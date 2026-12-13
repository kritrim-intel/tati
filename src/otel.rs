//! Export tati's spans to an OpenTelemetry backend such as Jaeger, with the `otel` feature.
//!
//! With the feature compiled in, `TATI_ENABLE_OTEL=true` in the environment makes building an
//! agent start the export, once per process, with no code in the harness. [`start`] does the
//! same from code. Only traces are exported, and only what the `tracing` spans carry: names,
//! ids, counts, times and error kinds, never a prompt, a reply or memory text. No
//! OpenTelemetry type is part of this API.
//!
//! Export never fails or slows a run: an ended span is handed to a worker thread, which sends
//! it as soon as it can, so no buffer waits to fill. A collector that cannot be reached is
//! logged at most once a minute.

use std::fmt;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use opentelemetry::trace::TracerProvider as _;
use opentelemetry_otlp::{Protocol, SpanExporter as OtlpExporter, WithExportConfig};
use opentelemetry_sdk::Resource;
use opentelemetry_sdk::error::{OTelSdkError, OTelSdkResult};
use opentelemetry_sdk::trace::{SdkTracerProvider, Span, SpanData, SpanExporter, SpanProcessor};
use thiserror::Error;
use tracing_subscriber::Layer as _;
use tracing_subscriber::filter::filter_fn;
use tracing_subscriber::layer::SubscriberExt;

/// Turns export on from the environment.
pub const ENABLE_VARIABLE: &str = "TATI_ENABLE_OTEL";
/// Where the collector listens (standard OpenTelemetry variable).
pub const ENDPOINT_VARIABLE: &str = "OTEL_EXPORTER_OTLP_ENDPOINT";
/// The service name on every span (standard OpenTelemetry variable).
pub const SERVICE_VARIABLE: &str = "OTEL_SERVICE_NAME";
/// The collector a local Jaeger or OpenTelemetry Collector listens on.
pub const DEFAULT_ENDPOINT: &str = "http://localhost:4318";
/// The service name when none is set.
pub const DEFAULT_SERVICE_NAME: &str = "tati";

const EXPORT_TIMEOUT: Duration = Duration::from_secs(3);
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const LOG_INTERVAL: Duration = Duration::from_secs(60);

/// Why export did not start.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OtelError {
    /// The application already installed a global `tracing` subscriber, and tati leaves it
    /// alone. Add your own OpenTelemetry layer to it, or call [`start`] before installing it.
    #[error("a global tracing subscriber is already installed; tati leaves it alone")]
    SubscriberInstalled,
    /// The exporter or its worker could not be set up.
    #[error("cannot set up the OpenTelemetry export: {0}")]
    Setup(String),
}

/// Where to send traces and under which name. Every field has a default.
#[derive(Debug, Clone, Default)]
pub struct OtelOptions {
    endpoint: Option<String>,
    service_name: Option<String>,
}

impl OtelOptions {
    /// Options with every default.
    pub fn new() -> Self {
        Self::default()
    }

    /// Options read from `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_SERVICE_NAME`.
    pub fn from_env() -> Self {
        let read = |name| std::env::var(name).ok().filter(|v| !v.trim().is_empty());
        Self {
            endpoint: read(ENDPOINT_VARIABLE),
            service_name: read(SERVICE_VARIABLE),
        }
    }

    /// The collector's base URL (default [`DEFAULT_ENDPOINT`]); `/v1/traces` is added.
    pub fn endpoint(mut self, url: impl Into<String>) -> Self {
        self.endpoint = Some(url.into());
        self
    }

    /// The service name on every span (default [`DEFAULT_SERVICE_NAME`]).
    pub fn service_name(mut self, name: impl Into<String>) -> Self {
        self.service_name = Some(name.into());
        self
    }

    fn traces_url(&self) -> String {
        let base = self.endpoint.as_deref().unwrap_or(DEFAULT_ENDPOINT);
        format!("{}/v1/traces", base.trim_end_matches('/'))
    }
}

/// The export, once started.
struct Running {
    provider: SdkTracerProvider,
}

/// What the one start did. Held while setting up, so a `shutdown` cannot slip in between.
static STATE: Mutex<Option<Result<Running, OtelError>>> = Mutex::new(None);

/// Start the export with `options`, once per process: a second call changes nothing and
/// returns what the first did. Installs a global `tracing` subscriber with the export layer,
/// unless the application already installed one, which is [`OtelError::SubscriberInstalled`].
pub fn start(options: OtelOptions) -> Result<(), OtelError> {
    let mut state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    state
        .get_or_insert_with(|| setup(&options))
        .as_ref()
        .map(|_| ())
        .map_err(Clone::clone)
}

/// Start the export from the environment when `TATI_ENABLE_OTEL` is true (`1`, `true`, `yes`
/// or `on`). Called when an agent is built; does nothing otherwise, and a failure is logged,
/// never returned.
pub(crate) fn init_from_env() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let mut failure = None;
    ONCE.call_once(|| {
        let on = std::env::var(ENABLE_VARIABLE).is_ok_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
        if on {
            failure = start(OtelOptions::from_env()).err();
        }
    });
    // Logged after the `Once` is released: the application's subscriber runs here, and may
    // build an agent itself.
    if let Some(error) = failure {
        tracing::warn!(target: "tati", %error, "telemetry export did not start");
    }
}

/// Send what is still queued and stop the export. Safe to call at any time and more than
/// once, started or not. Spans are exported as they end, so this only matters for the last
/// few at exit; call it at the end of `main`.
pub fn shutdown() {
    let state = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(Ok(running)) = state.as_ref() {
        let _ = running.provider.shutdown_with_timeout(SHUTDOWN_TIMEOUT);
    }
}

fn setup(options: &OtelOptions) -> Result<Running, OtelError> {
    let setup = |what: &str, e: &dyn fmt::Display| OtelError::Setup(format!("{what}: {e}"));
    let exporter = OtlpExporter::builder()
        .with_http()
        .with_protocol(Protocol::HttpBinary)
        .with_endpoint(options.traces_url())
        .with_timeout(EXPORT_TIMEOUT)
        .build()
        .map_err(|e| setup("exporter", &e))?;
    let name = options
        .service_name
        .clone()
        .unwrap_or_else(|| DEFAULT_SERVICE_NAME.to_owned());
    let provider = SdkTracerProvider::builder()
        .with_span_processor(Immediate::start(exporter).map_err(|e| setup("worker", &e))?)
        .with_resource(Resource::builder().with_service_name(name).build())
        .build();
    // Only what tati itself records: a span or event of the application or of a dependency, with
    // whatever fields it carries, never leaves through here.
    let layer = tracing_opentelemetry::layer()
        .with_tracer(provider.tracer("tati"))
        .with_filter(filter_fn(|meta| meta.target() == "tati"));
    // The global slot decides, so a scoped subscriber that came and went does not count.
    if tracing::subscriber::set_global_default(tracing_subscriber::registry().with(layer)).is_err()
    {
        let _ = provider.shutdown_with_timeout(SHUTDOWN_TIMEOUT);
        return Err(OtelError::SubscriberInstalled);
    }
    Ok(Running { provider })
}

enum Message {
    Span(Box<SpanData>),
    /// Export what is queued, then answer.
    Flush(Sender<()>),
    /// Export what is queued, answer, and end the worker.
    Stop(Sender<()>),
}

/// Hands every ended span to a worker thread, which exports it right away. Ending a span never
/// waits for the network.
struct Immediate {
    tx: Mutex<Option<Sender<Message>>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    exporter: Arc<RwLock<OtlpExporter>>,
}

impl fmt::Debug for Immediate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Immediate")
    }
}

impl Immediate {
    fn start(exporter: OtlpExporter) -> Result<Self, std::io::Error> {
        let exporter = Arc::new(RwLock::new(exporter));
        let (tx, rx) = mpsc::channel();
        let (ready, started) = mpsc::channel();
        let used = exporter.clone();
        let worker = std::thread::Builder::new()
            .name("tati-otel".into())
            .spawn(move || {
                // Built here, so that a failure is reported and nothing is dropped elsewhere.
                match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(runtime) => {
                        let _ = ready.send(Ok(()));
                        work(&rx, &runtime, &used);
                    }
                    Err(error) => {
                        let _ = ready.send(Err(error));
                    }
                }
            })?;
        match started.recv() {
            Ok(Ok(())) => {}
            Ok(Err(error)) => return Err(error),
            Err(_) => return Err(std::io::Error::other("the export worker ended at once")),
        }
        Ok(Self {
            tx: Mutex::new(Some(tx)),
            worker: Mutex::new(Some(worker)),
            exporter,
        })
    }

    fn send(&self, message: Message) -> bool {
        let tx = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        tx.as_ref().is_some_and(|tx| tx.send(message).is_ok())
    }

    /// Ask the worker to export what is queued and answer. Whether it answered in time.
    fn flush(&self, timeout: Duration) -> bool {
        let (done, wait) = mpsc::channel();
        self.send(Message::Flush(done)) && wait.recv_timeout(timeout).is_ok()
    }

    /// Close the queue, export what is in it and end the worker. Whether that finished in
    /// time; a worker that did not is left to finish on its own.
    fn stop(&self, timeout: Duration) -> bool {
        let (done, wait) = mpsc::channel();
        // Taken and used under one lock: no span is queued after the stop message.
        let sent = self
            .tx
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .is_some_and(|tx| tx.send(Message::Stop(done)).is_ok());
        let finished = sent && wait.recv_timeout(timeout).is_ok();
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if finished && let Some(worker) = worker {
            let _ = worker.join();
        }
        finished || !sent
    }
}

impl SpanProcessor for Immediate {
    fn on_start(&self, _: &mut Span, _: &opentelemetry::Context) {}

    fn on_end(&self, span: SpanData) {
        self.send(Message::Span(Box::new(span)));
    }

    fn force_flush(&self) -> OTelSdkResult {
        if self.flush(SHUTDOWN_TIMEOUT) {
            Ok(())
        } else {
            Err(OTelSdkError::Timeout(SHUTDOWN_TIMEOUT))
        }
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        if self.stop(timeout) {
            Ok(())
        } else {
            Err(OTelSdkError::Timeout(timeout))
        }
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.exporter
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .set_resource(resource);
    }
}

/// Most spans one request carries.
const BATCH: usize = 512;

/// The worker: export whatever is queued as soon as it arrives.
fn work(
    rx: &Receiver<Message>,
    runtime: &tokio::runtime::Runtime,
    exporter: &RwLock<OtlpExporter>,
) {
    let mut last_logged: Option<Instant> = None;
    let mut export = |batch: &mut Vec<SpanData>| {
        if batch.is_empty() {
            return;
        }
        let batch = std::mem::take(batch);
        let exporter = exporter.read().unwrap_or_else(PoisonError::into_inner);
        if let Err(error) = runtime.block_on(exporter.export(batch))
            && last_logged.is_none_or(|at| at.elapsed() >= LOG_INTERVAL)
        {
            last_logged = Some(Instant::now());
            // Not through `tracing`: this export is the only subscriber there is.
            eprintln!("tati: telemetry export failed: {error}");
        }
    };
    let mut batch = Vec::new();
    while let Ok(first) = rx.recv() {
        let mut next = Some(first);
        while let Some(message) = next {
            match message {
                Message::Span(span) => {
                    batch.push(*span);
                    if batch.len() >= BATCH {
                        export(&mut batch);
                    }
                }
                Message::Flush(done) => {
                    export(&mut batch);
                    let _ = done.send(());
                }
                Message::Stop(done) => {
                    export(&mut batch);
                    let _ = done.send(());
                    return;
                }
            }
            next = rx.try_recv().ok();
        }
        export(&mut batch);
    }
}
