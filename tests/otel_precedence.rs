//! The application's own subscriber wins: tati installs nothing over it and logs why export
//! did not start. Case 2 runs as a child process, because the subscriber is global.

mod otel_support;

use std::sync::Arc;

use otel_support::Collector;
use tati::agent::{Agent, Context};
use tati::otel::{OtelError, OtelOptions, start};
use tati::testing::MockModel;
use tracing::field::{Field, Visit};
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

/// Prints every event message, so a parent process can read what was logged.
struct PrintEvents;

struct Message(String);

impl Visit for Message {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.0 = format!("{value:?}");
        }
    }
}

impl Subscriber for PrintEvents {
    fn enabled(&self, _: &Metadata<'_>) -> bool {
        true
    }
    fn new_span(&self, _: &Attributes<'_>) -> Id {
        Id::from_u64(1)
    }
    fn record(&self, _: &Id, _: &Record<'_>) {}
    fn record_follows_from(&self, _: &Id, _: &Id) {}
    fn event(&self, event: &Event<'_>) {
        let mut message = Message(String::new());
        event.record(&mut message);
        println!("EVENT {}", message.0);
    }
    fn enter(&self, _: &Id) {}
    fn exit(&self, _: &Id) {}
}

#[tokio::test]
async fn an_existing_subscriber_is_left_alone_and_the_reason_is_logged() {
    let collector = Collector::start().await;
    let exe = std::env::current_exe().unwrap();
    let url = collector.url.clone();
    let output = tokio::task::spawn_blocking(move || {
        std::process::Command::new(exe)
            .args(["precedence_child", "--exact", "--nocapture"])
            .env("TATI_OTEL_CHILD", "1")
            .env("TATI_ENABLE_OTEL", "true")
            .env("OTEL_EXPORTER_OTLP_ENDPOINT", url)
            .output()
            .unwrap()
    })
    .await
    .unwrap();

    let out = String::from_utf8_lossy(&output.stdout);
    assert!(output.status.success(), "{out}");
    assert!(
        out.contains("EVENT telemetry export did not start"),
        "{out}"
    );
    assert!(out.contains("EXPLICIT SubscriberInstalled"), "{out}");
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
    assert!(collector.paths().is_empty(), "nothing may be exported");
}

/// Runs only as the child of the test above.
#[tokio::test]
async fn precedence_child() {
    if std::env::var("TATI_OTEL_CHILD").is_err() {
        return;
    }
    tracing::subscriber::set_global_default(PrintEvents).unwrap();
    Agent::builder("mine", Arc::new(MockModel::from_texts(["ok"])))
        .instructions("Be brief.")
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    let explicit = start(OtelOptions::new());
    assert_eq!(explicit, Err(OtelError::SubscriberInstalled));
    println!("EXPLICIT SubscriberInstalled");
}
