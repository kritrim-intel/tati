//! Local evaluation snapshot browser and optional registered suite runner.

use super::{
    Dataset, DetailedReport, EvalSnapshotStore, EvaluationSnapshot, RepeatedReport,
    SnapshotStoreError, Suite,
};
use crate::{agent::Agent, model::ChatModel};
use axum::{
    Json, Router,
    extract::{Path, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::{get, post},
};
use std::{
    net::{Ipv4Addr, SocketAddr},
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

const HTML: &str = include_str!("../../tools/eval-viewer/dist/index.html");
const JS: &str = include_str!("../../tools/eval-viewer/dist/app.js");
const LICENSES: &str = include_str!("../../tools/eval-viewer/dist/THIRD_PARTY_LICENSES.txt");
const CSS: &str = include_str!("../../tools/eval-viewer/dist/app.css");

#[derive(Clone)]
struct UiState {
    store: Arc<dyn EvalSnapshotStore>,
    host: String,
    suites: Arc<Vec<RegisteredSuite>>,
    job: Arc<tokio::sync::Mutex<Option<RunStatus>>>,
    stop: tokio_util::sync::CancellationToken,
    cancel: Arc<tokio::sync::Mutex<Option<tokio_util::sync::CancellationToken>>>,
}

/// A suite the application explicitly allows the local UI to run.
#[derive(Clone)]
pub struct RegisteredSuite {
    /// Unique ASCII name (letters, digits, hyphens and underscores; at most 128).
    pub name: String,
    /// The cases to evaluate.
    pub dataset: Dataset,
    /// Agent reused across cases and repetitions.
    pub agent: Arc<Agent>,
    /// Optional judge reused across cases.
    pub judge: Option<Arc<dyn ChatModel>>,
    /// Number of dataset repetitions (at most 100; at most 500 attempts).
    pub repeats: NonZeroUsize,
}

#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum RunState {
    Running,
    Cancelling,
    Completed,
    Failed,
    Cancelled,
}

#[derive(Debug)]
enum RunError {
    Cancelled,
    ServerStopped,
    Other(String),
}

#[derive(Clone, serde::Serialize)]
struct RunStatus {
    id: u64,
    suite: String,
    completed: usize,
    total: usize,
    status: RunState,
    snapshot: Option<String>,
    error: Option<String>,
}
static NEXT_RUN: AtomicU64 = AtomicU64::new(1);

fn validate_suites(suites: &[RegisteredSuite]) -> std::io::Result<()> {
    let mut names = std::collections::HashSet::new();
    for suite in suites {
        let attempts = suite.dataset.cases.len().checked_mul(suite.repeats.get());
        let error = if !super::history::valid_name(&suite.name) {
            Some("invalid name")
        } else if !names.insert(&suite.name) {
            Some("duplicate name")
        } else if suite.repeats.get() > 100 || !matches!(attempts, Some(1..=500)) {
            Some("attempt count must be between 1 and 500, with at most 100 repeats")
        } else {
            None
        };
        if let Some(error) = error {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                format!("suite {:?}: {error}", suite.name),
            ));
        }
    }
    Ok(())
}
async fn suites(State(state): State<UiState>) -> Json<Vec<String>> {
    Json(
        state
            .suites
            .iter()
            .map(|suite| suite.name.clone())
            .collect(),
    )
}
async fn run_status(State(state): State<UiState>) -> Json<Option<RunStatus>> {
    Json(state.job.lock().await.clone())
}
async fn start_run(
    State(state): State<UiState>,
    Path(name): Path<String>,
) -> Result<(StatusCode, Json<RunStatus>), (StatusCode, &'static str)> {
    let suite = state
        .suites
        .iter()
        .find(|suite| suite.name == name)
        .cloned()
        .ok_or((StatusCode::NOT_FOUND, "suite not found"))?;
    let mut job = state.job.lock().await;
    if job
        .as_ref()
        .is_some_and(|job| matches!(job.status, RunState::Running | RunState::Cancelling))
    {
        return Err((StatusCode::CONFLICT, "an evaluation is already running"));
    }
    let id = NEXT_RUN.fetch_add(1, Ordering::Relaxed);
    let status = RunStatus {
        id,
        suite: suite.name.clone(),
        completed: 0,
        total: suite.dataset.cases.len() * suite.repeats.get(),
        status: RunState::Running,
        snapshot: None,
        error: None,
    };
    let cancel = tokio_util::sync::CancellationToken::new();
    *state.cancel.lock().await = Some(cancel.clone());
    *job = Some(status.clone());
    drop(job);
    let worker_state = state.clone();
    let stop = state.stop.clone();
    let worker = tokio::spawn(async move {
        execute_suite_with_cancel(worker_state, suite, id, stop, cancel).await
    });
    tokio::spawn(async move {
        let result = worker
            .await
            .unwrap_or_else(|e| Err(RunError::Other(e.to_string())));
        if let Some(job) = state.job.lock().await.as_mut().filter(|job| job.id == id) {
            match result {
                Ok(name) => {
                    job.status = RunState::Completed;
                    job.snapshot = Some(name);
                }
                Err(error) => {
                    job.status = if matches!(error, RunError::Cancelled) {
                        RunState::Cancelled
                    } else {
                        RunState::Failed
                    };
                    job.error = Some(match error {
                        RunError::Cancelled => "cancelled".into(),
                        RunError::ServerStopped => "server stopped".into(),
                        RunError::Other(error) => error,
                    });
                }
            }
        }
    });
    Ok((StatusCode::ACCEPTED, Json(status)))
}

#[cfg(test)]
async fn execute_suite(state: UiState, suite: RegisteredSuite, id: u64) -> Result<String, String> {
    execute_suite_with_cancel(state, suite, id, Default::default(), Default::default())
        .await
        .map_err(|e| format!("{e:?}"))
}

async fn execute_suite_with_cancel(
    state: UiState,
    suite: RegisteredSuite,
    id: u64,
    stop: tokio_util::sync::CancellationToken,
    cancel: tokio_util::sync::CancellationToken,
) -> Result<String, RunError> {
    let interrupted = || {
        if stop.is_cancelled() {
            Some(RunError::ServerStopped)
        } else if cancel.is_cancelled() {
            Some(RunError::Cancelled)
        } else {
            None
        }
    };
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|e| RunError::Other(e.to_string()))?
        .as_nanos();
    let suffix = format!("{}-{time}-{id}", std::process::id());
    let final_name = format!("ui-complete-{suffix}");
    let partial_name = format!("ui-partial-{suffix}");
    let mut runs = Vec::new();
    for repeat in 0..suite.repeats.get() {
        let mut cases = Vec::new();
        for case in &suite.dataset.cases {
            if let Some(error) = interrupted() {
                return Err(error);
            }
            let case_cancel = tokio_util::sync::CancellationToken::new();
            let one_case = Suite {
                cases: vec![case.clone()],
                judge: suite.judge.clone(),
            };
            let report = one_case.run_detailed_with_cancel(&suite.agent, case_cancel.clone());
            tokio::pin!(report);
            let report = tokio::select! {
                report = &mut report => report,
                () = stop.cancelled() => { case_cancel.cancel(); report.await },
                () = cancel.cancelled() => { case_cancel.cancel(); report.await },
            };
            if let Some(error) = interrupted() {
                return Err(error);
            }
            cases.extend(report.cases);
            if let Some(job) = state.job.lock().await.as_mut().filter(|job| job.id == id) {
                job.completed += 1;
            }
        }
        runs.push(DetailedReport { cases });
        let snapshot = EvaluationSnapshot {
            report: RepeatedReport {
                dataset: suite.dataset.name.clone(),
                runs: runs.clone(),
            },
            dataset: suite.dataset.clone(),
        };
        let name = if repeat + 1 == suite.repeats.get() {
            &final_name
        } else {
            &partial_name
        };
        state
            .store
            .save(name, &snapshot)
            .await
            .map_err(|e| RunError::Other(e.to_string()))?;
        if let Some(job) = state.job.lock().await.as_mut().filter(|job| job.id == id) {
            job.snapshot = Some(name.clone());
        }
        if let Some(error) = interrupted() {
            return Err(error);
        }
    }
    Ok(final_name)
}

async fn cancel_run(
    State(state): State<UiState>,
    Path(id): Path<u64>,
) -> Result<StatusCode, StatusCode> {
    let mut job = state.job.lock().await;
    if !job
        .as_ref()
        .is_some_and(|job| job.id == id && job.status == RunState::Running)
    {
        return Err(StatusCode::CONFLICT);
    }
    if let Some(token) = state.cancel.lock().await.as_ref() {
        token.cancel();
    }
    if let Some(job) = job.as_mut() {
        job.status = RunState::Cancelling;
    }
    Ok(StatusCode::ACCEPTED)
}

async fn check_host(
    State(state): State<UiState>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok());
    let default_host = state.host.strip_suffix(":80");
    let allowed =
        host == Some(state.host.as_str()) || default_host.is_some_and(|h| host == Some(h));
    let origin_host = default_host.unwrap_or(&state.host);
    let origin_ok = req.method() == axum::http::Method::GET
        || req
            .headers()
            .get(header::ORIGIN)
            .and_then(|value| value.to_str().ok())
            == Some(format!("http://{origin_host}").as_str());
    let mut response = if allowed && origin_ok {
        next.run(req).await
    } else {
        StatusCode::FORBIDDEN.into_response()
    };
    response.headers_mut().insert(
        header::CACHE_CONTROL,
        header::HeaderValue::from_static("no-store"),
    );
    response.headers_mut().insert(
        header::X_CONTENT_TYPE_OPTIONS,
        header::HeaderValue::from_static("nosniff"),
    );
    response.headers_mut().insert(
        header::CONTENT_SECURITY_POLICY,
        header::HeaderValue::from_static(
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        ),
    );
    response
}
async fn index() -> Html<&'static str> {
    Html(HTML)
}
async fn js() -> ([(header::HeaderName, &'static str); 1], &'static str) {
    (
        [(header::CONTENT_TYPE, "text/javascript; charset=utf-8")],
        JS,
    )
}
async fn css() -> ([(header::HeaderName, &'static str); 1], &'static str) {
    ([(header::CONTENT_TYPE, "text/css; charset=utf-8")], CSS)
}
async fn licenses() -> &'static str {
    LICENSES
}
async fn list(State(s): State<UiState>) -> Result<Json<Vec<String>>, StatusCode> {
    s.store.list().await.map(Json).map_err(map_error)
}
#[derive(serde::Serialize)]
struct SnapshotView {
    snapshot: EvaluationSnapshot,
    passed: Vec<Vec<bool>>,
}
async fn load(
    State(s): State<UiState>,
    Path(name): Path<String>,
) -> Result<Json<SnapshotView>, StatusCode> {
    if !super::history::valid_name(&name) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let snapshot = s.store.load(&name).await.map_err(map_error)?;
    let passed = snapshot
        .report
        .runs
        .iter()
        .map(|run| run.cases.iter().map(|case| case.passed()).collect())
        .collect();
    Ok(Json(SnapshotView { snapshot, passed }))
}
async fn compare(
    State(s): State<UiState>,
    Path((base, candidate)): Path<(String, String)>,
) -> Result<Json<super::Comparison>, (StatusCode, String)> {
    if !super::history::valid_name(&base) || !super::history::valid_name(&candidate) {
        return Err((StatusCode::BAD_REQUEST, "Invalid snapshot name".into()));
    }
    let baseline = s
        .store
        .load(&base)
        .await
        .map_err(|e| (map_error(e), "Cannot load baseline".into()))?;
    let candidate = s
        .store
        .load(&candidate)
        .await
        .map_err(|e| (map_error(e), "Cannot load candidate".into()))?;
    baseline
        .compare(&candidate)
        .map(Json)
        .map_err(|e| (StatusCode::UNPROCESSABLE_ENTITY, e.to_string()))
}
fn map_error(e: SnapshotStoreError) -> StatusCode {
    match e {
        SnapshotStoreError::NotFound(_) => StatusCode::NOT_FOUND,
        SnapshotStoreError::InvalidName(_) => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}
fn router(state: UiState) -> Router {
    Router::new()
        .route("/", get(index))
        .route("/app.js", get(js))
        .route("/app.css", get(css))
        .route("/licenses", get(licenses))
        .route("/api/suites", get(suites))
        .route("/api/run", get(run_status))
        .route("/api/run/{id}/cancel", post(cancel_run))
        .route("/api/suites/{name}/run", post(start_run))
        .route("/api/snapshots", get(list))
        .route("/api/snapshots/{name}", get(load))
        .route("/api/compare/{baseline}/{candidate}", get(compare))
        .layer(middleware::from_fn_with_state(state.clone(), check_host))
        .with_state(state)
}

/// Bind a loopback-only listener and serve the UI until the task is cancelled.
///
/// The application supplies a store; no agent or model is created by the UI. The UI
/// exposes saved snapshots, which can contain sensitive data, to local browser users.
/// A nonzero port is required so the browser URL is known to the caller.
pub async fn serve(store: Arc<dyn EvalSnapshotStore>, port: u16) -> std::io::Result<()> {
    serve_with_suites(store, Vec::new(), port).await
}

/// Serve the UI with explicitly registered suites that may be launched by local users.
///
/// At most one run executes at once. Run status is in memory and is lost on restart.
/// Any local process able to connect may run the supplied agents and tools. Only
/// same-origin browser requests may start jobs; register trusted capabilities only.
pub async fn serve_with_suites(
    store: Arc<dyn EvalSnapshotStore>,
    suites: Vec<RegisteredSuite>,
    port: u16,
) -> std::io::Result<()> {
    validate_suites(&suites)?;
    if port == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "port must be nonzero",
        ));
    }
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let listener = tokio::net::TcpListener::bind(address).await?;
    let stop = tokio_util::sync::CancellationToken::new();
    let _stop_on_drop = stop.clone().drop_guard();
    axum::serve(
        listener,
        router(UiState {
            store,
            host: address.to_string(),
            suites: Arc::new(suites),
            job: Arc::new(tokio::sync::Mutex::new(None)),
            stop,
            cancel: Arc::new(tokio::sync::Mutex::new(None)),
        }),
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agent::Agent,
        eval::{Case, Check, Dataset, SnapshotStore},
        testing::{MockModel, Turn},
    };
    use std::{
        num::NonZeroUsize,
        time::{SystemTime, UNIX_EPOCH},
    };

    struct PendingModel(tokio::sync::Notify);
    #[async_trait::async_trait]
    impl ChatModel for PendingModel {
        async fn count_tokens(
            &self,
            _request: &crate::model::ChatRequest,
        ) -> Result<crate::model::TokenCount, crate::error::ModelError> {
            Ok(crate::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<crate::model::ModelInfo, crate::error::ModelError> {
            Ok(crate::model::ModelInfo::default())
        }

        async fn chat(
            &self,
            _: crate::model::ChatRequest,
        ) -> Result<crate::model::ChatResponse, crate::error::ModelError> {
            self.0.notify_one();
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn cancels_pending_agent_and_judge() {
        for judge_case in [false, true] {
            for shutdown in [false, true] {
                let pending = Arc::new(PendingModel(tokio::sync::Notify::new()));
                let model: Arc<dyn ChatModel> = if judge_case {
                    Arc::new(MockModel::new([Turn::text("yes")]))
                } else {
                    pending.clone()
                };
                let suite = RegisteredSuite {
                    name: "test".into(),
                    dataset: Dataset {
                        name: "test".into(),
                        cases: vec![Case {
                            name: "case".into(),
                            task: "question".into(),
                            checks: vec![],
                            rubric: judge_case.then(|| "judge".into()),
                        }],
                    },
                    agent: Arc::new(
                        Agent::builder("test", model)
                            .instructions("Answer.")
                            .build()
                            .unwrap(),
                    ),
                    judge: judge_case.then(|| pending.clone() as Arc<dyn ChatModel>),
                    repeats: NonZeroUsize::new(1).unwrap(),
                };
                let state = UiState {
                    store: Arc::new(SnapshotStore::new(
                        std::env::temp_dir().join("tati-unused-cancel-test"),
                    )),
                    host: "127.0.0.1:1".into(),
                    suites: Arc::new(vec![]),
                    job: Arc::new(tokio::sync::Mutex::new(None)),
                    stop: Default::default(),
                    cancel: Arc::new(tokio::sync::Mutex::new(None)),
                };
                let stop = tokio_util::sync::CancellationToken::new();
                let cancel = tokio_util::sync::CancellationToken::new();
                let worker = tokio::spawn(execute_suite_with_cancel(
                    state,
                    suite,
                    1,
                    stop.clone(),
                    cancel.clone(),
                ));
                tokio::time::timeout(std::time::Duration::from_secs(5), pending.0.notified())
                    .await
                    .unwrap();
                if shutdown {
                    stop.cancel();
                } else {
                    cancel.cancel();
                }
                let result = tokio::time::timeout(std::time::Duration::from_secs(5), worker)
                    .await
                    .unwrap()
                    .unwrap();
                assert!(matches!(
                    result,
                    Err(RunError::Cancelled | RunError::ServerStopped)
                ));
            }
        }
    }

    #[tokio::test]
    async fn serves_saved_runs_and_validates_comparisons_and_host() {
        let path = std::env::temp_dir().join(format!(
            "tati-ui-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = Arc::new(SnapshotStore::new(&path));
        let agent = Agent::builder("test", Arc::new(MockModel::new([Turn::text("yes")])))
            .instructions("Answer the question.")
            .build()
            .unwrap();
        let dataset = Dataset {
            name: "sample".into(),
            cases: vec![Case {
                name: "case".into(),
                task: "question".into(),
                checks: vec![Check::AnswerEquals("yes".into())],
                rubric: None,
            }],
        };
        let snapshot = dataset
            .run_snapshot(&agent, None, NonZeroUsize::new(1).unwrap())
            .await;
        store.save("baseline", &snapshot).await.unwrap();
        let mut different = snapshot.clone();
        different.dataset.name = "different".into();
        different.report.dataset = "different".into();
        store.save("different", &different).await.unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(
            axum::serve(
                listener,
                router(UiState {
                    store,
                    host: addr.to_string(),
                    suites: Arc::new(Vec::new()),
                    job: Arc::new(tokio::sync::Mutex::new(None)),
                    stop: tokio_util::sync::CancellationToken::new(),
                    cancel: Arc::new(tokio::sync::Mutex::new(None)),
                }),
            )
            .into_future(),
        );
        let client = reqwest::Client::new();
        let url = format!("http://{addr}");
        let names: Vec<String> = client
            .get(format!("{url}/api/snapshots"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(names, ["baseline", "different"]);
        let view: serde_json::Value = client
            .get(format!("{url}/api/snapshots/baseline"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(view["passed"][0][0], true);
        assert_eq!(
            client
                .get(format!("{url}/api/compare/baseline/baseline"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            client
                .get(format!("{url}/api/snapshots/missing"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::NOT_FOUND
        );
        let mismatch = client
            .get(format!("{url}/api/compare/baseline/different"))
            .send()
            .await
            .unwrap();
        assert_eq!(mismatch.status(), StatusCode::UNPROCESSABLE_ENTITY);
        assert!(mismatch.text().await.unwrap().contains("dataset"));
        assert_eq!(
            client
                .get(format!("{url}/api/snapshots/bad%20name"))
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::BAD_REQUEST
        );
        let forbidden = client
            .get(format!("{url}/"))
            .header(header::HOST, "attacker.example")
            .send()
            .await
            .unwrap();
        assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
        assert_eq!(
            forbidden.headers()[header::X_CONTENT_TYPE_OPTIONS],
            "nosniff"
        );
        assert!(
            client
                .get(format!("{url}/app.js"))
                .send()
                .await
                .unwrap()
                .text()
                .await
                .unwrap()
                .contains("Tati evaluations")
        );
        task.abort();
        let _ = std::fs::remove_dir_all(path);
    }
    struct GatedStore {
        inner: SnapshotStore,
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
        fail: bool,
        gated: std::sync::atomic::AtomicBool,
    }
    #[async_trait::async_trait]
    impl EvalSnapshotStore for GatedStore {
        async fn save(
            &self,
            name: &str,
            snapshot: &EvaluationSnapshot,
        ) -> Result<(), SnapshotStoreError> {
            let first = !self.gated.swap(true, Ordering::SeqCst);
            if first {
                self.entered.notify_one();
                self.release.notified().await;
            }
            if self.fail && !first {
                return Err(std::io::Error::other("test storage failure").into());
            }
            self.inner.save(name, snapshot).await
        }
        async fn load(&self, name: &str) -> Result<EvaluationSnapshot, SnapshotStoreError> {
            self.inner.load(name).await
        }
        async fn list(&self) -> Result<Vec<String>, SnapshotStoreError> {
            self.inner.list().await
        }
    }
    async fn exercise_job(fail: bool, cancel: bool, api_cancel: bool) {
        let path = std::env::temp_dir().join(format!(
            "tati-ui-run-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = Arc::new(GatedStore {
            inner: SnapshotStore::new(&path),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            fail,
            gated: std::sync::atomic::AtomicBool::new(false),
        });
        let agent = Arc::new(
            Agent::builder(
                "test",
                Arc::new(MockModel::new([Turn::text("yes"), Turn::text("yes")])),
            )
            .instructions("Answer.")
            .build()
            .unwrap(),
        );
        let suite = RegisteredSuite {
            name: "sample".into(),
            dataset: Dataset {
                name: "sample".into(),
                cases: vec![Case {
                    name: "case".into(),
                    task: "question".into(),
                    checks: vec![Check::AnswerEquals("yes".into())],
                    rubric: None,
                }],
            },
            agent,
            judge: None,
            repeats: NonZeroUsize::new(2).unwrap(),
        };
        assert!(validate_suites(&[suite.clone(), suite.clone()]).is_err());
        let stop = tokio_util::sync::CancellationToken::new();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(
            axum::serve(
                listener,
                router(UiState {
                    store: store.clone(),
                    host: addr.to_string(),
                    suites: Arc::new(vec![suite]),
                    job: Arc::new(tokio::sync::Mutex::new(None)),
                    stop: stop.clone(),
                    cancel: Arc::new(tokio::sync::Mutex::new(None)),
                }),
            )
            .into_future(),
        );
        let client = reqwest::Client::new();
        let url = format!("http://{addr}");
        let endpoint = format!("{url}/api/suites/sample/run");
        assert_eq!(
            client
                .post(&endpoint)
                .header(header::ORIGIN, "https://evil.example")
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            client.post(&endpoint).send().await.unwrap().status(),
            StatusCode::FORBIDDEN
        );
        let first = client.post(&endpoint).header(header::ORIGIN, &url).send();
        let second = client.post(&endpoint).header(header::ORIGIN, &url).send();
        let (first, second) = tokio::join!(first, second);
        let statuses = [first.unwrap().status(), second.unwrap().status()];
        assert!(statuses.contains(&StatusCode::ACCEPTED));
        assert!(statuses.contains(&StatusCode::CONFLICT));
        tokio::time::timeout(std::time::Duration::from_secs(5), store.entered.notified())
            .await
            .unwrap();
        let status: serde_json::Value = client
            .get(format!("{url}/api/run"))
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        assert_eq!(status["completed"], 1);
        assert_eq!(status["total"], 2);
        assert_eq!(status["status"], "running");
        assert_eq!(
            client
                .post(&endpoint)
                .header(header::ORIGIN, &url)
                .send()
                .await
                .unwrap()
                .status(),
            StatusCode::CONFLICT
        );
        if api_cancel {
            let endpoint = format!("{url}/api/run/{}/cancel", status["id"].as_u64().unwrap());
            assert_eq!(
                client
                    .post(&endpoint)
                    .header(header::ORIGIN, "https://evil.example")
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                client
                    .post(&endpoint)
                    .header(header::ORIGIN, &url)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::ACCEPTED
            );
        } else if cancel {
            stop.cancel();
        } else {
            store.release.notify_one();
        }
        if api_cancel {
            let pending: serde_json::Value = client
                .get(format!("{url}/api/run"))
                .send()
                .await
                .unwrap()
                .json()
                .await
                .unwrap();
            assert_eq!(pending["status"], "cancelling");
            assert_eq!(
                client
                    .post(&endpoint)
                    .header(header::ORIGIN, &url)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::CONFLICT
            );
        }
        if cancel || api_cancel {
            store.release.notify_one();
        }
        let status = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let status: serde_json::Value = client
                    .get(format!("{url}/api/run"))
                    .send()
                    .await
                    .unwrap()
                    .json()
                    .await
                    .unwrap();
                if status["status"] != "running" && status["status"] != "cancelling" {
                    break status;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        if api_cancel {
            assert_eq!(status["status"], "cancelled");
            let name = status["snapshot"].as_str().unwrap();
            assert_eq!(store.load(name).await.unwrap().report.runs.len(), 1);
        } else if cancel {
            assert_eq!(status["status"], "failed");
            assert_eq!(status["error"], "server stopped");
            let name = status["snapshot"].as_str().unwrap();
            assert_eq!(store.load(name).await.unwrap().report.runs.len(), 1);
        } else if fail {
            assert_eq!(status["status"], "failed");
            assert!(
                status["error"]
                    .as_str()
                    .unwrap()
                    .contains("test storage failure")
            );
            let name = status["snapshot"].as_str().unwrap();
            assert_eq!(store.load(name).await.unwrap().report.runs.len(), 1);
        } else {
            assert_eq!(status["status"], "completed");
            let name = status["snapshot"].as_str().unwrap();
            let saved = store.load(name).await.unwrap();
            assert_eq!(saved.report.runs.len(), 2);
            assert_eq!(
                client
                    .post(&endpoint)
                    .header(header::ORIGIN, &url)
                    .send()
                    .await
                    .unwrap()
                    .status(),
                StatusCode::ACCEPTED
            );
            tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    let next: serde_json::Value = client
                        .get(format!("{url}/api/run"))
                        .send()
                        .await
                        .unwrap()
                        .json()
                        .await
                        .unwrap();
                    if next["status"] != "running" {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
        server.abort();
        let _ = std::fs::remove_dir_all(path);
    }
    #[tokio::test]
    async fn starts_registered_suites_and_saves_progress() {
        exercise_job(false, false, false).await;
    }
    #[tokio::test]
    async fn surfaces_snapshot_store_failure() {
        exercise_job(true, false, false).await;
    }
    #[tokio::test]
    async fn stops_an_active_run_on_shutdown_signal() {
        exercise_job(false, true, false).await;
    }
    #[tokio::test]
    async fn cancels_an_active_run_from_same_origin() {
        exercise_job(false, false, true).await;
    }
    #[test]
    fn validates_registered_suite_names_and_limits() {
        let agent = Arc::new(
            Agent::builder("test", Arc::new(MockModel::new([Turn::text("yes")])))
                .instructions("Answer.")
                .build()
                .unwrap(),
        );
        let mut suite = RegisteredSuite {
            name: "sample".into(),
            dataset: Dataset {
                name: "sample".into(),
                cases: vec![Case {
                    name: "case".into(),
                    task: "question".into(),
                    checks: vec![],
                    rubric: None,
                }],
            },
            agent,
            judge: None,
            repeats: NonZeroUsize::new(1).unwrap(),
        };
        assert!(validate_suites(&[suite.clone()]).is_ok());
        assert!(validate_suites(&[suite.clone(), suite.clone()]).is_err());
        suite.name = "bad name".into();
        assert!(validate_suites(&[suite.clone()]).is_err());
        suite.name = "sample".into();
        suite.repeats = NonZeroUsize::new(101).unwrap();
        assert!(validate_suites(&[suite.clone()]).is_err());
        suite.repeats = NonZeroUsize::new(1).unwrap();
        suite.dataset.cases = vec![suite.dataset.cases[0].clone(); 501];
        assert!(validate_suites(&[suite]).is_err());
    }
    #[tokio::test]
    async fn saves_completed_repeats_under_distinct_partial_and_final_names() {
        let path = std::env::temp_dir().join(format!(
            "tati-ui-direct-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = Arc::new(SnapshotStore::new(&path));
        let agent = Arc::new(
            Agent::builder(
                "test",
                Arc::new(MockModel::new([Turn::text("yes"), Turn::text("yes")])),
            )
            .instructions("Answer.")
            .build()
            .unwrap(),
        );
        let suite = RegisteredSuite {
            name: "sample".into(),
            dataset: Dataset {
                name: "sample".into(),
                cases: vec![Case {
                    name: "case".into(),
                    task: "question".into(),
                    checks: vec![],
                    rubric: None,
                }],
            },
            agent,
            judge: None,
            repeats: NonZeroUsize::new(2).unwrap(),
        };
        let job = Arc::new(tokio::sync::Mutex::new(Some(RunStatus {
            id: 1,
            suite: "sample".into(),
            completed: 0,
            total: 2,
            status: RunState::Running,
            snapshot: None,
            error: None,
        })));
        let state = UiState {
            store: store.clone(),
            host: "127.0.0.1:8090".into(),
            suites: Arc::new(vec![]),
            job: job.clone(),
            stop: tokio_util::sync::CancellationToken::new(),
            cancel: Arc::new(tokio::sync::Mutex::new(None)),
        };
        let final_name = execute_suite(state, suite, 1).await.unwrap();
        let names = store.list().await.unwrap();
        assert_eq!(names.len(), 2);
        assert!(final_name.starts_with("ui-complete-"));
        let partial = names
            .iter()
            .find(|name| name.starts_with("ui-partial-"))
            .unwrap();
        assert_eq!(store.load(partial).await.unwrap().report.runs.len(), 1);
        assert_eq!(store.load(&final_name).await.unwrap().report.runs.len(), 2);
        assert_eq!(job.lock().await.as_ref().unwrap().completed, 2);
        let _ = std::fs::remove_dir_all(path);
    }
    #[tokio::test]
    async fn cancellation_is_scoped_to_the_active_run() {
        let token = tokio_util::sync::CancellationToken::new();
        let state = UiState {
            store: Arc::new(SnapshotStore::new(std::env::temp_dir())),
            host: "127.0.0.1:8090".into(),
            suites: Arc::new(vec![]),
            job: Arc::new(tokio::sync::Mutex::new(Some(RunStatus {
                id: 7,
                suite: "sample".into(),
                completed: 0,
                total: 1,
                status: RunState::Running,
                snapshot: None,
                error: None,
            }))),
            stop: tokio_util::sync::CancellationToken::new(),
            cancel: Arc::new(tokio::sync::Mutex::new(Some(token.clone()))),
        };
        assert_eq!(
            cancel_run(State(state.clone()), Path(8)).await.unwrap_err(),
            StatusCode::CONFLICT
        );
        assert!(!token.is_cancelled());
        assert_eq!(
            cancel_run(State(state), Path(7)).await.unwrap(),
            StatusCode::ACCEPTED
        );
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn keeps_the_prior_repeat_if_a_later_save_fails() {
        let path = std::env::temp_dir().join(format!(
            "tati-ui-partial-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let store = Arc::new(GatedStore {
            inner: SnapshotStore::new(&path),
            entered: tokio::sync::Notify::new(),
            release: tokio::sync::Notify::new(),
            fail: true,
            gated: std::sync::atomic::AtomicBool::new(false),
        });
        store.release.notify_one();
        let agent = Arc::new(
            Agent::builder(
                "test",
                Arc::new(MockModel::new([Turn::text("yes"), Turn::text("yes")])),
            )
            .instructions("Answer.")
            .build()
            .unwrap(),
        );
        let suite = RegisteredSuite {
            name: "sample".into(),
            dataset: Dataset {
                name: "sample".into(),
                cases: vec![Case {
                    name: "case".into(),
                    task: "question".into(),
                    checks: vec![],
                    rubric: None,
                }],
            },
            agent,
            judge: None,
            repeats: NonZeroUsize::new(2).unwrap(),
        };
        let job = Arc::new(tokio::sync::Mutex::new(Some(RunStatus {
            id: 1,
            suite: "sample".into(),
            completed: 0,
            total: 2,
            status: RunState::Running,
            snapshot: None,
            error: None,
        })));
        let state = UiState {
            store: store.clone(),
            host: "127.0.0.1:8090".into(),
            suites: Arc::new(vec![]),
            job: job.clone(),
            stop: tokio_util::sync::CancellationToken::new(),
            cancel: Arc::new(tokio::sync::Mutex::new(None)),
        };
        assert!(
            execute_suite(state, suite, 1)
                .await
                .unwrap_err()
                .contains("test storage failure")
        );
        let name = job.lock().await.as_ref().unwrap().snapshot.clone().unwrap();
        assert!(name.starts_with("ui-partial-"));
        assert_eq!(store.load(&name).await.unwrap().report.runs.len(), 1);
        let _ = std::fs::remove_dir_all(path);
    }
}
