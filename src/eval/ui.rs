//! Local, read-only evaluation snapshot UI.

use super::{EvalSnapshotStore, EvaluationSnapshot, SnapshotStoreError};
use axum::{
    Json, Router,
    extract::{Path, State},
    http::{StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response},
    routing::get,
};
use std::{
    net::{Ipv4Addr, SocketAddr},
    sync::Arc,
};

const HTML: &str = include_str!("../../tools/eval-viewer/dist/index.html");
const JS: &str = include_str!("../../tools/eval-viewer/dist/app.js");
const LICENSES: &str = include_str!("../../tools/eval-viewer/dist/THIRD_PARTY_LICENSES.txt");
const CSS: &str = include_str!("../../tools/eval-viewer/dist/app.css");

#[derive(Clone)]
struct UiState {
    store: Arc<dyn EvalSnapshotStore>,
    host: String,
}

async fn check_host(
    State(state): State<UiState>,
    req: axum::extract::Request,
    next: Next,
) -> Response {
    let allowed = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        == Some(state.host.as_str());
    let mut response = if allowed {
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
    if port == 0 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "port must be nonzero",
        ));
    }
    let address = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    let listener = tokio::net::TcpListener::bind(address).await?;
    axum::serve(
        listener,
        router(UiState {
            store,
            host: address.to_string(),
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
}
