//! Seam: `Agent::run` with `MockModel`, the `otel` feature and `TATI_ENABLE_OTEL=true`, against
//! a local OTLP/HTTP collector. One process, one pipeline: the export starts when the first
//! agent is built. The other cases (variable off, an existing subscriber, an unreachable
//! collector) need a process of their own and live in `otel_*.rs`.

mod otel_support;

use std::sync::Arc;

use otel_support::Collector;
use tati::agent::{Agent, Context};
use tati::memory::{InMemoryStore, Memory, MemoryScope, RecallPolicy};
use tati::otel::{OtelOptions, shutdown, start};
use tati::testing::MockModel;

async fn collector() -> Collector {
    static ONCE: tokio::sync::OnceCell<Collector> = tokio::sync::OnceCell::const_new();
    ONCE.get_or_init(|| async {
        let collector = Collector::start().await;
        start(
            OtelOptions::new()
                .endpoint(collector.url.clone())
                .service_name("tati-test"),
        )
        .unwrap();
        collector
    })
    .await
    .clone()
}

#[tokio::test]
async fn a_run_is_exported_as_a_trace_without_content() {
    let collector = collector().await;
    let store = Arc::new(InMemoryStore::new());
    store
        .write(&MemoryScope::new("s"), "deploy SECRET-FACT")
        .await
        .unwrap();
    let model = Arc::new(MockModel::from_texts(["SECRET-REPLY"]));

    Agent::builder("exported-agent", model)
        .instructions("SECRET-INSTRUCTIONS")
        .recall(store, RecallPolicy::new("s"))
        .build()
        .unwrap()
        .run("deploy SECRET-TASK", Context::new())
        .await
        .unwrap();

    assert!(
        collector.wait_for("exported-agent").await,
        "no span arrived"
    );
    assert!(collector.wait_for("recall").await);
    for name in ["invoke_agent", "chat", "tati-test", "gen_ai.agent.name"] {
        assert!(collector.contains(name), "{name} is missing");
    }
    assert!(
        collector.paths().iter().all(|p| p == "/v1/traces"),
        "{:?}",
        collector.paths()
    );
    for secret in [
        "SECRET-TASK",
        "SECRET-FACT",
        "SECRET-REPLY",
        "SECRET-INSTRUCTIONS",
    ] {
        assert!(!collector.contains(secret), "{secret} was exported");
    }
}

#[tokio::test]
async fn a_second_agent_and_a_second_start_do_not_start_another_pipeline() {
    let collector = collector().await;
    let build = |name: &str| {
        Agent::builder(name, Arc::new(MockModel::from_texts(["ok"])))
            .instructions("Be brief.")
            .build()
            .unwrap()
    };
    build("first-agent")
        .run("go", Context::new())
        .await
        .unwrap();
    // A second start returns what the first did, and installs nothing.
    start(OtelOptions::new().endpoint("http://127.0.0.1:1")).unwrap();
    build("second-agent")
        .run("go", Context::new())
        .await
        .unwrap();

    assert!(collector.wait_for("first-agent").await);
    assert!(
        collector.wait_for("second-agent").await,
        "the first pipeline still serves"
    );
}

/// The same export, started by the environment alone: a child process of this test binary runs
/// an agent with `TATI_ENABLE_OTEL` set and no telemetry code.
#[tokio::test]
async fn the_environment_alone_starts_the_export() {
    let collector = Collector::start().await;
    let exe = std::env::current_exe().unwrap();
    let url = collector.url.clone();
    let status = tokio::task::spawn_blocking(move || {
        std::process::Command::new(exe)
            .args(["env_child", "--exact", "--nocapture"])
            .env("TATI_OTEL_CHILD", "1")
            .env("TATI_ENABLE_OTEL", "true")
            .env("OTEL_EXPORTER_OTLP_ENDPOINT", url)
            .env("OTEL_SERVICE_NAME", "env-service")
            .status()
            .unwrap()
    })
    .await
    .unwrap();

    assert!(status.success());
    assert!(collector.wait_for("env-agent").await, "no span arrived");
    assert!(collector.contains("env-service"));
}

/// Runs only as the child of the test above.
#[tokio::test]
async fn env_child() {
    if std::env::var("TATI_OTEL_CHILD").is_err() {
        return;
    }
    Agent::builder("env-agent", Arc::new(MockModel::from_texts(["ok"])))
        .instructions("Be brief.")
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    // Safe to call more than once; the spans above were already exported as they ended.
    shutdown();
    shutdown();
}

#[tokio::test]
async fn spans_of_the_application_are_not_exported() {
    let collector = collector().await;
    {
        let span = tracing::info_span!("host-span", note = "HOST-SECRET");
        let _entered = span.enter();
        tracing::info!("HOST-EVENT");
    }
    Agent::builder("after-host", Arc::new(MockModel::from_texts(["ok"])))
        .instructions("Be brief.")
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert!(collector.wait_for("after-host").await);
    for host in ["host-span", "HOST-SECRET", "HOST-EVENT"] {
        assert!(!collector.contains(host), "{host} was exported");
    }
}
