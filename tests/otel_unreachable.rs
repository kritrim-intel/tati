//! A collector that cannot answer never fails or slows a run: it accepts the connection and
//! then says nothing, so an export that waited for it would wait out its whole timeout.

use std::sync::Arc;
use std::time::{Duration, Instant};

use tati::agent::{Agent, Context};
use tati::otel::{OtelOptions, shutdown, start};
use tati::testing::MockModel;

/// Accepts connections and never answers; the sockets are kept open until the process ends.
fn silent_collector() -> String {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        let mut held = Vec::new();
        while let Ok((stream, _)) = listener.accept() {
            held.push(stream);
        }
    });
    url
}

#[tokio::test]
async fn a_collector_that_does_not_answer_does_not_fail_or_slow_the_run() {
    start(OtelOptions::new().endpoint(silent_collector())).unwrap();

    let started = Instant::now();
    for i in 0..5 {
        let response = Agent::builder("lonely", Arc::new(MockModel::from_texts(["ok"])))
            .instructions("Be brief.")
            .build()
            .unwrap()
            .run(format!("go {i}"), Context::new())
            .await
            .unwrap();
        assert_eq!(response.text(), "ok");
    }
    // One export alone waits three seconds for an answer that never comes.
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );

    // Shutdown is bounded too: it gives up waiting for the collector.
    let before = Instant::now();
    shutdown();
    assert!(before.elapsed() < Duration::from_secs(10));
}
