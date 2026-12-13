//! Send a run's trace to Jaeger (or any OTLP/HTTP backend). No telemetry code is needed: the
//! `otel` feature plus one environment variable is enough; `shutdown()` at the end only makes
//! sure the last spans left the process.
//!
//! Start Jaeger (the UI is on http://localhost:16686, OTLP/HTTP on port 4318):
//!
//! ```text
//! docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest
//! ```
//!
//! Then run the example and look for the service `tati-example` in the UI:
//!
//! ```text
//! TATI_ENABLE_OTEL=true OTEL_SERVICE_NAME=tati-example \
//!     cargo run --example otel_jaeger --features otel
//! ```
//!
//! It uses a scripted `MockModel`, so no model server is needed. Set
//! `OTEL_EXPORTER_OTLP_ENDPOINT` to use another collector than `http://localhost:4318`.
//! Without `TATI_ENABLE_OTEL` nothing is exported.

use std::sync::Arc;

use tati::agent::{Agent, Context};
use tati::memory::{InMemoryStore, Memory, MemoryScope, RecallPolicy};
use tati::testing::MockModel;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store = Arc::new(InMemoryStore::new());
    let me = MemoryScope::new("me");
    store
        .write(&me, "The deploy key rotates every Monday.")
        .await?;

    // Building the agent starts the export when TATI_ENABLE_OTEL is true.
    let agent = Agent::builder("helper", Arc::new(MockModel::from_texts(["Every Monday."])))
        .instructions("Answer from the notes.")
        .recall(store, RecallPolicy::new(me))
        .build()?;

    let response = agent
        .run("When does the deploy key rotate?", Context::new())
        .await?;
    println!("{}", response.text());

    tati::otel::shutdown();
    Ok(())
}
