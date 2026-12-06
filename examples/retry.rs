//! Retry and endpoint admission: wrap a scripted model that fails twice, then succeeds,
//! with `Retry` and a shared `ConcurrencyLimit`. A `ManualClock` stands in for time, so the
//! backoff schedule prints instantly.
//!
//! Run with `cargo run --example retry`. No server or environment variables needed. To wrap a
//! real local model, replace the `MockModel` with an `OpenAiCompatClient` and drop the
//! `.clock(..)` and `.jitter(..)` lines.

use std::sync::Arc;
use std::time::Duration;

use tati::{
    error::ModelError,
    message::Message,
    model::{ChatModel, ChatRequest, ConcurrencyLimit, JitterMode, Retry, RetryPolicy},
    testing::{ManualClock, MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let flaky: Arc<dyn ChatModel> = Arc::new(MockModel::new([
        Turn::error(ModelError::Transport("connection refused".into())),
        Turn::error(ModelError::Api {
            status: 503,
            body: "model is loading".into(),
            retry_after: None,
        }),
        Turn::text("finally up"),
    ]));

    let clock = Arc::new(ManualClock::new());
    let limit = ConcurrencyLimit::new(1); // clone this into every agent sharing one GPU
    let policy = RetryPolicy::default()
        .with_max_attempts(4)
        .with_initial_delay(Duration::from_millis(500))
        .with_jitter(JitterMode::None)
        .with_deadline(Duration::from_secs(30));

    let model = Retry::builder(flaky)
        .policy(policy)
        .clock(clock.clone())
        .limit(limit.clone())
        .build()?;

    let reply = model
        .chat(ChatRequest::new(vec![Message::user("hello?")]))
        .await?;
    println!("answer: {}", reply.message.content());
    println!("backoff waits: {:?}", clock.sleeps());
    println!("free permits: {}", limit.available());
    Ok(())
}
