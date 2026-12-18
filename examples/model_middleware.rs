//! Model middleware: code that runs around every model call of an agent. One middleware adds a
//! line to the system prompt of each request, another times the call and counts the calls.
//!
//! Run with `cargo run --example model_middleware`. It uses a scripted `MockModel`, so no server
//! is needed.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use async_trait::async_trait;
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{ChatStream, ModelContext, ModelMiddleware, Next, map_request};
use tati::testing::MockModel;

/// Times how long a call takes to open and counts the calls.
#[derive(Default)]
struct Timing(AtomicUsize);

#[async_trait]
impl ModelMiddleware for Timing {
    fn usage_tracked(&self) -> bool {
        true
    }

    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        let call = self.0.fetch_add(1, Ordering::Relaxed) + 1;
        let started = Instant::now();
        let stream = next.run(ctx.request).await;
        println!("model call {call} opened in {:?}", started.elapsed());
        stream
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(MockModel::from_texts(["Bonjour."]));
    let agent = Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        // The first one added is the outermost.
        .model_middleware(Timing::default())
        .model_middleware(map_request(|mut request| {
            if let Some(Message::System { content }) = request.messages.first_mut() {
                content.push_str(" Always answer in French.");
            }
            request
        }))
        .build()?;

    let response = agent.run("Say hello.", Context::new()).await?;
    println!("answer: {}", response.text());
    println!(
        "system prompt sent: {}",
        model.requests()[0].messages[0].content()
    );
    Ok(())
}
