//! See what a run did: the timing of each model call and the run summary.
//!
//! Run with `TATI_MODEL=<model> cargo run --example observability`. Optional variables:
//! `TATI_BACKEND` (`ollama`, the default, or `llama-server`) and `TATI_BASE_URL`.
//!
//! With the `tracing` feature the same run also emits spans; install the subscriber your
//! application uses to see them.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use tati::agent::{Agent, AgentEvent, Context};
use tati::message::TokenPrice;
use tati::model::{OpenAiCompatClient, StreamEvent};
use tati::tool::{FunctionTool, ToolError, ToolOutput};

#[derive(Deserialize, JsonSchema)]
struct Add {
    a: i64,
    b: i64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(model) = std::env::var("TATI_MODEL") else {
        eprintln!("set TATI_MODEL to a model your server has, for example TATI_MODEL=qwen3.5:4b");
        return Ok(());
    };
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(&model),
        _ => OpenAiCompatClient::ollama(&model),
    };
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    let agent = Agent::builder("calculator", Arc::new(builder.build()?))
        .instructions("Always call the add tool to add numbers. Never compute the sum yourself.")
        .tool(FunctionTool::new(
            "add",
            "Add two integers.",
            |x: Add, _| async move { Ok::<_, ToolError>(ToolOutput::new((x.a + x.b).to_string())) },
        ))
        .build()?;

    // Example prices per million tokens; use those of the hosted model you compare with.
    let price = TokenPrice::new(1.0, 4.0)?;

    let mut stream = agent.run_stream("What is 17 + 25?", Context::new());
    while let Some(event) = stream.next().await {
        match event {
            // One per model call, from a client that measures it.
            AgentEvent::Model(StreamEvent::Timing(timing)) => println!(
                "call: {:?}, first token after {:?}, {:?} tokens/s",
                timing.duration,
                timing.time_to_first_token,
                timing.server.and_then(|s| s.output_tokens_per_second),
            ),
            AgentEvent::Done(run) => {
                println!("answer: {}", run.text());
                println!(
                    "{} model calls in {:?}, {} tokens",
                    run.summary.model_calls,
                    run.summary.model_time,
                    run.usage.total_tokens()
                );
                println!(
                    "hosted, at the example prices: {:.5}",
                    run.usage.cost(&price)
                );
                for (name, tool) in &run.summary.tools {
                    println!(
                        "{name}: {} calls, {} errors, {:?}",
                        tool.calls, tool.errors, tool.time
                    );
                }
            }
            _ => {}
        }
    }
    Ok(())
}
