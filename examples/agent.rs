//! Agent tour: a tool loop, streamed events, tool progress and cancellation.
//!
//! Run with `cargo run --example agent`. With `TATI_MODEL=<model>` it talks to a local Ollama
//! (`TATI_URL` overrides the endpoint); without it a scripted `MockModel` plays the model,
//! so no server is needed.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::{
    agent::{Agent, AgentEvent, Context},
    message::ToolCall,
    model::{ChatModel, OpenAiCompatClient},
    testing::{MockModel, Turn},
    tool::{Tool, ToolContext, ToolError, ToolOutput},
};

struct Add;

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object",
               "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        // Shown to whoever watches the run, never to the model.
        ctx.report_progress("adding").await;
        let a = args["a"]
            .as_i64()
            .ok_or_else(|| ToolError::msg("a must be an integer"))?;
        let b = args["b"]
            .as_i64()
            .ok_or_else(|| ToolError::msg("b must be an integer"))?;
        Ok(ToolOutput::new((a + b).to_string()))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model: Arc<dyn ChatModel> = match std::env::var("TATI_MODEL") {
        Ok(name) if !name.is_empty() => {
            let mut builder = OpenAiCompatClient::ollama(&name);
            if let Ok(url) = std::env::var("TATI_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        _ => Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 17, "b": 25}))]),
            Turn::text("17 + 25 = 42"),
        ])),
    };

    let agent = Agent::builder("calculator", model)
        .instructions("You are terse. Use the add tool for arithmetic.")
        .tool(Add)
        .max_iterations(5)
        .finalize_on_exhaustion(true)
        .build()?;

    let mut stream = agent.run_stream("What is 17 plus 25?", Context::new());
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::ModelCall { iteration } => println!("-- model call {iteration}"),
            AgentEvent::ToolCall(call) => println!("tool call: {} {}", call.name, call.arguments),
            AgentEvent::ToolProgress {
                tool_name, data, ..
            } => println!("tool progress: {tool_name}: {data}"),
            AgentEvent::ToolResult {
                tool_name, output, ..
            } => println!("tool result: {tool_name} -> {}", output.content),
            AgentEvent::Done(response) => {
                println!("answer: {}", response.text());
                println!(
                    "finish: {}, iterations: {}, tokens: {}",
                    response.finish_reason,
                    response.iterations,
                    response.usage.total_tokens()
                );
                // The context carries the conversation: pass it to the next run.
                let next = agent.run("And plus 1?", response.context).await?;
                println!("follow-up history length: {}", next.context.messages.len());
            }
            _ => {}
        }
    }
    Ok(())
}
