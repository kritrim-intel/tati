//! Bounded tool-call repair: a model that sends a broken tool call gets one corrective turn.
//!
//! Run with `cargo run --example tool_repair`. With `TATI_MODEL=<model>` it talks to a local
//! Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it a
//! scripted `MockModel` plays a model whose first call has the wrong argument type. The
//! counter shows the rejected call never ran.

use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use tati::{
    agent::{Agent, AgentEvent, Context, ToolRepairPolicy},
    message::ToolCall,
    model::{ChatModel, OpenAiCompatClient},
    testing::{MockModel, Turn},
    tool::{Tool, ToolContext, ToolError, ToolOutput},
};

#[derive(Clone, Default)]
struct Add {
    runs: Arc<AtomicUsize>,
}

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
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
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
        Ok(name) => {
            let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
                Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
                _ => OpenAiCompatClient::ollama(&name),
            }
            .api_key_env("TATI_API_KEY");
            if let Ok(url) = std::env::var("TATI_BASE_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        Err(_) => {
            eprintln!("(no TATI_MODEL set: using a scripted MockModel)");
            Arc::new(MockModel::new([
                // The model passes a string where the schema wants an integer.
                Turn::tool_calls(vec![ToolCall::new(
                    "c1",
                    "add",
                    json!({"a": "two", "b": 3}),
                )]),
                Turn::tool_calls(vec![ToolCall::new("c2", "add", json!({"a": 2, "b": 3}))]),
                Turn::text("2 + 3 = 5"),
            ]))
        }
    };

    let add = Add::default();
    let agent = Agent::builder("calc", model)
        .instructions("You are a calculator. Use the add tool for arithmetic.")
        .tool(add.clone())
        .max_iterations(6)
        // Up to two corrective turns per run; each also spends an iteration.
        .tool_repair(ToolRepairPolicy::new(2))
        .build()?;

    let mut stream = agent.run_stream("What is 2 + 3?", Context::new());
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::ToolRepair { iteration, problem } => {
                println!("repair after iteration {iteration}: {problem}");
            }
            AgentEvent::ToolResult {
                tool_name, output, ..
            } => println!("tool {tool_name} ran -> {}", output.content),
            AgentEvent::Done(response) => {
                println!("answer: {}", response.text());
                println!("finish: {}", response.finish_reason);
                println!("model calls: {}", response.iterations);
            }
            _ => {}
        }
    }
    println!("tool executions: {}", add.runs.load(Ordering::SeqCst));
    Ok(())
}
