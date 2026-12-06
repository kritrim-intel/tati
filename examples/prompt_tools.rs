//! Tool calling for a model without native tool support: `ToolCallMode::PromptJson`.
//!
//! Run with `cargo run --example prompt_tools`. With `TATI_MODEL=<model>` it talks to a
//! local Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint);
//! without it a scripted `MockModel` plays the model (it bypasses the codec, so the loop is shown).

use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::Arc;
use tati::{
    agent::{Agent, Context},
    message::{Message, ToolCall},
    model::{ChatModel, OpenAiCompatClient, ToolCallMode},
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
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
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
            .api_key_env("TATI_API_KEY")
            // The one switch: tools travel in the prompt, calls come back as JSON text.
            .tool_call_mode(ToolCallMode::PromptJson);
            if let Ok(url) = std::env::var("TATI_BASE_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        Err(_) => {
            eprintln!("(no TATI_MODEL set: using a scripted MockModel, which skips the codec)");
            Arc::new(MockModel::new([
                Turn::tool_calls(vec![ToolCall::new(
                    "call_0",
                    "add",
                    json!({"a": 2, "b": 3}),
                )]),
                Turn::text("2 + 3 = 5"),
            ]))
        }
    };

    let agent = Agent::builder("calc", model)
        .instructions("You are a calculator. Use the add tool for arithmetic.")
        .tool(Add)
        .max_iterations(4)
        .finalize_on_exhaustion(true)
        .build()?;

    let response = agent.run("What is 2 + 3?", Context::new()).await?;
    println!("answer: {}", response.text());
    println!("finish: {}", response.finish_reason);
    // Canonical history keeps real tool calls and results even though the model only ever
    // saw plain messages.
    for message in &response.context.messages {
        match message {
            Message::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                println!("history: call {:?}", tool_calls[0])
            }
            Message::Tool {
                call_id, content, ..
            } => {
                println!("history: result {call_id} = {content}")
            }
            _ => {}
        }
    }
    Ok(())
}
