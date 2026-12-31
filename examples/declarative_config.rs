//! An agent described by a JSON document, with the tools and the model supplied by code.
//!
//! Run with `cargo run --example declarative_config`. The document is read from the path in
//! `TATI_AGENT_CONFIG` when set, and from an embedded copy otherwise. The model is a scripted
//! mock, so no server is needed. To use a real server, replace `build_with_model` with `build`
//! and set `TATI_MODEL` or `TATI_BASE_URL` as needed.

use std::sync::Arc;

use serde_json::{Value, json};
use tati::agent::Context;
use tati::config::AgentConfig;
use tati::testing::{MockModel, Turn};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

const EMBEDDED: &str = r#"{
  "name": "support",
  "instructions": "Answer order questions with the lookup tool.",
  "model": { "provider": "ollama", "name": "qwen3.5:4b", "context_size": 8192, "api_key_env": "EXAMPLE_API_KEY" },
  "tools": ["lookup_order"],
  "max_iterations": 4,
  "limits": { "total_tokens": 20000 }
}"#;

/// A tool the program owns. The document only names it.
struct LookupOrder;

#[async_trait::async_trait]
impl Tool for LookupOrder {
    fn name(&self) -> &str {
        "lookup_order"
    }
    fn description(&self) -> &str {
        "Return the status of an order by its id."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
    }
    async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("order B200 has shipped"))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let config = match std::env::var("TATI_AGENT_CONFIG") {
        Ok(path) => AgentConfig::load(path)?,
        Err(_) => AgentConfig::from_json(EMBEDDED)?,
    };

    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(LookupOrder)];
    // The scripted model asks for the tool once, then answers. It stands in for a real client.
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![tati::message::ToolCall::new(
            "call-1",
            "lookup_order",
            json!({"id": "B200"}),
        )]),
        Turn::text("Order B200 has shipped."),
    ]));

    // The environment is read for the overrides; the API key comes only from `EXAMPLE_API_KEY`.
    let agent = config.build_with_model(&tati::config::ProcessEnv, model, &tools)?;
    let response = agent.run("Where is order B200?", Context::new()).await?;
    println!("{}", response.text());
    Ok(())
}
