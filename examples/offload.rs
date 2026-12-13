//! Offloading: a large tool result is replaced by a preview and an id, and the model reads
//! more with `read_offloaded`.
//!
//! Run with `cargo run --example offload`. A scripted `MockModel` stands in for a real one.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall};
use tati::offload::{InMemoryOffloadStore, Offload};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let log: String = (1..=400).map(|n| format!("line {n}\n")).collect();
    let read_log = FunctionTool::new("read_log", "Reads the log.", move |_: NoArgs, _| {
        let log = log.clone();
        async move { Ok(ToolOutput::new(log)) }
    });
    let store = Arc::new(InMemoryOffloadStore::new());
    let offload = Offload::new(store).with_sizes(1_000, 100, 200)?;

    // The scripted model only calls the tool. A real model sees the id in the preview and can
    // call `read_offloaded` to read the rest. The history holds the preview, not the log.
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("1", "read_log", json!({}))]),
        Turn::text("The log is long; I will read the end."),
    ]));
    let agent = Agent::builder("reader", model)
        .instructions("Answer questions about the log.")
        .tool(read_log)
        .plugin(offload)
        .build()?;
    let response = agent
        .run("What is at the end of the log?", Context::new())
        .await?;

    for message in &response.context.messages {
        if let Message::Tool { content, .. } = message {
            println!(
                "history holds {} characters:\n{content}",
                content.chars().count()
            );
        }
    }
    Ok(())
}
