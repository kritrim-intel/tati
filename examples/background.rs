//! A slow tool run in the background: acknowledged at once, delivered before a later model call.
//!
//! Run with `cargo run --example background`. Scripted `MockModel`s stand in for a real one.

use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall};
use tati::runtime::BackgroundPolicy;
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let crawl = FunctionTool::new("crawl", "Crawls a site slowly.", |_: NoArgs, _| async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        Ok(ToolOutput::new("42 pages"))
    });
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c1", "crawl", json!({}))]),
        Turn::text("The crawl is running; I will report when it is done."),
        Turn::text("The site has 42 pages."),
    ]));
    let agent = Agent::builder("helper", model)
        .instructions("Answer briefly.")
        .tool(crawl)
        .background(BackgroundPolicy::new(["crawl"]))
        .build()?;

    let response = agent.run("How big is the site?", Context::new()).await?;
    for message in &response.context.messages {
        match message {
            Message::Tool {
                tool_name, content, ..
            } => println!("[{tool_name}] {content}"),
            Message::Assistant { .. } => println!("assistant: {}", message.content()),
            _ => {}
        }
    }
    println!("-> {}", response.text());
    Ok(())
}
