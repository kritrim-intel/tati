//! Run token limits: a model that keeps calling a tool is stopped by what it spends.
//!
//! Run with `cargo run --example run_limits`. It uses a scripted `MockModel`, so no server is
//! needed.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context, RunLimits};
use tati::message::{ToolCall, Usage};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct NoArgs {}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Every reply asks for the tool again and reports 400 completion tokens.
    let usage = Usage {
        input_tokens: 1_000,
        output_tokens: 400,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new((0..10).map(|i| {
        let call = ToolCall::new(format!("c{i}"), "check", json!({}));
        Turn::tool_calls(vec![call]).with_usage(usage)
    })));
    let check = FunctionTool::new("check", "Check the job.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("not done yet"))
    });

    let agent = Agent::builder("watcher", model)
        .instructions("Check the job until it is done.")
        .tool(check)
        .limits(RunLimits::default().output_tokens(1_000))
        .build()?;
    let response = agent.run("Wait for the job.", Context::new()).await?;

    println!(
        "{} after {} model calls and {} output tokens",
        response.finish_reason, response.iterations, response.usage.output_tokens
    );
    Ok(())
}
