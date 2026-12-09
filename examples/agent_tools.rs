//! The ready-made agent tools: `notebook`, `subagent`, `handoff_to_user`, `sleep` and `stop`.
//!
//! Run with `cargo run --example agent_tools --features tools`. A scripted `MockModel` plays the
//! lead and a second one plays the subagent, so no server is needed. Pass `--help` for this
//! text. `mcp_router` is shown in the guide: it needs the `mcp` feature and a server to start.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context, DelegateBudget};
use tati::message::ToolCall;
use tati::model::FinishReason;
use tati::testing::{MockModel, Turn};
use tati::vended_tools::{SubagentTool, handoff_to_user, notebook, sleep, stop};

fn call(id: &str, name: &str, args: serde_json::Value) -> Turn {
    Turn::tool_calls(vec![ToolCall::new(id, name, args)])
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|a| a == "--help" || a == "-h") {
        println!(
            "{}",
            include_str!("agent_tools.rs")
                .lines()
                .take(5)
                .collect::<Vec<_>>()
                .join("\n")
        );
        return Ok(());
    }

    // The subagent: a fresh agent for one task, on the same budget as the whole run.
    let helper = Arc::new(MockModel::from_texts(["Paris"]));
    let subagent = SubagentTool::builder(DelegateBudget::new(1, 12), helper)
        .instructions("Answer in one word.")
        .build()?;

    let lead_model = Arc::new(MockModel::new([
        call(
            "1",
            "notebook",
            json!({"action": "create", "name": "plan", "text": "ask the helper"}),
        ),
        call("2", "subagent", json!({"task": "Capital of France?"})),
        call(
            "3",
            "handoff_to_user",
            json!({"message": "Paris is the answer. Send it?"}),
        ),
        call("4", "stop", json!({"message": "Sent: Paris."})),
    ]));
    let lead = Agent::builder("lead", lead_model)
        .instructions("You are a careful assistant.")
        .tool(notebook())
        .tool(subagent)
        .tool(handoff_to_user())
        .tool(sleep())
        .tool(stop())
        .build()?;

    let mut paused = lead
        .run(
            "Find the capital of France and ask me before sending.",
            Context::new(),
        )
        .await?;
    while paused.finish_reason == FinishReason::Interrupt {
        let question = paused.interrupts().next().expect("a question");
        println!("the agent asks: {}", question.reason["message"]);
        let answers = [(question.id.clone(), json!("yes, send it"))];
        paused = lead.resume(paused.context, answers).await?;
    }
    println!("final answer: {}", paused.text());
    println!("notebooks: {}", paused.context.state["notebooks"]);
    Ok(())
}
