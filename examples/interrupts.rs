//! Pause and resume: a tool that needs approval stops the run, the caller answers, and the run
//! carries on from a context that went through JSON, as after a restart.
//!
//! Run with `cargo run --example interrupts`. It uses a scripted `MockModel`.

use std::sync::Arc;

use serde_json::json;
use tati::{
    agent::{Agent, Context},
    message::ToolCall,
    testing::{MockModel, Turn},
    tool::{Approval, FunctionTool, ToolContext, ToolOutput},
};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct File {
    path: String,
}

fn delete_file() -> FunctionTool {
    FunctionTool::new(
        "delete_file",
        "Delete a file.",
        |args: File, ctx: ToolContext| async move {
            // A question of the tool's own, on top of the approval.
            let reason = ctx.interrupt("why", format!("Why delete {}?", args.path))?;
            Ok(ToolOutput::new(format!(
                "(pretend) deleted {} because {reason}",
                args.path
            )))
        },
    )
    .with_approval(Approval::Always)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let call = ToolCall::new("c1", "delete_file", json!({"path": "old.log"}));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call]),
        Turn::text("The file is gone."),
    ]));
    let agent = Agent::builder("ops", model)
        .instructions("You manage files.")
        .tool(delete_file())
        .build()?;

    let mut response = agent.run("Remove old.log.", Context::new()).await?;
    while response.context.pause.is_some() {
        let mut answers = Vec::new();
        for interrupt in response.interrupts() {
            println!("asked `{}`: {}", interrupt.question, interrupt.reason);
            let answer = match interrupt.question.as_str() {
                "approval" => json!(true),
                _ => json!("it is old"),
            };
            answers.push((interrupt.id.clone(), answer));
        }
        // What another process would load and resume.
        let saved = serde_json::to_string(&response.context)?;
        let context: Context = serde_json::from_str(&saved)?;
        response = agent.resume(context, answers).await?;
    }
    for message in &response.context.messages {
        println!("{message:?}");
    }
    println!("answer: {}", response.text());
    Ok(())
}
