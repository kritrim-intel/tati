//! Skills: instruction files the model loads on demand.
//!
//! Run with `cargo run --features skills --example skills`. A scripted `MockModel` stands in
//! for a real one, so no server is needed.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::ToolCall;
use tati::skills::Skills;
use tati::testing::{MockModel, Turn};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Every folder under `examples/skills` with a SKILL.md is one skill.
    let skills = Skills::from_dir("examples/skills")?;
    for skill in skills.list() {
        println!("skill {}: {}", skill.name(), skill.description());
    }
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "1",
            "skill",
            json!({"name": "release"}),
        )]),
        Turn::text("Fixed the crash on save (#12)."),
    ]));
    let agent = Agent::builder("writer", model.clone())
        .instructions("You help with project chores.")
        .plugin(skills)
        .build()?;
    let response = agent.run("Write the release note.", Context::new()).await?;

    println!("loaded: {:?}", Skills::loaded(&response.context));
    println!(
        "system prompt:\n{}",
        model.requests()[0].messages[0].content()
    );
    println!("answer: {}", response.text());
    Ok(())
}
