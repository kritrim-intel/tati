//! Bounded delegation: a lead agent hands tasks to named specialists through one `delegate`
//! tool, under a depth and model-turn budget that belongs to one run tree.
//!
//! Run with `cargo run --example delegation`. With `TATI_MODEL=<model>` it talks to a local
//! Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it
//! scripted `MockModel`s play every agent.

use std::sync::Arc;

use serde_json::json;
use tati::{
    agent::{Agent, Context, DelegateBudget, DelegateTool},
    message::ToolCall,
    model::{ChatModel, OpenAiCompatClient},
    testing::{MockModel, Turn},
};

fn local_model() -> Result<Option<Arc<dyn ChatModel>>, Box<dyn std::error::Error>> {
    let Ok(name) = std::env::var("TATI_MODEL") else {
        return Ok(None);
    };
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
        _ => OpenAiCompatClient::ollama(&name),
    }
    .api_key_env("TATI_API_KEY");
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    Ok(Some(Arc::new(builder.build()?)))
}

fn delegate(id: &str, role: &str, task: &str) -> ToolCall {
    ToolCall::new(id, "delegate", json!({ "role": role, "task": task }))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let live = local_model()?;
    let model = |script: Vec<Turn>| -> Arc<dyn ChatModel> {
        match &live {
            Some(model) => model.clone(),
            None => Arc::new(MockModel::new(script)),
        }
    };
    if live.is_none() {
        eprintln!("(no TATI_MODEL set: using scripted MockModels)");
    }

    // Each specialist keeps its own model, instructions and iteration limit.
    let researcher = Agent::builder(
        "researcher",
        model(vec![Turn::text("Paris is the capital of France.")]),
    )
    .instructions("Answer the factual question in one short sentence.")
    .max_iterations(3)
    .build()?;
    let writer = Agent::builder(
        "writer",
        model(vec![Turn::text(
            "France's capital, Paris, sits on the Seine.",
        )]),
    )
    .instructions("Turn the facts you are given into one friendly sentence.")
    .max_iterations(3)
    .build()?;

    // One budget for the whole tree: at most 2 levels of delegation and 8 model turns spent
    // by the lead and its delegated runs together (each root run gets a fresh pool).
    let budget = DelegateBudget::new(2, 8);
    let delegate_tool = DelegateTool::builder(budget.clone())
        .specialist("researcher", "Looks up facts.", &researcher)
        .specialist("writer", "Writes the final wording.", &writer)
        .max_result_chars(500)
        .build()?;

    // The lead decides who does what and writes the final answer itself.
    let lead = Agent::builder(
        "lead",
        model(vec![
            Turn::tool_calls(vec![delegate(
                "c1",
                "researcher",
                "What is the capital of France?",
            )]),
            Turn::tool_calls(vec![delegate(
                "c2",
                "writer",
                "Write one friendly sentence about: Paris is the capital of France.",
            )]),
            Turn::text("Answer: France's capital, Paris, sits on the Seine."),
        ]),
    )
    .instructions("Use the delegate tool for research and wording, then answer.")
    .tool(delegate_tool)
    .build()?;

    let response = lead
        .run("What is the capital of France?", Context::new())
        .await?;
    println!("answer: {}", response.text());
    println!(
        "turn budget for the whole tree: {} (lead included)",
        budget.max_turns()
    );
    Ok(())
}
