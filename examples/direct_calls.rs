//! Call a tool yourself, then let the model use the result: the app already knows the model
//! will need the notes, so it does not wait for the model to ask.
//!
//! Run with `cargo run --example direct_calls`. It uses a scripted `MockModel`; set
//! `TATI_MODEL` (and optionally `TATI_URL`) to use an Ollama model.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::Message;
use tati::model::{ChatModel, OpenAiCompatClient};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolContext, ToolOutput};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Notes {
    /// Whose notes to load.
    user: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model: Arc<dyn ChatModel> = match std::env::var("TATI_MODEL") {
        Ok(name) if !name.is_empty() => {
            let mut builder = OpenAiCompatClient::ollama(&name);
            if let Ok(url) = std::env::var("TATI_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        _ => Arc::new(MockModel::new([Turn::text("You need oat milk.")])),
    };
    let load = FunctionTool::new(
        "load_notes",
        "Load a user's saved notes.",
        |args: Notes, _: ToolContext| async move {
            Ok(ToolOutput::new(format!(
                "Notes of {}: buy oat milk.",
                args.user
            )))
        },
    );
    let agent = Agent::builder("helper", model)
        .instructions("Answer briefly from what you know about the user.")
        .tool(load)
        .build()?;

    let loaded = agent
        .call_tool("load_notes", json!({"user": "Mina"}), Context::new())
        .await?;
    println!(
        "loaded: {}",
        loaded.message.as_ref().map_or("", Message::content)
    );

    let answer = agent.run("What do I need to buy?", loaded.context).await?;
    println!("{}", answer.text());
    Ok(())
}
