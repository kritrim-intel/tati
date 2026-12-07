//! Sessions: save a conversation to disk and resume it by id as if after a restart, with the
//! state a tool kept.
//!
//! Run with `cargo run --example sessions`. With `TATI_MODEL=<model>` it talks to a local
//! Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it a
//! scripted `MockModel` plays the model. The snapshot goes to a temporary directory that the
//! example removes at the end.

use std::path::PathBuf;
use std::sync::Arc;

use serde_json::json;
use tati::{
    agent::Agent,
    message::ToolCall,
    model::{ChatModel, OpenAiCompatClient},
    session::{FileSessionStore, Session, SessionId, SessionStore},
    testing::{MockModel, Turn},
    tool::{FunctionTool, ToolContext, ToolOutput},
};

/// A live model when `TATI_MODEL` is set, otherwise a `MockModel` that plays `script`.
fn model(script: Vec<Turn>) -> Result<Arc<dyn ChatModel>, Box<dyn std::error::Error>> {
    match std::env::var("TATI_MODEL") {
        Ok(name) => {
            let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
                Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
                _ => OpenAiCompatClient::ollama(&name),
            }
            .api_key_env("TATI_API_KEY");
            if let Ok(url) = std::env::var("TATI_BASE_URL") {
                builder = builder.base_url(url);
            }
            Ok(Arc::new(builder.build()?))
        }
        Err(_) => Ok(Arc::new(MockModel::new(script))),
    }
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Name {
    name: String,
}

/// Keeps the name in the conversation's state and ends the run: no second model call is needed.
fn remember_name() -> FunctionTool {
    FunctionTool::new(
        "remember_name",
        "Remember the user's name.",
        |args: Name, ctx: ToolContext| async move {
            ctx.state().set("name", args.name);
            ctx.stop_run();
            Ok(ToolOutput::new("I will remember that."))
        },
    )
}

/// The agent is rebuilt on every start: a snapshot stores the conversation, not the agent.
fn agent(script: Vec<Turn>) -> Result<Agent, Box<dyn std::error::Error>> {
    Ok(Agent::builder("helper", model(script)?)
        .instructions("Answer in one short sentence. Save a name the user tells you.")
        .tool(remember_name())
        .build()?)
}

/// A new, empty directory that this process created: `create_dir` fails if the path exists,
/// so the cleanup at the end can never delete something that was already there.
async fn create_private_dir() -> Result<PathBuf, Box<dyn std::error::Error>> {
    for n in 0..100 {
        let path = std::env::temp_dir().join(format!("tati-sessions-{}-{n}", std::process::id()));
        match tokio::fs::create_dir(&path).await {
            Ok(()) => return Ok(path),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    }
    Err("no free temporary directory name".into())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = create_private_dir().await?;
    let id = SessionId::new("ada-chat")?;

    // First start: no snapshot yet, so `open` begins an empty session.
    {
        let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(&dir));
        let mut session = Session::open(store, id.clone()).await?;
        session
            .context_mut()
            .metadata
            .insert("user".into(), json!("ada"));
        let call = ToolCall::new("c1", "remember_name", json!({"name": "Ada"}));
        let reply = session
            .run(
                &agent(vec![Turn::tool_calls(vec![call])])?,
                "My name is Ada.",
            )
            .await?;
        println!("first run:  {}", reply.text());
        println!("saved at revision {}", session.revision());
    }

    // Second start: a new store and a new agent, resumed by id.
    {
        let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(&dir));
        let mut session = Session::resume(store, id.clone()).await?;
        println!(
            "resumed {} messages, metadata {:?}, state {:?}",
            session.context().messages.len(),
            session.context().metadata,
            session.context().state
        );
        let reply = session
            .run(
                &agent(vec![Turn::text("Your name is Ada.")])?,
                "What is my name?",
            )
            .await?;
        println!("second run: {}", reply.text());
        println!(
            "revision {}, total tokens {}",
            session.revision(),
            session.context().usage.total_tokens()
        );
    }

    tokio::fs::remove_dir_all(&dir).await?;
    Ok(())
}
