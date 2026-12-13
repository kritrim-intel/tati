//! Sessions beyond save and resume: streaming, listing, history with restore, and saving after
//! each tool batch.
//!
//! Run with `cargo run --example session_lifecycle`. A scripted `MockModel` stands in for a
//! real one, and the sessions go to a temporary directory.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::json;
use tati::agent::Agent;
use tati::message::ToolCall;
use tati::runtime::AgentEvent;
use tati::session::{FileSessionStore, SaveStrategy, Session, SessionId, SessionStore};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("tati-session-example-{}", std::process::id()));
    // Keep the last 3 earlier revisions of each session.
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(&dir).with_history(3));

    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("1", "look", json!({}))]),
        Turn::text("I looked."),
        Turn::text("Hello again."),
    ]));
    let look = FunctionTool::new("look", "Looks around.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("a quiet room"))
    });
    // `checkpoints` makes the agent report each finished tool batch, so the session can save it.
    let agent = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(look)
        .checkpoints(true)
        .build()?;

    let id = SessionId::new("demo")?;
    let mut session = Session::open(store.clone(), id.clone())
        .await?
        .with_save_strategy(SaveStrategy::AfterEachBatch);

    // A streamed run: saved as it goes, and before `Done` is handed over.
    let mut stream = session.run_stream(&agent, "Look around.")?;
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::Checkpoint(_) => println!("a tool batch finished and was saved"),
            AgentEvent::Done(response) => println!("answer: {}", response.text()),
            _ => {}
        }
    }
    drop(stream);
    session.run(&agent, "Say hello.").await?;

    println!("sessions: {:?}", store.list().await?);
    println!("revisions: {:?}", session.revisions().await?);

    // Go back to the first revision; the undo is itself a new revision.
    let first = session.revisions().await?[0];
    session.restore(first).await?;
    println!(
        "restored: {} messages, revision {}",
        session.context().messages.len(),
        session.revision()
    );

    session.delete().await?;
    println!("after delete: {:?}", store.list().await?);
    let _ = std::fs::remove_dir_all(dir);
    Ok(())
}
