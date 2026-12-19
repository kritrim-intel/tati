//! Run and reopen a durable session with a scripted model.
//!
//! Run with `cargo run --example durable_agent`. Pass a directory and a fresh run ID
//! to keep the files between invocations.

use std::{collections::BTreeMap, sync::Arc};

use tati::{
    agent::Agent,
    session::{FileSessionStore, Session, SessionId},
    testing::MockModel,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| format!("target/durable-agent-{}", std::process::id()));
    let run = SessionId::new(std::env::args().nth(2).unwrap_or_else(|| "summary".into()))?;
    let store = Arc::new(FileSessionStore::new(dir));
    let model = Arc::new(MockModel::from_texts(["The draft is due Tuesday."]));
    let agent = Agent::builder("notes", model.clone())
        .instructions("Preserve deadlines when summarizing notes.")
        .build()?;
    let task = "Summarize: Send the draft on Tuesday.";

    let mut session = Session::open(store.clone(), SessionId::new("notes")?).await?;
    let response = session
        .run_durable(&agent, &run, task, BTreeMap::new(), false)
        .await?;
    println!("{}", response.text());

    let mut reopened = Session::open(store, SessionId::new("notes")?).await?;
    let response = reopened
        .run_durable(&agent, &run, task, BTreeMap::new(), false)
        .await?;
    println!(
        "Recovered: {} ({} model calls)",
        response.text(),
        model.call_count()
    );
    Ok(())
}
