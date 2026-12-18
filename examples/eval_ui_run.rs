//! Run a scripted evaluation in the UI: cargo run --features eval-ui --example eval_ui_run -- ./snapshots
use std::{num::NonZeroUsize, sync::Arc};
use tati::{
    agent::Agent,
    eval::{
        Case, Check, Dataset, SnapshotStore,
        ui::{self, RegisteredSuite},
    },
    testing::{MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::args_os()
        .nth(1)
        .ok_or("provide a snapshot directory")?;
    let port: u16 = match std::env::args_os().nth(2) {
        Some(value) => value
            .into_string()
            .map_err(|_| "port must be Unicode")?
            .parse()?,
        None => 8090,
    };
    let model = Arc::new(MockModel::new((0..100).map(|_| Turn::text("Paris"))));
    let agent = Arc::new(
        Agent::builder("geography", model)
            .instructions("Answer the question.")
            .build()?,
    );
    let suite = RegisteredSuite {
        name: "geography".into(),
        dataset: Dataset {
            name: "geography".into(),
            cases: vec![Case {
                name: "capital".into(),
                task: "Capital of France?".into(),
                checks: vec![Check::AnswerEquals("Paris".into())],
                rubric: None,
            }],
        },
        agent,
        judge: None,
        repeats: NonZeroUsize::new(2).ok_or("invalid repeat count")?,
    };
    println!("Starting on http://127.0.0.1:{port}/; the scripted model has 100 replies.");
    ui::serve_with_suites(Arc::new(SnapshotStore::new(directory)), vec![suite], port).await?;
    Ok(())
}
