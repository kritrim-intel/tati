//! Run with: cargo run --features orchestration --example plan_fan_out

use std::{num::NonZeroUsize, sync::Arc};

use serde_json::json;
use tati::{
    orchestration::{FanOut, JoinPolicy, SequentialPlanner, Synthesize},
    runtime::ContextBudget,
    testing::{MockModel, Turn},
    workflow::{FileCheckpointStore, RunId, StepError, TypedOutcome, function_step},
};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("tati-plan-fan-out-{}", std::process::id()));
    let store = FileCheckpointStore::new(dir.join("workflows"));
    let items = Arc::new(FileCheckpointStore::new(dir.join("items")));
    let planner = function_step("planner", |_, _| async {
        Ok(json!({
            "stages": [{
                "worker": "fetch_note",
                "input": [
                    {"id": "delivery", "input": "The parcel arrived."},
                    {"id": "damage", "input": "The box was damaged."},
                    {"id": "signature", "input": null}
                ]
            }],
            "synthesize": "summary"
        }))
    });
    let worker = function_step("fetch_note", |data, _| async move {
        data["item"]
            .as_str()
            .map(|text| json!(text))
            .ok_or_else(|| StepError::Failed("the carrier did not provide this note".into()))
    });
    let synth = Synthesize::new(
        "summary",
        Arc::new(MockModel::new([Turn::text(
            "The parcel arrived with damage. No signature was available.",
        )])),
        "Summarize the carrier notes and account for missing evidence.",
        ContextBudget::new(4096, 256),
    )?;
    let map = FanOut::new(worker, items).join(JoinPolicy::Quorum(
        NonZeroUsize::new(2).unwrap_or(NonZeroUsize::MIN),
    ));
    let workflow = SequentialPlanner::new(planner, "parcel-registry-v1")
        .fan_out(map)
        .synthesizer(synth)
        .build("carrier-notes")?;
    let outcome = workflow
        .run(
            &RunId::new("example")?,
            &store,
            &json!("What happened to the parcel?"),
            CancellationToken::new(),
        )
        .await?;
    std::fs::remove_dir_all(dir)?;
    let TypedOutcome::Completed(report) = outcome else {
        return Err(format!("unexpected plan outcome: {outcome:?}").into());
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
