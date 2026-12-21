//! Run with: cargo run --features orchestration --example sequential_plan

use serde_json::json;
use tati::{
    orchestration::{PlanWorkerInput, SequentialPlanner},
    workflow::{FileCheckpointStore, RunId, StepError, TypedOutcome, function_step},
};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("tati-plan-example-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let planner = function_step("planner", |_, _| async {
        Ok(json!({
            "stages": [
                {"worker": "count_words", "input": "The parcel arrived"},
                {"worker": "count_words", "input": "The box was damaged"}
            ],
            "synthesize": "total"
        }))
    });
    let count = function_step("count_words", |input, _| async {
        let input: PlanWorkerInput =
            serde_json::from_value(input).map_err(|error| StepError::Decode(error.to_string()))?;
        let text = input
            .item
            .as_str()
            .ok_or_else(|| StepError::RequestReplan {
                reason: "count_words requires a text item".into(),
            })?;
        Ok(json!(text.split_whitespace().count()))
    });
    let total = function_step("total", |input, _| async {
        let input: PlanWorkerInput =
            serde_json::from_value(input).map_err(|error| StepError::Decode(error.to_string()))?;
        let total = input.completed.iter().try_fold(0_u64, |total, stage| {
            let count = stage
                .output
                .as_u64()
                .ok_or_else(|| StepError::Decode("total requires a numeric word count".into()))?;
            total
                .checked_add(count)
                .ok_or_else(|| StepError::Failed("word count overflow".into()))
        })?;
        Ok(json!(total))
    });
    let workflow = SequentialPlanner::new(planner, "parcel-registry-v1")
        .worker(count)
        .synthesizer(total)
        .build("parcel-notes")?;
    let outcome = workflow
        .run(
            &RunId::new("example")?,
            &store,
            &json!("Count the words in the parcel notes."),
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
