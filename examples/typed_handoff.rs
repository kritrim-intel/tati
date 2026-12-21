//! Route an offline support ticket to a specialist and return a typed decision.
//! cargo run --features orchestration --example typed_handoff

use std::sync::Arc;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::{
    agent::Agent,
    message::ToolCall,
    orchestration::HandoffTeam,
    testing::{MockModel, Turn},
    workflow::{FileCheckpointStore, RunId, Runnable, TypedOutcome, Workflow},
};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Deserialize, JsonSchema, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
enum SupportDecision {
    Refunded { ticket: String, amount: u64 },
    Rejected { ticket: String, reason: String },
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let triage = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "route",
        "transfer_to_agent",
        json!({"target": "billing", "reason": "Decide the refund request for S-42."}),
    )])]));
    let billing = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "decision",
        "submit_decision",
        json!({"decision": "rejected", "ticket": "S-42", "reason": "The order has already been refunded"}),
    )])]));
    let triage = Agent::builder("triage", triage)
        .instructions("Route billing requests to the billing specialist.")
        .build()?;
    let billing = Agent::builder("billing", billing)
        .instructions("Decide refund requests and call submit_decision.")
        .build()?;
    let team = HandoffTeam::new(
        [
            ("triage".to_owned(), Arc::new(triage)),
            ("billing".to_owned(), Arc::new(billing)),
        ]
        .into(),
        "triage",
        1,
    )
    .build_typed::<SupportDecision>(
        Workflow::builder("support-team").version("1"),
        "submit_decision",
    )?;

    let runner: &dyn Runnable<String, SupportDecision> = &team;
    let dir = std::env::temp_dir().join(format!("tati-typed-handoff-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let outcome = runner
        .run(
            &RunId::new("S-42")?,
            &store,
            &"I would like a refund for ticket S-42.".to_owned(),
            CancellationToken::new(),
        )
        .await;
    std::fs::remove_dir_all(dir)?;
    match outcome? {
        TypedOutcome::Completed(decision) => println!("{decision:?}"),
        other => return Err(format!("support team ended with {other:?}").into()),
    }
    Ok(())
}
