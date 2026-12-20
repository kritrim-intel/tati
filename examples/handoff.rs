//! Route a support request between two scripted specialists, without a model server.

use std::sync::Arc;

use serde_json::json;
use tati::{
    agent::Agent,
    message::ToolCall,
    orchestration::{HandoffTeam, HistoryTransfer},
    testing::{MockModel, Turn},
    workflow::Workflow,
};
use tokio_util::sync::CancellationToken;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dispatch = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "route-1",
        "transfer_to_agent",
        json!({"target": "billing", "reason": "Explain why this invoice has two entries."}),
    )])]));
    let billing = Arc::new(MockModel::from_texts([
        "The second entry is a credit. The invoice shows the net amount due.",
    ]));
    let dispatcher = Arc::new(
        Agent::builder("dispatcher", dispatch.clone())
            .instructions("Route billing questions to the billing specialist.")
            .build()?,
    );
    let specialist = Arc::new(
        Agent::builder("billing", billing.clone())
            .instructions("Answer the customer's billing question.")
            .build()?,
    );

    let workflow = HandoffTeam::new(
        [
            ("dispatcher".into(), dispatcher),
            ("billing".into(), specialist),
        ]
        .into(),
        "dispatcher",
        1,
    )
    .history(HistoryTransfer::AsNotes)
    .build(Workflow::builder("support").version("v1"))?;

    let result = workflow
        .run(
            json!("Why does my invoice have two entries?"),
            CancellationToken::new(),
        )
        .await;
    let answer = result
        .value()
        .and_then(serde_json::Value::as_str)
        .ok_or("the support workflow did not produce text")?;
    println!("{answer}");
    println!(
        "Model calls: dispatcher {}, billing {}",
        dispatch.call_count(),
        billing.call_count()
    );
    Ok(())
}
