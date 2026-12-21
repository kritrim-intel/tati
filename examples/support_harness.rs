//! Run an offline support assistant as a standalone agent and as a workflow.
//! cargo run --example support_harness

use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::agent::Agent;
use tati::message::ToolCall;
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};
use tati::workflow::{
    FileCheckpointStore, RunId, Runnable, StepContext, StepError, TypedAgent, TypedAgentStep,
    TypedOutcome, TypedStep, TypedWorkflow,
};
use tokio_util::sync::CancellationToken;

#[derive(Clone, Deserialize, JsonSchema, Serialize)]
struct SupportRequest {
    ticket: String,
    message: String,
}

#[derive(Deserialize, JsonSchema, Serialize)]
#[serde(tag = "proposal", rename_all = "snake_case")]
enum Proposal {
    Refund { amount: u64 },
    Reject { reason: String },
}

#[derive(Deserialize, JsonSchema, Serialize)]
struct Draft {
    request: SupportRequest,
    proposal: Proposal,
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
enum SupportDecision {
    Refunded { ticket: String, amount: u64 },
    Rejected { ticket: String, reason: String },
}

#[derive(Deserialize, JsonSchema)]
struct Lookup {}

fn decide(draft: Draft) -> SupportDecision {
    let ticket = draft.request.ticket;
    match draft.proposal {
        Proposal::Refund { amount } if amount <= 20 => SupportDecision::Refunded { ticket, amount },
        Proposal::Refund { .. } => SupportDecision::Rejected {
            ticket,
            reason: "Above the automatic refund limit".into(),
        },
        Proposal::Reject { reason } => SupportDecision::Rejected { ticket, reason },
    }
}

struct Decide;

#[async_trait]
impl TypedStep for Decide {
    type Input = Draft;
    type Output = SupportDecision;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(&self, draft: Draft, _: &StepContext) -> Result<SupportDecision, StepError> {
        Ok(decide(draft))
    }
}

fn task(request: &SupportRequest) -> String {
    format!("Ticket {}: {}", request.ticket, request.message)
}

fn draft(request: SupportRequest, proposal: Proposal) -> Draft {
    Draft { request, proposal }
}

fn script() -> [Turn; 3] {
    [
        Turn::tool_calls(vec![ToolCall::new("order", "lookup_order", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new(
            "invalid",
            "submit_proposal",
            json!({"proposal": "deny"}),
        )]),
        Turn::tool_calls(vec![ToolCall::new(
            "final",
            "submit_proposal",
            json!({
                "proposal": "reject",
                "reason": "The order has already been refunded"
            }),
        )]),
    ]
}

async fn run(
    runner: &dyn Runnable<SupportRequest, SupportDecision>,
    store: &FileCheckpointStore,
    id: &str,
    request: &SupportRequest,
) -> Result<SupportDecision, Box<dyn std::error::Error>> {
    match runner
        .run(&RunId::new(id)?, store, request, CancellationToken::new())
        .await?
    {
        TypedOutcome::Completed(decision) => Ok(decision),
        outcome => Err(std::io::Error::other(format!("{id}: {outcome:?}")).into()),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Arc::new(
        Agent::builder(
            "support",
            Arc::new(MockModel::new([script(), script()].into_iter().flatten())),
        )
        .instructions("Look up the order and call submit_proposal with the final recommendation.")
        .tool(FunctionTool::new(
            "lookup_order",
            "Look up the order history.",
            |_: Lookup, _| async { Ok(ToolOutput::new("Order already refunded.")) },
        ))
        .submit::<Proposal>("submit_proposal")
        .build()?,
    );

    let standalone = TypedAgent::new(TypedAgentStep::new(
        "support",
        agent.clone(),
        task,
        |input, proposal| decide(draft(input, proposal)),
    ))?;
    let workflow = TypedWorkflow::builder("support_workflow")
        .version("support-v1")
        .then(TypedAgentStep::new("support", agent, task, draft))
        .then(Decide)
        .build()?;
    let request = SupportRequest {
        ticket: "ticket-1042".into(),
        message: "Can I have another refund?".into(),
    };
    let dir = std::env::temp_dir().join(format!(
        "tati-support-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let store = FileCheckpointStore::new(dir);

    let standalone = run(&standalone, &store, "standalone", &request).await?;
    let workflow = run(&workflow, &store, "workflow", &request).await?;
    assert_eq!(standalone, workflow);
    println!("{workflow:?}");

    tokio::fs::remove_dir_all(store.dir()).await?;
    Ok(())
}
