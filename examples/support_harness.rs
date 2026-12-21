//! Run an offline support assistant standalone and in a workflow with a human verdict.
//! cargo run --example support_harness

use std::{path::PathBuf, sync::Arc};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::agent::{Agent, AgentBuildError};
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

#[derive(Clone, Copy, Deserialize, JsonSchema, Serialize)]
#[serde(rename_all = "snake_case")]
enum Specialist {
    Refunds,
    Accounts,
}

impl Specialist {
    fn name(self) -> &'static str {
        match self {
            Self::Refunds => "refunds",
            Self::Accounts => "accounts",
        }
    }
}

#[derive(Deserialize, JsonSchema, Serialize)]
struct Route {
    specialist: Specialist,
}

#[derive(Deserialize, JsonSchema, Serialize)]
struct Routed {
    request: SupportRequest,
    route: Route,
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

fn apply_policy(draft: Draft) -> SupportDecision {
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

#[derive(Deserialize, JsonSchema, Serialize)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
enum HumanVerdict {
    Accept,
    Reject { reason: String },
}

struct Policy;

#[async_trait]
impl TypedStep for Policy {
    type Input = Draft;
    type Output = SupportDecision;

    fn name(&self) -> &str {
        "policy"
    }

    async fn run(&self, draft: Draft, _: &StepContext) -> Result<SupportDecision, StepError> {
        Ok(apply_policy(draft))
    }
}

struct Decide;

#[async_trait]
impl TypedStep for Decide {
    type Input = SupportDecision;
    type Output = SupportDecision;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(
        &self,
        candidate: SupportDecision,
        ctx: &StepContext,
    ) -> Result<SupportDecision, StepError> {
        match ctx.request("support_decision", "v1", &candidate)? {
            HumanVerdict::Accept => Ok(candidate),
            HumanVerdict::Reject { reason } => {
                let ticket = match candidate {
                    SupportDecision::Refunded { ticket, .. }
                    | SupportDecision::Rejected { ticket, .. } => ticket,
                };
                Ok(SupportDecision::Rejected { ticket, reason })
            }
        }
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

fn route(specialist: &str) -> Turn {
    Turn::tool_calls(vec![ToolCall::new(
        "route",
        "submit_route",
        json!({"specialist": specialist}),
    )])
}

fn support_agent(name: &str, model: Arc<MockModel>) -> Result<Arc<Agent>, AgentBuildError> {
    Agent::builder(name, model)
        .instructions("Look up the order and call submit_proposal with the final recommendation.")
        .tool(FunctionTool::new(
            "lookup_order",
            "Look up the order history.",
            |_: Lookup, _| async { Ok(ToolOutput::new("Order already refunded.")) },
        ))
        .submit::<Proposal>("submit_proposal")
        .build()
        .map(Arc::new)
}

fn support_workflow(
    triage: Arc<MockModel>,
    refunds: Arc<MockModel>,
    accounts: Arc<MockModel>,
) -> Result<TypedWorkflow<SupportRequest, SupportDecision>, Box<dyn std::error::Error>> {
    let triage = Arc::new(
        Agent::builder("triage", triage)
            .instructions("Route the ticket to refunds or accounts using submit_route.")
            .submit::<Route>("submit_route")
            .max_iterations(2)
            .build()?,
    );
    let specialist = |kind: Specialist, model| {
        let name = kind.name();
        let agent = support_agent(name, model)?;
        Ok::<_, AgentBuildError>(TypedAgentStep::new(
            name,
            agent,
            |routed: &Routed| task(&routed.request),
            |routed: Routed, proposal| draft(routed.request, proposal),
        ))
    };
    Ok(TypedWorkflow::builder("support_workflow")
        .version("support-v1")
        .then(TypedAgentStep::new(
            "triage",
            triage,
            task,
            |request, route| Routed { request, route },
        ))
        .branch(
            "specialist",
            |input: &Routed| Some(input.route.specialist.name().into()),
            vec![
                Box::new(specialist(Specialist::Refunds, refunds)?),
                Box::new(specialist(Specialist::Accounts, accounts)?),
            ],
        )
        .then(Policy)
        .then(Decide)
        .build()?)
}

fn scratch_dir() -> PathBuf {
    std::env::temp_dir().join(format!(
        "tati-support-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock should be past the Unix epoch")
            .as_nanos()
    ))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let refunds = Arc::new(MockModel::new([script(), script()].into_iter().flatten()));
    let standalone = TypedAgent::new(TypedAgentStep::new(
        "refunds",
        support_agent("refunds", refunds.clone())?,
        task,
        |input, proposal| apply_policy(draft(input, proposal)),
    ))?;
    let workflow = support_workflow(
        Arc::new(MockModel::new([route("refunds")])),
        refunds,
        Arc::new(MockModel::new([])),
    )?;
    let request = SupportRequest {
        ticket: "ticket-1042".into(),
        message: "Can I have another refund?".into(),
    };
    let store = FileCheckpointStore::new(scratch_dir());

    let standalone = run(&standalone, &store, "standalone", &request).await?;
    let workflow_run = RunId::new("workflow")?;
    let pending = workflow
        .run(&workflow_run, &store, &request, CancellationToken::new())
        .await?;
    let TypedOutcome::AwaitingAnswers(requests) = pending else {
        return Err(std::io::Error::other(format!("expected human review: {pending:?}")).into());
    };
    let [pending] = requests.as_slice() else {
        return Err(std::io::Error::other("expected exactly one human request").into());
    };
    let verdict = serde_json::to_value(HumanVerdict::Accept)?;
    let answers = [(pending.id.clone(), verdict)].into_iter().collect();
    let result = workflow
        .resume(
            &workflow_run,
            &store,
            &request,
            answers,
            CancellationToken::new(),
        )
        .await?;
    let TypedOutcome::Completed(decision) = result else {
        return Err(
            std::io::Error::other(format!("support review did not complete: {result:?}")).into(),
        );
    };
    assert_eq!(standalone, decision);
    println!("{decision:?}");

    tokio::fs::remove_dir_all(store.dir()).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tati::workflow::FailureKind;

    #[tokio::test]
    async fn the_selected_specialist_proposal_passes_through_policy_and_human_review() {
        let triage = Arc::new(MockModel::new([route("refunds")]));
        let refunds = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
            "refund",
            "submit_proposal",
            json!({"proposal": "refund", "amount": 21}),
        )])]));
        let accounts = Arc::new(MockModel::new([]));
        let flow = support_workflow(triage.clone(), refunds.clone(), accounts.clone()).unwrap();
        let store = FileCheckpointStore::new(scratch_dir());
        let request = SupportRequest {
            ticket: "ticket-123".into(),
            message: "Refund the order.".into(),
        };
        let run = RunId::new("refund").unwrap();
        let TypedOutcome::AwaitingAnswers(requests) = flow
            .run(&run, &store, &request, CancellationToken::new())
            .await
            .unwrap()
        else {
            panic!("expected a human verdict");
        };
        let [verdict] = requests.as_slice() else {
            panic!("expected one human verdict");
        };
        let decision = SupportDecision::Rejected {
            ticket: "ticket-123".into(),
            reason: "Above the automatic refund limit".into(),
        };
        assert_eq!(verdict.reason, serde_json::to_value(&decision).unwrap());

        let result = flow
            .resume(
                &run,
                &store,
                &request,
                [(verdict.id.clone(), json!({"verdict": "accept"}))]
                    .into_iter()
                    .collect(),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        tokio::fs::remove_dir_all(store.dir()).await.unwrap();
        assert_eq!(result, TypedOutcome::Completed(decision));
        for model in [&triage, &refunds] {
            assert_eq!(model.call_count(), 1);
            let request = &model.requests()[0];
            assert!(
                request
                    .messages
                    .iter()
                    .any(|message| { message.content() == "Ticket ticket-123: Refund the order." })
            );
        }
        assert_eq!(accounts.call_count(), 0);
    }

    #[tokio::test]
    async fn unknown_specialists_do_not_dispatch_after_triage_retries() {
        let triage = Arc::new(MockModel::new([route("unknown"), route("unknown")]));
        let refunds = Arc::new(MockModel::new(script()));
        let accounts = Arc::new(MockModel::new(script()));
        let flow = support_workflow(triage.clone(), refunds.clone(), accounts.clone()).unwrap();
        let store = FileCheckpointStore::new(scratch_dir());
        let request = SupportRequest {
            ticket: "ticket-123".into(),
            message: "I would like a refund.".into(),
        };
        let outcome = flow
            .run(
                &RunId::new("unknown").unwrap(),
                &store,
                &request,
                CancellationToken::new(),
            )
            .await
            .unwrap();
        tokio::fs::remove_dir_all(store.dir()).await.unwrap();
        assert!(matches!(
            outcome,
            TypedOutcome::Failed {
                step,
                kind: FailureKind::InvalidModelOutput { reply: Some(reply) },
                ..
            } if step == "triage" && reply == r#"{"specialist":"unknown"}"#
        ));
        assert_eq!(triage.call_count(), 2);
        assert_eq!(refunds.call_count(), 0);
        assert_eq!(accounts.call_count(), 0);
    }
}
