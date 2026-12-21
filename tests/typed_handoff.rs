#![cfg(feature = "orchestration")]

use std::{path::PathBuf, sync::Arc};

use async_trait::async_trait;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::{
    agent::Agent,
    message::ToolCall,
    orchestration::{FinalResponder, HandoffError, HandoffTeam, HistoryTransfer},
    testing::{MockModel, Turn},
    workflow::{
        CheckpointError, CheckpointStore, FailureKind, FileCheckpointStore, RunId, Runnable, Step,
        StepContext, StepError, TypedAgent, TypedAgentStep, TypedOutcome, TypedStep, TypedWorkflow,
        Workflow,
    },
};
use tokio_util::sync::CancellationToken;

#[derive(Clone, Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
enum SupportDecision {
    Refunded { ticket: String, amount: u64 },
    Rejected { ticket: String, reason: String },
}

struct StoreDir(PathBuf);

impl StoreDir {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("tati-typed-team-{}-{name}", std::process::id())))
    }

    fn store(&self) -> FileCheckpointStore {
        FileCheckpointStore::new(&self.0)
    }
}

impl Drop for StoreDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn specialist(name: &str, model: Arc<MockModel>) -> Arc<Agent> {
    Arc::new(
        Agent::builder(name, model)
            .instructions("Handle the support request.")
            .build()
            .unwrap(),
    )
}

fn team(first: Arc<MockModel>, second: Arc<MockModel>) -> HandoffTeam {
    HandoffTeam::new(
        [
            ("first".into(), specialist("first", first)),
            ("second".into(), specialist("second", second)),
        ]
        .into(),
        "first",
        1,
    )
}

fn transfer() -> ToolCall {
    ToolCall::new(
        "route",
        "transfer_to_agent",
        json!({"target": "second", "reason": "finish the support request"}),
    )
}

#[tokio::test]
async fn typed_team_offers_one_submit_contract_and_returns_the_last_specialists_value() {
    let first = Arc::new(MockModel::new([Turn::tool_calls(vec![
        submit(json!({"decision": "refunded", "ticket": "S-1", "amount": "invalid"})),
        transfer(),
    ])]));
    let second = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "final",
        "submit_decision",
        json!({"decision": "rejected", "ticket": "S-1", "reason": "Already refunded"}),
    )])]));
    let runner = team(first.clone(), second.clone())
        .history(HistoryTransfer::Keep)
        .build_typed::<SupportDecision>(Workflow::builder("typed-support"), "submit_decision")
        .unwrap();
    let dir = StoreDir::new("shared");
    let outcome = run(&runner, &dir.store(), "one", "Refund S-1").await;
    assert_eq!(
        outcome,
        TypedOutcome::Completed(SupportDecision::Rejected {
            ticket: "S-1".into(),
            reason: "Already refunded".into(),
        })
    );

    let first_request = first.requests().remove(0);
    let second_request = second.requests().remove(0);
    let contract = |tools: Vec<tati::model::ToolSpec>| {
        tools
            .into_iter()
            .find(|spec| spec.name == "submit_decision")
            .unwrap()
            .parameters
    };
    assert!(
        second_request
            .messages
            .iter()
            .all(|message| message.tool_calls().is_empty())
    );
    assert_eq!(
        contract(first_request.tools),
        contract(second_request.tools)
    );
}

async fn run(
    runner: &dyn Runnable<String, SupportDecision>,
    store: &FileCheckpointStore,
    id: &str,
    input: &str,
) -> TypedOutcome<SupportDecision> {
    runner
        .run(
            &RunId::new(id).unwrap(),
            store,
            &input.to_owned(),
            CancellationToken::new(),
        )
        .await
        .unwrap()
}

fn submit(args: serde_json::Value) -> ToolCall {
    ToolCall::new("final", "submit_decision", args)
}

struct Decide(SupportDecision);

#[async_trait]
impl TypedStep for Decide {
    type Input = String;
    type Output = SupportDecision;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(&self, _: String, _: &StepContext) -> Result<SupportDecision, StepError> {
        Ok(self.0.clone())
    }
}

#[tokio::test]
async fn agent_team_and_workflow_return_equal_support_decisions() {
    let dir = StoreDir::new("equivalent");
    let store = dir.store();
    for (name, decision) in [
        (
            "refund",
            SupportDecision::Refunded {
                ticket: "S-42".into(),
                amount: 12,
            },
        ),
        (
            "reject",
            SupportDecision::Rejected {
                ticket: "S-42".into(),
                reason: "Already refunded".into(),
            },
        ),
    ] {
        let args = serde_json::to_value(&decision).unwrap();
        let decision_model = || {
            Arc::new(MockModel::new([Turn::tool_calls(vec![submit(
                args.clone(),
            )])]))
        };
        let agent = Agent::builder("solo", decision_model())
            .instructions("Handle the support request.")
            .submit::<SupportDecision>("submit_decision")
            .build()
            .unwrap();
        let agent = TypedAgent::new(TypedAgentStep::new(
            "agent",
            Arc::new(agent),
            String::clone,
            |_, decision| decision,
        ))
        .unwrap();
        let team = team(
            Arc::new(MockModel::new([Turn::tool_calls(vec![transfer()])])),
            decision_model(),
        )
        .build_typed::<SupportDecision>(Workflow::builder("team"), "submit_decision")
        .unwrap();
        let workflow = TypedWorkflow::builder("workflow")
            .then(Decide(decision.clone()))
            .build()
            .unwrap();

        let runners: [(&str, &dyn Runnable<String, SupportDecision>); 3] =
            [("agent", &agent), ("team", &team), ("workflow", &workflow)];
        for (kind, runner) in runners {
            let id = format!("{name}-{kind}");
            assert_eq!(
                run(runner, &store, &id, "Refund S-42").await,
                TypedOutcome::Completed(decision.clone()),
                "{id}"
            );
        }
    }
}

#[tokio::test]
async fn typed_team_rejects_text_and_exhausted_invalid_submission() {
    let dir = StoreDir::new("invalid");
    let invalid = json!({"decision": "refunded", "ticket": "S-1", "amount": "twelve"});
    for (id, model, reply) in [
        (
            "missing",
            MockModel::from_texts(["A plausible answer"]),
            "A plausible answer".to_owned(),
        ),
        (
            "invalid",
            MockModel::new([Turn::tool_calls(vec![submit(invalid.clone())])]),
            invalid.to_string(),
        ),
    ] {
        let agent = Agent::builder("second", Arc::new(model))
            .instructions("Finish the support request.")
            .max_iterations(1)
            .build()
            .unwrap();
        let entry = specialist(
            "first",
            Arc::new(MockModel::new([Turn::tool_calls(vec![transfer()])])),
        );
        let team = HandoffTeam::new(
            [("first".into(), entry), ("second".into(), Arc::new(agent))].into(),
            "first",
            1,
        )
        .build_typed::<SupportDecision>(Workflow::builder("failed-team"), "submit_decision")
        .unwrap();
        let outcome = run(&team, &dir.store(), id, "Refund S-1").await;
        assert!(
            matches!(&outcome, TypedOutcome::Failed {
                step,
                kind: FailureKind::InvalidModelOutput { reply: Some(actual) },
                ..
            } if step == "handoff-1" && actual == &reply),
            "{id}: {outcome:?}"
        );
    }
}

#[derive(Deserialize, JsonSchema, Serialize)]
struct ChangedDecision {
    approved: bool,
}

#[tokio::test]
async fn resumed_typed_team_reuses_completed_hops_and_checks_the_contract() {
    let dir = StoreDir::new("restart");
    let runner = team(
        Arc::new(MockModel::new([Turn::tool_calls(vec![transfer()])])),
        Arc::new(MockModel::from_texts(["plain text"])),
    )
    .build_typed::<SupportDecision>(Workflow::builder("restart"), "submit_decision")
    .unwrap();

    let run_id = RunId::new("recover").unwrap();
    let input = "Refund S-1";
    assert!(matches!(
        run(&runner, &dir.store(), "recover", input).await,
        TypedOutcome::Failed { step, .. } if step == "handoff-1"
    ));
    let saved = dir.store().inspect(&run_id).await.unwrap().unwrap();
    assert_eq!(saved.attempts, [1, 1, 0]);

    let entry = Arc::new(MockModel::new([]));
    let recipient = Arc::new(MockModel::new([Turn::tool_calls(vec![submit(json!({
        "decision": "refunded", "ticket": "S-1", "amount": 12
    }))])]));
    let changed = team(entry.clone(), recipient.clone())
        .build_typed::<ChangedDecision>(Workflow::builder("restart"), "submit_decision")
        .unwrap();
    assert!(matches!(
        changed
            .run(
                &run_id,
                &dir.store(),
                &input.to_owned(),
                CancellationToken::new()
            )
            .await,
        Err(CheckpointError::Mismatch(_))
    ));
    assert_eq!(recipient.call_count(), 0);

    let rebuilt = team(entry.clone(), recipient.clone())
        .build_typed::<SupportDecision>(Workflow::builder("restart"), "submit_decision")
        .unwrap();
    let expected = TypedOutcome::Completed(SupportDecision::Refunded {
        ticket: "S-1".into(),
        amount: 12,
    });
    let store = dir.store();
    assert_eq!(run(&rebuilt, &store, "recover", input).await, expected);
    assert_eq!(
        store.inspect(&run_id).await.unwrap().unwrap().attempts,
        [1, 2, 1]
    );
    assert_eq!(run(&rebuilt, &store, "recover", input).await, expected);
    assert_eq!(entry.call_count(), 0);
    assert_eq!(recipient.call_count(), 1);
    assert_eq!(
        recipient.requests()[0].messages.last().unwrap().content(),
        "finish the support request"
    );
}

#[tokio::test]
async fn a_valid_submit_wins_over_a_transfer_in_the_same_batch() {
    let dir = StoreDir::new("precedence");
    let first = Arc::new(MockModel::new([Turn::tool_calls(vec![
        transfer(),
        submit(json!({"decision": "refunded", "ticket": "S-1", "amount": 12})),
    ])]));
    let second = Arc::new(MockModel::new([]));
    let runner = team(first, second.clone())
        .build_typed::<SupportDecision>(Workflow::builder("precedence"), "submit_decision")
        .unwrap();
    assert_eq!(
        run(&runner, &dir.store(), "one", "Refund S-1").await,
        TypedOutcome::Completed(SupportDecision::Refunded {
            ticket: "S-1".into(),
            amount: 12,
        })
    );
    assert_eq!(second.call_count(), 0);
}

#[test]
fn typed_team_rejects_unsupported_responders_and_colliding_tools() {
    let build = || team(Arc::new(MockModel::new([])), Arc::new(MockModel::new([])));
    assert!(matches!(
        build()
            .final_responder(FinalResponder::Forward {
                from: "second".into()
            })
            .build_typed::<SupportDecision>(Workflow::builder("forward"), "submit_decision"),
        Err(HandoffError::TypedResponder)
    ));
    assert!(matches!(
        build().build_typed::<SupportDecision>(Workflow::builder("collision"), "transfer-to-agent"),
        Err(HandoffError::TeamTools { agent, .. }) if agent == "first"
    ));
    assert!(matches!(
        build().build_typed::<String>(Workflow::builder("scalar"), "submit_decision"),
        Err(HandoffError::Submission(_))
    ));
}

struct ConfirmTicket;

#[async_trait]
impl Step for ConfirmTicket {
    fn name(&self) -> &str {
        "confirm-ticket"
    }

    async fn run(
        &self,
        task: serde_json::Value,
        ctx: &StepContext,
    ) -> Result<serde_json::Value, StepError> {
        let confirmed: bool = ctx.request("confirmed", "v1", &task)?;
        Ok(if confirmed {
            task
        } else {
            json!("Do not refund")
        })
    }
}

#[tokio::test]
async fn typed_team_runner_resumes_a_workflow_request_before_dispatching_hops() {
    let dir = StoreDir::new("confirm");
    let store = dir.store();
    let run_id = RunId::new("confirm").unwrap();
    let input = "Refund S-1".to_owned();
    let entry = Arc::new(MockModel::new([Turn::tool_calls(vec![transfer()])]));
    let recipient = Arc::new(MockModel::new([Turn::tool_calls(vec![submit(json!({
        "decision": "refunded", "ticket": "S-1", "amount": 12
    }))])]));
    let runner = team(entry.clone(), recipient.clone())
        .build_typed::<SupportDecision>(
            Workflow::builder("confirm").step(ConfirmTicket),
            "submit_decision",
        )
        .unwrap();
    let runner: &dyn Runnable<String, SupportDecision> = &runner;
    let TypedOutcome::AwaitingAnswers(requests) = runner
        .run(&run_id, &store, &input, CancellationToken::new())
        .await
        .unwrap()
    else {
        panic!("expected confirmation before routing");
    };
    assert_eq!(entry.call_count(), 0);
    assert_eq!(recipient.call_count(), 0);

    let answers = [(requests[0].id.clone(), json!(true))]
        .into_iter()
        .collect();
    let outcome = runner
        .resume(&run_id, &store, &input, answers, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        outcome,
        TypedOutcome::Completed(SupportDecision::Refunded {
            ticket: "S-1".into(),
            amount: 12,
        })
    );
    assert_eq!(entry.call_count(), 1);
    assert_eq!(recipient.call_count(), 1);
}

#[test]
fn typed_team_rejects_names_reserved_by_a_specialists_background_policy() {
    use tati::{
        agent::AgentBuildError,
        runtime::BackgroundPolicy,
        tool::{FunctionTool, ToolOutput},
    };

    let name = "submit_decision";
    let specialist = Agent::builder("solo", Arc::new(MockModel::new([])))
        .instructions("Handle the support request.")
        .tool(FunctionTool::new(
            name,
            "A background task",
            |_: SupportDecision, _| async { Ok(ToolOutput::new("background result")) },
        ))
        .background(BackgroundPolicy::new([name]))
        .build()
        .unwrap();
    // Removing a live tool doesn't change the agent's background policy.
    assert!(specialist.tools().remove(name));
    let build = HandoffTeam::new([("solo".into(), Arc::new(specialist))].into(), "solo", 0)
        .build_typed::<SupportDecision>(Workflow::builder("background"), name);
    assert!(matches!(
        build,
        Err(HandoffError::Submission(AgentBuildError::BackgroundStopTool(tool))) if tool == name
    ));
}
