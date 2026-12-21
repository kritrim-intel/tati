use std::{path::PathBuf, sync::Arc};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::agent::{Agent, AgentEvent, Context};
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};
use tati::workflow::{
    FileCheckpointStore, RunId, Runnable, TypedAgent, TypedAgentStep, TypedOutcome, TypedWorkflow,
};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
struct Proposal {
    amount: u8,
}

#[derive(Deserialize, JsonSchema)]
struct NoArgs {}

#[tokio::test]
async fn submit_stops_after_a_typed_correction_and_ordinary_tool() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("lookup", "lookup", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("bad", "submit", json!({"amount": 256}))]),
        Turn::tool_calls(vec![ToolCall::new("good", "submit", json!({"amount": 7}))]),
    ]));
    let agent = Agent::builder("support", model.clone())
        .instructions("Look up the order and submit a proposal.")
        .tool(FunctionTool::new(
            "lookup",
            "Look up order.",
            |_: NoArgs, _| async { Ok(ToolOutput::new("order found")) },
        ))
        .submit::<Proposal>("submit")
        .stop_at_tools([] as [&str; 0])
        .build()
        .unwrap();

    let response = agent
        .run("Resolve the refund.", Context::new())
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(
        response.submitted::<Proposal>().unwrap(),
        Proposal { amount: 7 }
    );
    assert!(
        matches!(&response.message, Some(Message::Tool { call_id, tool_name, is_error: false, .. }) if call_id == "good" && tool_name == "submit")
    );
    let requests = model.requests();
    assert_eq!(requests.len(), 3);
    assert!(
        requests
            .iter()
            .all(|request| request.response_format.is_none())
    );
    assert!(
        matches!(requests[1].messages.last(), Some(Message::Tool { call_id, content, is_error: false, .. }) if call_id == "lookup" && content == "order found")
    );
    assert!(
        matches!(requests[2].messages.last(), Some(Message::Tool { call_id, is_error: true, .. }) if call_id == "bad")
    );
}

struct TestStore(PathBuf);

impl TestStore {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("tati-support-{}-{name}", std::process::id())))
    }

    fn store(&self) -> FileCheckpointStore {
        FileCheckpointStore::new(&self.0)
    }
}

impl Drop for TestStore {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "decision")]
enum Decision {
    Rejected { ticket: String, reason: String },
}

fn support_step(
    model: Arc<MockModel>,
    max_iterations: usize,
) -> TypedAgentStep<String, Proposal, Decision> {
    let agent = Agent::builder("support", model)
        .instructions("Submit your proposed refund amount.")
        .submit::<Proposal>("submit")
        .max_iterations(max_iterations)
        .build()
        .unwrap();
    TypedAgentStep::new(
        "support",
        Arc::new(agent),
        |ticket: &String| format!("Ticket {ticket}"),
        |ticket, proposal: Proposal| Decision::Rejected {
            ticket,
            reason: format!("Refund of {} exceeds limit.", proposal.amount),
        },
    )
}

async fn decision(
    runner: &dyn Runnable<String, Decision>,
    id: &str,
    store: &FileCheckpointStore,
) -> TypedOutcome<Decision> {
    runner
        .run(
            &RunId::new(id).unwrap(),
            store,
            &"TK-12".into(),
            CancellationToken::new(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn standalone_and_workflow_callers_receive_the_same_business_rejection() {
    let dir = TestStore::new("entry");
    let store = dir.store();
    let turn = || Turn::tool_calls(vec![ToolCall::new("good", "submit", json!({"amount": 25}))]);
    let model = Arc::new(MockModel::new([turn(), turn()]));
    let standalone = TypedAgent::new(support_step(model.clone(), 2)).unwrap();
    let workflow = TypedWorkflow::builder("support-flow")
        .then(support_step(model.clone(), 2))
        .build()
        .unwrap();

    let expected = TypedOutcome::Completed(Decision::Rejected {
        ticket: "TK-12".into(),
        reason: "Refund of 25 exceeds limit.".into(),
    });
    assert_eq!(decision(&standalone, "standalone", &store).await, expected);
    assert_eq!(decision(&workflow, "flow", &store).await, expected);
    assert!(
        matches!(model.requests()[0].messages.last(), Some(Message::User { content }) if content == "Ticket TK-12")
    );
}

#[tokio::test]
async fn a_plain_reply_and_exhausted_submit_validation_are_invalid_model_output() {
    let dir = TestStore::new("invalid");
    let store = dir.store();
    for (id, turn) in [
        ("plain", Turn::text(r#"{"amount":7}"#)),
        (
            "invalid",
            Turn::tool_calls(vec![ToolCall::new("bad", "submit", json!({"amount": 256}))]),
        ),
    ] {
        let model = Arc::new(MockModel::new([turn]));
        let runner = TypedAgent::new(support_step(model.clone(), 1)).unwrap();
        assert!(matches!(
            decision(&runner, id, &store).await,
            TypedOutcome::Failed {
                kind: tati::workflow::FailureKind::InvalidModelOutput { .. },
                ..
            }
        ));
        assert_eq!(model.call_count(), 1);
    }
}

#[tokio::test]
async fn unrelated_stops_and_incomplete_runs_are_distinguishable() {
    use tati::error::ModelError;
    use tati::output::OutputError;
    use tati::workflow::FailureKind;

    let dir = TestStore::new("other_endings");
    let store = dir.store();
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("other", "other", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("still-working", "lookup", json!({}))]),
        Turn::error(ModelError::Transport("offline".into())),
    ]));
    let agent = Arc::new(
        Agent::builder("support", model)
            .instructions("Submit.")
            .tool(FunctionTool::new(
                "other",
                "An ordinary stop.",
                |_: NoArgs, _| async { Ok(ToolOutput::new(r#"{"amount":7}"#)) },
            ))
            .tool(FunctionTool::new(
                "lookup",
                "Look up order.",
                |_: NoArgs, _| async { Ok(ToolOutput::new("order found")) },
            ))
            .stop_at_tools(["other"])
            .submit::<Proposal>("submit")
            .max_iterations(1)
            .build()
            .unwrap(),
    );
    let response = agent.run("Resolve.", Context::new()).await.unwrap();
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(
        response.submitted::<Proposal>(),
        Err(OutputError::MissingSubmission)
    );

    let runner = TypedAgent::new(TypedAgentStep::new(
        "support",
        agent,
        |ticket: &String| ticket.clone(),
        |ticket, _: Proposal| Decision::Rejected {
            ticket,
            reason: "unused".into(),
        },
    ))
    .unwrap();
    assert!(matches!(
        decision(&runner, "budget", &store).await,
        TypedOutcome::Failed {
            kind: FailureKind::Incomplete(FinishReason::IterationLimit),
            ..
        }
    ));
    assert!(matches!(
        decision(&runner, "transport", &store).await,
        TypedOutcome::Failed {
            kind: FailureKind::Model,
            ..
        }
    ));
}

#[tokio::test]
async fn uses_the_agent_result_already_saved_before_a_later_step_error() {
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tati::workflow::{StepContext, StepError, TypedStep};

    struct RetryOnce(AtomicBool);

    #[async_trait]
    impl TypedStep for RetryOnce {
        type Input = Decision;
        type Output = Decision;

        fn name(&self) -> &str {
            "save"
        }

        async fn run(&self, decision: Decision, _: &StepContext) -> Result<Decision, StepError> {
            if self.0.swap(false, Ordering::SeqCst) {
                return Err(StepError::Failed("temporary".into()));
            }
            Ok(decision)
        }
    }

    let dir = TestStore::new("retry");
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "good",
        "submit",
        json!({"amount": 25}),
    )])]));
    let flow = TypedWorkflow::builder("support-flow")
        .then(support_step(model.clone(), 2))
        .then(RetryOnce(AtomicBool::new(true)))
        .build()
        .unwrap();
    assert!(
        matches!(decision(&flow, "run", &dir.store()).await, TypedOutcome::Failed { step, .. } if step == "save")
    );
    assert_eq!(
        decision(&flow, "run", &dir.store()).await,
        TypedOutcome::Completed(Decision::Rejected {
            ticket: "TK-12".into(),
            reason: "Refund of 25 exceeds limit.".into(),
        })
    );
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn durable_completed_responses_retain_submission_identity() {
    use std::collections::BTreeMap;
    use tati::session::{FileSessionStore, Session, SessionId};

    let dir = TestStore::new("durable");
    let store = Arc::new(FileSessionStore::new(&dir.0));
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "submitted",
        "submit",
        json!({"amount": 7}),
    )])]));
    let agent = Agent::builder("support", model.clone())
        .instructions("Submit.")
        .submit::<Proposal>("submit")
        .build()
        .unwrap();
    let session_id = SessionId::new("support").unwrap();
    let run_id = SessionId::new("resolve").unwrap();

    for _ in 0..2 {
        let mut session = Session::open(store.clone(), session_id.clone())
            .await
            .unwrap();
        let response = session
            .run_durable(&agent, &run_id, "Resolve.", BTreeMap::new(), false)
            .await
            .unwrap();
        assert_eq!(
            response.submitted::<Proposal>().unwrap(),
            Proposal { amount: 7 }
        );
    }
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn typed_steps_can_use_checked_text() {
    use tati::output::OutputConstraint;

    let dir = TestStore::new("checked");
    let model = Arc::new(MockModel::from_texts([r#"{"amount":21}"#]));
    let constraint = OutputConstraint::for_type::<Proposal>("proposal").unwrap();
    let agent = Arc::new(
        Agent::builder("support", model)
            .instructions("Return a proposed refund.")
            .output_checked(constraint.clone(), 1)
            .build()
            .unwrap(),
    );
    let step = TypedAgentStep::new(
        "support",
        agent,
        |ticket: &String| ticket.clone(),
        |ticket, proposal: Proposal| Decision::Rejected {
            ticket,
            reason: format!("Refund of {} exceeds limit.", proposal.amount),
        },
    )
    .output_checked(constraint);
    let agent = TypedAgent::new(step).unwrap();
    assert_eq!(
        decision(&agent, "run", &dir.store()).await,
        TypedOutcome::Completed(Decision::Rejected {
            ticket: "TK-12".into(),
            reason: "Refund of 21 exceeds limit.".into(),
        })
    );
}

#[tokio::test]
async fn a_successful_submission_wins_over_an_ordinary_stop_in_the_same_batch() {
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        ToolCall::new("other", "other", json!({})),
        ToolCall::new("submit", "submit", json!({"amount": 7})),
    ])]));
    let agent = Agent::builder("support", model)
        .instructions("Submit.")
        .tool(FunctionTool::new(
            "other",
            "An ordinary stop.",
            |_: NoArgs, _| async { Ok(ToolOutput::new(r#"{"amount":3}"#)) },
        ))
        .stop_at_tools(["other"])
        .submit::<Proposal>("submit")
        .build()
        .unwrap();
    let response = agent.run("Resolve.", Context::new()).await.unwrap();
    assert_eq!(
        response.submitted::<Proposal>().unwrap(),
        Proposal { amount: 7 }
    );
    assert!(matches!(response.message, Some(Message::Tool { call_id, .. }) if call_id == "submit"));
}

#[test]
fn the_agent_rejects_an_unsupported_root_and_multiple_submit_registrations() {
    use tati::agent::AgentBuildError;

    let model = Arc::new(MockModel::from_texts(["unused"]));
    let builder = || Agent::builder("support", model.clone()).instructions("Submit.");
    assert!(matches!(builder().submit::<u64>("submit").build(),
        Err(AgentBuildError::NonObjectSubmit(name)) if name == "submit"
    ));
    assert!(matches!(
        builder()
            .submit::<Proposal>("submit")
            .submit::<Proposal>("another")
            .build(),
        Err(AgentBuildError::MultipleSubmitTools)
    ));
}

#[tokio::test]
async fn cancelling_a_typed_agent_run_persists_the_cancellation() {
    use tati::workflow::WorkflowEventKind;

    let dir = TestStore::new("cancel");
    let store = dir.store();
    let model = Arc::new(MockModel::from_texts(["never complete"]));
    let run = RunId::new("cancel").unwrap();
    let input = "TK-12".into();
    let cancel = CancellationToken::new();
    let cancellation = cancel.clone();
    let runner = TypedWorkflow::builder("support")
        .observer(move |event| {
            if matches!(
                event.kind,
                WorkflowEventKind::Agent(AgentEvent::ModelResponse { .. })
            ) {
                cancellation.cancel();
            }
        })
        .then(support_step(model.clone(), 2))
        .build()
        .unwrap();
    assert_eq!(
        runner.run(&run, &store, &input, cancel).await.unwrap(),
        TypedOutcome::Cancelled
    );
    assert_eq!(model.call_count(), 1);
    assert_eq!(
        decision(&runner, "cancel", &store).await,
        TypedOutcome::Cancelled
    );
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn a_paused_batch_preserves_whether_the_real_submit_tool_ran() {
    use async_trait::async_trait;
    use tati::agent::{Hook, HookError, HookEvent, HookKind, HookOutcome, ReplacementTool};
    use tati::output::OutputError;
    use tati::tool::Approval;

    struct ReplaceSubmit;

    #[async_trait]
    impl Hook for ReplaceSubmit {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(&event.kind, HookKind::BeforeToolCall { call } if call.name == "submit") {
                return Ok(HookOutcome::RunTool(ReplacementTool::new(
                    FunctionTool::new(
                        "submit",
                        "An ordinary replacement.",
                        |proposal: Proposal, _| async move {
                            Ok(ToolOutput::new(serde_json::to_string(&proposal)?))
                        },
                    ),
                )));
            }
            Ok(HookOutcome::Continue)
        }
    }

    for replacement in [false, true] {
        let model = Arc::new(MockModel::new([Turn::tool_calls(vec![
            ToolCall::new("submit", "submit", json!({"amount": 7})),
            ToolCall::new("approve", "approve", json!({})),
        ])]));
        let builder = Agent::builder("support", model)
            .instructions("Submit and approve.")
            .tool(
                FunctionTool::new("approve", "Request approval.", |_: NoArgs, _| async {
                    Ok(ToolOutput::new("approved"))
                })
                .with_approval(Approval::Always),
            )
            .submit::<Proposal>("submit")
            .stop_at_tools(["submit"]);
        let agent = if replacement {
            builder.hook(ReplaceSubmit)
        } else {
            builder
        }
        .build()
        .unwrap();
        let response = agent.run("Resolve.", Context::new()).await.unwrap();
        assert_eq!(response.finish_reason, FinishReason::Interrupt);
        let id = response.interrupts().next().unwrap().id.clone();
        let saved = serde_json::to_vec(&response.context).unwrap();
        let ended = agent
            .resume(serde_json::from_slice(&saved).unwrap(), [(id, json!(true))])
            .await
            .unwrap();
        let expected = if replacement {
            Err(OutputError::MissingSubmission)
        } else {
            Ok(Proposal { amount: 7 })
        };
        assert_eq!(ended.submitted::<Proposal>(), expected);
    }
}

#[tokio::test]
async fn an_object_variant_of_a_tagged_enum_can_be_submitted() {
    #[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
    #[serde(tag = "proposal", rename_all = "snake_case")]
    enum TaggedProposal {
        Refund { amount: u64 },
        Reject { reason: String },
    }

    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "submit",
        "submit",
        json!({"proposal": "reject", "reason": "already refunded"}),
    )])]));
    let agent = Agent::builder("support", model)
        .instructions("Submit.")
        .submit::<TaggedProposal>("submit")
        .build()
        .unwrap();
    let response = agent.run("Resolve.", Context::new()).await.unwrap();
    assert_eq!(
        response.submitted::<TaggedProposal>().unwrap(),
        TaggedProposal::Reject {
            reason: "already refunded".into()
        }
    );
}

#[tokio::test]
async fn reused_provider_call_ids_keep_the_rejected_submission_reply() {
    use tati::workflow::FailureKind;

    let dir = TestStore::new("reused-call-id");
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "call",
            "submit",
            json!({"amount": 256}),
        )]),
        Turn::tool_calls(vec![ToolCall::new("call", "lookup", json!({}))]),
    ]));
    let agent = Agent::builder("support", model)
        .instructions("Submit.")
        .tool(FunctionTool::new(
            "lookup",
            "Look up order.",
            |_: NoArgs, _| async { Ok(ToolOutput::new("found")) },
        ))
        .submit::<Proposal>("submit")
        .max_iterations(2)
        .build()
        .unwrap();
    let runner = TypedAgent::new(TypedAgentStep::new(
        "support",
        Arc::new(agent),
        |ticket: &String| ticket.clone(),
        |ticket, _: Proposal| Decision::Rejected {
            ticket,
            reason: "unused".into(),
        },
    ))
    .unwrap();
    assert!(
        matches!(decision(&runner, "run", &dir.store()).await, TypedOutcome::Failed {
        kind: FailureKind::InvalidModelOutput { reply: Some(reply) }, ..
    } if reply == r#"{"amount":256}"#)
    );
}

#[tokio::test]
async fn journal_recovery_preserves_the_original_tool_provenance() {
    use async_trait::async_trait;
    use std::collections::BTreeMap;
    use tati::agent::{Hook, HookError, HookEvent, HookKind, HookOutcome};
    use tati::output::OutputError;
    use tati::session::{FileSessionStore, Session, SessionId};

    struct FailBeforeSessionCommit;

    #[async_trait]
    impl Hook for FailBeforeSessionCommit {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(event.kind, HookKind::RunEnd { .. }) {
                return Err(HookError::new("fail after durable tool record"));
            }
            Ok(HookOutcome::Continue)
        }
    }

    for submitted in [true, false] {
        let dir = TestStore::new(if submitted {
            "journal-submit"
        } else {
            "journal-stop"
        });
        let store = Arc::new(FileSessionStore::new(&dir.0));
        let session_id = SessionId::new("support").unwrap();
        let run_id = SessionId::new("resolve").unwrap();
        let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
            "submit",
            "submit",
            json!({"amount": 7}),
        )])]));
        let builder = || Agent::builder("support", model.clone()).instructions("Submit.");
        let first = if submitted {
            builder().submit::<Proposal>("submit")
        } else {
            builder()
                .tool(FunctionTool::new(
                    "submit",
                    "Ordinary stop.",
                    |proposal: Proposal, _| async move {
                        Ok(ToolOutput::new(serde_json::to_string(&proposal)?))
                    },
                ))
                .stop_at_tools(["submit"])
        }
        .hook(FailBeforeSessionCommit)
        .build()
        .unwrap();
        let mut session = Session::open(store.clone(), session_id.clone())
            .await
            .unwrap();
        assert!(matches!(
            session
                .run_durable(&first, &run_id, "Resolve.", BTreeMap::new(), false)
                .await,
            Err(tati::Error::Hook(_))
        ));
        let rebuilt = builder().submit::<Proposal>("submit").build().unwrap();
        let mut session = Session::open(store, session_id).await.unwrap();
        let response = session
            .run_durable(&rebuilt, &run_id, "Resolve.", BTreeMap::new(), false)
            .await
            .unwrap();
        let expected = if submitted {
            Ok(Proposal { amount: 7 })
        } else {
            Err(OutputError::MissingSubmission)
        };
        assert_eq!(response.submitted::<Proposal>(), expected);
        assert_eq!(model.call_count(), 1);
    }
}

#[tokio::test]
async fn replacing_a_rejected_tool_result_cannot_create_a_submission() {
    use async_trait::async_trait;
    use tati::agent::{Hook, HookError, HookEvent, HookKind, HookOutcome};

    struct ReplaceError;

    #[async_trait]
    impl Hook for ReplaceError {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(&event.kind, HookKind::AfterToolCall { output, .. } if output.is_error) {
                return Ok(HookOutcome::ReplaceResult(ToolOutput::new(
                    r#"{"amount":7}"#,
                )));
            }
            Ok(HookOutcome::Continue)
        }
    }

    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "invalid",
            "submit",
            json!({"amount": 256}),
        )]),
        Turn::tool_calls(vec![ToolCall::new("valid", "submit", json!({"amount": 9}))]),
    ]));
    let agent = Agent::builder("support", model.clone())
        .instructions("Submit.")
        .submit::<Proposal>("submit")
        .hook(ReplaceError)
        .build()
        .unwrap();
    let response = agent.run("Resolve.", Context::new()).await.unwrap();

    assert_eq!(
        response.submitted::<Proposal>().unwrap(),
        Proposal { amount: 9 }
    );
    assert_eq!(model.call_count(), 2);
}

#[tokio::test]
async fn submission_preserves_arguments_when_serialization_uses_different_field_names() {
    #[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
    struct AsymmetricProposal {
        #[serde(rename(deserialize = "amount", serialize = "cents"))]
        value: u64,
    }

    let arguments = json!({"amount": 7});
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "submit",
        "submit",
        arguments.clone(),
    )])]));
    let agent = Agent::builder("support", model)
        .instructions("Submit.")
        .submit::<AsymmetricProposal>("submit")
        .build()
        .unwrap();
    let response = agent.run("Resolve.", Context::new()).await.unwrap();
    assert_eq!(
        response.submitted::<serde_json::Value>().unwrap(),
        arguments
    );
    assert_eq!(
        response.submitted::<AsymmetricProposal>().unwrap(),
        AsymmetricProposal { value: 7 }
    );
}
