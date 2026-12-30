#![cfg(feature = "orchestration")]

use std::sync::Arc;

use serde_json::json;
use tati::{
    agent::Agent,
    message::{Message, ToolCall},
    orchestration::{
        FinalResponder, HandoffError, HandoffTeam, HistoryTransfer, HistoryTransferEvent,
        ToolExchangeNote,
    },
    testing::{MockModel, Turn},
    tool::{FunctionTool, ToolOutput, ToolSet},
    workflow::{StepError, StepOutcome, Workflow},
};
use tokio_util::sync::CancellationToken;

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Empty {}

fn lookup() -> FunctionTool {
    FunctionTool::new("lookup", "Read a record", |_: Empty, _| async {
        Ok(ToolOutput::new("record"))
    })
}

fn hop(target: &str) -> Turn {
    Turn::tool_calls(vec![ToolCall::new(
        "route",
        "transfer_to_agent",
        json!({"target": target, "reason": "finish the task"}),
    )])
}

fn team(first: Arc<MockModel>, second: Arc<MockModel>, max_hops: usize) -> HandoffTeam {
    let first = Agent::builder("first", first)
        .instructions("Route tasks.")
        .tool(lookup())
        .build()
        .unwrap();
    let second = Agent::builder("second", second)
        .instructions("Finish tasks.")
        .build()
        .unwrap();
    registered_team(first, second, max_hops)
}

fn registered_team(first: Agent, second: Agent, max_hops: usize) -> HandoffTeam {
    HandoffTeam::new(
        [
            ("first".into(), Arc::new(first)),
            ("second".into(), Arc::new(second)),
        ]
        .into(),
        "first",
        max_hops,
    )
}

#[test]
fn transfer_sanitizes_exchanges() {
    let mut tools = ToolSet::new();
    tools.add(lookup()).unwrap();
    let clean_call = ToolCall::new("valid", "lookup", json!({}));
    let history = vec![
        Message::system("secret system"),
        Message::user("task"),
        Message::Assistant {
            content: "working".into(),
            reasoning: Some("secret reasoning".into()),
            opaque_reasoning: None,
            usage: None,
            tool_calls: vec![
                clean_call.clone(),
                ToolCall::new("pending", "lookup", json!({})),
                ToolCall::new("route", "transfer_to_agent", json!({})),
            ],
        },
        Message::tool("valid", "lookup", "record"),
        Message::tool("route", "transfer_to_agent", "secret route"),
        Message::tool("unmatched", "lookup", "secret orphan"),
    ];
    let keep = HistoryTransfer::Keep.transfer(&history, &tools, &["transfer_to_agent"], |_| {
        panic!("unexpected downgrade")
    });
    assert_eq!(
        keep,
        [
            Message::user("task"),
            Message::assistant_with_tools("working", vec![clean_call]),
            Message::tool("valid", "lookup", "record"),
        ]
    );
    let mut events = Vec::new();
    let notes = HistoryTransfer::Keep.transfer(
        &history,
        &ToolSet::new(),
        &["transfer_to_agent"],
        |event| events.push(event),
    );
    assert_eq!(events, [HistoryTransferEvent::Downgraded]);
    assert_eq!(
        &notes[..2],
        &[Message::user("task"), Message::assistant("working")]
    );
    let note: ToolExchangeNote = serde_json::from_str(notes[2].content()).unwrap();
    assert_eq!(note.tool_name, "lookup");
    assert_eq!(note.content, "record");
    assert!(!note.is_error);
    assert_eq!(
        notes,
        HistoryTransfer::AsNotes.transfer(&history, &tools, &["transfer_to_agent"], |_| {})
    );
    assert_eq!(
        notes[..2],
        HistoryTransfer::Drop.transfer(&history, &tools, &[], |_| {})
    );
}

#[tokio::test]
async fn last_and_named_forward_preserve_exact_bytes_and_no_relay() {
    for responder in [
        FinalResponder::LastAgent,
        FinalResponder::Forward {
            from: "second".into(),
        },
    ] {
        let first = Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new("read", "lookup", json!({}))]),
            hop("second").with_reasoning("secret"),
        ]));
        let answer = "  record ✓\r\n";
        let second = Arc::new(MockModel::from_texts([answer]));
        let events = Arc::new(std::sync::Mutex::new(Vec::new()));
        let observed = events.clone();
        let workflow = team(first.clone(), second.clone(), 2)
            .history(HistoryTransfer::Keep)
            .final_responder(responder)
            .build(Workflow::builder("handoffs").observer(move |event| {
                use tati::workflow::WorkflowEventKind;
                if matches!(
                    event.kind,
                    WorkflowEventKind::StepStarted | WorkflowEventKind::HistoryTransfer(_)
                ) {
                    observed.lock().unwrap().push(event.clone());
                }
            }))
            .unwrap();
        let dir = std::env::temp_dir().join(format!("tati-handoff-trace-{}", std::process::id()));
        let store = tati::workflow::FileCheckpointStore::new(&dir);
        let run = tati::workflow::RunId::new("handoff-trace").unwrap();
        let outcome = workflow
            .run_resumable(&run, &store, json!("start"), CancellationToken::new())
            .await
            .unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        {
            use tati::workflow::WorkflowEventKind;
            let events = events.lock().unwrap();
            assert!(events.iter().any(|event| event.step == "handoff-0"
                && matches!(event.kind, WorkflowEventKind::StepStarted)));
            let downgrade = events
                .iter()
                .find(|event| {
                    matches!(
                        event.kind,
                        WorkflowEventKind::HistoryTransfer(HistoryTransferEvent::Downgraded)
                    )
                })
                .unwrap();
            assert_eq!(downgrade.workflow, "handoffs");
            assert_eq!(downgrade.step, "handoff-0");
            assert_eq!(downgrade.run_id.as_ref(), Some(&run));
            assert_eq!(downgrade.attempt, Some(1));
            assert!(!format!("{downgrade:?}").contains("secret"));
            assert!(!format!("{downgrade:?}").contains("finish the task"));
        }
        assert_eq!(outcome.value(), Some(&json!(answer)), "{outcome:?}");
        assert_eq!(first.call_count(), 2);
        assert_eq!(second.call_count(), 1);
        let requests = second.requests();
        assert!(
            requests[0]
                .messages
                .iter()
                .all(|message| message.tool_calls().is_empty())
        );
        assert!(
            requests[0]
                .messages
                .iter()
                .any(|message| message.content().contains("\"tool_name\":\"lookup\""))
        );
        assert!(
            !serde_json::to_string(&requests[0].messages)
                .unwrap()
                .contains("secret")
        );
    }
}

#[tokio::test]
async fn named_forward_returns_the_senders_original_text() {
    use tati::{
        error::ModelError,
        model::{ChatModel, ChatRequest, ChatResponse},
    };

    struct Sender;

    #[async_trait::async_trait]
    impl ChatModel for Sender {
        async fn count_tokens(
            &self,
            _request: &tati::model::ChatRequest,
        ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
            Ok(tati::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
            Ok(tati::model::ModelInfo::default())
        }

        async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
            let model = MockModel::new([hop("second")]);
            let mut response = model.chat(ChatRequest::default()).await?;
            if let Message::Assistant { content, .. } = &mut response.message {
                *content = "  earlier answer ✓\r\n".into();
            }
            Ok(response)
        }
    }

    let first = Arc::new(
        Agent::builder("first", Arc::new(Sender))
            .instructions("Route tasks.")
            .build()
            .unwrap(),
    );
    let last_model = Arc::new(MockModel::from_texts(["last answer"]));
    let second = Arc::new(
        Agent::builder("second", last_model.clone())
            .instructions("Answer the task.")
            .build()
            .unwrap(),
    );
    let flow = HandoffTeam::new(
        [("first".into(), first), ("second".into(), second)].into(),
        "first",
        1,
    )
    .final_responder(FinalResponder::Forward {
        from: "first".into(),
    })
    .build(Workflow::builder("named-forward"))
    .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(result.value(), Some(&json!("  earlier answer ✓\r\n")));
    assert_eq!(last_model.call_count(), 1);
}

#[tokio::test]
async fn bounds_routing_and_synthesizes_once() {
    let first = Arc::new(MockModel::new([hop("second")]));
    let second = Arc::new(MockModel::from_texts(["answer"]));
    let flow = team(first.clone(), second.clone(), 0)
        .build(Workflow::builder("limited"))
        .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(
        result.step("handoff-0"),
        Some(&StepOutcome::Failed(StepError::HandoffLimit))
    );
    assert_eq!(second.call_count(), 0);

    let first = Arc::new(MockModel::new([hop("second")]));
    let synthesis = Arc::new(MockModel::from_texts(["combined"]));
    let flow = team(first, second, 1)
        .final_responder(FinalResponder::Synthesize {
            model: synthesis.clone(),
            instructions: "Combine the answers.".into(),
        })
        .build(Workflow::builder("synthesis"))
        .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(result.value(), Some(&json!("combined")), "{result:?}");
    assert_eq!(synthesis.call_count(), 1);
}

#[test]
fn rejects_unknown_configured_target() {
    let result = HandoffTeam::new(Default::default(), "missing", 1).build(Workflow::builder("bad"));
    assert!(matches!(result, Err(HandoffError::UnknownTarget(name)) if name == "missing"));
}

#[tokio::test]
async fn restarted_workflow_reuses_completed_handoff() {
    use std::{path::PathBuf, process::Command, time::Duration};

    use tati::workflow::{FileCheckpointStore, RunId, WorkflowEventKind};

    const CHILD_DIR: &str = "TATI_TEST_HANDOFF_CHILD_DIR";
    let run = RunId::new("route").unwrap();
    if let Some(dir) = std::env::var_os(CHILD_DIR) {
        let dir = PathBuf::from(dir);
        let marker = dir.join("next-hop");
        let flow = team(
            Arc::new(MockModel::new([hop("second")])),
            Arc::new(MockModel::new([])),
            1,
        )
        .build(Workflow::builder("restart").observer(move |event| {
            if event.step == "handoff-1" && matches!(event.kind, WorkflowEventKind::StepStarted) {
                std::fs::write(&marker, b"ready").unwrap();
                std::thread::sleep(Duration::from_secs(30));
            }
        }))
        .unwrap();
        flow.run_resumable(
            &run,
            &FileCheckpointStore::new(dir),
            json!("start"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
        panic!("child should be killed at the next-hop boundary");
    }

    let dir = std::env::temp_dir().join(format!(
        "tati-handoff-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    ));
    std::fs::create_dir(&dir).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "restarted_workflow_reuses_completed_handoff"])
        .env(CHILD_DIR, &dir)
        .spawn()
        .unwrap();
    let reached_boundary = tokio::time::timeout(Duration::from_secs(10), async {
        while !dir.join("next-hop").exists() {
            if child.try_wait().unwrap().is_some() {
                return false;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        true
    })
    .await;
    let _ = child.kill();
    assert!(!child.wait().unwrap().success());
    assert!(
        reached_boundary.unwrap(),
        "child exited before the next hop"
    );

    let entry = Arc::new(MockModel::new([]));
    let recipient = Arc::new(MockModel::from_texts(["resumed"]));
    let flow = team(entry.clone(), recipient.clone(), 1)
        .build(Workflow::builder("restart"))
        .unwrap();
    let outcome = flow
        .run_resumable(
            &run,
            &FileCheckpointStore::new(&dir),
            json!("start"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(outcome.value(), Some(&json!("resumed")), "{outcome:?}");
    assert_eq!(entry.call_count(), 0);
    assert_eq!(recipient.call_count(), 1);
    assert_eq!(
        recipient.requests()[0].messages.last(),
        Some(&Message::user("finish the task"))
    );
}

#[tokio::test]
async fn model_cannot_route_to_unregistered_target() {
    let first = Arc::new(MockModel::new([hop("unknown"), Turn::text("fallback")]));
    let second = Arc::new(MockModel::new([]));
    let flow = team(first.clone(), second.clone(), 1)
        .build(Workflow::builder("unknown"))
        .unwrap();
    let outcome = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(outcome.value(), Some(&json!("fallback")));
    assert_eq!(second.call_count(), 0);
    assert!(matches!(
        first.requests()[1].messages.last(),
        Some(Message::Tool { is_error: true, .. })
    ));
}

#[tokio::test]
async fn delegation_transfer_is_explicit_and_reports_downgrade() {
    use tati::agent::{AgentEvent, Context, DelegateBudget, DelegateTool};
    use tati::tool::Tool;

    for opt_in in [false, true] {
        let specialist_model = Arc::new(MockModel::from_texts(["child answer"]));
        let specialist = Agent::builder("specialist", specialist_model.clone())
            .instructions("Answer the delegated task.")
            .build()
            .unwrap();
        let builder = DelegateTool::builder(DelegateBudget::new(1, 8)).name("assign");
        let delegate = if opt_in {
            builder.specialist_with_transfer(
                "specialist",
                "Answer the task.",
                &specialist,
                HistoryTransfer::Keep,
            )
        } else {
            builder.specialist("specialist", "Answer the task.", &specialist)
        }
        .build()
        .unwrap();
        assert_eq!(delegate.wants_history(), opt_in);
        let model = Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new("lookup-1", "lookup", json!({}))]),
            Turn::tool_calls(vec![ToolCall::new(
                "assign-1",
                "assign",
                json!({"role": "specialist", "task": "finish"}),
            )]),
            Turn::text("lead answer"),
        ]));
        let agent = Agent::builder("lead", model)
            .instructions("Delegate work.")
            .tool(lookup())
            .tool(delegate)
            .build()
            .unwrap();
        let mut stream = agent.run_stream("original task", Context::new());
        let mut downgrades = 0;
        while let Some(event) = stream.next().await {
            if let AgentEvent::ToolProgress { data, .. } = event {
                assert_eq!(data, json!({"event": "history_transfer_downgraded"}));
                downgrades += 1;
            }
        }
        let requests = specialist_model.requests();
        assert_eq!(requests.len(), 1);
        assert_eq!(downgrades, usize::from(opt_in));
        assert_eq!(
            requests[0]
                .messages
                .iter()
                .any(|message| message.content().contains("\"tool_name\":\"lookup\"")),
            opt_in,
        );
        assert!(
            requests[0]
                .messages
                .iter()
                .all(|message| message.tool_calls().is_empty())
        );
    }
}

#[test]
fn keep_renames_reused_call_ids_without_losing_results() {
    let mut tools = ToolSet::new();
    tools.add(lookup()).unwrap();
    let call = ToolCall::new("same", "lookup", json!({}));
    let history = [
        Message::assistant_with_tools("", vec![call.clone()]),
        Message::tool("same", "lookup", "first"),
        Message::assistant_with_tools("", vec![call]),
        Message::tool("same", "lookup", "second"),
    ];
    let transferred = HistoryTransfer::Keep.transfer(&history, &tools, &[], |_| {});
    assert_eq!(&transferred[..2], &history[..2]);
    assert_eq!(transferred[2].tool_calls()[0].id, "same-1");
    assert_eq!(transferred[3], Message::tool("same-1", "lookup", "second"));
}

#[tokio::test]
async fn rejected_route_diagnostics_stay_with_the_sender() {
    use tati::agent::ToolRepairPolicy;

    let first_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "bad-route-id",
            "transfer_to_agent",
            json!({"target": "invalid", "reason": "private draft"}),
        )]),
        hop("second"),
    ]));
    let second_model = Arc::new(MockModel::from_texts(["answer"]));
    let first = Agent::builder("first", first_model.clone())
        .instructions("Route tasks.")
        .tool_repair(ToolRepairPolicy::new(1))
        .build()
        .unwrap();
    let second = Agent::builder("second", second_model.clone())
        .instructions("Finish tasks.")
        .build()
        .unwrap();
    let flow = registered_team(first, second, 1)
        .history(HistoryTransfer::Keep)
        .build(Workflow::builder("repair"))
        .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(result.value(), Some(&json!("answer")));
    let sender = serde_json::to_string(&first_model.requests()[1].messages).unwrap();
    let receiver = serde_json::to_string(&second_model.requests()[0].messages).unwrap();
    assert!(sender.contains("private draft"));
    for private in [
        "bad-route-id",
        "private draft",
        "Your tool call was rejected",
    ] {
        assert!(!receiver.contains(private), "{receiver}");
    }
}

#[tokio::test]
async fn handoff_omits_background_start_acknowledgements() {
    use tati::runtime::BackgroundPolicy;

    let first_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("work-id", "pending", json!({}))]),
        hop("second"),
    ]));
    let second_model = Arc::new(MockModel::from_texts(["answer"]));
    let first = Agent::builder("first", first_model.clone())
        .instructions("Route tasks.")
        .tool(FunctionTool::new(
            "pending",
            "Slow lookup",
            |_: Empty, _| async {
                std::future::pending::<Result<ToolOutput, tati::tool::ToolError>>().await
            },
        ))
        .background(BackgroundPolicy::new(["pending"]))
        .build()
        .unwrap();
    let second = Agent::builder("second", second_model.clone())
        .instructions("Finish tasks.")
        .build()
        .unwrap();
    let flow = registered_team(first, second, 1)
        .history(HistoryTransfer::AsNotes)
        .build(Workflow::builder("background"))
        .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(result.value(), Some(&json!("answer")));
    let sender = serde_json::to_string(&first_model.requests()[1].messages).unwrap();
    let receiver = serde_json::to_string(&second_model.requests()[0].messages).unwrap();
    assert!(sender.contains("in the background"));
    assert!(!receiver.contains("in the background"));
    assert!(!receiver.contains("work-id"));
}

#[test]
fn keep_downgrades_unloaded_deferred_tools() {
    let mut tools = ToolSet::new();
    tools.add_deferred(lookup()).unwrap();
    let history = [
        Message::assistant_with_tools("", vec![ToolCall::new("read", "lookup", json!({}))]),
        Message::tool("read", "lookup", "record"),
    ];
    let mut events = Vec::new();
    let output = HistoryTransfer::Keep.transfer(&history, &tools, &[], |event| events.push(event));
    assert_eq!(events, [HistoryTransferEvent::Downgraded]);
    assert!(output[0].tool_calls().is_empty());
    assert_eq!(
        serde_json::from_str::<ToolExchangeNote>(output[0].content())
            .unwrap()
            .content,
        "record"
    );
}

#[tokio::test]
async fn successful_handoff_takes_precedence_over_another_stop_tool() {
    let first_model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        ToolCall::new("stop", "lookup", json!({})),
        ToolCall::new(
            "route",
            "transfer_to_agent",
            json!({"target": "second", "reason": "finish"}),
        ),
    ])]));
    let second_model = Arc::new(MockModel::from_texts(["recipient answer"]));
    let first = Agent::builder("first", first_model.clone())
        .instructions("Route tasks.")
        .tool(lookup())
        .stop_at_tools(["lookup"])
        .build()
        .unwrap();
    let second = Agent::builder("second", second_model.clone())
        .instructions("Finish tasks.")
        .build()
        .unwrap();
    let flow = registered_team(first, second, 1)
        .build(Workflow::builder("competing-stops"))
        .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert_eq!(result.value(), Some(&json!("recipient answer")));
    assert_eq!(first_model.call_count(), 1);
    assert_eq!(second_model.call_count(), 1);
}

#[tokio::test]
async fn forwarding_a_route_only_sender_reports_missing_answer() {
    let first = Arc::new(MockModel::new([hop("second")]));
    let second = Arc::new(MockModel::from_texts(["answer"]));
    let flow = team(first, second.clone(), 1)
        .final_responder(FinalResponder::Forward {
            from: "first".into(),
        })
        .build(Workflow::builder("missing-answer"))
        .unwrap();
    let result = flow.run(json!("start"), CancellationToken::new()).await;
    assert!(matches!(
        result.step("handoff-response"),
        Some(StepOutcome::Failed(StepError::Failed(error))) if error.contains("no answer")
    ));
    assert_eq!(second.call_count(), 1);
}

#[tokio::test]
async fn reused_context_hides_exhausted_repair_diagnostics_from_delegates_and_tools() {
    use tati::agent::{Context, DelegateBudget, DelegateTool, ToolRepairPolicy};
    use tati::tool::ToolContext;

    let first_model = Arc::new(MockModel::new([
        hop("unknown"),
        Turn::tool_calls(vec![ToolCall::new(
            "rejected-forever",
            "transfer_to_agent",
            json!({"target": "invalid", "reason": "old private diagnostic"}),
        )]),
        Turn::tool_calls(vec![
            ToolCall::new("inspect", "inspect_metadata", json!({})),
            ToolCall::new(
                "delegate",
                "delegate",
                json!({"role": "second", "task": "finish"}),
            ),
        ]),
        Turn::text("answer"),
    ]));
    let second_model = Arc::new(MockModel::from_texts(["child answer"]));
    let second = Agent::builder("second", second_model.clone())
        .instructions("Finish tasks.")
        .build()
        .unwrap();
    let delegate = DelegateTool::builder(DelegateBudget::new(1, 8))
        .specialist_with_transfer("second", "Finish tasks.", &second, HistoryTransfer::Keep)
        .build()
        .unwrap();
    let first = Agent::builder("first", first_model.clone())
        .instructions("Delegate tasks.")
        .tool_repair(ToolRepairPolicy::new(1))
        .tool(FunctionTool::new(
            "inspect_metadata",
            "Read the caller metadata.",
            |_: Empty, ctx: ToolContext| async move {
                Ok(ToolOutput::new(
                    serde_json::to_string(ctx.metadata()).unwrap(),
                ))
            },
        ))
        .tool(delegate)
        .build()
        .unwrap();
    let mut context = Context::new();
    context
        .metadata
        .insert("caller_key".into(), json!("visible"));
    let failed = first.run("first task", context).await.unwrap();
    assert!(failed.error.is_some());
    first
        .run("retry with a new task", failed.context)
        .await
        .unwrap();

    let receiver = serde_json::to_string(&second_model.requests()[0].messages).unwrap();
    let last = serde_json::to_string(&first_model.requests().last().unwrap().messages).unwrap();
    assert!(!receiver.contains("rejected-forever"), "{receiver}");
    assert!(!receiver.contains("old private diagnostic"), "{receiver}");
    assert!(last.contains("caller_key"));
    assert!(!last.contains("_tati_transfer_private"));
}

#[tokio::test]
async fn abandoning_a_pause_keeps_background_acknowledgements_out_of_delegation() {
    use tati::agent::{Context, DelegateBudget, DelegateTool};
    use tati::runtime::BackgroundPolicy;
    use tati::tool::ToolContext;

    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            ToolCall::new("work-id", "lookup", json!({})),
            ToolCall::new("question-id", "ask", json!({})),
        ]),
        Turn::tool_calls(vec![ToolCall::new(
            "delegate-id",
            "delegate",
            json!({"role": "second", "task": "finish"}),
        )]),
        Turn::text("answer"),
    ]));
    let recipient = Arc::new(MockModel::from_texts(["child answer"]));
    let second = Agent::builder("second", recipient.clone())
        .instructions("Finish tasks.")
        .build()
        .unwrap();
    let delegate = DelegateTool::builder(DelegateBudget::new(1, 8))
        .specialist_with_transfer("second", "Finish tasks.", &second, HistoryTransfer::AsNotes)
        .build()
        .unwrap();
    let first = Agent::builder("first", model)
        .instructions("Delegate tasks.")
        .tool(lookup())
        .tool(FunctionTool::new(
            "ask",
            "Ask a question.",
            |_: Empty, ctx: ToolContext| async move {
                ctx.interrupt("confirm", "Proceed?")?;
                Ok(ToolOutput::new("confirmed"))
            },
        ))
        .tool(delegate)
        .background(BackgroundPolicy::new(["lookup"]))
        .build()
        .unwrap();
    let mut context = first
        .run("first task", Context::new())
        .await
        .unwrap()
        .context;
    assert!(context.pause.is_some());
    context.abandon_pause();
    assert!(
        context
            .messages
            .iter()
            .any(|message| message.content().contains("in the background"))
    );
    first
        .run("continue with a new task", context)
        .await
        .unwrap();
    let receiver = serde_json::to_string(&recipient.requests()[0].messages).unwrap();
    assert!(!receiver.contains("in the background"), "{receiver}");
    assert!(!receiver.contains("work-id"), "{receiver}");
}
