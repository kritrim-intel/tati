#![cfg(feature = "orchestration")]

use std::{
    num::NonZeroUsize,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use tati::{
    orchestration::{
        FanOut, FanOutEvent, FanOutReport, ItemFailure, ItemOutcome, JoinPolicy, PlanFailure,
        PlanReport, SequentialPlanner, Synthesize,
    },
    runtime::ContextBudget,
    testing::{MockModel, Turn},
    workflow::{
        FileCheckpointStore, RunId, StepError, TypedOutcome, WorkflowEventKind, function_step,
    },
};
use tokio_util::sync::CancellationToken;

struct TestDir(PathBuf);

impl TestDir {
    fn new() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("tati-map-{}-{now}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn item_store(&self) -> Arc<FileCheckpointStore> {
        Arc::new(FileCheckpointStore::new(self.0.join("items")))
    }

    fn parent_store(&self) -> FileCheckpointStore {
        FileCheckpointStore::new(self.0.join("parent"))
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn planner(items: usize, synthesis: bool) -> impl tati::workflow::Step {
    function_step("planner", move |_, _| async move {
        Ok(json!({
            "stages": [{
                "worker": "map",
                "input": (0..items).map(|index| json!({"id": format!("item-{index}"), "input": index})).collect::<Vec<_>>(),
            }],
            "synthesize": synthesis.then_some("summary"),
        }))
    })
}

fn report(value: TypedOutcome<PlanReport>) -> PlanReport {
    match value {
        TypedOutcome::Completed(report) => report,
        other => panic!("expected report, got {other:?}"),
    }
}

fn evidence(report: &PlanReport) -> FanOutReport {
    serde_json::from_value(report.completed[0].output.clone()).unwrap()
}

fn width(count: usize) -> NonZeroUsize {
    NonZeroUsize::new(count).unwrap()
}

#[tokio::test]
async fn quorum_and_best_effort_keep_ordered_typed_failures_and_lifecycle_events() {
    let dir = TestDir::new();
    for (index, policy, joined) in [
        (0, JoinPolicy::Quorum(width(2)), true),
        (1, JoinPolicy::Quorum(width(3)), false),
        (2, JoinPolicy::BestEffort, true),
    ] {
        let events = Arc::new(Mutex::new(Vec::new()));
        let observed = events.clone();
        let run = RunId::new(format!("join-{index}")).unwrap();
        let worker = function_step("map", move |input, _| async move {
            if input["item"] != 1 {
                return Ok(input["item"].clone());
            }
            if index == 2 {
                return Err(StepError::Output(tati::output::OutputError::Model(
                    tati::error::ModelError::Auth("private provider detail".into()),
                )));
            }
            Err(StepError::Failed("private worker detail".into()))
        });
        let workflow = SequentialPlanner::new(planner(3, false), "v1")
            .fan_out(
                FanOut::new(worker, dir.item_store())
                    .concurrency(width(2))
                    .join(policy),
            )
            .observer(move |event| {
                if let WorkflowEventKind::FanOut(kind) = event.kind {
                    observed.lock().unwrap().push(kind);
                }
            })
            .build("join")
            .unwrap();
        let report = report(
            workflow
                .run(
                    &run,
                    &dir.parent_store(),
                    &Value::Null,
                    CancellationToken::new(),
                )
                .await
                .unwrap(),
        );
        assert_eq!(report.failure, (!joined).then_some(PlanFailure::FanOutJoin));
        let evidence = evidence(&report);
        assert_eq!(evidence.joined(), joined);
        assert_eq!(
            evidence
                .items
                .iter()
                .map(|item| item.id.as_str())
                .collect::<Vec<_>>(),
            ["item-0", "item-1", "item-2"]
        );
        assert_eq!(
            evidence.items[1].outcome,
            ItemOutcome::Failed {
                kind: if index == 2 {
                    ItemFailure::Model
                } else {
                    ItemFailure::Worker
                }
            }
        );
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 6);
        for item in 0..3 {
            let start = events
                .iter()
                .position(|event| *event == FanOutEvent::Started { index: item })
                .unwrap();
            let finish = events
                .iter()
                .position(
                    |event| matches!(event, FanOutEvent::Finished { index, .. } if *index == item),
                )
                .unwrap();
            assert!(start < finish);
        }
    }
}

#[tokio::test]
async fn all_or_fail_cancels_an_active_sibling_and_skips_queued_work() {
    let dir = TestDir::new();
    let active = Arc::new(tokio::sync::Notify::new());
    let worker = function_step("map", move |input, _| {
        let active = active.clone();
        async move {
            match input["item"].as_u64().unwrap() {
                0 => {
                    active.notified().await;
                    Err(StepError::Failed("failed".into()))
                }
                1 => {
                    active.notify_one();
                    std::future::pending().await
                }
                _ => panic!("queued item dispatched"),
            }
        }
    });
    let workflow = SequentialPlanner::new(planner(3, false), "v1")
        .fan_out(FanOut::new(worker, dir.item_store()).concurrency(width(2)))
        .build("join")
        .unwrap();
    let run = RunId::new("fail-fast").unwrap();
    let store = dir.parent_store();
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        workflow.run(&run, &store, &Value::Null, CancellationToken::new()),
    )
    .await
    .unwrap()
    .unwrap();
    let result = report(result);
    let joined = evidence(&result);
    assert_eq!(result.failure, Some(PlanFailure::FanOutJoin));
    assert_eq!(
        joined.items[1].outcome,
        ItemOutcome::Failed {
            kind: ItemFailure::Cancelled
        }
    );
    assert_eq!(joined.items[2].outcome, ItemOutcome::Skipped);
}

#[tokio::test]
async fn item_timeout_is_typed_and_invalid_item_limits_reject_the_plan() {
    let dir = TestDir::new();
    let timed = SequentialPlanner::new(planner(1, false), "v1")
        .fan_out(
            FanOut::new(
                function_step("map", |_, _| async { std::future::pending().await }),
                dir.item_store(),
            )
            .join(JoinPolicy::BestEffort)
            .item_timeout(Duration::from_millis(5)),
        )
        .build("timeout")
        .unwrap();
    let result = report(
        timed
            .run(
                &RunId::new("timeout").unwrap(),
                &dir.parent_store(),
                &Value::Null,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(
        evidence(&result).items[0].outcome,
        ItemOutcome::Failed {
            kind: ItemFailure::TimedOut
        }
    );

    let limited = SequentialPlanner::new(planner(2, false), "v1")
        .fan_out(
            FanOut::new(
                function_step("map", |_, _| async { panic!("invalid items dispatched") }),
                dir.item_store(),
            )
            .max_items(width(1)),
        )
        .build("limit")
        .unwrap();
    let result = report(
        limited
            .run(
                &RunId::new("limit").unwrap(),
                &dir.parent_store(),
                &Value::Null,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert!(matches!(result.failure, Some(PlanFailure::InvalidPlan(_))));
    assert!(result.completed.is_empty());
}

#[tokio::test]
async fn synthesis_sends_one_complete_envelope_or_returns_overflow_without_a_call() {
    let dir = TestDir::new();
    for (suffix, window) in [("fits", 4096), ("overflows", 32)] {
        let model = Arc::new(MockModel::new([Turn::text("summary")]));
        let events = Arc::new(Mutex::new(Vec::new()));
        let observed = events.clone();
        let worker = function_step("map", |input, _| async move {
            if input["item"] == 0 {
                Ok(json!("first item evidence"))
            } else {
                Err(StepError::Failed("failure details kept private".into()))
            }
        });
        let workflow = SequentialPlanner::new(planner(2, true), "v1")
            .fan_out(FanOut::new(worker, dir.item_store()).join(JoinPolicy::BestEffort))
            .synthesizer(
                Synthesize::new(
                    "summary",
                    model.clone(),
                    "Summarize the evidence.",
                    ContextBudget::new(window, 16),
                )
                .unwrap(),
            )
            .observer(move |event| {
                if matches!(event.kind, WorkflowEventKind::SynthesisOverflow { .. }) {
                    observed.lock().unwrap().push(event.clone());
                }
            })
            .build("synthesis")
            .unwrap();
        let result = report(
            workflow
                .run(
                    &RunId::new(suffix).unwrap(),
                    &dir.parent_store(),
                    &Value::Null,
                    CancellationToken::new(),
                )
                .await
                .unwrap(),
        );
        let requests = model.requests();
        assert_eq!(evidence(&result).items.len(), 2);
        if window == 4096 {
            assert!(result.failure.is_none());
            assert_eq!(result.synthesis.unwrap().output, "summary");
            assert_eq!(requests.len(), 1);
            let prompt: Value = serde_json::from_str(requests[0].messages[1].content()).unwrap();
            assert_eq!(
                prompt["completed"][0]["output"]["items"][0]["outcome"]["output"],
                "first item evidence"
            );
            assert_eq!(
                prompt["completed"][0]["output"]["items"][1]["outcome"]["kind"],
                "worker"
            );
            assert_eq!(requests[0].options.max_tokens, Some(16));
        } else {
            assert!(matches!(
                result.failure,
                Some(PlanFailure::SynthesisTooLarge { .. })
            ));
            assert!(requests.is_empty());
            let events = events.lock().unwrap();
            assert_eq!(events.len(), 1);
            let event = &events[0];
            assert_eq!(event.run_id.as_ref().map(RunId::as_str), Some(suffix));
            assert_eq!(event.step, "plan.result");
            assert_eq!(event.attempt, Some(1));
            assert!(!format!("{event:?}").contains("first item evidence"));
        }
    }
}

#[tokio::test]
async fn kill_after_three_items_reuses_their_evidence_and_resumes_only_the_last_two() {
    use std::{io::Write, process::Command};

    const CHILD: &str = "TATI_FAN_OUT_KILL";
    let child_path = std::env::var_os(CHILD);
    let child = child_path.is_some();
    let dir = child_path.map_or_else(TestDir::new, |path| TestDir(PathBuf::from(path)));
    let run = RunId::new("fan-out").unwrap();
    let store = dir.parent_store();
    let model_input = json!([0, 1, 2, 3, 4]);
    let build = |dir: &TestDir, log_calls: bool| {
        let root = dir.0.clone();
        let calls = Arc::new(AtomicUsize::new(0));
        let worker = function_step("map", move |input, ctx| {
            let prior = calls.fetch_add(1, Ordering::SeqCst);
            let root = root.clone();
            async move {
                let item = input["item"].as_u64().unwrap();
                if log_calls {
                    if child {
                        assert_eq!(prior as u64, item);
                    } else {
                        assert_eq!(prior as u64 + 3, item);
                    }
                    if child && item == 3 {
                        std::fs::write(root.join("kill"), ctx.idempotency_key().unwrap()).unwrap();
                        std::future::pending::<()>().await;
                    }
                    if !child && item == 3 {
                        assert_eq!(ctx.attempt(), Some(2));
                        assert_eq!(
                            std::fs::read_to_string(root.join("kill")).unwrap(),
                            ctx.idempotency_key().unwrap()
                        );
                    }
                    let mut file = std::fs::OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(root.join("calls"))
                        .unwrap();
                    writeln!(file, "{item}").unwrap();
                }
                Ok(input["item"].clone())
            }
        });
        SequentialPlanner::new(planner(5, false), "v1")
            .fan_out(FanOut::new(worker, dir.item_store()))
            .build("fan-out")
            .unwrap()
    };
    if child {
        let _ = build(&dir, true)
            .run(&run, &store, &model_input, CancellationToken::new())
            .await;
        panic!("child should be killed during item four");
    }
    let mut process = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "kill_after_three_items_reuses_their_evidence_and_resumes_only_the_last_two",
        ])
        .env(CHILD, &dir.0)
        .spawn()
        .unwrap();
    for _ in 0..500 {
        if dir.0.join("kill").exists() || process.try_wait().unwrap().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let _ = process.kill();
    process.wait().unwrap();
    assert!(dir.0.join("kill").exists());
    assert_eq!(
        std::fs::read_to_string(dir.0.join("calls")).unwrap(),
        "0\n1\n2\n"
    );

    let workflow = build(&dir, true);
    assert!(matches!(
        workflow
            .run(&run, &store, &json!([0, 1, 2, 4]), CancellationToken::new())
            .await,
        Err(tati::workflow::CheckpointError::Mismatch(_))
    ));
    let resumed = report(
        workflow
            .run(&run, &store, &model_input, CancellationToken::new())
            .await
            .unwrap(),
    );
    assert_eq!(
        std::fs::read_to_string(dir.0.join("calls")).unwrap(),
        "0\n1\n2\n3\n4\n"
    );
    let other = TestDir::new();
    let uninterrupted = report(
        build(&other, false)
            .run(
                &run,
                &other.parent_store(),
                &model_input,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(evidence(&resumed), evidence(&uninterrupted));
}

#[tokio::test]
async fn the_manifest_rejects_a_changed_item_list_before_any_dispatch() {
    let dir = TestDir::new();
    let run = RunId::new("manifest").unwrap();
    let build = |count| {
        let map = function_step("map", move |_, _| async move {
            assert_eq!(count, 2, "changed item list dispatched");
            Ok(Value::Null)
        });
        SequentialPlanner::new(planner(count, false), "v1")
            .fan_out(FanOut::new(map, dir.item_store()))
            .build("manifest")
            .unwrap()
    };
    let original = report(
        build(2)
            .run(
                &run,
                &dir.parent_store(),
                &Value::Null,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(evidence(&original).items.len(), 2);

    let new_parent = FileCheckpointStore::new(dir.0.join("other-parent"));
    let changed = build(3)
        .run(&run, &new_parent, &Value::Null, CancellationToken::new())
        .await
        .unwrap();
    assert!(
        matches!(changed, TypedOutcome::Failed { error: StepError::Failed(reason), .. }
        if reason.contains("fan-out checkpoint identity mismatch"))
    );
}

#[tokio::test]
async fn a_paused_item_resumes_with_the_parent_answer_without_replaying_completed_items() {
    let dir = TestDir::new();
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let worker = function_step("map", move |input, ctx| {
        let counted = counted.clone();
        async move {
            if input["item"] == 0 {
                counted.fetch_add(1, Ordering::SeqCst);
                Ok(json!("completed"))
            } else {
                let approved: bool = ctx.request("approval", "v1", "Continue this item?")?;
                Ok(json!(approved))
            }
        }
    });
    let workflow = SequentialPlanner::new(planner(2, false), "v1")
        .fan_out(FanOut::new(worker, dir.item_store()))
        .build("pause")
        .unwrap();
    let store = dir.parent_store();
    let run = RunId::new("pause").unwrap();
    let outcome = workflow
        .run(&run, &store, &Value::Null, CancellationToken::new())
        .await
        .unwrap();
    let TypedOutcome::AwaitingAnswers(requests) = outcome else {
        panic!("expected a pending item answer, got {outcome:?}");
    };
    let answers = [(requests[0].id.clone(), json!(true))]
        .into_iter()
        .collect();
    let settled = report(
        workflow
            .resume(
                &run,
                &store,
                &Value::Null,
                answers,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(
        evidence(&settled).items[1].outcome,
        ItemOutcome::Completed {
            output: json!(true)
        }
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn checkpointed_item_usage_still_counts_against_the_plan_budget_after_resume() {
    use tati::{
        agent::Agent,
        message::Usage,
        runtime::RunLimits,
        workflow::{AgentStep, Step},
    };

    let dir = TestDir::new();
    let usage = Usage {
        input_tokens: 1,
        output_tokens: 1,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new([
        Turn::text("first").with_usage(usage),
        Turn::text("second").with_usage(usage),
    ]));
    let agent = Agent::builder("counter", model.clone())
        .instructions("Record this item.")
        .build()
        .unwrap();
    let agent_step = Arc::new(AgentStep::new("counter", Arc::new(agent)));
    let worker = function_step("map", move |input, ctx| {
        let agent_step = agent_step.clone();
        async move {
            if input["item"] == 1 {
                let _: bool = ctx.request("approval", "v1", "Continue this item?")?;
            }
            agent_step.run(input, &ctx).await
        }
    });
    let workflow = SequentialPlanner::new(planner(2, true), "v1")
        .fan_out(FanOut::new(worker, dir.item_store()))
        .synthesizer(function_step("summary", |_, _| async {
            panic!("synthesis exceeded the shared budget")
        }))
        .token_limits(RunLimits::default().total_tokens(4))
        .build("budget")
        .unwrap();
    let store = dir.parent_store();
    let run = RunId::new("budget").unwrap();
    let outcome = workflow
        .run(&run, &store, &Value::Null, CancellationToken::new())
        .await
        .unwrap();
    let TypedOutcome::AwaitingAnswers(requests) = outcome else {
        panic!("expected a pending item answer, got {outcome:?}");
    };
    let answers = [(requests[0].id.clone(), json!(true))]
        .into_iter()
        .collect();
    let settled = report(
        workflow
            .resume(
                &run,
                &store,
                &Value::Null,
                answers,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(settled.failure, Some(PlanFailure::BudgetExhausted));
    assert_eq!(evidence(&settled).items.len(), 2);
    assert_eq!(model.requests().len(), 2);
}

#[tokio::test]
async fn durable_agent_answers_are_scoped_to_the_paused_item() {
    use tati::{
        agent::Agent,
        message::ToolCall,
        session::FileSessionStore,
        tool::{FunctionTool, ToolOutput},
        workflow::AgentStep,
    };

    let dir = TestDir::new();
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("ask", "confirm", json!({}))]),
        Turn::text("approved"),
        Turn::text("next item"),
    ]));
    let agent = Arc::new(
        Agent::builder("approval", model.clone())
            .instructions("Process the item.")
            .tool(FunctionTool::new(
                "confirm",
                "Ask a question.",
                |_: Value, ctx| async move {
                    let answer = ctx.interrupt("confirm", "Proceed?")?;
                    Ok(ToolOutput::new(answer.to_string()))
                },
            ))
            .build()
            .unwrap(),
    );
    let build = |answers| {
        let mut step = AgentStep::new("map", agent.clone())
            .durable(Arc::new(FileSessionStore::new(dir.0.join("sessions"))));
        if let Some(answers) = answers {
            step = step.with_answers(answers);
        }
        SequentialPlanner::new(planner(2, false), "v1")
            .fan_out(FanOut::new(step, dir.item_store()))
            .build("durable-pause")
            .unwrap()
    };
    let store = dir.parent_store();
    let run = RunId::new("durable-pause").unwrap();
    let outcome = build(None)
        .run(&run, &store, &Value::Null, CancellationToken::new())
        .await
        .unwrap();
    let TypedOutcome::Paused(questions) = outcome else {
        panic!("expected a paused agent item, got {outcome:?}");
    };
    let answers = vec![(questions[0].id.clone(), json!(true))];
    let resumed = report(
        build(Some(answers))
            .run(&run, &store, &Value::Null, CancellationToken::new())
            .await
            .unwrap(),
    );
    let outcomes: Vec<_> = evidence(&resumed)
        .items
        .into_iter()
        .map(|item| item.outcome)
        .collect();
    assert_eq!(
        outcomes,
        [
            ItemOutcome::Completed {
                output: json!("approved")
            },
            ItemOutcome::Completed {
                output: json!("next item")
            },
        ]
    );
    assert_eq!(model.requests().len(), 3);
}

#[tokio::test]
async fn a_timed_out_durable_tool_requires_recovery_before_the_item_can_settle() {
    use std::collections::BTreeMap;
    use tati::{
        agent::Agent,
        message::ToolCall,
        session::{FileSessionStore, ToolRecovery},
        tool::FunctionTool,
        workflow::AgentStep,
    };

    let dir = TestDir::new();
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "job",
        "job",
        json!({}),
    )])]));
    let starts = Arc::new(AtomicUsize::new(0));
    let started = starts.clone();
    let agent = Arc::new(
        Agent::builder("job", model.clone())
            .instructions("Run the job.")
            .tool(FunctionTool::new(
                "job",
                "Run the job.",
                move |_: Value, _| {
                    let started = started.clone();
                    async move {
                        started.fetch_add(1, Ordering::SeqCst);
                        std::future::pending().await
                    }
                },
            ))
            .build()
            .unwrap(),
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let build = |decisions| {
        let observed = events.clone();
        let step = AgentStep::new("map", agent.clone())
            .durable(Arc::new(FileSessionStore::new(dir.0.join("sessions"))))
            .with_recovery(decisions);
        SequentialPlanner::new(planner(1, false), "v1")
            .fan_out(FanOut::new(step, dir.item_store()).item_timeout(Duration::from_millis(150)))
            .observer(move |event| {
                if matches!(event.kind, WorkflowEventKind::RecoveryRequired) {
                    observed.lock().unwrap().push(event.clone());
                }
            })
            .build("timeout-recovery")
            .unwrap()
    };
    let store = dir.parent_store();
    let run = RunId::new("timeout-recovery").unwrap();
    let outcome = build(BTreeMap::new())
        .run(&run, &store, &Value::Null, CancellationToken::new())
        .await
        .unwrap();
    let TypedOutcome::Failed {
        error: StepError::RecoveryRequired { operation },
        ..
    } = outcome
    else {
        panic!("expected explicit recovery for the timed-out tool, got {outcome:?}");
    };
    {
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 1);
        assert_eq!(events[0].run_id.as_ref(), Some(&run));
        assert_eq!(events[0].step, "plan.0.stage.0/item-0");
        assert_eq!(events[0].attempt, Some(1));
        assert!(!format!("{:?}", events[0]).contains(&operation));
    }
    let decisions = [(
        operation,
        ToolRecovery::Fail("Stop this interrupted item.".into()),
    )]
    .into_iter()
    .collect();
    let resumed = report(
        build(decisions)
            .run(&run, &store, &Value::Null, CancellationToken::new())
            .await
            .unwrap(),
    );
    assert_eq!(
        evidence(&resumed).items[0].outcome,
        ItemOutcome::Failed {
            kind: ItemFailure::TimedOut
        }
    );
    assert_eq!(starts.load(Ordering::SeqCst), 1);
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn spend_before_a_human_question_is_counted_even_if_the_item_is_reentered() {
    use tati::{
        agent::Agent,
        message::Usage,
        runtime::RunLimits,
        workflow::{AgentStep, Step},
    };

    let dir = TestDir::new();
    let model = Arc::new(MockModel::new([Turn::text("draft").with_usage(Usage {
        input_tokens: 2,
        output_tokens: 2,
        cached_tokens: 0,
    })]));
    let agent = Agent::builder("draft", model.clone())
        .instructions("Draft.")
        .build()
        .unwrap();
    let worker = Arc::new(AgentStep::new("draft", Arc::new(agent)));
    let map = function_step("map", move |input, ctx| {
        let worker = worker.clone();
        async move {
            let draft = worker.run(input, &ctx).await?;
            let _: bool = ctx.request("approval", "v1", "Approve the draft?")?;
            Ok(draft)
        }
    });
    let workflow = SequentialPlanner::new(planner(1, false), "v1")
        .fan_out(FanOut::new(map, dir.item_store()))
        .token_limits(RunLimits::default().total_tokens(4))
        .build("budget-before-approval")
        .unwrap();
    let store = dir.parent_store();
    let run = RunId::new("budget-before-approval").unwrap();
    let outcome = workflow
        .run(&run, &store, &Value::Null, CancellationToken::new())
        .await
        .unwrap();
    let TypedOutcome::AwaitingAnswers(requests) = outcome else {
        panic!("expected a pending item answer, got {outcome:?}");
    };
    let answers = [(requests[0].id.clone(), json!(true))]
        .into_iter()
        .collect();
    let settled = report(
        workflow
            .resume(
                &run,
                &store,
                &Value::Null,
                answers,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(settled.failure, Some(PlanFailure::BudgetExhausted));
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn synthesis_preflight_counts_message_text_without_transport_escaping() {
    use tati::{
        runtime::TokenEstimator,
        workflow::{StepOutcome, Workflow},
    };

    struct Bytes;
    impl TokenEstimator for Bytes {
        fn count(&self, text: &str) -> usize {
            text.len()
        }
    }
    let input = json!({"evidence": "quotes: \"A\" and \"B\""});
    // Both messages have four tokens of framing in the runtime estimator.
    let window = input.to_string().len() + "Summarize".len() + 8 + 4;
    let model = Arc::new(MockModel::new([Turn::text("done")]));
    let workflow = Workflow::builder("framing")
        .step(
            Synthesize::new(
                "summary",
                model.clone(),
                "Summarize",
                ContextBudget::new(window, 4),
            )
            .unwrap()
            .estimator(Arc::new(Bytes)),
        )
        .build()
        .unwrap();
    let result = workflow.run(input, CancellationToken::new()).await;
    assert_eq!(
        result.step("summary"),
        Some(&StepOutcome::Completed(json!("done")))
    );
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn fail_fast_drains_every_interrupted_durable_worker_before_reporting_recovery() {
    use tati::{
        agent::Agent,
        message::ToolCall,
        session::FileSessionStore,
        tool::FunctionTool,
        workflow::{AgentStep, Step, StepContext},
    };

    struct Worker {
        agent: AgentStep,
        entered: Arc<tokio::sync::Semaphore>,
        settled: Arc<AtomicUsize>,
    }
    #[async_trait::async_trait]
    impl Step for Worker {
        fn name(&self) -> &str {
            "map"
        }

        async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
            if input["item"] == 0 {
                self.entered.acquire_many(2).await.unwrap().forget();
                Err(StepError::Failed("stop siblings".into()))
            } else {
                self.agent.run(input, ctx).await
            }
        }

        async fn settle_interrupted(&self, ctx: &StepContext) -> Result<(), StepError> {
            let result = self.agent.settle_interrupted(ctx).await;
            if matches!(result, Err(StepError::RecoveryRequired { .. })) {
                self.settled.fetch_add(1, Ordering::SeqCst);
            }
            result
        }
    }

    let dir = TestDir::new();
    let entered = Arc::new(tokio::sync::Semaphore::new(0));
    let settled = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("one", "job", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("two", "job", json!({}))]),
    ]));
    let notify = entered.clone();
    let agent = Agent::builder("job", model.clone())
        .instructions("Run the job.")
        .tool(FunctionTool::new(
            "job",
            "Run the job.",
            move |_: Value, _| {
                let notify = notify.clone();
                async move {
                    notify.add_permits(1);
                    std::future::pending().await
                }
            },
        ))
        .build()
        .unwrap();
    let step = AgentStep::new("job", Arc::new(agent))
        .durable(Arc::new(FileSessionStore::new(dir.0.join("sessions"))));
    let worker = Worker {
        agent: step,
        entered,
        settled: settled.clone(),
    };
    let recoveries = Arc::new(Mutex::new(Vec::new()));
    let observed = recoveries.clone();
    let workflow = SequentialPlanner::new(planner(3, false), "v1")
        .fan_out(FanOut::new(worker, dir.item_store()).concurrency(width(3)))
        .observer(move |event| {
            if matches!(event.kind, WorkflowEventKind::RecoveryRequired) {
                observed.lock().unwrap().push(event.clone());
            }
        })
        .build("drain")
        .unwrap();
    let store = dir.parent_store();
    let run = RunId::new("drain").unwrap();
    let outcome = tokio::time::timeout(
        Duration::from_secs(3),
        workflow.run(&run, &store, &Value::Null, CancellationToken::new()),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(matches!(
        outcome,
        TypedOutcome::Failed {
            error: StepError::RecoveryRequired { .. },
            ..
        }
    ));
    let recoveries = recoveries.lock().unwrap();
    let mut steps: Vec<_> = recoveries.iter().map(|event| event.step.as_str()).collect();
    steps.sort_unstable();
    assert_eq!(steps, ["plan.0.stage.0/item-1", "plan.0.stage.0/item-2"]);
    assert!(
        recoveries
            .iter()
            .all(|event| event.run_id.as_ref() == Some(&run) && event.attempt == Some(1))
    );
    assert_eq!(settled.load(Ordering::SeqCst), 2);
    assert_eq!(model.requests().len(), 2);
}

#[tokio::test]
async fn synthesis_checks_the_highest_token_cost_across_all_router_candidates() {
    use tati::{
        error::ModelError,
        message::Message,
        model::{Candidate, ChatModel, ChatRequest, ChatResponse, Fallback, Router},
        runtime::TokenEstimator,
        workflow::{StepOutcome, Workflow},
    };

    struct Projection(&'static str, Arc<AtomicUsize>);
    #[async_trait::async_trait]
    impl ChatModel for Projection {
        async fn count_tokens(
            &self,
            _request: &tati::model::ChatRequest,
        ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
            Ok(tati::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
            Ok(tati::model::ModelInfo::default())
        }

        fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
            let mut projected = request.clone();
            projected.messages.push(Message::system(self.0));
            Ok(projected)
        }

        async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse, ModelError> {
            self.1.fetch_add(1, Ordering::SeqCst);
            Err(ModelError::Auth("must not dispatch".into()))
        }
    }

    struct Weighted;
    impl TokenEstimator for Weighted {
        fn count(&self, text: &str) -> usize {
            text.len() + 100 * text.bytes().filter(|byte| *byte == b'!').count()
        }
    }
    let calls = Arc::new(AtomicUsize::new(0));
    let router = Router::builder(Fallback)
        .candidate(Candidate::new(
            "primary",
            Arc::new(Projection("a longer but cheaper projection", calls.clone())),
        ))
        .candidate(Candidate::new(
            "fallback",
            Arc::new(Projection("!!!", calls.clone())),
        ))
        .build()
        .unwrap();
    let synth = Synthesize::new(
        "synthesis",
        Arc::new(router),
        "Summarize",
        ContextBudget::new(128, 16),
    )
    .unwrap()
    .estimator(Arc::new(Weighted));
    let workflow = Workflow::builder("routing").step(synth).build().unwrap();
    let result = workflow.run(Value::Null, CancellationToken::new()).await;
    assert!(matches!(
        result.step("synthesis"),
        Some(StepOutcome::Failed(StepError::SynthesisTooLarge { .. }))
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn parent_cancellation_waits_for_the_item_checkpoint_to_settle() {
    use tati::workflow::{
        Checkpoint, CheckpointClaim, CheckpointError, CheckpointStatus, CheckpointStore,
    };

    struct SlowStore {
        inner: FileCheckpointStore,
        saving: Arc<tokio::sync::Notify>,
        release: Arc<tokio::sync::Notify>,
    }
    #[async_trait::async_trait]
    impl CheckpointStore for SlowStore {
        async fn claim(&self, run: &RunId) -> Result<Box<dyn CheckpointClaim>, CheckpointError> {
            self.inner.claim(run).await
        }

        async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError> {
            self.inner.load(run).await
        }

        async fn save(&self, run: &RunId, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
            if checkpoint.workflow == "fan-out-item-v1" && checkpoint.revision == 1 {
                self.saving.notify_one();
                self.release.notified().await;
            }
            self.inner.save(run, checkpoint).await
        }
    }

    let dir = TestDir::new();
    let entered = Arc::new(tokio::sync::Notify::new());
    let saving = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let item_store = Arc::new(SlowStore {
        inner: FileCheckpointStore::new(dir.0.join("items")),
        saving: saving.clone(),
        release: release.clone(),
    });
    let signal = entered.clone();
    let worker = function_step("map", move |_, _| {
        signal.notify_one();
        async { std::future::pending().await }
    });
    let events = Arc::new(Mutex::new(Vec::new()));
    let observed = events.clone();
    let workflow = SequentialPlanner::new(planner(1, false), "v1")
        .fan_out(FanOut::new(worker, item_store))
        .observer(move |event| {
            if matches!(
                event.kind,
                WorkflowEventKind::StepFinished(tati::workflow::StepStatus::Cancelled)
                    | WorkflowEventKind::FanOut(FanOutEvent::Finished {
                        status: tati::workflow::StepStatus::Cancelled,
                        ..
                    })
            ) {
                observed.lock().unwrap().push(event.clone());
            }
        })
        .build("cancel-drain")
        .unwrap();
    let store = dir.parent_store();
    let run = RunId::new("cancel-drain").unwrap();
    let cancel = CancellationToken::new();
    let (result, ()) = tokio::time::timeout(Duration::from_secs(3), async {
        tokio::join!(
            workflow.run(&run, &store, &Value::Null, cancel.clone()),
            async {
                entered.notified().await;
                cancel.cancel();
                saving.notified().await;
                let status = store.inspect(&run).await.unwrap().unwrap().status;
                assert_eq!(status, CheckpointStatus::Running);
                release.notify_one();
            }
        )
    })
    .await
    .unwrap();
    assert!(matches!(result.unwrap(), TypedOutcome::Cancelled));
    {
        let events = events.lock().unwrap();
        assert_eq!(events.len(), 2);
        assert!(
            events
                .iter()
                .all(|event| event.run_id.as_ref() == Some(&run))
        );
        assert_eq!(events[0].step, "plan.0.stage.0/item-0");
        assert_eq!(events[1].step, "plan.0.stage.0");
    }
    assert_eq!(
        store.inspect(&run).await.unwrap().unwrap().status,
        CheckpointStatus::Cancelled
    );
}

#[tokio::test]
async fn a_failed_fallback_projection_does_not_block_a_usable_synthesizer() {
    use tati::{
        error::ModelError,
        model::{Candidate, ChatModel, ChatRequest, ChatResponse, Fallback, Router},
        workflow::{StepOutcome, Workflow},
    };

    struct RejectsProjection;
    #[async_trait::async_trait]
    impl ChatModel for RejectsProjection {
        async fn count_tokens(
            &self,
            _request: &tati::model::ChatRequest,
        ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
            Ok(tati::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
            Ok(tati::model::ModelInfo::default())
        }

        fn wire_request(&self, _: &ChatRequest) -> Result<ChatRequest, ModelError> {
            Err(ModelError::InvalidRequest("unsupported options".into()))
        }

        async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
            panic!("the primary should answer");
        }
    }

    let model = Arc::new(MockModel::new([Turn::text("primary")]));
    let router = Router::builder(Fallback)
        .candidate(Candidate::new("primary", model.clone()))
        .candidate(Candidate::new("incompatible", Arc::new(RejectsProjection)))
        .build()
        .unwrap();
    let synthesis = Synthesize::new(
        "summary",
        Arc::new(router),
        "Summarize",
        ContextBudget::new(128, 16),
    )
    .unwrap();
    let result = Workflow::builder("synthesis")
        .step(synthesis)
        .build()
        .unwrap()
        .run(Value::Null, CancellationToken::new())
        .await;
    assert_eq!(
        result.step("summary"),
        Some(&StepOutcome::Completed(json!("primary")))
    );
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn same_named_agents_in_separate_stores_keep_distinct_persisted_journal_usage() {
    use tati::{
        agent::Agent,
        message::Usage,
        session::FileSessionStore,
        workflow::{AgentStep, Step},
    };

    let dir = TestDir::new();
    let usage = Usage {
        input_tokens: 2,
        output_tokens: 0,
        cached_tokens: 0,
    };
    let build = |subdirectory| {
        let model = Arc::new(MockModel::new([Turn::text("answer").with_usage(usage)]));
        let agent = Agent::builder("shared-name", model)
            .instructions("Respond.")
            .build()
            .unwrap();
        Arc::new(
            AgentStep::new("shared-name", Arc::new(agent))
                .durable(Arc::new(FileSessionStore::new(dir.0.join(subdirectory)))),
        )
    };
    let first = build("first");
    let second = build("second");
    let worker = function_step("map", move |input, ctx| {
        let first = first.clone();
        let second = second.clone();
        async move {
            first.run(input.clone(), &ctx).await?;
            second.run(input, &ctx).await?;
            let _: bool = ctx.request("approval", "v1", "Approve?")?;
            Ok(Value::Null)
        }
    });
    let workflow = SequentialPlanner::new(planner(1, false), "v1")
        .fan_out(FanOut::new(worker, dir.item_store()))
        .build("same-name")
        .unwrap();
    let run = RunId::new("same-name").unwrap();
    let result = workflow
        .run(
            &run,
            &dir.parent_store(),
            &Value::Null,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(result, TypedOutcome::AwaitingAnswers(_)));

    let item = std::fs::read_dir(dir.0.join("items"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
        .map(|path| serde_json::from_slice::<Value>(&std::fs::read(path).unwrap()).unwrap())
        .find(|record| record["workflow"] == "fan-out-item-v1")
        .unwrap();
    let spend = item["input"]["journal_spend"].as_object().unwrap();
    assert_eq!(spend.len(), 2);
    assert!(spend.values().all(|usage| usage["input_tokens"] == 2));
}
