#![cfg(feature = "orchestration")]

use std::{
    num::NonZeroU8,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

use serde_json::{Value, json};
use tati::{
    orchestration::{PlanFailure, PlanReport, PlannerInput, SequentialPlanner},
    workflow::{FileCheckpointStore, RunId, StepError, TypedOutcome, function_step},
};
use tokio_util::sync::CancellationToken;

fn plan(items: &[u8]) -> Value {
    json!({"stages": items.iter().map(|item| json!({"worker": "worker", "input": item})).collect::<Vec<_>>()})
}

fn report(outcome: TypedOutcome<PlanReport>) -> PlanReport {
    match outcome {
        TypedOutcome::Completed(report) => report,
        other => panic!("expected report, got {other:?}"),
    }
}

#[tokio::test]
async fn validation_exhausts_repairs_without_dispatching_any_worker() {
    let bad_plans = [
        json!({"stages": [{"worker": "unknown", "input": 1}]}),
        json!({"stages": [{"worker": "worker", "input": 1, "extra": true}]}),
        json!({"stages": [{"worker": "worker"}]}),
        plan(&[1, 2, 3]),
        json!({"stages": [{"worker": "worker", "input": 1}], "synthesize": "missing"}),
        plan(&[]),
        plan(&[2, 2]),
    ];
    let dir = std::env::temp_dir().join(format!("tati-plan-validation-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    for (index, bad_plan) in bad_plans.into_iter().enumerate() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counted = calls.clone();
        let planner = function_step("planner", move |input, _| {
            let count = counted.fetch_add(1, Ordering::SeqCst);
            let input: PlannerInput = serde_json::from_value(input).unwrap();
            assert_eq!(input.feedback.is_some(), count == 1);
            let bad_plan = bad_plan.clone();
            async move { Ok(bad_plan) }
        });
        let workflow = SequentialPlanner::new(planner, "v1")
            .bounds(NonZeroU8::new(2).unwrap(), 1, 1)
            .worker(function_step("worker", |_, _| async {
                panic!("invalid plan dispatched")
            }))
            .build("planning")
            .unwrap();
        let result = report(
            workflow
                .run(
                    &RunId::new(format!("bad-{index}")).unwrap(),
                    &store,
                    &Value::Null,
                    CancellationToken::new(),
                )
                .await
                .unwrap(),
        );
        assert!(matches!(result.failure, Some(PlanFailure::InvalidPlan(_))));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn bounded_replanning_retains_completed_work_and_rejects_repeated_plans() {
    let dir = std::env::temp_dir().join(format!("tati-plan-replan-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    for (mode, expected) in [
        (0, None),
        (1, Some(PlanFailure::NoProgress)),
        (2, Some(PlanFailure::ReplanLimit("blocked".into()))),
    ] {
        let planner = function_step("planner", move |input, _| async move {
            let input: PlannerInput = serde_json::from_value(input).unwrap();
            if let Some(feedback) = input.feedback {
                assert_eq!(feedback, "blocked");
                assert_eq!(input.completed[0].output, json!(1));
                return Ok(match mode {
                    0 => plan(&[3]),
                    1 => plan(&[1, 2]),
                    _ => plan(&[4]),
                });
            }
            Ok(plan(&[1, 2]))
        });
        let workflow = SequentialPlanner::new(planner, "v1")
            .worker(function_step("worker", |input, _| async move {
                match input["item"].as_u64().unwrap() {
                    2 | 4 => Err(StepError::RequestReplan {
                        reason: "blocked".into(),
                    }),
                    _ => Ok(input["item"].clone()),
                }
            }))
            .build("planning")
            .unwrap();
        let result = report(
            workflow
                .run(
                    &RunId::new(format!("replan-{mode}")).unwrap(),
                    &store,
                    &Value::Null,
                    CancellationToken::new(),
                )
                .await
                .unwrap(),
        );
        assert_eq!(result.failure, expected);
        let work: Vec<_> = result
            .completed
            .into_iter()
            .map(|work| work.output)
            .collect();
        assert_eq!(
            work,
            if mode == 0 {
                vec![json!(1), json!(3)]
            } else {
                vec![json!(1)]
            }
        );
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn process_kill_reuses_the_plan_and_first_stage_and_rejects_registry_mismatch() {
    use std::{process::Command, time::Duration};

    const CHILD: &str = "TATI_SEQUENTIAL_PLAN_KILL";
    let child_path = std::env::var_os(CHILD);
    let is_child = child_path.is_some();
    let dir = child_path.map(std::path::PathBuf::from).unwrap_or_else(|| {
        std::env::temp_dir().join(format!("tati-plan-kill-{}", std::process::id()))
    });
    let store = FileCheckpointStore::new(&dir);
    let run = RunId::new("recover").unwrap();
    let create_marker = |path| {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap();
    };
    let build = |version| {
        let planner_dir = dir.clone();
        let worker_dir = dir.clone();
        SequentialPlanner::new(
            function_step("planner", move |_, _| {
                create_marker(planner_dir.join("planned"));
                async { Ok(plan(&[1, 2])) }
            }),
            version,
        )
        .worker(function_step("worker", move |input, _| {
            let dir = worker_dir.clone();
            async move {
                if input["item"] == json!(1) {
                    create_marker(dir.join("first"));
                } else if is_child {
                    create_marker(dir.join("interrupted"));
                    std::future::pending::<()>().await;
                }
                Ok(input["item"].clone())
            }
        }))
        .build("planning")
        .unwrap()
    };
    if is_child {
        let _ = build("v1")
            .run(&run, &store, &Value::Null, CancellationToken::new())
            .await;
        panic!("child must be killed during the second stage");
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "process_kill_reuses_the_plan_and_first_stage_and_rejects_registry_mismatch",
        ])
        .env(CHILD, &dir)
        .spawn()
        .unwrap();
    let mut interrupted = false;
    for _ in 0..500 {
        if dir.join("interrupted").exists() {
            interrupted = true;
            break;
        }
        if child.try_wait().unwrap().is_some() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let _ = child.kill();
    child.wait().unwrap();
    assert!(interrupted, "child did not reach the second stage");

    assert!(matches!(
        build("v2")
            .run(&run, &store, &Value::Null, CancellationToken::new())
            .await,
        Err(tati::workflow::CheckpointError::Mismatch(_))
    ));
    assert!(matches!(
        build("v1")
            .run(&run, &store, &json!("changed"), CancellationToken::new())
            .await,
        Err(tati::workflow::CheckpointError::Mismatch(_))
    ));
    let result = report(
        build("v1")
            .run(&run, &store, &Value::Null, CancellationToken::new())
            .await
            .unwrap(),
    );
    assert_eq!(
        result
            .completed
            .into_iter()
            .map(|work| work.output)
            .collect::<Vec<_>>(),
        [json!(1), json!(2)]
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn token_budget_exposes_completed_work_and_blocks_the_next_worker() {
    use tati::{
        agent::Agent,
        message::Usage,
        runtime::RunLimits,
        testing::{MockModel, Turn},
        workflow::AgentStep,
    };

    let model = Arc::new(MockModel::new([Turn::text("finished").with_usage(Usage {
        input_tokens: 4,
        output_tokens: 2,
        cached_tokens: 0,
    })]));
    let worker = Agent::builder("budget", model)
        .instructions("Do the work.")
        .build()
        .unwrap();
    let mut proposal = plan(&[1, 2]);
    proposal["synthesize"] = json!("synthesis");
    let workflow = SequentialPlanner::new(
        function_step("planner", move |_, _| {
            let proposal = proposal.clone();
            async move { Ok(proposal) }
        }),
        "v1",
    )
    .worker(AgentStep::new("worker", Arc::new(worker)))
    .synthesizer(function_step("synthesis", |_, _| async {
        panic!("synthesis exceeded the budget")
    }))
    .token_limits(RunLimits::default().total_tokens(6))
    .build("planning")
    .unwrap();
    let dir = std::env::temp_dir().join(format!("tati-plan-budget-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let result = report(
        workflow
            .run(
                &RunId::new("budget").unwrap(),
                &store,
                &Value::Null,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert_eq!(result.failure, Some(PlanFailure::BudgetExhausted));
    assert_eq!(result.completed.len(), 1);
    assert_eq!(result.completed[0].output, json!("finished"));
    assert!(result.synthesis.is_none());
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn repairs_can_succeed_and_synthesis_preserves_a_null_output() {
    let dir = std::env::temp_dir().join(format!("tati-plan-repair-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let planner = function_step("planner", |input, _| async move {
        if input["feedback"].is_null() {
            Err(StepError::Incomplete(tati::model::FinishReason::MaxTokens))
        } else {
            Ok(json!({"stages": [{"worker": "worker", "input": null}], "synthesize": "summary"}))
        }
    });
    let workflow = SequentialPlanner::new(planner, "v1")
        .worker(function_step("worker", |input, _| async move {
            assert!(input["item"].is_null());
            Ok(json!("evidence"))
        }))
        .synthesizer(function_step("summary", |input, _| async move {
            assert_eq!(input["completed"][0]["output"], "evidence");
            Ok(Value::Null)
        }))
        .build("planning")
        .unwrap();
    let result = report(
        workflow
            .run(
                &RunId::new("repair").unwrap(),
                &store,
                &Value::Null,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    assert!(result.failure.is_none());
    assert_eq!(result.synthesis.unwrap().output, Value::Null);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn changing_only_the_synthesizer_is_not_replan_progress() {
    let dir = std::env::temp_dir().join(format!("tati-plan-no-progress-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let planner = function_step("planner", |input, _| async move {
        let mut proposal = plan(&[1]);
        if !input["feedback"].is_null() {
            proposal["synthesize"] = json!("summary");
        }
        Ok(proposal)
    });
    let calls = Arc::new(AtomicUsize::new(0));
    let dispatched = calls.clone();
    let workflow = SequentialPlanner::new(planner, "v1")
        .worker(function_step("worker", move |_, _| {
            dispatched.fetch_add(1, Ordering::SeqCst);
            async {
                Err(StepError::RequestReplan {
                    reason: "blocked".into(),
                })
            }
        }))
        .synthesizer(function_step("summary", |_, _| async {
            panic!("stalled plan synthesized")
        }))
        .build("planning")
        .unwrap();
    let result = report(
        workflow
            .run(
                &RunId::new("stall").unwrap(),
                &store,
                &Value::Null,
                CancellationToken::new(),
            )
            .await
            .unwrap(),
    );
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(result.failure, Some(PlanFailure::NoProgress));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}
