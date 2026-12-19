//! Parallel groups, branches and resumable runs of workflows, through the public API.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use serde_json::{Value, json};
use tati::workflow::{
    CheckpointError, CheckpointStore, FileCheckpointStore, RunId, Step, StepError, StepOutcome,
    Workflow, WorkflowBuildError, function_step,
};
use tokio_util::sync::CancellationToken;

fn boxed(step: impl Step + 'static) -> Box<dyn Step> {
    Box::new(step)
}

/// A step that adds `n` to a number and counts its calls.
fn counted_add(name: &'static str, n: i64, calls: Arc<AtomicUsize>) -> impl Step + 'static {
    function_step(name, move |input: Value, _ctx| {
        let calls = calls.clone();
        async move {
            calls.fetch_add(1, Ordering::SeqCst);
            let v = input
                .as_i64()
                .ok_or_else(|| StepError::Failed("not a number".into()))?;
            Ok(json!(v + n))
        }
    })
}

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("tati-graph-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn run_id(id: &str) -> RunId {
    RunId::new(id).expect("valid run id")
}

#[tokio::test]
async fn parallel_children_share_the_input_and_report_by_name() {
    let wf = Workflow::builder("fan")
        .parallel(
            "fan_out",
            vec![
                boxed(function_step("double", |input: Value, _| async move {
                    Ok(json!(input.as_i64().unwrap_or(0) * 2))
                })),
                boxed(function_step("square", |input: Value, _| async move {
                    let n = input.as_i64().unwrap_or(0);
                    Ok(json!(n * n))
                })),
            ],
        )
        .step(function_step("sum", |input: Value, _| async move {
            let total: i64 = input
                .as_object()
                .unwrap()
                .values()
                .filter_map(Value::as_i64)
                .sum();
            Ok(json!(total))
        }))
        .build()
        .unwrap();

    let out = wf.run(json!(3), CancellationToken::new()).await;
    assert_eq!(out.steps[0].name, "fan_out");
    assert_eq!(
        out.step("fan_out"),
        Some(&StepOutcome::Completed(json!({"double": 6, "square": 9})))
    );
    assert_eq!(out.value(), Some(&json!(15)));
}

#[tokio::test]
async fn a_failing_child_cancels_its_siblings_and_fails_the_group() {
    let sibling_cancelled = Arc::new(AtomicBool::new(false));
    let flag = sibling_cancelled.clone();
    let wf = Workflow::builder("fail_fast")
        .parallel(
            "group",
            vec![
                boxed(function_step("slow", move |_, ctx| {
                    let flag = flag.clone();
                    async move {
                        ctx.cancel().cancelled().await;
                        flag.store(true, Ordering::SeqCst);
                        Err(StepError::Cancelled)
                    }
                })),
                boxed(function_step("boom", |_, _| async {
                    Err(StepError::Failed("boom".into()))
                })),
            ],
        )
        .step(function_step("after", |input, _| async move { Ok(input) }))
        .build()
        .unwrap();

    let out = wf.run(json!(1), CancellationToken::new()).await;
    assert_eq!(
        out.step("group"),
        Some(&StepOutcome::Failed(StepError::Failed("boom".into())))
    );
    assert_eq!(out.step("after"), Some(&StepOutcome::NotRun));
    assert!(
        sibling_cancelled.load(Ordering::SeqCst),
        "sibling saw the cancel"
    );
    assert!(!out.is_completed());
    assert!(out.value().is_none());
}

#[tokio::test]
async fn cancelling_the_run_cancels_a_parallel_group() {
    let token = CancellationToken::new();
    let wf = Workflow::builder("cancel_group")
        .parallel(
            "group",
            vec![boxed(function_step("wait", |_, ctx| async move {
                ctx.cancel().cancelled().await;
                Err(StepError::Cancelled)
            }))],
        )
        .build()
        .unwrap();

    let trigger = token.clone();
    tokio::spawn(async move {
        tokio::task::yield_now().await;
        trigger.cancel();
    });
    let out = wf.run(json!(null), token).await;
    assert_eq!(out.step("group"), Some(&StepOutcome::Cancelled));
}

#[tokio::test]
async fn a_branch_runs_the_arm_it_selects() {
    let wf = Workflow::builder("route")
        .branch(
            "route",
            |input| match input["kind"].as_str() {
                Some("card") => Some("card".into()),
                Some("cash") => Some("cash".into()),
                _ => None,
            },
            vec![
                boxed(function_step("card", |input: Value, _| async move {
                    Ok(json!({"paid_by": "card", "amount": input["amount"]}))
                })),
                boxed(function_step("cash", |input: Value, _| async move {
                    Ok(json!({"paid_by": "cash", "amount": input["amount"]}))
                })),
            ],
        )
        .build()
        .unwrap();

    let out = wf
        .run(
            json!({"kind": "cash", "amount": 7}),
            CancellationToken::new(),
        )
        .await;
    assert_eq!(out.value(), Some(&json!({"paid_by": "cash", "amount": 7})));
    // The arm that was not chosen never runs and is not in the outcome list.
    assert!(out.step("card").is_none());
}

#[tokio::test]
async fn a_branch_with_no_matching_arm_fails() {
    let wf = Workflow::builder("route")
        .branch(
            "route",
            |input| input["kind"].as_str().map(str::to_owned),
            vec![boxed(function_step(
                "card",
                |input, _| async move { Ok(input) },
            ))],
        )
        .build()
        .unwrap();

    let unknown = wf
        .run(json!({"kind": "crypto"}), CancellationToken::new())
        .await;
    assert!(matches!(
        unknown.step("route"),
        Some(StepOutcome::Failed(StepError::Failed(reason))) if reason.contains("crypto")
    ));

    let none = wf.run(json!({}), CancellationToken::new()).await;
    assert!(matches!(
        none.step("route"),
        Some(StepOutcome::Failed(StepError::Failed(reason))) if reason.contains("chose no arm")
    ));
}

#[test]
fn build_rejects_duplicate_names_across_nodes() {
    let dup_in_group = Workflow::builder("w")
        .step(function_step("a", |v, _| async move { Ok(v) }))
        .parallel(
            "g",
            vec![boxed(function_step("a", |v, _| async move { Ok(v) }))],
        )
        .build();
    assert!(matches!(
        dup_in_group,
        Err(WorkflowBuildError::DuplicateStep(name)) if name == "a"
    ));

    let group_named_like_step = Workflow::builder("w")
        .branch(
            "x",
            |_| Some("x".into()),
            vec![boxed(function_step("x", |v, _| async move { Ok(v) }))],
        )
        .build();
    assert!(matches!(
        group_named_like_step,
        Err(WorkflowBuildError::DuplicateStep(name)) if name == "x"
    ));
}

#[test]
fn build_rejects_empty_groups_and_empty_branch_arms() {
    let empty_group = Workflow::builder("w").parallel("g", vec![]).build();
    assert!(matches!(
        empty_group,
        Err(WorkflowBuildError::EmptyGroup(name)) if name == "g"
    ));

    let no_arms = Workflow::builder("w").branch("b", |_| None, vec![]).build();
    assert!(matches!(
        no_arms,
        Err(WorkflowBuildError::EmptyGroup(name)) if name == "b"
    ));
}

#[tokio::test]
async fn a_resumed_run_reruns_only_the_node_that_failed() {
    let dir = temp_dir("resume");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("order-1");
    let first = Arc::new(AtomicUsize::new(0));
    let second = Arc::new(AtomicUsize::new(0));
    let third = Arc::new(AtomicUsize::new(0));
    let fail_second = Arc::new(AtomicBool::new(true));

    let build = |fail: Arc<AtomicBool>, second: Arc<AtomicUsize>| {
        let flaky = fail;
        Workflow::builder("orders")
            .step(counted_add("one", 1, first.clone()))
            .step(function_step("two", move |input: Value, _| {
                let flaky = flaky.clone();
                let second = second.clone();
                async move {
                    second.fetch_add(1, Ordering::SeqCst);
                    if flaky.load(Ordering::SeqCst) {
                        return Err(StepError::Failed("payment service down".into()));
                    }
                    Ok(json!(input.as_i64().unwrap() * 10))
                }
            }))
            .step(counted_add("three", 5, third.clone()))
            .build()
            .unwrap()
    };

    let wf = build(fail_second.clone(), second.clone());
    let out = wf
        .run_resumable(&run, &store, json!(4), CancellationToken::new())
        .await
        .unwrap();
    assert!(matches!(out.step("two"), Some(StepOutcome::Failed(_))));
    assert_eq!(out.step("three"), Some(&StepOutcome::NotRun));
    assert_eq!(first.load(Ordering::SeqCst), 1);

    fail_second.store(false, Ordering::SeqCst);
    let wf = build(fail_second, second.clone());
    let out = wf
        .run_resumable(&run, &store, json!(4), CancellationToken::new())
        .await
        .unwrap();
    assert!(out.is_completed(), "{out:?}");
    assert_eq!(out.value(), Some(&json!(55)));
    // "one" finished in the first run and was not rerun; "two" ran again, then "three".
    assert_eq!(first.load(Ordering::SeqCst), 1);
    assert_eq!(second.load(Ordering::SeqCst), 2);
    assert_eq!(third.load(Ordering::SeqCst), 1);
    assert_eq!(out.step("one"), Some(&StepOutcome::Completed(json!(5))));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_finished_run_resumes_without_running_anything() {
    let dir = temp_dir("finished");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("done");
    let calls = Arc::new(AtomicUsize::new(0));
    let wf = Workflow::builder("w")
        .step(counted_add("inc", 1, calls.clone()))
        .build()
        .unwrap();

    let first = wf
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    let again = wf
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(first, again);
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn progress_survives_a_cancel_between_nodes() {
    let dir = temp_dir("cancel");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("cancelled");
    let calls = Arc::new(AtomicUsize::new(0));
    let token = CancellationToken::new();
    let stopper = token.clone();
    let wf = Workflow::builder("w")
        .step(function_step("first", move |input: Value, _| {
            let stopper = stopper.clone();
            async move {
                stopper.cancel();
                Ok(input)
            }
        }))
        .step(counted_add("second", 1, calls.clone()))
        .build()
        .unwrap();

    let out = wf
        .run_resumable(&run, &store, json!(1), token)
        .await
        .unwrap();
    assert_eq!(out.step("first"), Some(&StepOutcome::Completed(json!(1))));
    assert_eq!(out.step("second"), Some(&StepOutcome::Cancelled));
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let resumed = wf
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert!(resumed.is_completed());
    assert_eq!(resumed.value(), Some(&json!(2)));
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn resuming_with_another_input_is_refused() {
    let dir = temp_dir("input");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("input-check");
    let wf = Workflow::builder("w")
        .step(function_step("fail", |_, _| async {
            Err(StepError::Failed("no".into()))
        }))
        .build()
        .unwrap();
    wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();

    let err = wf
        .run_resumable(&run, &store, json!(2), CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, CheckpointError::Mismatch(reason) if reason.contains("input")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn resuming_a_changed_workflow_is_refused() {
    let dir = temp_dir("shape");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("shape-check");
    let calls = Arc::new(AtomicUsize::new(0));
    let original = Workflow::builder("w")
        .step(counted_add("a", 1, calls.clone()))
        .step(function_step("b", |_, _| async {
            Err(StepError::Failed("no".into()))
        }))
        .build()
        .unwrap();
    original
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();

    let renamed = Workflow::builder("w")
        .step(counted_add("renamed", 1, calls.clone()))
        .step(function_step("b", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    let err = renamed
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, CheckpointError::Mismatch(reason) if reason.contains("node 0")));
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "the renamed step did not run"
    );

    let other_workflow = Workflow::builder("other")
        .step(counted_add("a", 1, calls.clone()))
        .build()
        .unwrap();
    let err = other_workflow
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, CheckpointError::Mismatch(reason) if reason.contains("`w`")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_parallel_group_is_one_checkpoint_unit() {
    let dir = temp_dir("group");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("group-run");
    let calls = Arc::new(AtomicUsize::new(0));
    let wf = Workflow::builder("w")
        .parallel(
            "both",
            vec![
                boxed(counted_add("x", 1, calls.clone())),
                boxed(counted_add("y", 2, calls.clone())),
            ],
        )
        .build()
        .unwrap();

    let out = wf
        .run_resumable(&run, &store, json!(10), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        out.step("both"),
        Some(&StepOutcome::Completed(json!({"x": 11, "y": 12})))
    );
    let again = wf
        .run_resumable(&run, &store, json!(10), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(again, out);
    assert_eq!(calls.load(Ordering::SeqCst), 2, "the group ran once");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn run_ids_are_names_not_paths() {
    assert!(RunId::new("order-2026.12_19").is_ok());
    for bad in ["", "../escape", "a/b", ".hidden", "with space"] {
        assert!(
            matches!(RunId::new(bad), Err(CheckpointError::InvalidRunId { .. })),
            "accepted {bad:?}"
        );
    }
    assert!(RunId::new("x".repeat(129)).is_err());
}

#[tokio::test]
async fn file_store_round_trips_and_reports_missing_and_corrupt_files() {
    let dir = temp_dir("store");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("store-check");
    assert!(store.load(&run).await.unwrap().is_none());

    let wf = Workflow::builder("w")
        .step(function_step("a", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    wf.run_resumable(&run, &store, json!("hi"), CancellationToken::new())
        .await
        .unwrap();
    let saved = store.load(&run).await.unwrap().expect("checkpoint saved");
    assert_eq!(saved.workflow, "w");
    assert_eq!(saved.input, json!("hi"));
    assert_eq!(saved.completed.len(), 1);
    assert!(
        !dir.join("store-check.json.tmp").exists(),
        "temporary file renamed away"
    );

    std::fs::write(dir.join("broken.json"), b"{ not json").unwrap();
    let broken = run_id("broken");
    assert!(matches!(
        store.load(&broken).await,
        Err(CheckpointError::Corrupt(_))
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn resuming_refuses_a_changed_node_that_has_not_run_yet() {
    let dir = temp_dir("unfinished");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("unfinished-check");
    let fail = Arc::new(AtomicBool::new(true));
    let flaky = fail.clone();
    let original = Workflow::builder("w")
        .step(function_step("a", |v, _| async move { Ok(v) }))
        .step(function_step("b", move |_, _| {
            let flaky = flaky.clone();
            async move {
                if flaky.load(Ordering::SeqCst) {
                    Err(StepError::Failed("down".into()))
                } else {
                    Ok(json!("b"))
                }
            }
        }))
        .build()
        .unwrap();
    original
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();

    // `a` completed, `b` failed; swap `b` for `c` before resuming.
    let changed = Workflow::builder("w")
        .step(function_step("a", |v, _| async move { Ok(v) }))
        .step(function_step("c", |_, _| async move { Ok(json!("c")) }))
        .build()
        .unwrap();
    let err = changed
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(err, CheckpointError::Mismatch(reason) if reason.contains("node 1")));

    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn a_child_that_cancels_itself_stops_its_siblings() {
    let wf = Workflow::builder("self_cancel")
        .parallel(
            "group",
            vec![
                boxed(function_step("waits", |_, ctx| async move {
                    ctx.cancel().cancelled().await;
                    Err(StepError::Cancelled)
                })),
                boxed(function_step("gives_up", |_, _| async {
                    Err(StepError::Cancelled)
                })),
            ],
        )
        .build()
        .unwrap();

    let out = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        wf.run(json!(null), CancellationToken::new()),
    )
    .await
    .expect("the group ends instead of waiting for the sibling forever");
    assert_eq!(out.step("group"), Some(&StepOutcome::Cancelled));
}

#[tokio::test]
async fn a_child_error_after_the_run_was_cancelled_is_not_a_failure() {
    let token = CancellationToken::new();
    let trigger = token.clone();
    let wf = Workflow::builder("late_error")
        .parallel(
            "group",
            vec![boxed(function_step("errors", move |_, _| {
                let trigger = trigger.clone();
                async move {
                    trigger.cancel();
                    Err(StepError::Failed("unrelated".into()))
                }
            }))],
        )
        .build()
        .unwrap();

    let out = wf.run(json!(null), token).await;
    assert_eq!(out.step("group"), Some(&StepOutcome::Cancelled));
}

#[tokio::test]
async fn the_documented_box_new_form_compiles_for_groups_and_branches() {
    let wf = Workflow::builder("documented")
        .parallel(
            "checks",
            vec![
                Box::new(function_step("stock", |_, _| async { Ok(json!(true)) })),
                Box::new(function_step("address", |_, _| async { Ok(json!(true)) })),
            ],
        )
        .branch(
            "route",
            |_| Some("auto".into()),
            vec![Box::new(function_step("auto", |v, _| async move { Ok(v) }))],
        )
        .build()
        .unwrap();
    let out = wf.run(json!(null), CancellationToken::new()).await;
    assert!(out.is_completed());
}
