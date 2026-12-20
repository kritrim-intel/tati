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
    assert_eq!(out.step("first"), Some(&StepOutcome::Cancelled));
    assert_eq!(out.step("second"), Some(&StepOutcome::NotRun));
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    let resumed = wf
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await;
    assert!(matches!(resumed, Err(CheckpointError::Cancelled)));
    assert_eq!(calls.load(Ordering::SeqCst), 0);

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

#[tokio::test]
async fn retry_exposes_incrementing_attempt_and_stable_node_key() {
    let dir = temp_dir("durable-attempt");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("attempt-run");
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = seen.clone();
    let wf = Workflow::builder("w")
        .step(function_step("node", move |input, ctx| {
            let captured = captured.clone();
            async move {
                let mut seen = captured.lock().unwrap();
                seen.push((
                    ctx.run_id().map(ToString::to_string),
                    ctx.attempt(),
                    ctx.idempotency_key().map(str::to_owned),
                ));
                if seen.len() == 1 {
                    Err(StepError::Failed("retry".into()))
                } else {
                    Ok(input)
                }
            }
        }))
        .build()
        .unwrap();
    wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec![
            (
                Some("attempt-run".into()),
                Some(1),
                Some("attempt-run/node".into())
            ),
            (
                Some("attempt-run".into()),
                Some(2),
                Some("attempt-run/node".into())
            )
        ]
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn competing_runner_is_busy_while_first_is_executing() {
    let dir = temp_dir("durable-busy");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("busy");
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let wf = Workflow::builder("w")
        .step(function_step("node", {
            let started = started.clone();
            let release = release.clone();
            move |input, _| {
                let started = started.clone();
                let release = release.clone();
                async move {
                    started.notify_one();
                    release.notified().await;
                    Ok(input)
                }
            }
        }))
        .build()
        .unwrap();
    let first = wf.run_resumable(&run, &store, json!(1), CancellationToken::new());
    tokio::pin!(first);
    tokio::select! { _ = &mut first => panic!("first run ended early"), _ = started.notified() => {} }
    assert!(matches!(
        wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
            .await,
        Err(CheckpointError::Busy)
    ));
    release.notify_one();
    first.await.unwrap();
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn inspection_shows_running_node_and_attempt() {
    let dir = temp_dir("durable-inspect");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("inspect");
    let started = Arc::new(tokio::sync::Notify::new());
    let wf = Workflow::builder("w")
        .step(function_step("node", {
            let started = started.clone();
            move |_, _| {
                let started = started.clone();
                async move {
                    started.notify_one();
                    std::future::pending::<Result<Value, StepError>>().await
                }
            }
        }))
        .build()
        .unwrap();
    let first = wf.run_resumable(&run, &store, json!(1), CancellationToken::new());
    tokio::pin!(first);
    tokio::select! { _ = &mut first => panic!("run ended early"), _ = started.notified() => {} }
    let inspection = store.inspect(&run).await.unwrap().unwrap();
    assert_eq!(inspection.status, tati::workflow::CheckpointStatus::Running);
    assert_eq!(inspection.next_node.as_deref(), Some("node"));
    assert_eq!(inspection.attempts, vec![1]);
}

#[tokio::test]
async fn cancelled_run_is_not_implicitly_restarted() {
    let dir = temp_dir("durable-cancel");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("cancel");
    let calls = Arc::new(AtomicUsize::new(0));
    let wf = Workflow::builder("w")
        .step(counted_add("node", 1, calls.clone()))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    cancel.cancel();
    wf.run_resumable(&run, &store, json!(1), cancel)
        .await
        .unwrap();
    assert!(matches!(
        wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
            .await,
        Err(CheckpointError::Cancelled)
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn changing_workflow_version_refuses_resume() {
    let dir = temp_dir("durable-version");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("version");
    let first = Workflow::builder("w")
        .version("one")
        .step(function_step("n", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    first
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    let changed = Workflow::builder("w")
        .version("two")
        .step(function_step("n", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    assert!(matches!(
        changed
            .run_resumable(&run, &store, json!(1), CancellationToken::new())
            .await,
        Err(CheckpointError::Mismatch(_))
    ));
}

#[tokio::test]
async fn stale_checkpoint_write_is_rejected() {
    let dir = temp_dir("durable-stale");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("stale");
    let initial = tati::workflow::Checkpoint::new("w", json!(1), vec!["n".into()]);
    store.save(&run, &initial).await.unwrap();
    let saved = store.load(&run).await.unwrap().unwrap();
    store.save(&run, &saved).await.unwrap();
    assert!(matches!(
        store.save(&run, &saved).await,
        Err(CheckpointError::StaleRevision { .. })
    ));
}

#[tokio::test]
async fn cancellation_is_recorded_even_when_step_ignores_token() {
    let dir = temp_dir("durable-cancel-hung");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("hung");
    let started = Arc::new(tokio::sync::Notify::new());
    let wf = Workflow::builder("w")
        .step(function_step("n", {
            let started = started.clone();
            move |_, _| {
                let started = started.clone();
                async move {
                    started.notify_one();
                    std::future::pending::<Result<Value, StepError>>().await
                }
            }
        }))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let future = wf.run_resumable(&run, &store, json!(1), cancel.clone());
    tokio::pin!(future);
    tokio::select! { _ = &mut future => panic!("run ended early"), _ = started.notified() => {} }
    cancel.cancel();
    tokio::time::timeout(std::time::Duration::from_secs(2), &mut future)
        .await
        .expect("cancel must finish")
        .unwrap();
    assert_eq!(
        store.inspect(&run).await.unwrap().unwrap().status,
        tati::workflow::CheckpointStatus::Cancelled
    );
}

#[tokio::test]
async fn changing_children_of_a_parallel_node_refuses_resume() {
    let dir = temp_dir("durable-structure");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("structure");
    let first = Workflow::builder("w")
        .parallel(
            "p",
            vec![boxed(function_step("a", |v, _| async move { Ok(v) }))],
        )
        .build()
        .unwrap();
    first
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    let changed = Workflow::builder("w")
        .parallel(
            "p",
            vec![boxed(function_step("b", |v, _| async move { Ok(v) }))],
        )
        .build()
        .unwrap();
    assert!(matches!(
        changed
            .run_resumable(&run, &store, json!(1), CancellationToken::new())
            .await,
        Err(CheckpointError::Mismatch(_))
    ));
}

#[tokio::test]
async fn unsupported_and_inconsistent_checkpoints_are_refused_on_load() {
    let dir = temp_dir("durable-corrupt");
    std::fs::create_dir_all(&dir).unwrap();
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("corrupt");
    std::fs::write(
        dir.join("corrupt.json"),
        r#"{"version":99,"workflow":"w","input":null,"nodes":["n"],"completed":[]}"#,
    )
    .unwrap();
    assert!(matches!(
        store.load(&run).await,
        Err(CheckpointError::UnsupportedVersion(99))
    ));
    std::fs::write(dir.join("corrupt.json"), r#"{"version":1,"workflow":"w","input":null,"nodes":["n"],"completed":[],"attempts":[1,2],"status":"Running"}"#).unwrap();
    assert!(matches!(
        store.load(&run).await,
        Err(CheckpointError::Corrupt(_))
    ));
}

#[tokio::test]
async fn process_claim_worker() {
    let Some(dir) = std::env::var_os("TATI_WORKFLOW_TEST_WORKER") else {
        return;
    };
    let store = FileCheckpointStore::new(PathBuf::from(&dir));
    let wf = Workflow::builder("w")
        .step(function_step("n", move |_, _| {
            let dir = PathBuf::from(&dir);
            async move {
                std::fs::write(dir.join("started"), b"yes").unwrap();
                std::future::pending::<Result<Value, StepError>>().await
            }
        }))
        .build()
        .unwrap();
    wf.run_resumable(
        &run_id("process"),
        &store,
        json!(1),
        CancellationToken::new(),
    )
    .await
    .unwrap();
}

#[tokio::test]
async fn crashed_process_releases_claim_and_retries_with_same_key() {
    let dir = temp_dir("durable-process");
    std::fs::create_dir_all(&dir).unwrap();
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "process_claim_worker", "--nocapture"])
        .env("TATI_WORKFLOW_TEST_WORKER", &dir)
        .spawn()
        .unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !dir.join("started").exists() && std::time::Instant::now() < deadline {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert!(dir.join("started").exists());
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("process");
    let wf = Workflow::builder("w")
        .step(function_step("n", |input, ctx| async move {
            assert_eq!(ctx.run_id().unwrap().as_str(), "process");
            assert_eq!(ctx.attempt(), Some(2));
            assert_eq!(ctx.idempotency_key(), Some("process/n"));
            Ok(input)
        }))
        .build()
        .unwrap();
    assert!(matches!(
        wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
            .await,
        Err(CheckpointError::Busy)
    ));
    child.kill().unwrap();
    child.wait().unwrap();
    assert!(
        wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
            .await
            .unwrap()
            .is_completed()
    );
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn inspection_distinguishes_failed_from_in_flight() {
    let dir = temp_dir("durable-failed");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("failed");
    let wf = Workflow::builder("w")
        .step(function_step("n", |_, _| async {
            Err(StepError::Failed("error".into()))
        }))
        .build()
        .unwrap();
    wf.run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        store.inspect(&run).await.unwrap().unwrap().status,
        tati::workflow::CheckpointStatus::Failed
    );
}

#[tokio::test]
async fn legacy_checkpoint_loads_and_preserves_completed_work() {
    let dir = temp_dir("durable-legacy");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("legacy.json"), r#"{"version":1,"workflow":"w","input":1,"nodes":["a","b"],"completed":[{"name":"a","output":2}]}"#).unwrap();
    let store = FileCheckpointStore::new(&dir);
    assert_eq!(
        store
            .inspect(&run_id("legacy"))
            .await
            .unwrap()
            .unwrap()
            .attempts,
        vec![0, 0]
    );
    let calls = Arc::new(AtomicUsize::new(0));
    let wf = Workflow::builder("w")
        .step(counted_add("a", 1, calls.clone()))
        .step(counted_add("b", 1, calls.clone()))
        .build()
        .unwrap();
    let outcome = wf
        .run_resumable(
            &run_id("legacy"),
            &store,
            json!(1),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(outcome.value(), Some(&json!(3)));
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn unrelated_run_ids_do_not_share_lock_files() {
    let dir = temp_dir("durable-lock-names");
    let store = FileCheckpointStore::new(&dir);
    let _claim = store.claim(&run_id("a.write")).await.unwrap();
    let checkpoint = tati::workflow::Checkpoint::new("w", json!(1), vec!["n".into()]);
    tokio::time::timeout(
        std::time::Duration::from_secs(2),
        store.save(&run_id("a"), &checkpoint),
    )
    .await
    .expect("unrelated save must not block")
    .unwrap();
}

#[tokio::test]
async fn parallel_children_have_distinct_stable_keys() {
    let dir = temp_dir("durable-child-keys");
    let store = FileCheckpointStore::new(&dir);
    let keys = Arc::new(std::sync::Mutex::new(Vec::new()));
    let make = |name| {
        let keys = keys.clone();
        boxed(function_step(name, move |v, ctx| {
            let keys = keys.clone();
            async move {
                keys.lock()
                    .unwrap()
                    .push(ctx.idempotency_key().unwrap().to_owned());
                Ok(v)
            }
        }))
    };
    let wf = Workflow::builder("w")
        .parallel("group", vec![make("a"), make("b")])
        .build()
        .unwrap();
    wf.run_resumable(&run_id("run"), &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    let mut keys = keys.lock().unwrap().clone();
    keys.sort();
    assert_eq!(keys, vec!["run/group/a", "run/group/b"]);
}

#[tokio::test]
async fn cancelled_running_step_emits_finish_event() {
    use tati::workflow::{StepStatus, WorkflowEventKind};
    let dir = temp_dir("durable-finish-event");
    let store = FileCheckpointStore::new(&dir);
    let started = Arc::new(tokio::sync::Notify::new());
    let events = Arc::new(std::sync::Mutex::new(Vec::new()));
    let wf = Workflow::builder("w")
        .observer({
            let events = events.clone();
            move |event| {
                if let WorkflowEventKind::StepFinished(status) = event.kind {
                    events.lock().unwrap().push(status);
                }
            }
        })
        .step(function_step("n", {
            let started = started.clone();
            move |_, _| {
                let started = started.clone();
                async move {
                    started.notify_one();
                    std::future::pending::<Result<Value, StepError>>().await
                }
            }
        }))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let run = run_id("event");
    let future = wf.run_resumable(&run, &store, json!(1), cancel.clone());
    tokio::pin!(future);
    tokio::select! { _ = &mut future => panic!("ended"), _ = started.notified() => {} }
    cancel.cancel();
    future.await.unwrap();
    assert_eq!(*events.lock().unwrap(), vec![StepStatus::Cancelled]);
}

#[tokio::test]
async fn cancellation_takes_precedence_over_a_step_error() {
    let dir = temp_dir("durable-cancel-error");
    let store = FileCheckpointStore::new(&dir);
    let cancel = CancellationToken::new();
    let token = cancel.clone();
    let statuses = Arc::new(std::sync::Mutex::new(Vec::new()));
    let wf = Workflow::builder("w")
        .observer({
            let statuses = statuses.clone();
            move |event| {
                if let tati::workflow::WorkflowEventKind::StepFinished(status) = event.kind {
                    statuses.lock().unwrap().push(status);
                }
            }
        })
        .step(function_step("n", move |_, _| {
            let token = token.clone();
            async move {
                token.cancel();
                Err(StepError::Failed("late error".into()))
            }
        }))
        .build()
        .unwrap();
    let outcome = wf
        .run_resumable(&run_id("cancel-error"), &store, json!(1), cancel)
        .await
        .unwrap();
    assert_eq!(outcome.step("n"), Some(&StepOutcome::Cancelled));
    assert_eq!(
        *statuses.lock().unwrap(),
        vec![tati::workflow::StepStatus::Cancelled]
    );
}

#[tokio::test]
async fn escaped_key_segments_do_not_collide() {
    let dir = temp_dir("durable-key-escaping");
    let store = FileCheckpointStore::new(&dir);
    let keys = Arc::new(std::sync::Mutex::new(Vec::new()));
    let make = |name| {
        let keys = keys.clone();
        boxed(function_step(name, move |v, ctx| {
            let keys = keys.clone();
            async move {
                keys.lock()
                    .unwrap()
                    .push(ctx.idempotency_key().unwrap().to_owned());
                Ok(v)
            }
        }))
    };
    let wf = Workflow::builder("w")
        .step(function_step("a/b", {
            let keys = keys.clone();
            move |v, ctx| {
                let keys = keys.clone();
                async move {
                    keys.lock()
                        .unwrap()
                        .push(ctx.idempotency_key().unwrap().to_owned());
                    Ok(v)
                }
            }
        }))
        .parallel("a", vec![make("b")])
        .build()
        .unwrap();
    wf.run_resumable(&run_id("run"), &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(*keys.lock().unwrap(), vec!["run/a%2Fb", "run/a/b"]);
}

#[tokio::test]
async fn cancelled_parallel_sibling_does_not_mask_failure() {
    let dir = temp_dir("parallel-failure-after-cancel");
    let store = FileCheckpointStore::new(&dir);
    let wf = Workflow::builder("w")
        .parallel(
            "group",
            vec![
                boxed(function_step("fail", |_, ctx| async move {
                    ctx.cancel().cancelled().await;
                    Err(StepError::Failed("failure".into()))
                })),
                boxed(function_step("cancel", |_, _| async {
                    Err(StepError::Cancelled)
                })),
            ],
        )
        .build()
        .unwrap();
    let outcome = wf
        .run_resumable(
            &run_id("parallel"),
            &store,
            json!(1),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(
        outcome.step("group"),
        Some(StepOutcome::Failed(_))
    ));
}

#[tokio::test]
async fn dropping_a_running_future_closes_observer_event() {
    use tati::workflow::{StepStatus, WorkflowEventKind};
    let events = Arc::new(std::sync::Mutex::new(Vec::new()));
    let wf = Workflow::builder("w")
        .observer({
            let events = events.clone();
            move |event| {
                if let WorkflowEventKind::StepFinished(status) = event.kind {
                    events.lock().unwrap().push(status);
                }
            }
        })
        .step(function_step("n", |_, _| async {
            std::future::pending::<Result<Value, StepError>>().await
        }))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    {
        let future = wf.run(json!(1), cancel);
        tokio::pin!(future);
        tokio::select! { _ = &mut future => panic!("ended"), _ = tokio::task::yield_now() => {} }
    }
    assert_eq!(*events.lock().unwrap(), vec![StepStatus::Cancelled]);
}

#[tokio::test]
async fn completed_legacy_checkpoint_is_migrated() {
    let dir = temp_dir("legacy-complete");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("legacy.json"), r#"{"version":1,"workflow":"w","input":1,"nodes":["n"],"completed":[{"name":"n","output":2}]}"#).unwrap();
    let store = FileCheckpointStore::new(&dir);
    let wf = Workflow::builder("w")
        .step(function_step("n", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    wf.run_resumable(
        &run_id("legacy"),
        &store,
        json!(1),
        CancellationToken::new(),
    )
    .await
    .unwrap();
    assert_eq!(
        store.load(&run_id("legacy")).await.unwrap().unwrap().status,
        tati::workflow::CheckpointStatus::Completed
    );
}

#[tokio::test]
async fn new_checkpoint_without_structure_cannot_resume() {
    let dir = temp_dir("new-missing-structure");
    let store = FileCheckpointStore::new(&dir);
    let checkpoint = tati::workflow::Checkpoint::new("w", json!(1), vec!["n".into()]);
    store.save(&run_id("new"), &checkpoint).await.unwrap();
    let wf = Workflow::builder("w")
        .step(function_step("n", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    assert!(matches!(
        wf.run_resumable(&run_id("new"), &store, json!(1), CancellationToken::new())
            .await,
        Err(tati::workflow::CheckpointError::Mismatch(_))
    ));
}

#[tokio::test]
async fn modern_checkpoint_missing_structure_is_corrupt() {
    let dir = temp_dir("modern-missing-structure");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("bad.json"), r#"{"version":1,"revision":1,"workflow":"w","input":1,"nodes":["n"],"completed":[],"status":"Ready"}"#).unwrap();
    let store = FileCheckpointStore::new(&dir);
    assert!(matches!(
        store.load(&run_id("bad")).await,
        Err(tati::workflow::CheckpointError::Corrupt(_))
    ));
}

#[tokio::test]
async fn checkpoint_validation_preserves_a_valid_precreated_record() {
    let dir = temp_dir("precreated");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("precreated");
    let workflow = Workflow::builder("w")
        .version("1")
        .step(function_step("a", |value, _| async move { Ok(value) }))
        .build()
        .unwrap();
    let mut record = workflow.new_checkpoint(json!(1));
    store.save(&run, &record).await.unwrap();
    record.revision = 1;

    record.legacy_structure = true;
    assert!(matches!(
        store.save(&run, &record).await,
        Err(CheckpointError::Corrupt(_))
    ));
    record.legacy_structure = false;
    record.structure = Some(vec![vec!["step".into(), "wrong".into()]]);
    assert!(matches!(
        store.save(&run, &record).await,
        Err(CheckpointError::Corrupt(_))
    ));

    let outcome = workflow
        .run_resumable(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(outcome.value(), Some(&json!(1)));

    std::fs::write(dir.join("future.json"), br#"{"version":99,"revision":1}"#).unwrap();
    assert!(matches!(
        store.load(&run_id("future")).await,
        Err(CheckpointError::UnsupportedVersion(99))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn timed_out_step_is_not_checkpointed_and_legacy_work_remains_complete() {
    use std::time::Duration;
    use tati::workflow::CheckpointStatus;

    let dir = temp_dir("timed-legacy");
    let store = FileCheckpointStore::new(&dir);
    let run = run_id("timed");
    std::fs::create_dir_all(&dir).unwrap();
    // A version-one file predating revisions, attempts and structure metadata.
    let legacy = json!({
        "version": 1, "workflow": "timed", "input": 1, "nodes": ["first", "slow"],
        "completed": [{"name": "first", "output": 2}]
    });
    std::fs::write(dir.join("timed.json"), legacy.to_string()).unwrap();

    let workflow = Workflow::builder("timed")
        .step(function_step("first", |_, _| async {
            panic!("saved step reran")
        }))
        .step(function_step("slow", |_, _| std::future::pending()))
        .step_timeout(Duration::from_millis(20))
        .build()
        .unwrap();
    let result = workflow
        .run_resumable_measured(&run, &store, json!(1), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        result.outcome.step("first"),
        Some(&StepOutcome::Completed(json!(2)))
    );
    assert_eq!(
        result.outcome.step("slow"),
        Some(&StepOutcome::Failed(StepError::TimedOut))
    );
    assert!(result.usage_incomplete);
    assert!(result.elapsed >= Duration::from_millis(20));
    let checkpoint = store.load(&run).await.unwrap().unwrap();
    assert_eq!(checkpoint.status, CheckpointStatus::Failed);
    assert_eq!(checkpoint.completed.len(), 1);
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn expired_deadline_refuses_to_dispatch() {
    let workflow = Workflow::builder("expired")
        .deadline(std::time::UNIX_EPOCH)
        .step(function_step("work", |_, _| async {
            panic!("past deadline")
        }))
        .build()
        .unwrap();
    let result = workflow
        .run_measured(json!(null), CancellationToken::new())
        .await;
    assert_eq!(
        result.outcome.step("work"),
        Some(&StepOutcome::Failed(StepError::TimedOut))
    );
    assert!(result.usage_incomplete);
}

#[tokio::test]
async fn expired_deadline_refuses_to_call_branch_selector() {
    let workflow = Workflow::builder("expired")
        .deadline(std::time::UNIX_EPOCH)
        .branch(
            "choose",
            |_| panic!("selector ran after the deadline"),
            vec![boxed(function_step("work", |input, _| async { Ok(input) }))],
        )
        .build()
        .unwrap();
    let result = workflow.run(json!(null), CancellationToken::new()).await;
    assert_eq!(
        result.step("choose"),
        Some(&StepOutcome::Failed(StepError::TimedOut))
    );
}

#[tokio::test]
async fn expired_timer_wins_over_a_step_that_becomes_ready_late() {
    use std::{task::Poll, time::Duration};

    let polled_again = Arc::new(AtomicBool::new(false));
    let workflow = Workflow::builder("timer-first")
        .step_timeout(Duration::from_millis(20))
        .step(function_step("late", {
            let polled_again = polled_again.clone();
            move |_, _| {
                let polled_again = polled_again.clone();
                let mut first_poll = true;
                std::future::poll_fn(move |cx| {
                    if std::mem::take(&mut first_poll) {
                        // Model an executor stall: the next poll sees both futures ready.
                        std::thread::sleep(Duration::from_millis(30));
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    } else {
                        polled_again.store(true, Ordering::SeqCst);
                        Poll::Ready(Ok(json!(1)))
                    }
                })
            }
        }))
        .build()
        .unwrap();
    let result = workflow.run(json!(null), CancellationToken::new()).await;
    assert_eq!(
        result.step("late"),
        Some(&StepOutcome::Failed(StepError::TimedOut))
    );
    assert!(!polled_again.load(Ordering::SeqCst));
}

#[tokio::test]
async fn bounded_group_runs_up_to_two_steps_and_preserves_every_result() {
    use std::num::NonZeroUsize;

    let active = Arc::new(AtomicUsize::new(0));
    let maximum = Arc::new(AtomicUsize::new(0));
    let pairs = Arc::new(tokio::sync::Barrier::new(2));
    let steps = ["a", "b", "c", "d"].map(|name| {
        let active = active.clone();
        let maximum = maximum.clone();
        let pairs = pairs.clone();
        boxed(function_step(name, move |_, _| {
            let active = active.clone();
            let maximum = maximum.clone();
            let pairs = pairs.clone();
            async move {
                let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                maximum.fetch_max(count, Ordering::SeqCst);
                pairs.wait().await;
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(json!(name))
            }
        }))
    });
    let workflow = Workflow::builder("bounded")
        .parallel("group", steps.into())
        .parallel_limit(NonZeroUsize::new(2).unwrap())
        .build()
        .unwrap();
    let result = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        workflow.run(json!(null), CancellationToken::new()),
    )
    .await
    .unwrap();
    assert_eq!(maximum.load(Ordering::SeqCst), 2);
    assert_eq!(
        result.value(),
        Some(&json!({"a":"a", "b":"b", "c":"c", "d":"d"}))
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn checkpoint_conformance_checks_file_store_and_rejects_nonexclusive_claims() {
    use tati::workflow::{
        Checkpoint, CheckpointClaim, CheckpointConformanceError, check_checkpoint_store,
    };

    struct Broken(FileCheckpointStore);
    struct Unlocked;
    impl CheckpointClaim for Unlocked {}
    #[async_trait::async_trait]
    impl CheckpointStore for Broken {
        async fn claim(&self, _: &RunId) -> Result<Box<dyn CheckpointClaim>, CheckpointError> {
            Ok(Box::new(Unlocked))
        }
        async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError> {
            self.0.load(run).await
        }
        async fn save(&self, run: &RunId, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
            self.0.save(run, checkpoint).await
        }
    }

    let dir = temp_dir("conformance");
    let store = FileCheckpointStore::new(&dir);
    check_checkpoint_store(Arc::new(store.clone()), &run_id("correct"))
        .await
        .unwrap();
    let error = check_checkpoint_store(Arc::new(Broken(store)), &run_id("broken"))
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        CheckpointConformanceError::Contract("a second claim must return Busy")
    ));
    let _ = std::fs::remove_dir_all(dir);
}

#[tokio::test]
async fn durable_agents_report_usage_to_the_workflow_budget() {
    use tati::{
        agent::Agent,
        message::Usage,
        model::FinishReason,
        runtime::RunLimits,
        session::FileSessionStore,
        testing::{MockModel, Turn},
        workflow::AgentStep,
    };

    let dir = temp_dir("durable-budget");
    let store = FileCheckpointStore::new(dir.join("workflows"));
    let sessions = Arc::new(FileSessionStore::new(dir.join("sessions")));
    let spend = Usage {
        input_tokens: 4,
        output_tokens: 3,
        cached_tokens: 1,
    };
    let first = Arc::new(MockModel::new([Turn::text("spent").with_usage(spend)]));
    let blocked = Arc::new(MockModel::new([Turn::text("unexpected")]));
    let build = |model: Arc<MockModel>, name| {
        let agent = Agent::builder(name, model)
            .instructions("Answer briefly.")
            .build()
            .unwrap();
        AgentStep::new(name, Arc::new(agent)).durable(sessions.clone())
    };
    let workflow = Workflow::builder("budget")
        .step(build(first.clone(), "spend"))
        .step(build(blocked.clone(), "blocked"))
        .token_limits(RunLimits::default().output_tokens(3))
        .build()
        .unwrap();
    let result = workflow
        .run_resumable_measured(
            &run_id("budget"),
            &store,
            json!("same input"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(result.usage, spend);
    assert!(!result.usage_incomplete);
    assert_eq!(
        result.outcome.step("blocked"),
        Some(&StepOutcome::Failed(StepError::Incomplete(
            FinishReason::TokenLimit
        )))
    );
    assert_eq!((first.call_count(), blocked.call_count()), (1, 0));
    let _ = std::fs::remove_dir_all(dir);
}
