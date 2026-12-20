//! Orchestration recovery spike using the public workflow and session APIs.

use std::{
    path::{Path, PathBuf},
    process::{Child, Command},
    sync::Arc,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::json;
use tati::{
    agent::Agent,
    message::ToolCall,
    session::{FileSessionStore, ToolRecovery},
    testing::{MockModel, Turn},
    tool::{FunctionTool, ToolOutput},
    workflow::{
        AgentStep, CheckpointError, CheckpointStatus, CheckpointStore, FileCheckpointStore, RunId,
        StepError, StepOutcome, Workflow, function_step,
    },
};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Args {}

struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("tati-nested-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Worker(Child);

impl Worker {
    fn spawn(test: &str, variable: &str, dir: &Path) -> Self {
        Self(
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test])
                .env(variable, dir)
                .spawn()
                .unwrap(),
        )
    }

    async fn kill_at(mut self, marker: &Path) {
        tokio::time::timeout(Duration::from_secs(10), async {
            while !marker.exists() {
                assert!(self.0.try_wait().unwrap().is_none(), "worker exited early");
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("worker must reach its crash boundary");
        self.0.kill().unwrap();
        assert!(!self.0.wait().unwrap().success());
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn root_id() -> RunId {
    RunId::new("root").unwrap()
}

fn derive_run_id(ctx: &tati::workflow::StepContext) -> Result<RunId, StepError> {
    let run = ctx.run_id().unwrap();
    RunId::new(format!("{}.{}", run.as_str(), ctx.step()))
        .map_err(|error| StepError::Failed(error.to_string()))
}

fn child_id() -> RunId {
    RunId::new("root.nested").unwrap()
}

// Test-only composition seam. The caller supplies the same child definition on resume,
// optionally binding answers or recovery decisions to an AgentStep.
fn parent(child: Workflow, store: FileCheckpointStore) -> Workflow {
    let child = Arc::new(child);
    let store = Arc::new(store);
    Workflow::builder("parent")
        .step(function_step("nested", move |input, ctx| {
            let child = child.clone();
            let store = store.clone();
            async move {
                let derived = derive_run_id(&ctx)?;
                let outcome = child
                    .run_resumable(&derived, &*store, input, ctx.cancel().child_token())
                    .await
                    .map_err(|error| StepError::Failed(error.to_string()))?;
                match outcome.steps.iter().find_map(|step| match &step.outcome {
                    StepOutcome::Failed(error) => Some(error.clone()),
                    StepOutcome::Paused(questions) => Some(StepError::Paused(questions.clone())),
                    StepOutcome::Cancelled => Some(StepError::Cancelled),
                    _ => None,
                }) {
                    Some(error) => Err(error),
                    None => outcome
                        .value()
                        .cloned()
                        .ok_or_else(|| StepError::Failed("missing child result".into())),
                }
            }
        }))
        .build()
        .unwrap()
}

fn crash_workflow(dir: &Path, worker: bool) -> Workflow {
    let completed = dir.join("completed");
    let started = dir.join("started");
    Workflow::builder("child")
        .step(function_step("completed", move |input, _| {
            let completed = completed.clone();
            async move {
                std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(completed)
                    .expect("completed child must run exactly once");
                Ok(input)
            }
        }))
        .step(function_step("interrupted", move |input, ctx| {
            let started = started.clone();
            async move {
                let key = ctx.idempotency_key().unwrap();
                assert_eq!(ctx.run_id(), Some(&child_id()));
                if worker {
                    assert_eq!(ctx.attempt(), Some(1));
                    let staging = started.with_extension("tmp");
                    std::fs::write(&staging, key).unwrap();
                    std::fs::rename(staging, started).unwrap();
                    std::future::pending::<()>().await;
                } else {
                    assert_eq!(ctx.attempt(), Some(2));
                    assert_eq!(key, std::fs::read_to_string(started).unwrap());
                }
                Ok(input)
            }
        }))
        .build()
        .unwrap()
}

#[tokio::test]
async fn nested_worker() {
    let Some(dir) = std::env::var_os("TATI_NESTED_RECOVERY_WORKER") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let store = FileCheckpointStore::new(&dir);
    parent(crash_workflow(&dir, true), store.clone())
        .run_resumable(&root_id(), &store, json!(7), CancellationToken::new())
        .await
        .unwrap();
}

#[tokio::test]
async fn nested_process_crash_retries_only_the_interrupted_child() {
    let scratch = Scratch::new("kill");
    let dir = &scratch.0;
    let started = dir.join("started");
    Worker::spawn("nested_worker", "TATI_NESTED_RECOVERY_WORKER", dir)
        .kill_at(&started)
        .await;

    let store = FileCheckpointStore::new(dir);
    let child = crash_workflow(dir, false);
    assert!(matches!(
        child
            .run_resumable(&child_id(), &store, json!(8), CancellationToken::new())
            .await,
        Err(CheckpointError::Mismatch(_))
    ));
    let result = parent(child, store.clone())
        .run_resumable(&root_id(), &store, json!(7), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(result.value(), Some(&json!(7)), "{result:?}");
}

#[tokio::test]
async fn nested_durable_pause_resumes_and_completed_child_reuses_output() {
    let scratch = Scratch::new("pause");
    let dir = &scratch.0;
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("call", "confirm", json!({}))]),
        Turn::text("confirmed"),
    ]));
    let agent = Arc::new(
        Agent::builder("approval", model.clone())
            .instructions("Follow the task.")
            .tool(FunctionTool::new(
                "confirm",
                "Ask a question.",
                |_: Args, ctx| async move {
                    let answer = ctx.interrupt("confirm", "Proceed?")?;
                    Ok(ToolOutput::new(answer.to_string()))
                },
            ))
            .build()
            .unwrap(),
    );
    let build_child = |answers| {
        let step = AgentStep::new("approval", agent.clone())
            .durable(Arc::new(FileSessionStore::new(dir.join("sessions"))));
        let step = match answers {
            Some(answers) => step.with_answers(answers),
            None => step,
        };
        Workflow::builder("child").step(step).build().unwrap()
    };
    let open = || FileCheckpointStore::new(dir);
    let store = open();
    let input = json!("review");
    let paused = parent(build_child(None), open())
        .run_resumable(&root_id(), &store, input.clone(), CancellationToken::new())
        .await
        .unwrap();
    let Some(StepOutcome::Paused(questions)) = paused.step("nested") else {
        panic!("{paused:?}");
    };
    assert_eq!(questions.len(), 1);
    assert_eq!(questions[0].question, "confirm");
    for id in [root_id(), child_id()] {
        assert_eq!(
            store.inspect(&id).await.unwrap().unwrap().status,
            CheckpointStatus::Paused
        );
    }

    for (workflow, id) in [
        (parent(build_child(None), open()), root_id()),
        (build_child(None), child_id()),
    ] {
        assert!(matches!(
            workflow
                .run_resumable(&id, &store, json!("changed"), CancellationToken::new())
                .await,
            Err(CheckpointError::Mismatch(_))
        ));
        assert_eq!(
            store.inspect(&id).await.unwrap().unwrap().status,
            CheckpointStatus::Paused
        );
    }
    assert_eq!(model.call_count(), 1);
    let result = parent(
        build_child(Some(vec![(questions[0].id.clone(), json!(true))])),
        open(),
    )
    .run_resumable(&root_id(), &open(), input.clone(), CancellationToken::new())
    .await
    .unwrap();
    assert_eq!(result.value(), Some(&json!("confirmed")), "{result:?}");
    let calls = model.call_count();
    assert_eq!(calls, 2);
    // A fresh workflow store forces AgentStep to recover from its completed session
    // journal instead of returning the child workflow's cached output.
    let replayed = build_child(None)
        .run_resumable(
            &child_id(),
            &FileCheckpointStore::new(dir.join("replay")),
            input,
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(replayed.value(), result.value());
    assert_eq!(model.call_count(), calls);
}

#[tokio::test]
async fn inline_nested_cancellation_leaves_the_child_in_flight() {
    let scratch = Scratch::new("inline-cancel");
    let store = FileCheckpointStore::new(&scratch.0);
    let cancel = CancellationToken::new();
    let child = Workflow::builder("child")
        .step(function_step("worker", {
            let cancel = cancel.clone();
            move |_, _| {
                let cancel = cancel.clone();
                async move {
                    cancel.cancel();
                    std::future::pending().await
                }
            }
        }))
        .build()
        .unwrap();
    let result = tokio::time::timeout(Duration::from_secs(5), async {
        parent(child, store.clone())
            .run_resumable(&root_id(), &store, json!(null), cancel)
            .await
    })
    .await
    .unwrap()
    .unwrap();
    assert_eq!(result.step("nested"), Some(&StepOutcome::Cancelled));
    assert_eq!(
        store.inspect(&child_id()).await.unwrap().unwrap().status,
        CheckpointStatus::Running
    );
}

#[tokio::test]
async fn nested_cancellation_reaches_the_child_and_is_persisted() {
    let scratch = Scratch::new("cancel");
    let store = FileCheckpointStore::new(&scratch.0);
    let entered = Arc::new(Notify::new());
    let child = Workflow::builder("child")
        .step(function_step("worker", {
            let entered = entered.clone();
            move |_, ctx| {
                let entered = entered.clone();
                async move {
                    entered.notify_one();
                    ctx.cancel().cancelled().await;
                    Err(StepError::Cancelled)
                }
            }
        }))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let child = Arc::new(child);
    let (send_worker, receive_worker) = tokio::sync::oneshot::channel();
    let send_worker = std::sync::Mutex::new(Some(send_worker));
    let workflow = Workflow::builder("parent")
        .step(function_step("nested", move |input, ctx| {
            let child_cancel = ctx.cancel().child_token();
            let derived = derive_run_id(&ctx).unwrap();
            let store = store.clone();
            let send_worker = send_worker.lock().unwrap().take().unwrap();
            let child = child.clone();
            async move {
                // A caller-owned worker can settle even after the parent drops its step future.
                let worker = tokio::spawn(async move {
                    child
                        .run_resumable(&derived, &store, input, child_cancel)
                        .await
                });
                send_worker.send(worker).unwrap();
                std::future::pending().await
            }
        }))
        .build()
        .unwrap();
    let store = FileCheckpointStore::new(&scratch.0);
    let run = root_id();
    let (result, child_result) = tokio::time::timeout(Duration::from_secs(5), async {
        let _cancel_on_timeout = cancel.clone().drop_guard();
        tokio::join!(
            workflow.run_resumable(&run, &store, json!(null), cancel.clone()),
            async {
                let worker = receive_worker.await.unwrap();
                entered.notified().await;
                cancel.cancel();
                worker.await.unwrap().unwrap()
            }
        )
    })
    .await
    .expect("child workflow must settle cancellation");
    assert_eq!(child_result.step("worker"), Some(&StepOutcome::Cancelled));
    assert_eq!(
        result.unwrap().step("nested"),
        Some(&StepOutcome::Cancelled)
    );
    for id in [root_id(), child_id()] {
        assert_eq!(
            store.inspect(&id).await.unwrap().unwrap().status,
            CheckpointStatus::Cancelled
        );
    }
}

fn tool_workflow(
    dir: &Path,
    worker: bool,
    model: Arc<MockModel>,
    recovery: std::collections::BTreeMap<String, ToolRecovery>,
) -> Workflow {
    let effect = dir.join("effect");
    let agent = Arc::new(
        Agent::builder("actor", model)
            .instructions("Follow the task.")
            .tool(FunctionTool::new(
                "effect",
                "Apply an effect.",
                move |_: Args, ctx| {
                    let effect = effect.clone();
                    async move {
                        let operation = ctx.operation_id().unwrap();
                        if worker {
                            let staging = effect.with_extension("tmp");
                            std::fs::write(&staging, operation).unwrap();
                            std::fs::rename(staging, &effect).unwrap();
                            std::future::pending::<()>().await;
                        }
                        assert_eq!(operation, std::fs::read_to_string(&effect).unwrap());
                        std::fs::write(effect.with_extension("retried"), operation).unwrap();
                        Ok(ToolOutput::new("applied"))
                    }
                },
            ))
            .build()
            .unwrap(),
    );
    Workflow::builder("child")
        .step(
            AgentStep::new("actor", agent)
                .durable(Arc::new(FileSessionStore::new(dir.join("sessions"))))
                .with_recovery(recovery),
        )
        .build()
        .unwrap()
}

#[tokio::test]
async fn uncertain_tool_worker() {
    let Some(dir) = std::env::var_os("TATI_NESTED_TOOL_WORKER") else {
        return;
    };
    let dir = PathBuf::from(dir);
    let store = FileCheckpointStore::new(&dir);
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "call",
        "effect",
        json!({}),
    )])]));
    parent(
        tool_workflow(&dir, true, model, Default::default()),
        store.clone(),
    )
    .run_resumable(&root_id(), &store, json!("act"), CancellationToken::new())
    .await
    .unwrap();
}

async fn recover_uncertain_tool(decision: ToolRecovery) {
    let scratch = Scratch::new("tool");
    let dir = &scratch.0;
    let effect = dir.join("effect");
    Worker::spawn("uncertain_tool_worker", "TATI_NESTED_TOOL_WORKER", dir)
        .kill_at(&effect)
        .await;

    let operation = std::fs::read_to_string(&effect).unwrap();
    let retried = effect.with_extension("retried");
    let model = Arc::new(MockModel::new([Turn::text("finished")]));
    let store = FileCheckpointStore::new(dir);
    let build = |recovery| {
        parent(
            tool_workflow(dir, false, model.clone(), recovery),
            store.clone(),
        )
    };
    let blocked = build(Default::default())
        .run_resumable(&root_id(), &store, json!("act"), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        blocked.step("nested"),
        Some(&StepOutcome::Failed(StepError::RecoveryRequired {
            operation: operation.clone()
        }))
    );
    assert_eq!(model.call_count(), 0);
    assert!(!retried.exists());
    let recovered = build([(operation.clone(), decision.clone())].into())
        .run_resumable(&root_id(), &store, json!("act"), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(recovered.value(), Some(&json!("finished")), "{recovered:?}");
    assert_eq!(model.call_count(), 1);
    match decision {
        ToolRecovery::Retry => assert_eq!(std::fs::read_to_string(retried).unwrap(), operation),
        ToolRecovery::Fail(_) => assert!(!retried.exists()),
    }
}

#[tokio::test]
async fn nested_uncertain_tool_can_be_retried_after_process_loss() {
    recover_uncertain_tool(ToolRecovery::Retry).await;
}

#[tokio::test]
async fn nested_uncertain_tool_can_be_failed_after_process_loss() {
    recover_uncertain_tool(ToolRecovery::Fail("external effect unknown".into())).await;
}
