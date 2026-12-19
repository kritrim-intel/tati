use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::json;
use tati::{
    Error,
    agent::{Agent, ContextBudget, ContextPolicy},
    message::{Message, ToolCall},
    model::FinishReason,
    session::{FileSessionStore, Session, SessionError, SessionId, SessionStore, ToolRecovery},
    testing::{MockModel, Turn},
    tool::{FunctionTool, ToolOutput},
    workflow::{
        AgentStep, CheckpointStatus, CheckpointStore, FileCheckpointStore, RunId, StepOutcome,
        Workflow,
    },
};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct Args {}

fn directory(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "tati-durable-{label}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ))
}

fn id(value: &str) -> SessionId {
    SessionId::new(value).unwrap()
}

async fn recover_parallel(retry: bool) {
    let dir = directory("parallel");
    let store = Arc::new(FileSessionStore::new(&dir));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            ToolCall::new("one", "complete", json!({})),
            ToolCall::new("two", "uncertain", json!({})),
        ]),
        Turn::text("done"),
    ]));
    let complete = Arc::new(AtomicUsize::new(0));
    let uncertain = Arc::new(Mutex::new(Vec::new()));
    let started = Arc::new(Notify::new());
    let agent = Arc::new(
        Agent::builder("example", model.clone())
            .instructions("Follow the task.")
            .context_policy(ContextPolicy::new(ContextBudget::new(4_096, 512)))
            .tool(FunctionTool::new("complete", "Complete a task.", {
                let count = complete.clone();
                move |_: Args, _| {
                    count.fetch_add(1, Ordering::SeqCst);
                    async { Ok(ToolOutput::new("saved sibling")) }
                }
            }))
            .tool(FunctionTool::new("uncertain", "Try an external effect.", {
                let calls = uncertain.clone();
                let started = started.clone();
                move |_: Args, ctx| {
                    let mut calls = calls.lock().unwrap();
                    calls.push(ctx.operation_id().unwrap().to_owned());
                    let first = calls.len() == 1;
                    let started = started.clone();
                    async move {
                        if first {
                            started.notify_one();
                            std::future::pending::<()>().await;
                        }
                        Ok(ToolOutput::new("retried"))
                    }
                }
            }))
            .build()
            .unwrap(),
    );
    let mut worker = tokio::spawn({
        let store = store.clone();
        let agent = agent.clone();
        async move {
            let mut session = Session::fresh(store, id("session"));
            for index in 0..8 {
                session.context_mut().messages.extend([
                    Message::user(format!("old item {index}: {}", "a".repeat(4_000))),
                    Message::assistant("noted"),
                ]);
            }
            session.save().await.unwrap();
            session
                .run_durable(&agent, &id("run"), "task", BTreeMap::new(), true)
                .await
        }
    });
    tokio::select! {
        result = &mut worker => panic!("worker ended before its intended crash: {result:?}"),
        result = tokio::time::timeout(Duration::from_secs(12), async {
            started.notified().await;
            loop {
                let record = store.load_run(&id("session"), &id("run")).await.unwrap();
                if record.data.to_string().contains("saved sibling") {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }) => result.expect("both tool boundaries must be reached before simulating a crash"),
    }
    worker.abort();
    assert!(worker.await.unwrap_err().is_cancelled());

    let reopened = Arc::new(FileSessionStore::new(&dir));
    let mut session = Session::open(reopened, id("session")).await.unwrap();
    let result = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            match session
                .run_durable(&agent, &id("run"), "task", BTreeMap::new(), true)
                .await
            {
                Err(Error::Session(SessionError::Busy { .. })) => tokio::task::yield_now().await,
                result => return result,
            }
        }
    })
    .await
    .unwrap();
    let Err(Error::Session(SessionError::RecoveryRequired { operation })) = result else {
        panic!("expected an uncertain tool, got {result:?}");
    };
    assert_eq!(operation, uncertain.lock().unwrap()[0]);
    assert_eq!(model.call_count(), 1);
    let decision = if retry {
        ToolRecovery::Retry
    } else {
        ToolRecovery::Fail("operator declined".into())
    };
    let answer = session
        .run_durable(
            &agent,
            &id("run"),
            "task",
            BTreeMap::from([(operation.clone(), decision)]),
            true,
        )
        .await
        .unwrap();
    assert_eq!(answer.text(), "done");
    assert_eq!(model.call_count(), 2);
    assert_eq!(complete.load(Ordering::SeqCst), 1);
    let calls = uncertain.lock().unwrap();
    assert_eq!(calls.len(), if retry { 2 } else { 1 });
    assert!(calls.iter().all(|id| id == &operation));
    let history = &model.requests()[1].messages;
    assert!(
        session
            .context()
            .messages
            .iter()
            .any(|message| message.content().starts_with("old item 0"))
    );
    assert!(
        !history
            .iter()
            .any(|message| message.content().starts_with("old item 0"))
    );
    assert!(
        history
            .iter()
            .any(|message| message.content() == "saved sibling")
    );
    assert!(history.iter().any(|message| message.content()
        == if retry {
            "retried"
        } else {
            "operator declined"
        }));
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn restarted_parallel_batch_keeps_sibling_and_requires_deliberate_retry() {
    recover_parallel(true).await;
}

#[tokio::test]
async fn restarted_parallel_batch_can_record_failure_without_retry() {
    recover_parallel(false).await;
}

#[tokio::test]
async fn paused_workflow_continues_the_same_agent_step_after_reopen() {
    let dir = directory("workflow");
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c", "confirm", json!({}))]),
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
    let workflow_store = FileCheckpointStore::new(dir.join("workflow"));
    let run = RunId::new("review").unwrap();
    let first = Workflow::builder("test")
        .step(
            AgentStep::new("approval", agent.clone())
                .durable(Arc::new(FileSessionStore::new(dir.join("agents")))),
        )
        .build()
        .unwrap();
    let paused = first
        .run_resumable(
            &run,
            &workflow_store,
            json!("Review"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let Some(StepOutcome::Paused(questions)) = paused.step("approval") else {
        panic!("{paused:?}")
    };
    assert_eq!(
        workflow_store.inspect(&run).await.unwrap().unwrap().status,
        CheckpointStatus::Paused
    );
    let resumed = Workflow::builder("test")
        .step(
            AgentStep::new("approval", agent)
                .durable(Arc::new(FileSessionStore::new(dir.join("agents"))))
                .with_answers(vec![(questions[0].id.clone(), json!(true))]),
        )
        .build()
        .unwrap();
    let result = resumed
        .run_resumable(
            &run,
            &FileCheckpointStore::new(dir.join("workflow")),
            json!("Review"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(result.value(), Some(&json!("confirmed")), "{result:?}");
    assert_eq!(model.call_count(), 2);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn incomplete_stream_is_requested_again_without_using_partial_reply() {
    let dir = directory("partial");
    let store = Arc::new(FileSessionStore::new(&dir));
    let model = Arc::new(MockModel::new([
        Turn::text("discard me")
            .fail_mid_stream(tati::error::ModelError::Transport("closed".into())),
        Turn::text("answer"),
    ]));
    let agent = Agent::builder("test", model.clone())
        .instructions("Follow the task.")
        .build()
        .unwrap();
    let mut session = Session::open(store.clone(), id("session")).await.unwrap();
    let interrupted = session
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), false)
        .await
        .unwrap();
    assert_eq!(interrupted.finish_reason, FinishReason::Error);
    let mut session = Session::open(store.clone(), id("session")).await.unwrap();
    let done = session
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), false)
        .await
        .unwrap();
    assert_eq!(done.text(), "answer");
    assert!(
        !model.requests()[1]
            .messages
            .iter()
            .any(|m| m.content() == "discard me")
    );
    let saved = store.load_run(&id("session"), &id("run")).await.unwrap();
    assert_eq!(saved.data["journal"]["operations"], json!([]));
    let mut reopened = Session::open(store, id("session")).await.unwrap();
    let repeated = reopened
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), false)
        .await
        .unwrap();
    assert_eq!(repeated.text(), "answer");
    assert_eq!(model.call_count(), 2);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn durable_crash_worker() {
    let Some(dir) = std::env::var_os("TATI_DURABLE_CRASH_DIR").map(PathBuf::from) else {
        return;
    };
    let store = Arc::new(FileSessionStore::new(&dir));
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "crash",
        "record",
        json!({}),
    )])]));
    let marker = dir.join("effect");
    let agent = Agent::builder("crash", model)
        .instructions("Record the effect.")
        .tool(FunctionTool::new(
            "record",
            "Record an effect.",
            move |_: Args, ctx| {
                let marker = marker.clone();
                async move {
                    std::fs::write(marker, ctx.operation_id().unwrap()).unwrap();
                    std::future::pending::<()>().await;
                    Ok(ToolOutput::new("unreachable"))
                }
            },
        ))
        .build()
        .unwrap();
    Session::fresh(store, id("session"))
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), true)
        .await
        .unwrap();
}

struct ChildGuard(std::process::Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

#[tokio::test]
async fn killed_process_leaves_a_recoverable_tool_intent_and_releases_the_claim() {
    let dir = directory("killed");
    let mut child = ChildGuard(
        std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "durable_crash_worker"])
            .env("TATI_DURABLE_CRASH_DIR", &dir)
            .stdout(std::process::Stdio::null())
            .spawn()
            .unwrap(),
    );
    let operation = tokio::time::timeout(Duration::from_secs(8), async {
        loop {
            if let Ok(value) = std::fs::read_to_string(dir.join("effect"))
                && !value.is_empty()
            {
                break value;
            }
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "crash worker exited before starting the tool"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap();
    let store = Arc::new(FileSessionStore::new(&dir));
    assert!(matches!(
        store.claim_run(&id("session"), &id("run")).await,
        Err(SessionError::Busy { .. })
    ));
    child.0.kill().unwrap();
    child.0.wait().unwrap();
    let model = Arc::new(MockModel::from_texts(["recovered"]));
    let agent = Agent::builder("crash", model.clone())
        .instructions("Record the effect.")
        .tool(FunctionTool::new(
            "record",
            "Record an effect.",
            |_: Args, _| async {
                panic!("operator chose failure, tool must not run");
                #[expect(unreachable_code)]
                Ok(ToolOutput::new(""))
            },
        ))
        .build()
        .unwrap();
    let mut session = Session::open(store, id("session")).await.unwrap();
    let response = session
        .run_durable(
            &agent,
            &id("run"),
            "task",
            BTreeMap::from([(operation, ToolRecovery::Fail("process killed".into()))]),
            false,
        )
        .await
        .unwrap();
    assert_eq!(response.text(), "recovered");
    assert_eq!(model.call_count(), 1);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn crash_after_session_commit_recovers_result_before_journal_cleanup() {
    let dir = directory("commit");
    let store = Arc::new(FileSessionStore::new(&dir));
    let model = Arc::new(MockModel::from_texts(["once"]));
    let agent = Agent::builder("committer", model.clone())
        .instructions("Answer once.")
        .build()
        .unwrap();
    let mut session = Session::open(store.clone(), id("session")).await.unwrap();
    session
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), true)
        .await
        .unwrap();
    let mut saved = store.load_run(&id("session"), &id("run")).await.unwrap();
    saved.data["completed"]["commit_revision"] = serde_json::Value::Null;
    store
        .save_run(&id("session"), &id("run"), &saved.data, saved.revision)
        .await
        .unwrap();
    let mut session = Session::open(store.clone(), id("session")).await.unwrap();
    let response = session
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), false)
        .await
        .unwrap();
    assert_eq!(response.text(), "once");
    assert_eq!(model.call_count(), 1);
    assert_eq!(session.revision(), 1);
    assert_eq!(
        store
            .load_run(&id("session"), &id("run"))
            .await
            .unwrap()
            .data["journal"]["operations"],
        json!([])
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn crash_after_answer_dispatch_requires_a_decision_and_reuses_saved_answer() {
    let dir = directory("answered");
    let store = Arc::new(FileSessionStore::new(&dir));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("one", "ask", json!({}))]),
        Turn::text("done"),
    ]));
    let entered = Arc::new(Notify::new());
    let answered = Arc::new(AtomicUsize::new(0));
    let agent = Arc::new(
        Agent::builder("questions", model.clone())
            .instructions("Ask before proceeding.")
            .tool(FunctionTool::new("ask", "Confirm the action.", {
                let entered = entered.clone();
                let answered = answered.clone();
                move |_: Args, ctx| {
                    let entered = entered.clone();
                    let answered = answered.clone();
                    async move {
                        let answer = ctx.interrupt("confirm", "Proceed?")?;
                        assert_eq!(answer, json!("yes"));
                        if answered.fetch_add(1, Ordering::SeqCst) == 0 {
                            entered.notify_one();
                            std::future::pending::<()>().await;
                        }
                        Ok(ToolOutput::new("confirmed"))
                    }
                }
            }))
            .build()
            .unwrap(),
    );
    let mut session = Session::open(store.clone(), id("session")).await.unwrap();
    let paused = session
        .run_durable(&agent, &id("run"), "task", BTreeMap::new(), true)
        .await
        .unwrap();
    let question = paused.interrupts().next().unwrap().id.clone();
    let worker = tokio::spawn({
        let agent = agent.clone();
        async move {
            session
                .answer_durable(
                    &agent,
                    &id("run"),
                    "task",
                    vec![(question, json!("yes"))],
                    BTreeMap::new(),
                    true,
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .unwrap();
    worker.abort();
    assert!(worker.await.unwrap_err().is_cancelled());
    let mut session = Session::open(store, id("session")).await.unwrap();
    let result = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let result = session
                .run_durable(&agent, &id("run"), "task", BTreeMap::new(), true)
                .await;
            if !matches!(result, Err(Error::Session(SessionError::Busy { .. }))) {
                break result;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let Err(Error::Session(SessionError::RecoveryRequired { operation })) = result else {
        panic!("expected an interrupted answered tool, got {result:?}");
    };
    let final_response = session
        .run_durable(
            &agent,
            &id("run"),
            "task",
            BTreeMap::from([(operation, ToolRecovery::Retry)]),
            false,
        )
        .await
        .unwrap();
    assert_eq!(final_response.text(), "done");
    assert_eq!(answered.load(Ordering::SeqCst), 2);
    assert_eq!(model.call_count(), 2);
    std::fs::remove_dir_all(dir).unwrap();
}
