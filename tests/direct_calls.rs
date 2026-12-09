//! Seam: a tool call made by the application goes the way a model's call goes.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, Context, ResumeError};
use tati::error::Error;
use tati::message::Message;
use tati::model::FinishReason;
use tati::runtime::{DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, ToolDenial};
use tati::session::{FileSessionStore, SessionId, SessionStore};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolContext, ToolOutput};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Note {
    text: String,
}

type Runs = Arc<AtomicUsize>;

fn save_note(runs: &Runs) -> FunctionTool {
    let runs = runs.clone();
    FunctionTool::new(
        "save_note",
        "Save a note.",
        move |args: Note, _: ToolContext| {
            runs.fetch_add(1, Ordering::SeqCst);
            async move { Ok(ToolOutput::new(format!("saved {}", args.text))) }
        },
    )
}

fn result(message: Option<&Message>) -> (&str, bool) {
    match message {
        Some(Message::Tool {
            content, is_error, ..
        }) => (content, *is_error),
        other => panic!("not a tool result: {other:?}"),
    }
}

#[tokio::test]
async fn the_call_joins_the_history_without_a_model_call() {
    let runs: Runs = Arc::default();
    let model = Arc::new(MockModel::new([Turn::text("you saved milk")]));
    let agent = Agent::builder("a", model.clone())
        .instructions("Help.")
        .tool(save_note(&runs))
        .build()
        .unwrap();

    let called = agent
        .call_tool("Save_Note", json!({"text": "milk"}), Context::new())
        .await
        .unwrap();

    assert_eq!(called.finish_reason, FinishReason::EndTurn);
    assert_eq!(result(called.message.as_ref()), ("saved milk", false));
    assert_eq!(called.iterations, 0);
    assert!(model.requests().is_empty());
    let [
        Message::Assistant { tool_calls, .. },
        Message::Tool { call_id, .. },
    ] = &called.context.messages[..]
    else {
        panic!("{:?}", called.context.messages);
    };
    assert_eq!(tool_calls[0].name, "save_note");
    assert_eq!(&tool_calls[0].id, call_id);

    // Two direct calls in one history keep distinct ids, and the history saves.
    let again = agent
        .call_tool("save_note", json!({"text": "eggs"}), called.context)
        .await
        .unwrap();
    let dir = std::env::temp_dir().join(format!("tati-direct-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = FileSessionStore::new(&dir);
    store
        .save(&SessionId::new("d").unwrap(), &again.context, 0)
        .await
        .unwrap();

    let run = agent.run("what did I save?", again.context).await.unwrap();
    assert_eq!(run.text(), "you saved milk");
    assert_eq!(model.requests()[0].messages.len(), 6);
}

#[tokio::test]
async fn bad_arguments_and_unknown_names_are_results() {
    let runs: Runs = Arc::default();
    let agent = Agent::builder("a", Arc::new(MockModel::new([])))
        .instructions("Help.")
        .tool(save_note(&runs))
        .build()
        .unwrap();

    for (name, args) in [("save_note", json!({})), ("nope", json!({}))] {
        let called = agent.call_tool(name, args, Context::new()).await.unwrap();
        assert!(result(called.message.as_ref()).1, "{called:?}");
    }
    // A name nothing answers to leaves no trace.
    let called = agent
        .call_tool("nope", json!({}), Context::new())
        .await
        .unwrap();
    assert!(called.context.messages.is_empty(), "{called:?}");
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

struct Deny;

#[async_trait]
impl Hook for Deny {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match event.kind {
            HookKind::BeforeToolCall { .. } => {
                HookOutcome::DenyTool(ToolDenial::new(DenialReason::Permission, "not today"))
            }
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn hooks_can_deny_it() {
    let runs: Runs = Arc::default();
    let agent = Agent::builder("a", Arc::new(MockModel::new([])))
        .instructions("Help.")
        .tool(save_note(&runs))
        .hook(Deny)
        .build()
        .unwrap();

    let called = agent
        .call_tool("save_note", json!({"text": "x"}), Context::new())
        .await
        .unwrap();

    let (content, is_error) = result(called.message.as_ref());
    assert!(is_error && content.contains("not today"), "{content}");
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn approval_pauses_it_and_the_answer_ends_it_without_a_model_call() {
    let runs: Runs = Arc::default();
    let model = Arc::new(MockModel::new([]));
    let agent = Agent::builder("a", model.clone())
        .instructions("Help.")
        .tool(save_note(&runs).with_approval(Approval::Always))
        .build()
        .unwrap();

    let paused = agent
        .call_tool("save_note", json!({"text": "x"}), Context::new())
        .await
        .unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);
    assert_eq!(runs.load(Ordering::SeqCst), 0);
    assert!(paused.context.messages.is_empty());
    let blocked = agent
        .call_tool("save_note", json!({"text": "y"}), paused.context.clone())
        .await;
    assert!(matches!(blocked, Err(Error::Resume(ResumeError::Paused))));

    // Through JSON, as after a restart.
    let saved = serde_json::to_string(&paused.context).unwrap();
    let context: Context = serde_json::from_str(&saved).unwrap();
    let answers: Vec<(String, Value)> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    let done = agent.resume(context, answers).await.unwrap();

    assert_eq!(done.finish_reason, FinishReason::EndTurn);
    assert_eq!(result(done.message.as_ref()), ("saved x", false));
    assert_eq!(runs.load(Ordering::SeqCst), 1);
    assert!(model.requests().is_empty());
}

#[tokio::test]
async fn a_call_no_server_would_accept_is_not_recorded() {
    let runs: Runs = Arc::default();
    let agent = Agent::builder("a", Arc::new(MockModel::new([])))
        .instructions("Help.")
        .tool(save_note(&runs))
        .build()
        .unwrap();

    for (name, args) in [("bad name", json!({})), ("save_note", json!("text"))] {
        let called = agent.call_tool(name, args, Context::new()).await.unwrap();
        assert!(result(called.message.as_ref()).1, "{called:?}");
        assert!(called.context.messages.is_empty(), "{called:?}");
    }
    // No arguments is an empty object.
    let called = agent
        .call_tool("save_note", Value::Null, Context::new())
        .await
        .unwrap();
    let Some(Message::Assistant { tool_calls, .. }) = called.context.messages.first() else {
        panic!("{called:?}");
    };
    assert_eq!(tool_calls[0].arguments, json!({}));
}
