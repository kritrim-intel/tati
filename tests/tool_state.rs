//! Seam: `Agent::run` with tools that keep state and ask the run to stop, with `MockModel`.

use std::sync::Arc;

use serde_json::{Map, Value, json};
use tati::agent::{Agent, AgentBuilder, Context, ToolExecution};
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::session::{FileSessionStore, Session, SessionId};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolContext, ToolOutput, ToolState};
use tokio_util::sync::CancellationToken;

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

fn increment(old: Option<Value>) -> Option<Value> {
    Some(json!(old.and_then(|v| v.as_u64()).unwrap_or(0) + 1))
}

/// Counts its calls in the state and returns the count it sees.
fn count() -> FunctionTool {
    FunctionTool::new(
        "count",
        "Counts.",
        |_: NoArgs, ctx: ToolContext| async move {
            tokio::task::yield_now().await;
            ctx.state().update("count", increment);
            Ok(ToolOutput::new(
                ctx.state().get("count").unwrap().to_string(),
            ))
        },
    )
}

fn finish(fails: bool) -> FunctionTool {
    FunctionTool::new(
        "finish",
        "Ends.",
        move |_: NoArgs, ctx: ToolContext| async move {
            ctx.stop_run();
            assert!(ctx.stop_requested());
            Ok(match fails {
                true => ToolOutput::error("Error: not yet"),
                false => ToolOutput::new("finished"),
            })
        },
    )
}

fn calls(names: &[&str]) -> Turn {
    Turn::tool_calls(
        names
            .iter()
            .enumerate()
            .map(|(i, name)| ToolCall::new(format!("c{i}"), *name, json!({})))
            .collect(),
    )
}

fn agent(turns: impl IntoIterator<Item = Turn>) -> AgentBuilder {
    Agent::builder("a", Arc::new(MockModel::new(turns)))
        .instructions("Use the tools.")
        .tool(count())
}

fn results(context: &Context) -> Vec<&str> {
    context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .map(Message::content)
        .collect()
}

#[tokio::test]
async fn state_carries_over_turns_runs_and_concurrent_calls() {
    for execution in [ToolExecution::Concurrent, ToolExecution::Sequential] {
        let agent = agent([
            calls(&["count", "count"]),
            calls(&["count"]),
            Turn::text("end"),
            calls(&["count"]),
            Turn::text("end"),
        ])
        .tool_execution(execution)
        .build()
        .unwrap();
        let mut context = Context::new();
        context.state.insert("kept".into(), json!(true));

        let first = agent.run("go", context).await.unwrap();
        let second = agent.run("again", first.context).await.unwrap();

        assert_eq!(second.context.state["count"], json!(4), "{execution:?}");
        assert_eq!(second.context.state["kept"], json!(true));
        assert!(second.context.metadata.is_empty());
    }
}

#[tokio::test]
async fn state_survives_a_session_save_and_load() {
    let dir = std::env::temp_dir().join(format!("tati-state-{}", std::process::id()));
    let store = Arc::new(FileSessionStore::new(&dir));
    let id = SessionId::new("state").unwrap();
    let agent = agent([
        calls(&["count"]),
        Turn::text("end"),
        calls(&["count"]),
        Turn::text("end"),
    ])
    .build()
    .unwrap();

    let mut session = Session::open(store.clone(), id.clone()).await.unwrap();
    session.run(&agent, "go").await.unwrap();
    let mut resumed = Session::resume(store, id).await.unwrap();
    assert_eq!(resumed.context().state["count"], json!(1));
    let response = resumed.run(&agent, "again").await.unwrap();
    std::fs::remove_dir_all(&dir).unwrap();

    assert_eq!(results(&response.context), ["1", "2"]);
}

#[tokio::test]
async fn a_stop_request_ends_the_run_after_the_whole_batch() {
    let model = Arc::new(MockModel::new([
        calls(&["finish", "count"]),
        Turn::text("never asked"),
    ]));
    let agent = Agent::builder("a", model.clone())
        .instructions("Use the tools.")
        .tool(count())
        .tool(finish(false))
        .tool_execution(ToolExecution::Sequential)
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.text(), "finished");
    assert_eq!(response.iterations, 1);
    assert_eq!(results(&response.context), ["finished", "1"]);
    assert_eq!(response.context.state["count"], json!(1));
    assert_eq!(model.requests().len(), 1);
}

#[tokio::test]
async fn a_failed_call_does_not_stop_the_run() {
    let agent = agent([calls(&["finish"]), Turn::text("carried on")])
        .tool(finish(true))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "carried on");
    assert_eq!(response.iterations, 2);
}

#[tokio::test]
async fn a_cancelled_run_hands_back_the_state_written_so_far() {
    let token = CancellationToken::new();
    let cancel = token.clone();
    let hang = FunctionTool::new("hang", "Hangs.", move |_: NoArgs, ctx: ToolContext| {
        let cancel = cancel.clone();
        async move {
            ctx.state().set("started", true);
            ctx.stop_run();
            cancel.cancel();
            std::future::pending::<()>().await;
            Ok(ToolOutput::new("unreachable"))
        }
    });
    let agent = agent([calls(&["hang"])]).tool(hang).build().unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), token)
        .await
        .unwrap();

    // The aborted call failed, so its stop request does not turn the cancel into an answer.
    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.context.state["started"], json!(true));
}

#[tokio::test]
async fn a_tool_can_be_tried_on_its_own_state() {
    let state = ToolState::new(Map::from_iter([("count".to_owned(), json!(5))]));
    let ctx = ToolContext::default().with_state(state.clone());

    ctx.state().update("count", increment);

    assert_eq!(state.get("count"), Some(json!(6)));
    assert_eq!(state.remove("count"), Some(json!(6)));
    assert!(state.snapshot().is_empty());
}
