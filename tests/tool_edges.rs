//! Seam: `Agent` runs that hit the edges of tool dispatch, with `MockModel`.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, Context, ToolRepairPolicy};
use tati::message::{ContentBlock, Message, ToolCall};
use tati::model::ToolSpec;
use tati::output::OutputConstraint;
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
use tati::session::{FileSessionStore, SessionId, SessionStore};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, Tool, ToolContext, ToolError, ToolOutput, ToolSet};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

fn calls(calls: &[(&str, &str)]) -> Turn {
    Turn::tool_calls(
        calls
            .iter()
            .map(|(id, name)| ToolCall::new(*id, *name, json!({})))
            .collect(),
    )
}

fn agent(turns: impl IntoIterator<Item = Turn>) -> tati::agent::AgentBuilder {
    Agent::builder("a", Arc::new(MockModel::new(turns))).instructions("Use the tools.")
}

fn returning(name: &str, content: &'static str) -> FunctionTool {
    FunctionTool::new(
        name,
        "Returns.",
        move |_: NoArgs, _: ToolContext| async move { Ok(ToolOutput::new(content)) },
    )
}

fn results(context: &Context) -> Vec<(&str, &str)> {
    context
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool {
                call_id, content, ..
            } => Some((call_id.as_str(), content.as_str())),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_tool_that_finished_keeps_its_result_when_a_cancel_lands() {
    for _ in 0..50 {
        let token = CancellationToken::new();
        let cancel = token.clone();
        let pay = FunctionTool::new("pay", "Pays.", move |_: NoArgs, _: ToolContext| {
            let cancel = cancel.clone();
            async move {
                cancel.cancel();
                Ok(ToolOutput::new("paid"))
            }
        });
        let agent = agent([calls(&[("c1", "pay")])]).tool(pay).build().unwrap();

        let response = agent
            .run_with_cancel("go", Context::new(), token)
            .await
            .unwrap();

        assert_eq!(results(&response.context), [("c1", "paid")]);
    }
}

#[tokio::test]
async fn repeated_call_ids_in_one_reply_are_made_unique() {
    let agent = agent([
        calls(&[("c1", "n"), ("c1", "n"), ("c1-2", "n")]),
        Turn::text("end"),
    ])
    .tool(returning("n", "ok"))
    .build()
    .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    let ids: Vec<&str> = results(&response.context).iter().map(|r| r.0).collect();
    assert_eq!(ids, ["c1", "c1-3", "c1-2"]);
    let dir = std::env::temp_dir().join(format!("tati-ids-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let saved = store
        .save(&SessionId::new("ids").unwrap(), &response.context, 0)
        .await;
    let _ = std::fs::remove_dir_all(&dir);
    saved.unwrap();
}

/// Holds the result of `first` until `second` says it is through its reports.
struct WaitFor(Arc<Notify>);

#[async_trait]
impl Hook for WaitFor {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if let HookKind::AfterToolCall { call, .. } = &event.kind
            && call.name == "first"
        {
            self.0.notified().await;
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn a_result_hook_waiting_on_a_reporting_sibling_does_not_deadlock() {
    let reported = Arc::new(Notify::new());
    let done = reported.clone();
    let second = FunctionTool::new("second", "Reports.", move |_: NoArgs, ctx: ToolContext| {
        let done = done.clone();
        async move {
            // Far more than the progress channel holds.
            tokio::task::yield_now().await;
            for n in 0..500 {
                ctx.report_progress(n).await;
            }
            done.notify_one();
            Ok(ToolOutput::new("second"))
        }
    });
    let agent = agent([
        calls(&[("c0", "first"), ("c1", "second")]),
        Turn::text("end"),
    ])
    .tool(returning("first", "first"))
    .tool(second)
    .hook(WaitFor(reported))
    .build()
    .unwrap();

    let response = tokio::time::timeout(Duration::from_secs(5), agent.run("go", Context::new()))
        .await
        .expect("the run deadlocked")
        .unwrap();

    assert_eq!(response.text(), "end");
}

#[tokio::test]
async fn a_stop_result_that_is_only_blocks_is_the_answer() {
    let data = FunctionTool::new("data", "Data.", |_: NoArgs, _: ToolContext| async {
        Ok(ToolOutput::new("").with_block(ContentBlock::json(json!({"n": 1}))))
    });
    let agent = agent([calls(&[("c0", "data")])])
        .tool(data)
        .stop_at_tools(["data"])
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.output_text(), r#"{"n":1}"#);
    let constraint = OutputConstraint::json_object();
    let decoded: serde_json::Value = response.decode_output(&constraint).unwrap();
    assert_eq!(decoded, json!({"n": 1}));
}

struct Renamed;

#[async_trait]
impl Tool for Renamed {
    fn name(&self) -> &str {
        "good"
    }
    fn description(&self) -> &str {
        "Good."
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object"})
    }
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: "bad name".into(),
            description: "Good.".into(),
            parameters: self.parameters(),
        }
    }
    async fn call(&self, _: serde_json::Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("ok"))
    }
}

#[test]
fn the_registered_name_is_the_advertised_one() {
    let mut tools = ToolSet::new();
    tools.add(Renamed).unwrap();
    assert_eq!(tools.specs()[0].name, "good");
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Named {
    #[allow(dead_code)]
    #[serde(deserialize_with = "not_empty")]
    #[schemars(with = "String")]
    name: String,
}

fn not_empty<'de, D: serde::Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    let value = <String as serde::Deserialize>::deserialize(d)?;
    if value.is_empty() {
        return Err(serde::de::Error::custom("name must not be empty"));
    }
    Ok(value)
}

#[tokio::test]
async fn arguments_the_type_refuses_reject_the_whole_batch_under_repair() {
    let ran = Arc::new(AtomicUsize::new(0));
    let count = ran.clone();
    let act = FunctionTool::new("act", "Acts.", move |_: NoArgs, _: ToolContext| {
        count.fetch_add(1, Ordering::SeqCst);
        async { Ok(ToolOutput::new("acted")) }
    });
    let greet = FunctionTool::new("greet", "Greets.", |_: Named, _: ToolContext| async {
        Ok(ToolOutput::new("hi"))
    });
    let reply = Turn::tool_calls(vec![
        ToolCall::new("c0", "act", json!({})),
        ToolCall::new("c1", "greet", json!({"name": ""})),
    ]);
    let agent = agent([reply, Turn::text("end")])
        .tool(act)
        .tool(greet)
        .tool_repair(ToolRepairPolicy::new(1))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    assert_eq!(ran.load(Ordering::SeqCst), 0);
}
