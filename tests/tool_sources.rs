//! Seam: tool groups and changing an agent's tools while it runs.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall};
use tati::testing::{MockModel, Turn};
use tati::tool::{
    FunctionTool, LiveTools, Tool, ToolContext, ToolOutput, ToolSet, ToolSetError, ToolSource,
};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

fn tool(name: &str) -> FunctionTool {
    let reply = format!("{name} ran");
    FunctionTool::new(name, "A tool.", move |_: NoArgs, _: ToolContext| {
        let reply = reply.clone();
        async move { Ok(ToolOutput::new(reply)) }
    })
}

struct Pack(&'static [&'static str]);

impl ToolSource for Pack {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.0
            .iter()
            .map(|name| Arc::new(tool(name)) as Arc<dyn Tool>)
            .collect()
    }
}

fn names(tools: &ToolSet) -> Vec<&str> {
    tools.names().collect()
}

#[test]
fn a_source_is_added_whole_or_not_at_all() {
    let live = LiveTools::new(ToolSet::new());
    live.add(&Pack(&["read", "write"])).unwrap();

    let error = live.add(&Pack(&["list", "read"]));

    assert_eq!(error, Err(ToolSetError::Duplicate("read".into())));
    assert_eq!(names(&live.snapshot()), ["read", "write"]);
}

#[test]
fn removing_a_tool_keeps_the_others_reachable() {
    let live = LiveTools::new(ToolSet::new());
    live.add(&Pack(&["a", "b", "c"])).unwrap();
    let before = live.snapshot();

    assert!(live.remove("a"));
    assert!(!live.remove("a"));

    let after = live.snapshot();
    assert_eq!(names(&after), ["b", "c"]);
    assert_eq!(after.resolve("C"), Some("c"));
    assert!(after.get("c").is_some_and(|t| t.name() == "c"));
    // A snapshot taken earlier is unchanged.
    assert_eq!(names(&before), ["a", "b", "c"]);
}

fn call(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, name, json!({}))
}

fn offered(model: &MockModel) -> Vec<Vec<String>> {
    model
        .requests()
        .iter()
        .map(|r| r.tools.iter().map(|t| t.name.clone()).collect())
        .collect()
}

#[tokio::test]
async fn a_change_applies_from_the_next_model_call_not_the_batch_in_flight() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "swap"), call("c2", "old")]),
        Turn::tool_calls(vec![call("c3", "old"), call("c4", "new")]),
        Turn::text("done"),
    ]));
    let handle: Arc<std::sync::OnceLock<LiveTools>> = Arc::default();
    let from_tool = handle.clone();
    let swap = FunctionTool::new("swap", "Swaps tools.", move |_: NoArgs, _: ToolContext| {
        let tools = from_tool.get().unwrap().clone();
        async move {
            tools.remove("old");
            tools.add_tool(tool("new"))?;
            Ok(ToolOutput::new("swapped"))
        }
    });
    let agent = Agent::builder("a", model.clone())
        .instructions("Use the tools.")
        .tool(swap)
        .tools(&Pack(&["old"]))
        .tool_execution(tati::runtime::ToolExecution::Sequential)
        .build()
        .unwrap();
    handle.set(agent.tools().clone()).unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    let results: Vec<&str> = response
        .context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .map(Message::content)
        .collect();
    // `old` was removed before its call in the first batch started, and still ran.
    assert_eq!(results[..2], ["swapped", "old ran"]);
    assert!(results[2].contains("unknown tool `old`"), "{results:?}");
    assert_eq!(results[3], "new ran");
    assert_eq!(
        offered(&model),
        [["swap", "old"], ["swap", "new"], ["swap", "new"]]
    );
}
