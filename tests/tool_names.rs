//! Seam: `ToolSet` and `Agent::run` with names the model did not spell exactly.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall};
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolContext, ToolOutput, ToolSet, ToolSetError};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

fn tool(name: &str) -> FunctionTool {
    let reply = name.to_owned();
    FunctionTool::new(name, "A tool.", move |_: NoArgs, _: ToolContext| {
        let reply = reply.clone();
        async move { Ok(ToolOutput::new(reply)) }
    })
}

fn set(names: &[&str]) -> ToolSet {
    let mut set = ToolSet::new();
    for name in names {
        set.add(tool(name)).unwrap();
    }
    set
}

#[test]
fn names_resolve_exactly_then_by_underscore_then_ignoring_case() {
    let set = set(&["read-file", "Search", "search", "list_dir"]);

    assert_eq!(set.resolve("read-file"), Some("read-file"));
    assert_eq!(set.resolve("read_file"), Some("read-file"));
    assert_eq!(set.resolve("READ-FILE"), Some("read-file"));
    // Exact beats case; among case matches the first registered wins.
    assert_eq!(set.resolve("search"), Some("search"));
    assert_eq!(set.resolve("SEARCH"), Some("Search"));
    // Only `_` reads as `-`, not the other way round.
    assert_eq!(set.resolve("list-dir"), None);
    assert_eq!(set.resolve("readfile"), None);
}

#[test]
fn names_that_differ_only_by_hyphen_and_underscore_are_rejected() {
    let mut set = set(&["read-file"]);

    let error = set.add(tool("read_file")).err();

    assert_eq!(
        error,
        Some(ToolSetError::Ambiguous {
            name: "read_file".into(),
            existing: "read-file".into(),
        })
    );
}

#[derive(Default)]
struct Seen(Arc<Mutex<Vec<String>>>);

#[async_trait]
impl Hook for Seen {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if let HookKind::BeforeToolCall { call } = &event.kind {
            self.0.lock().unwrap().push(call.name.clone());
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn hooks_history_stop_tools_and_approval_see_the_registered_name() {
    let seen = Seen::default();
    let log = seen.0.clone();
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        ToolCall::new("c0", "Read_File", json!({})),
        ToolCall::new("c1", "DELETE", json!({})),
    ])]));
    let agent = Agent::builder("a", model)
        .instructions("Use the tools.")
        .tool(tool("read_file"))
        .tool(tool("delete").with_approval(Approval::Always))
        .stop_at_tools(["read_file"])
        .hook(seen)
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    // The misspelling did not get round the approval requirement.
    let asked = response.interrupts().next().unwrap();
    assert_eq!(asked.call.name, "delete");
    let id = asked.id.clone();
    let response = agent
        .resume(response.context, [(id, json!(true))])
        .await
        .unwrap();

    assert_eq!(response.text(), "read_file");
    // The waiting call goes past the hooks again on resume.
    assert_eq!(*log.lock().unwrap(), ["read_file", "delete", "delete"]);
    let asked: Vec<&str> = response
        .context
        .messages
        .iter()
        .flat_map(Message::tool_calls)
        .map(|call| call.name.as_str())
        .collect();
    assert_eq!(asked, ["read_file", "delete"]);
}
