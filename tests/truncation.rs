//! Seam: `Agent::run` / `run_stream` against the stub server. A reply that finished with
//! `MaxTokens` never reaches tool dispatch, even when its tool calls parse.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, Context, ToolRepairPolicy};
use tati::model::{ChatModel, FinishReason, OpenAiCompatClient, ToolCallMode};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

use common::{StubReply, StubServer, chunk};

#[derive(Clone, Default)]
struct Add {
    runs: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object",
               "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        Ok(ToolOutput::new("5"))
    }
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Native,
    PromptJson,
}

fn model(stub: &StubServer, mode: Mode) -> Arc<dyn ChatModel> {
    let mut builder = OpenAiCompatClient::builder(&stub.base_url(), "m");
    if matches!(mode, Mode::PromptJson) {
        builder = builder.tool_call_mode(ToolCallMode::PromptJson);
    }
    Arc::new(builder.build().unwrap())
}

/// A reply with a complete, valid call that stopped at the token limit.
fn truncated_call(mode: Mode) -> StubReply {
    let usage = json!({"model": "m", "choices": [],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 2}});
    let delta = match mode {
        Mode::Native => json!({"content": "Let me add.", "tool_calls": [{
            "index": 0, "id": "c0", "type": "function",
            "function": {"name": "add", "arguments": r#"{"a":2,"b":3}"#}}]}),
        Mode::PromptJson => json!({"content":
            r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}"#}),
    };
    StubReply::sse(vec![chunk("m", delta, Some("length")), usage])
}

fn agent(model: Arc<dyn ChatModel>, add: &Add, repair: usize) -> Agent {
    let mut builder = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(add.clone());
    if repair > 0 {
        builder = builder.tool_repair(ToolRepairPolicy::new(repair));
    }
    builder.build().unwrap()
}

fn assert_truncated_and_clean(response: &tati::agent::AgentResponse) {
    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(response.error, None);
    assert_eq!(response.usage.input_tokens, 10);
    let message = response.message.as_ref().expect("partial message kept");
    assert!(message.tool_calls().is_empty());
    // No call without a result: no stored message holds a tool call at all.
    assert!(
        response
            .context
            .messages
            .iter()
            .all(|m| m.tool_calls().is_empty())
    );
    assert_eq!(response.context.messages.last(), Some(message));
}

#[tokio::test]
async fn a_max_tokens_reply_with_parsed_calls_never_dispatches() {
    for mode in [Mode::Native, Mode::PromptJson] {
        for repair in [0, 3] {
            let stub = StubServer::start(vec![truncated_call(mode), truncated_call(mode)]).await;
            let add = Add::default();
            let response = agent(model(&stub, mode), &add, repair)
                .run("add", Context::new())
                .await
                .unwrap();
            assert_eq!(add.runs.load(Ordering::SeqCst), 0, "{mode:?} {repair}");
            assert_eq!(stub.requests().len(), 1, "{mode:?} {repair}");
            assert_truncated_and_clean(&response);
        }
    }
}

#[tokio::test]
async fn run_stream_ends_with_max_tokens_and_runs_no_tool() {
    for mode in [Mode::Native, Mode::PromptJson] {
        let stub = StubServer::start(vec![truncated_call(mode)]).await;
        let add = Add::default();
        let mut stream = agent(model(&stub, mode), &add, 0).run_stream("add", Context::new());
        let mut done = None;
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::ToolCall(_) => panic!("{mode:?}: tool dispatched"),
                AgentEvent::Done(response) => done = Some(response),
                _ => {}
            }
        }
        assert_eq!(add.runs.load(Ordering::SeqCst), 0);
        assert_truncated_and_clean(&done.expect("done"));
    }
}
