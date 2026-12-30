//! Seam 1: `Agent::run` / `Agent::run_stream` against the stub HTTP server, with
//! `MockModel` and hand-written models for loop logic that needs exact control.

mod common;

use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;

use async_trait::async_trait;
use futures_core::Stream;
use serde_json::{Value, json};
use tati::agent::{
    Agent, AgentBuildError, AgentEvent, CancelPolicy, Context, Hook, HookError, HookEvent,
    HookKind, HookOutcome, ToolExecution,
};
use tati::error::ModelError;
use tati::message::{Message, ToolCall, Usage};
use tati::model::{
    ChatModel, ChatRequest, ChatResponse, ChatStream, FinishReason, OpenAiCompatClient, StreamEvent,
};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, Tool, ToolContext, ToolError, ToolOutput};
use tokio::sync::{Barrier, Notify};
use tokio_util::sync::CancellationToken;

use common::{StubReply, StubServer, chunk};

// ---------------------------------------------------------------- helpers

fn model_for(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(&stub.base_url(), "m")
            .build()
            .unwrap(),
    )
}

/// A streamed text answer.
fn sse_text(text: &str) -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": text}), None),
        chunk("m", json!({}), Some("stop")),
        json!({"model": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
    ])
}

/// A streamed reply that requests tools; arguments are split into two fragments.
fn sse_tools(calls: &[(&str, &str, Value)]) -> StubReply {
    let mut events = Vec::new();
    for (i, (id, name, args)) in calls.iter().enumerate() {
        let text = args.to_string();
        let (a, b) = text.split_at(text.len() / 2);
        events.push(chunk(
            "m",
            json!({"tool_calls": [{"index": i, "id": id, "type": "function",
                                   "function": {"name": name, "arguments": a}}]}),
            None,
        ));
        events.push(chunk(
            "m",
            json!({"tool_calls": [{"index": i, "function": {"arguments": b}}]}),
            None,
        ));
    }
    events.push(chunk("m", json!({}), Some("tool_calls")));
    events.push(json!({"model": "m", "choices": [],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 2}}));
    StubReply::sse(events)
}

fn call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall::new(id, name, args)
}

fn agent(model: Arc<dyn ChatModel>, tools: Vec<Arc<dyn Tool>>) -> Agent {
    let mut builder = Agent::builder("helper", model).instructions("Be brief.");
    for tool in tools {
        builder = builder.tool_shared(tool);
    }
    builder.build().unwrap()
}

/// Every assistant tool call in `messages` is followed by exactly one result per call id,
/// in call order, before the next non-tool message.
fn assert_valid_tool_history(messages: &[Message]) {
    let mut i = 0;
    while i < messages.len() {
        let calls = messages[i].tool_calls();
        i += 1;
        if calls.is_empty() {
            continue;
        }
        for expected in calls {
            match messages.get(i) {
                Some(Message::Tool { call_id, .. }) => assert_eq!(call_id, &expected.id),
                other => panic!("call {} has no result, found {other:?}", expected.id),
            }
            i += 1;
        }
    }
}

fn tool_results(messages: &[Message]) -> Vec<(&str, &str, bool)> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool {
                call_id,
                content,
                is_error,
                ..
            } => Some((call_id.as_str(), content.as_str(), *is_error)),
            _ => None,
        })
        .collect()
}

async fn collect(mut stream: tati::agent::AgentStream) -> Vec<AgentEvent> {
    let mut out = Vec::new();
    while let Some(event) = stream.next().await {
        out.push(event);
    }
    out
}

/// Adds `a` and `b`.
struct Add;

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let a = args["a"].as_i64().unwrap_or(0);
        let b = args["b"].as_i64().unwrap_or(0);
        Ok(ToolOutput::new((a + b).to_string()))
    }
}

/// A configurable tool for loop tests.
struct Probe {
    name: &'static str,
    behavior: Behavior,
    calls: Arc<AtomicUsize>,
}

enum Behavior {
    Ok(&'static str),
    Fail,
    Panic,
    Sleep(Duration, &'static str),
    /// Wait on a two-party barrier: finishes only if a sibling runs at the same time.
    Rendezvous(Arc<Barrier>),
    /// Signal `started`, then wait for cancellation or `release`.
    Gate {
        started: Arc<Notify>,
        release: Arc<Notify>,
    },
    /// Signal `started`, hold a guard that sets `dropped` when the call is aborted.
    Hang {
        started: Arc<Notify>,
        dropped: Arc<AtomicUsize>,
    },
    NeedsApproval,
}

struct DropGuard(Arc<AtomicUsize>);
impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl Probe {
    fn make(name: &'static str, behavior: Behavior) -> (Arc<dyn Tool>, Arc<AtomicUsize>) {
        let calls = Arc::new(AtomicUsize::new(0));
        let tool = Arc::new(Probe {
            name,
            behavior,
            calls: calls.clone(),
        });
        (tool, calls)
    }
}

#[async_trait]
impl Tool for Probe {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "probe"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    fn approval(&self) -> Approval {
        match self.behavior {
            Behavior::NeedsApproval => Approval::Always,
            _ => Approval::Never,
        }
    }
    async fn call(&self, _args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        match &self.behavior {
            Behavior::Ok(text) => Ok(ToolOutput::new(*text)),
            Behavior::Fail => Err(ToolError::msg("boom")),
            Behavior::Panic => panic!("tool exploded"),
            Behavior::Sleep(d, text) => {
                tokio::time::sleep(*d).await;
                Ok(ToolOutput::new(*text))
            }
            Behavior::Rendezvous(barrier) => {
                barrier.wait().await;
                Ok(ToolOutput::new("met"))
            }
            Behavior::Gate { started, release } => {
                started.notify_one();
                tokio::select! {
                    () = ctx.cancellation.cancelled() => Ok(ToolOutput::error("saw cancellation")),
                    () = release.notified() => Ok(ToolOutput::new("released")),
                }
            }
            Behavior::Hang { started, dropped } => {
                let _guard = DropGuard(dropped.clone());
                started.notify_one();
                std::future::pending::<()>().await;
                Ok(ToolOutput::new("unreachable"))
            }
            Behavior::NeedsApproval => Ok(ToolOutput::new("ran")),
        }
    }
}

/// Wraps a model and fires `token` when the first reply stream is fully read, so the
/// cancellation lands after the model turn completed and before any tool is dispatched.
struct CancelWhenTurnEnds {
    inner: MockModel,
    token: CancellationToken,
}

struct EndSignal {
    inner: ChatStream,
    token: CancellationToken,
}

impl Stream for EndSignal {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<Self::Item>> {
        let polled = self.inner.as_mut().poll_next(cx);
        if let Poll::Ready(None) = polled {
            self.token.cancel();
        }
        polled
    }
}

#[async_trait]
impl ChatModel for CancelWhenTurnEnds {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        self.inner.chat(request).await
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let inner = self.inner.chat_stream(request).await?;
        Ok(Box::pin(EndSignal {
            inner,
            token: self.token.clone(),
        }))
    }
}

// ---------------------------------------------------------------- builder

#[test]
fn builder_validates_configuration_up_front() {
    let model: Arc<dyn ChatModel> = Arc::new(MockModel::from_texts(["x"]));
    let build = |f: fn(tati::agent::AgentBuilder) -> tati::agent::AgentBuilder| {
        f(Agent::builder("a", model.clone()).instructions("i")).build()
    };

    assert_eq!(
        Agent::builder(" ", model.clone())
            .instructions("i")
            .build()
            .err(),
        Some(AgentBuildError::EmptyName)
    );
    assert_eq!(
        Agent::builder("a", model.clone()).build().err(),
        Some(AgentBuildError::EmptyInstructions)
    );
    assert_eq!(
        build(|b| b.max_iterations(0)).err(),
        Some(AgentBuildError::ZeroIterations)
    );
    assert!(matches!(
        build(|b| b.tool(Add).tool(Add)).err(),
        Some(AgentBuildError::Tool(_))
    ));
    assert_eq!(
        build(|b| b.tool(Add).stop_at_tools(["nope"])).err(),
        Some(AgentBuildError::UnknownStopTool("nope".into()))
    );
    let converted: tati::Error = AgentBuildError::ZeroIterations.into();
    assert!(matches!(converted, tati::Error::Agent(_)));
    assert!(build(|b| b.tool(Add).stop_at_tools(["add"])).is_ok());
}

// ---------------------------------------------------------------- the loop over HTTP

#[tokio::test]
async fn plain_answer_ends_the_run_and_records_history_and_usage() {
    let stub = StubServer::start(vec![sse_text("hello there")]).await;
    let agent = agent(model_for(&stub), vec![Arc::new(Add)]);

    let response = agent.run("hi", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.text(), "hello there");
    assert_eq!(response.iterations, 1);
    assert_eq!(response.error, None);
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 10,
            output_tokens: 2,
            cached_tokens: 0
        }
    );
    assert_eq!(response.context.usage, response.usage);
    let history = &response.context.messages;
    assert_eq!(history.len(), 2);
    assert_eq!(history[0], Message::user("hi"));
    assert_eq!(history[1].content(), "hello there");

    let sent = &stub.requests()[0].body;
    assert_eq!(
        sent["messages"][0],
        json!({"role": "system", "content": "Be brief."})
    );
    assert_eq!(
        sent["messages"][1],
        json!({"role": "user", "content": "hi"})
    );
    assert_eq!(sent["tools"][0]["function"]["name"], "add");
}

#[tokio::test]
async fn tool_calls_run_and_their_results_go_back_to_the_model() {
    let stub = StubServer::start(vec![
        sse_tools(&[
            ("c1", "add", json!({"a": 2, "b": 3})),
            ("c2", "add", json!({"a": 10, "b": 20})),
        ]),
        sse_text("5 and 30"),
    ])
    .await;
    let agent = agent(model_for(&stub), vec![Arc::new(Add)]);

    let response = agent.run("add stuff", Context::new()).await.unwrap();

    assert_eq!(response.text(), "5 and 30");
    assert_eq!(response.iterations, 2);
    assert_eq!(response.usage.input_tokens, 20, "usage sums over calls");
    let history = &response.context.messages;
    assert_eq!(history.len(), 5);
    assert_eq!(history[1].tool_calls().len(), 2);
    assert_eq!(
        tool_results(history),
        vec![("c1", "5", false), ("c2", "30", false)]
    );
    assert_valid_tool_history(history);

    let second = &stub.requests()[1].body["messages"];
    assert_eq!(second[2]["role"], "assistant");
    assert_eq!(
        second[3],
        json!({"role": "tool", "tool_call_id": "c1", "content": "5"})
    );
    assert_eq!(
        second[4],
        json!({"role": "tool", "tool_call_id": "c2", "content": "30"})
    );
}

#[tokio::test]
async fn run_stream_yields_events_in_order_and_ends_with_done() {
    let stub = StubServer::start(vec![
        sse_tools(&[("c1", "add", json!({"a": 1, "b": 1}))]),
        sse_text("two"),
    ])
    .await;
    let agent = agent(model_for(&stub), vec![Arc::new(Add)]);

    let events = collect(agent.run_stream("go", Context::new())).await;

    let tags: Vec<&str> = events
        .iter()
        .map(|e| match e {
            AgentEvent::ModelCall { .. } => "call",
            AgentEvent::Model(StreamEvent::ContentDelta { .. }) => "delta",
            AgentEvent::Model(_) => "stream",
            AgentEvent::ModelResponse { .. } => "response",
            AgentEvent::ToolCall(_) => "tool_call",
            AgentEvent::ToolSelected { .. } => "tool_selected",
            AgentEvent::ToolResult { .. } => "tool_result",
            AgentEvent::Error(_) => "error",
            AgentEvent::Done(_) => "done",
            _ => "other",
        })
        .collect();
    let compact: Vec<&str> = {
        let mut v: Vec<&str> = Vec::new();
        for t in &tags {
            if !matches!(*t, "delta" | "stream") && v.last() != Some(t) {
                v.push(t);
            } else if matches!(*t, "delta" | "stream") && v.last() != Some(&"model") {
                v.push("model");
            }
        }
        v
    };
    assert_eq!(
        compact,
        [
            "call",
            "model",
            "response",
            "tool_call",
            "tool_selected",
            "tool_result",
            "call",
            "model",
            "response",
            "done"
        ]
    );
    let Some(AgentEvent::Done(done)) = events.last() else {
        panic!("last event is Done");
    };
    assert_eq!(done.text(), "two");
    let deltas = events
        .iter()
        .filter(|e| matches!(e, AgentEvent::Model(StreamEvent::ContentDelta { .. })))
        .count();
    assert!(deltas >= 1, "token deltas are forwarded");
}

#[tokio::test]
async fn unknown_tool_and_bad_arguments_become_error_results_the_model_can_see() {
    let stub = StubServer::start(vec![
        sse_tools(&[
            ("c1", "missing", json!({})),
            ("c2", "add", json!({"a": "x"})),
        ]),
        sse_text("sorry"),
    ])
    .await;
    let agent = agent(model_for(&stub), vec![Arc::new(Add)]);

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "sorry");
    let results = tool_results(&response.context.messages);
    assert!(
        results[0].1.starts_with("Error: unknown tool"),
        "{results:?}"
    );
    assert!(
        results[1].1.starts_with("Error: invalid arguments"),
        "{results:?}"
    );
    assert!(results.iter().all(|r| r.2));
}

#[tokio::test]
async fn http_failure_ends_the_run_with_error_and_keeps_the_history() {
    let stub = StubServer::start(vec![StubReply::status(
        500,
        json!({"error": {"message": "overloaded"}}),
    )])
    .await;
    let agent = agent(model_for(&stub), vec![]);

    let mut stream = agent.run_stream("hi", Context::new());
    let mut saw_error = false;
    let mut done = None;
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::Error(_) => saw_error = true,
            AgentEvent::Done(r) => done = Some(*r),
            _ => {}
        }
    }

    let response = done.expect("done");
    assert!(saw_error);
    assert!(response.error.is_some());
    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(response.message, None);
    assert_eq!(response.context.messages, vec![Message::user("hi")]);
}

#[tokio::test]
async fn a_truncated_model_turn_never_dispatches_tools() {
    // The stream opens a tool call and then ends without a finish reason.
    let stub = StubServer::start(vec![StubReply::sse_raw(vec![
        format!(
            "data: {}\n\n",
            chunk(
                "m",
                json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                       "function": {"name": "probe", "arguments": "{}"}}]}),
                None
            )
        )
        .into_bytes(),
    ])])
    .await;
    let (probe, calls) = Probe::make("probe", Behavior::Ok("x"));
    let agent = agent(model_for(&stub), vec![probe]);

    let response = agent.run("go", Context::new()).await.unwrap();

    assert!(response.error.is_some(), "{response:?}");
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(response.context.messages, vec![Message::user("go")]);
}

// ---------------------------------------------------------------- loop rules (MockModel)

#[tokio::test]
async fn tool_calls_in_one_reply_run_concurrently() {
    let barrier = Arc::new(Barrier::new(2));
    let (a, _) = Probe::make("a", Behavior::Rendezvous(barrier.clone()));
    let (b, _) = Probe::make("b", Behavior::Rendezvous(barrier));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "a", json!({})), call("2", "b", json!({}))]),
        Turn::text("done"),
    ]));
    let agent = agent(model, vec![a, b]);

    let response = tokio::time::timeout(Duration::from_secs(5), agent.run("go", Context::new()))
        .await
        .expect("sequential execution would deadlock on the barrier")
        .unwrap();

    assert_eq!(
        tool_results(&response.context.messages),
        vec![("1", "met", false), ("2", "met", false)]
    );
}

#[tokio::test]
async fn results_are_stored_in_call_order_even_when_they_finish_in_another() {
    let (slow, _) = Probe::make("slow", Behavior::Sleep(Duration::from_millis(150), "slow"));
    let (fast, _) = Probe::make("fast", Behavior::Ok("fast"));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("1", "slow", json!({})),
            call("2", "fast", json!({})),
        ]),
        Turn::text("done"),
    ]));
    let agent = agent(model, vec![slow, fast]);

    let events = collect(agent.run_stream("go", Context::new())).await;

    let completion: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::ToolResult { call_id, .. } => Some(call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(completion, ["2", "1"], "events arrive in completion order");
    let Some(AgentEvent::Done(done)) = events.last() else {
        panic!("done");
    };
    assert_eq!(
        tool_results(&done.context.messages),
        vec![("1", "slow", false), ("2", "fast", false)],
        "history keeps call order"
    );
}

#[tokio::test]
async fn a_panicking_tool_becomes_an_error_result_and_siblings_still_finish() {
    let (bad, _) = Probe::make("bad", Behavior::Panic);
    let (good, _) = Probe::make("good", Behavior::Ok("fine"));
    let (failing, _) = Probe::make("failing", Behavior::Fail);
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("1", "bad", json!({})),
            call("2", "good", json!({})),
            call("3", "failing", json!({})),
        ]),
        Turn::text("recovered"),
    ]));
    let agent = agent(model, vec![bad, good, failing]);

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "recovered");
    assert!(response.summary.usage_incomplete);
    let results = tool_results(&response.context.messages);
    assert_eq!(results[0], ("1", "Error: tool `bad` panicked", true));
    assert_eq!(results[1], ("2", "fine", false));
    assert_eq!(results[2], ("3", "Error: boom", true));
}

#[tokio::test]
async fn a_tool_that_needs_approval_is_not_run() {
    let (gated, calls) = Probe::make("gated", Behavior::NeedsApproval);
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "gated", json!({}))]),
        Turn::text("ok"),
    ]));
    let agent = agent(model, vec![gated]);

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 0);
    assert_eq!(response.finish_reason, FinishReason::Interrupt);
    assert_eq!(response.interrupts().next().unwrap().name, "approval");
}

#[tokio::test]
async fn stop_at_tools_ends_the_run_once_such_a_tool_succeeds() {
    let (submit, _) = Probe::make("submit", Behavior::Ok("submitted"));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "submit", json!({}))]),
        Turn::text("never reached"),
    ]));
    let agent = Agent::builder("a", model.clone())
        .instructions("i")
        .tool_shared(submit)
        .stop_at_tools(["submit"])
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.iterations, 1);
    assert_eq!(model.call_count(), 1);
    assert_eq!(response.text(), "submitted");
    assert!(matches!(response.message, Some(Message::Tool { .. })));
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn a_failed_stop_tool_does_not_end_the_run() {
    let (submit, _) = Probe::make("submit", Behavior::Fail);
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "submit", json!({}))]),
        Turn::text("gave up"),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("i")
        .tool_shared(submit)
        .stop_at_tools(["submit"])
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "gave up");
    assert_eq!(response.iterations, 2);
}

/// A tool that fires `token` while it runs, then succeeds.
struct CancelsWhileRunning {
    name: &'static str,
    token: CancellationToken,
}

#[async_trait]
impl Tool for CancelsWhileRunning {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "cancels the run"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.token.cancel();
        Ok(ToolOutput::new("submitted"))
    }
}

#[tokio::test]
async fn a_stop_tool_that_succeeded_wins_over_a_cancel_that_lands_after() {
    let token = CancellationToken::new();
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![call(
        "1",
        "submit",
        json!({}),
    )])]));
    let agent = Agent::builder("a", model)
        .instructions("i")
        .tool(CancelsWhileRunning {
            name: "submit",
            token: token.clone(),
        })
        .stop_at_tools(["submit"])
        .cancel_policy(CancelPolicy::AfterToolBatch)
        .build()
        .unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), token)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.text(), "submitted");
}

/// Records what a tool can see of the run.
type Seen = Arc<std::sync::Mutex<Vec<(String, Option<Value>)>>>;
struct Spy(Seen);

#[async_trait]
impl Tool for Spy {
    fn name(&self) -> &str {
        "spy"
    }
    fn description(&self) -> &str {
        "records its context"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.0.lock().unwrap().push((
            ctx.agent_name().to_owned(),
            ctx.metadata().get("session").cloned(),
        ));
        Ok(ToolOutput::new("seen"))
    }
}

#[tokio::test]
async fn tools_see_the_run_metadata_and_the_agent_name() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "spy", json!({}))]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("helper", model)
        .instructions("i")
        .tool(Spy(seen.clone()))
        .build()
        .unwrap();
    let mut ctx = Context::new();
    ctx.metadata.insert("session".into(), json!("s-42"));

    agent.run("go", ctx).await.unwrap();

    assert_eq!(
        *seen.lock().unwrap(),
        vec![("helper".to_owned(), Some(json!("s-42")))]
    );
}

fn looping_model(turns: usize) -> Arc<MockModel> {
    Arc::new(MockModel::new((0..turns).map(|i| {
        Turn::tool_calls(vec![call(&format!("c{i}"), "ok", json!({}))])
    })))
}

#[tokio::test]
async fn running_out_of_iterations_ends_with_iteration_limit_and_a_valid_history() {
    let (tool, calls) = Probe::make("ok", Behavior::Ok("y"));
    let model = looping_model(5);
    let agent = Agent::builder("a", model.clone())
        .instructions("i")
        .tool_shared(tool)
        .max_iterations(3)
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::IterationLimit);
    assert_eq!(response.iterations, 3);
    assert_eq!(model.call_count(), 3);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn finalization_reserves_the_last_iteration_for_a_tool_free_answer() {
    let (tool, _) = Probe::make("ok", Behavior::Ok("y"));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c0", "ok", json!({}))]),
        Turn::text("here is my best answer"),
    ]));
    let agent = Agent::builder("a", model.clone())
        .instructions("i")
        .tool_shared(tool)
        .max_iterations(2)
        .finalize_on_exhaustion(true)
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    let requests = model.requests();
    assert_eq!(requests[0].tools.len(), 1);
    assert!(requests[1].tools.is_empty(), "last call is tool-free");
    assert_eq!(response.finish_reason, FinishReason::IterationLimit);
    assert_eq!(response.text(), "here is my best answer");
}

#[tokio::test]
async fn tool_calls_made_in_the_finalization_turn_are_dropped_from_history() {
    let (tool, calls) = Probe::make("ok", Behavior::Ok("y"));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c0", "ok", json!({}))]),
        Turn::tool_calls(vec![call("c1", "ok", json!({}))]),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("i")
        .tool_shared(tool)
        .max_iterations(2)
        .finalize_on_exhaustion(true)
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(calls.load(Ordering::SeqCst), 1, "the stray call never ran");
    assert_eq!(response.finish_reason, FinishReason::IterationLimit);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn context_carries_the_conversation_into_the_next_run() {
    let model = Arc::new(MockModel::from_texts(["first", "second"]));
    let agent = agent(model.clone(), vec![]);

    let one = agent.run("a", Context::new()).await.unwrap();
    let two = agent.run("b", one.context).await.unwrap();

    let second_request = &model.requests()[1];
    assert_eq!(second_request.messages.len(), 4, "system, a, first, b");
    assert_eq!(two.context.messages.len(), 4);
    assert_eq!(two.context.usage, two.usage + Usage::default());
}

// ---------------------------------------------------------------- cancellation

#[tokio::test]
async fn cancelling_a_pending_model_call_ends_the_run_at_once() {
    let stub = StubServer::start(vec![sse_text("late").delayed(Duration::from_secs(30))]).await;
    let agent = Agent::builder("a", model_for(&stub))
        .instructions("i")
        .cancel_message("Stopped.")
        .build()
        .unwrap();
    let token = CancellationToken::new();
    let canceller = token.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        canceller.cancel();
    });

    let response = tokio::time::timeout(
        Duration::from_secs(5),
        agent.run_with_cancel("go", Context::new(), token),
    )
    .await
    .expect("cancellation must not wait for the model")
    .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.text(), "Stopped.");
    assert_eq!(
        response.context.messages,
        vec![Message::user("go"), Message::assistant("Stopped.")]
    );
}

#[tokio::test]
async fn cancelling_before_the_run_makes_no_model_call() {
    let model = Arc::new(MockModel::from_texts(["unused"]));
    let agent = agent(model.clone(), vec![]);
    let token = CancellationToken::new();
    token.cancel();

    let response = agent
        .run_with_cancel("go", Context::new(), token)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(model.call_count(), 0);
    assert_eq!(response.message, None);
}

#[tokio::test]
async fn cancel_before_dispatch_fills_every_slot_and_the_context_is_reusable() {
    let (a, a_calls) = Probe::make("a", Behavior::Ok("A"));
    let (b, b_calls) = Probe::make("b", Behavior::Ok("B"));
    let token = CancellationToken::new();
    let model = Arc::new(CancelWhenTurnEnds {
        inner: MockModel::new([Turn::tool_calls(vec![
            call("1", "a", json!({})),
            call("2", "b", json!({})),
        ])]),
        token: token.clone(),
    });
    let agent = agent(model, vec![a.clone(), b.clone()]);

    let response = agent
        .run_with_cancel("go", Context::new(), token)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(
        a_calls.load(Ordering::SeqCst) + b_calls.load(Ordering::SeqCst),
        0
    );
    let history = &response.context.messages;
    assert_eq!(
        history[1].tool_calls().len(),
        2,
        "the tool-call turn is kept"
    );
    let results = tool_results(history);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].0, "1");
    assert_eq!(results[1].0, "2");
    assert!(results.iter().all(|r| r.2 && r.1.starts_with("Error:")));
    assert_valid_tool_history(history);

    // The same context drives a fresh run, and the model sees a valid transcript.
    let next_model = Arc::new(MockModel::from_texts(["back again"]));
    let next_agent = self::agent(next_model.clone(), vec![a, b]);
    let again = next_agent.run("continue", response.context).await.unwrap();
    assert_eq!(again.text(), "back again");
    assert_valid_tool_history(&next_model.requests()[0].messages);
}

#[tokio::test]
async fn cancel_after_one_sibling_finishes_keeps_its_result_and_fills_the_other() {
    let started = Arc::new(Notify::new());
    let (quick, _) = Probe::make("quick", Behavior::Ok("A"));
    let (stuck, _) = Probe::make(
        "stuck",
        Behavior::Hang {
            started: started.clone(),
            dropped: Arc::new(AtomicUsize::new(0)),
        },
    );
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("1", "stuck", json!({})),
            call("2", "quick", json!({})),
        ]),
        Turn::text("unused"),
    ]));
    let agent = agent(model.clone(), vec![quick, stuck]);
    let token = CancellationToken::new();
    let mut stream = agent.run_stream_with_cancel("go", Context::new(), token.clone());

    let mut final_response = None;
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::ToolResult { call_id, .. } if call_id == "2" => {
                started.notified().await;
                token.cancel();
            }
            AgentEvent::Done(r) => final_response = Some(*r),
            _ => {}
        }
    }

    let response = final_response.expect("done");
    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    let results = tool_results(&response.context.messages);
    assert_eq!(results[0].0, "1");
    assert!(
        results[0].2,
        "the stuck call is an error result: {results:?}"
    );
    assert_eq!(
        results[1],
        ("2", "A", false),
        "the finished sibling is kept"
    );
    assert_valid_tool_history(&response.context.messages);
    assert_eq!(model.call_count(), 1, "no model call after cancelling");

    let next = Arc::new(MockModel::from_texts(["resumed"]));
    let again = self::agent(next.clone(), vec![])
        .run("more", response.context)
        .await
        .unwrap();
    assert_eq!(again.text(), "resumed");
    assert_valid_tool_history(&next.requests()[0].messages);
}

#[tokio::test]
async fn after_tool_batch_policy_lets_running_tools_finish_before_ending() {
    let started = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let (gate, _) = Probe::make(
        "gate",
        Behavior::Gate {
            started: started.clone(),
            release: release.clone(),
        },
    );
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "gate", json!({}))]),
        Turn::text("unused"),
    ]));
    let agent = Agent::builder("a", model.clone())
        .instructions("i")
        .tool_shared(gate)
        .cancel_policy(CancelPolicy::AfterToolBatch)
        .build()
        .unwrap();
    let token = CancellationToken::new();
    let run = tokio::spawn({
        let token = token.clone();
        async move { agent.run_with_cancel("go", Context::new(), token).await }
    });

    started.notified().await;
    token.cancel();
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert!(!run.is_finished(), "the batch is still running");
    release.notify_one();
    let response = run.await.unwrap().unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(
        tool_results(&response.context.messages),
        vec![("1", "released", false)]
    );
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn dropping_the_stream_aborts_tool_calls_in_flight() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicUsize::new(0));
    let (hang, _) = Probe::make(
        "hang",
        Behavior::Hang {
            started: started.clone(),
            dropped: dropped.clone(),
        },
    );
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![call(
        "1",
        "hang",
        json!({}),
    )])]));
    let agent = agent(model, vec![hang]);

    let stream = agent.run_stream("go", Context::new());
    started.notified().await;
    drop(stream);

    tokio::time::timeout(Duration::from_secs(5), async {
        while dropped.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the in-flight tool call is aborted");
}

// ---------------------------------------------------------------- live (opt-in)
//
// Skipped unless the model variable is set, so `cargo test` passes with no model running.
//   TATI_LIVE_OLLAMA_MODEL        model name; TATI_LIVE_OLLAMA_URL optional
//   TATI_LIVE_LLAMA_SERVER_MODEL  model name; TATI_LIVE_LLAMA_SERVER_URL optional
// Assertions check structure, never exact model wording.

fn live_client(
    model_var: &str,
    url_var: &str,
    preset: fn(&str) -> tati::model::OpenAiCompatBuilder,
) -> Option<Arc<dyn ChatModel>> {
    let model = std::env::var(model_var).ok().filter(|m| !m.is_empty())?;
    common::assert_only_live_backend(model_var);
    let mut builder = preset(&model);
    if let Ok(url) = std::env::var(url_var)
        && !url.is_empty()
    {
        builder = builder.base_url(url);
    }
    Some(Arc::new(
        builder.timeout(Duration::from_secs(180)).build().unwrap(),
    ))
}

async fn live_checks(model: Arc<dyn ChatModel>) {
    let agent = Agent::builder("live", model)
        .instructions("You are terse. Use the add tool for arithmetic.")
        .tool(Add)
        .max_iterations(4)
        .finalize_on_exhaustion(true)
        .build()
        .unwrap();

    let response = agent
        .run("What is 17 plus 25? Use the add tool.", Context::new())
        .await
        .unwrap();

    assert_eq!(response.error, None, "{response:?}");
    assert!(matches!(
        response.finish_reason,
        FinishReason::EndTurn | FinishReason::IterationLimit
    ));
    assert!(!response.text().is_empty(), "{response:?}");
    assert!(response.usage.input_tokens > 0);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn live_ollama() {
    let Some(model) = live_client(
        "TATI_LIVE_OLLAMA_MODEL",
        "TATI_LIVE_OLLAMA_URL",
        OpenAiCompatClient::ollama,
    ) else {
        return;
    };
    live_checks(model).await;
}

#[tokio::test]
async fn live_llama_server() {
    let Some(model) = live_client(
        "TATI_LIVE_LLAMA_SERVER_MODEL",
        "TATI_LIVE_LLAMA_SERVER_URL",
        OpenAiCompatClient::llama_server,
    ) else {
        return;
    };
    live_checks(model).await;
}

// ---------------------------------------------------------------- sequential execution

#[derive(serde::Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// Logs when it starts and ends, yielding in between so an overlapping sibling would show.
fn logged(name: &'static str, log: Arc<Mutex<Vec<String>>>) -> Arc<dyn Tool> {
    Arc::new(FunctionTool::new(
        name,
        "logs",
        move |_: NoArgs, _: ToolContext| {
            let log = log.clone();
            async move {
                log.lock().unwrap().push(format!("start {name}"));
                tokio::time::sleep(Duration::from_millis(5)).await;
                log.lock().unwrap().push(format!("end {name}"));
                Ok(ToolOutput::new(name))
            }
        },
    ))
}

fn sequential(model: Arc<dyn ChatModel>, tools: Vec<Arc<dyn Tool>>) -> tati::agent::AgentBuilder {
    let mut builder = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool_execution(ToolExecution::Sequential);
    for tool in tools {
        builder = builder.tool_shared(tool);
    }
    builder
}

fn two_calls(first: &str, second: &str) -> Arc<MockModel> {
    Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("1", first, json!({})),
            call("2", second, json!({})),
        ]),
        Turn::text("done"),
    ]))
}

#[tokio::test]
async fn sequential_calls_never_overlap_and_run_in_model_order() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let tools = vec![logged("a", log.clone()), logged("b", log.clone())];
    let agent = sequential(two_calls("b", "a"), tools).build().unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(
        *log.lock().unwrap(),
        ["start b", "end b", "start a", "end a"]
    );
    assert_eq!(
        tool_results(&response.context.messages),
        vec![("1", "b", false), ("2", "a", false)]
    );
}

#[tokio::test]
async fn sequential_failures_and_unapproved_calls_do_not_stop_later_calls() {
    let (bad, _) = Probe::make("bad", Behavior::Panic);
    let (failing, _) = Probe::make("failing", Behavior::Fail);
    let (gated, gated_calls) = Probe::make("gated", Behavior::NeedsApproval);
    let (good, _) = Probe::make("good", Behavior::Ok("fine"));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("1", "bad", json!({})),
            call("2", "gated", json!({})),
            call("3", "failing", json!({})),
            call("4", "good", json!({})),
        ]),
        Turn::text("done"),
    ]));
    let agent = sequential(model, vec![bad, failing, gated, good])
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();
    let id = paused.interrupts().next().unwrap().id.clone();
    let response = agent
        .resume(paused.context, [(id, json!(false))])
        .await
        .unwrap();

    assert_eq!(response.text(), "done");
    assert_eq!(gated_calls.load(Ordering::SeqCst), 0);
    let results = tool_results(&response.context.messages);
    assert_eq!(results[0], ("1", "Error: tool `bad` panicked", true));
    assert!(results[1].1.contains("denied (permission)"), "{results:?}");
    assert_eq!(results[2], ("3", "Error: boom", true));
    assert_eq!(results[3], ("4", "fine", false));
}

/// Cancels the run as soon as a first tool result is in.
struct CancelAfterResult(CancellationToken);

#[async_trait]
impl Hook for CancelAfterResult {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::AfterToolCall { .. }) {
            self.0.cancel();
        }
        Ok(HookOutcome::Continue)
    }
}

async fn cancelled_after_first_result(policy: CancelPolicy) -> (usize, Vec<(String, bool)>) {
    let (first, _) = Probe::make("first", Behavior::Ok("A"));
    let (second, second_calls) = Probe::make("second", Behavior::Ok("B"));
    let token = CancellationToken::new();
    let agent = sequential(two_calls("first", "second"), vec![first, second])
        .cancel_policy(policy)
        .hook(CancelAfterResult(token.clone()))
        .build()
        .unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), token)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_valid_tool_history(&response.context.messages);
    let results = tool_results(&response.context.messages)
        .into_iter()
        .map(|(_, content, is_error)| (content.to_owned(), is_error))
        .collect();
    (second_calls.load(Ordering::SeqCst), results)
}

#[tokio::test]
async fn sequential_immediate_cancel_keeps_queued_calls_from_starting() {
    let (second_calls, results) = cancelled_after_first_result(CancelPolicy::Immediate).await;

    assert_eq!(second_calls, 0);
    assert_eq!(results[0], ("A".to_owned(), false));
    assert!(results[1].1, "{results:?}");
}

#[tokio::test]
async fn sequential_after_tool_batch_cancel_still_runs_queued_calls() {
    let (second_calls, results) = cancelled_after_first_result(CancelPolicy::AfterToolBatch).await;

    assert_eq!(second_calls, 1);
    assert_eq!(results[1], ("B".to_owned(), false));
}
