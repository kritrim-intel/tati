//! Seam: `Agent::run`, `run_stream` and `resume` with `MockModel` turns that report usage.
//! Asserts when a run stops, what it spent and what its history holds.

mod common;

use futures_core::Stream;
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;
use tati::agent::{
    Agent, AgentBuildError, AgentEvent, Context, DelegateBudget, DelegateTool, RunLimits,
};
use tati::error::ModelError;
use tati::message::{Message, ToolCall, Usage};
use tati::model::{
    BlockDelta, BlockStart, ChannelStream, ChatModel, ChatRequest, ChatResponse, ChatStream,
    ConcurrencyLimit, FinishReason, Retry, RetryControl, RetryEvent, RetryObserver, RetryPolicy,
    StreamEvent,
};
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome, ToolRepairPolicy};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolOutput};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

fn noop() -> FunctionTool {
    FunctionTool::new("noop", "Does nothing.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("ok"))
    })
}

fn usage(input_tokens: u64, output_tokens: u64) -> Usage {
    Usage {
        input_tokens,
        output_tokens,
        cached_tokens: 0,
    }
}

fn calls_noop(id: &str) -> Turn {
    Turn::tool_calls(vec![ToolCall::new(id, "noop", json!({}))]).with_usage(usage(100, 10))
}

fn agent(model: &Arc<MockModel>, limits: RunLimits) -> Agent {
    Agent::builder("helper", model.clone())
        .instructions("Help.")
        .tool(noop())
        .limits(limits)
        .build()
        .unwrap()
}

/// Every tool call in `messages` has exactly one result.
fn assert_paired(messages: &[Message]) {
    for call in messages.iter().flat_map(Message::tool_calls) {
        let results = messages
            .iter()
            .filter(|m| matches!(m, Message::Tool { call_id, .. } if *call_id == call.id))
            .count();
        assert_eq!(results, 1, "{messages:?}");
    }
}

#[tokio::test]
async fn an_output_limit_ends_the_run_after_the_crossing_reply_has_had_its_tools_run() {
    let model = Arc::new(MockModel::new([
        calls_noop("a"),
        calls_noop("b"),
        Turn::text("never asked"),
    ]));
    let response = agent(&model, RunLimits::default().output_tokens(20))
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(model.call_count(), 2);
    assert_eq!(response.usage, usage(200, 20));
    assert!(response.error.is_none());
    assert!(matches!(
        response.context.messages.last(),
        Some(Message::Tool { .. })
    ));
    assert_paired(&response.context.messages);
}

#[tokio::test]
async fn a_total_limit_counts_input_and_output_in_run_and_run_stream() {
    let limits = RunLimits::default().total_tokens(150);
    let turns = || [calls_noop("a"), calls_noop("b"), Turn::text("never asked")];

    let model = Arc::new(MockModel::new(turns()));
    let response = agent(&model, limits)
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(model.call_count(), 2);

    let model = Arc::new(MockModel::new(turns()));
    let mut stream = agent(&model, limits).run_stream("go", Context::new());
    let mut finish = None;
    while let Some(event) = stream.next().await {
        if let AgentEvent::Done(response) = event {
            finish = Some(response.finish_reason);
        }
    }
    assert_eq!(finish, Some(FinishReason::TokenLimit));
}

#[tokio::test]
async fn a_limit_that_is_not_reached_changes_nothing_and_does_not_carry_over_runs() {
    let model = Arc::new(MockModel::new([
        Turn::text("one").with_usage(usage(10, 8)),
        Turn::text("two").with_usage(usage(10, 8)),
    ]));
    let agent = agent(&model, RunLimits::default().output_tokens(10));
    let first = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(first.finish_reason, FinishReason::EndTurn);
    // The context now holds 8 output tokens; the next run still has its own 10.
    let second = agent.run("again", first.context).await.unwrap();
    assert_eq!(second.finish_reason, FinishReason::EndTurn);
    assert_eq!(second.context.usage, usage(20, 16));
}

#[tokio::test]
async fn a_server_that_reports_no_usage_is_not_limited() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("a", "noop", json!({}))]),
        Turn::text("done"),
    ]));
    let response = agent(&model, RunLimits::default().total_tokens(1))
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
}

#[test]
fn a_zero_limit_is_refused() {
    for limits in [
        RunLimits::default().output_tokens(0),
        RunLimits::default().total_tokens(0),
    ] {
        let error = Agent::builder("helper", Arc::new(MockModel::from_texts(["x"])))
            .instructions("Help.")
            .limits(limits)
            .build()
            .err();
        assert_eq!(error, Some(AgentBuildError::ZeroTokenLimit));
    }
}

/// A lead whose only tool is a specialist that keeps calling `noop`.
fn lead(
    lead_limits: RunLimits,
    child_limits: RunLimits,
) -> (Agent, Arc<MockModel>, Arc<MockModel>) {
    let child_model = Arc::new(MockModel::new([
        calls_noop("c1"),
        calls_noop("c2"),
        calls_noop("c3"),
        Turn::text("child done"),
    ]));
    let child = agent(&child_model, child_limits);
    let tool = DelegateTool::builder(DelegateBudget::new(1, 20))
        .specialist("worker", "Works.", &child)
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "d",
            "delegate",
            json!({"role": "worker", "task": "work"}),
        )])
        .with_usage(usage(100, 10)),
        Turn::text("lead done").with_usage(usage(100, 10)),
    ]));
    let lead = Agent::builder("lead", lead_model.clone())
        .instructions("You lead.")
        .tool(tool)
        .limits(lead_limits)
        .build()
        .unwrap();
    (lead, lead_model, child_model)
}

fn only_result(messages: &[Message]) -> (&str, bool) {
    messages
        .iter()
        .find_map(|m| match m {
            Message::Tool {
                content, is_error, ..
            } => Some((content.as_str(), *is_error)),
            _ => None,
        })
        .unwrap()
}

#[tokio::test]
async fn a_parent_limit_stops_a_child_during_the_parent_s_tool_batch() {
    let (lead, lead_model, child_model) =
        lead(RunLimits::default().output_tokens(30), RunLimits::default());
    let response = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    // Lead 10, child 10 + 10: the third child call is never made, nor the lead's second.
    assert_eq!(child_model.call_count(), 2);
    assert_eq!(lead_model.call_count(), 1);
    assert_eq!(response.usage.output_tokens, 30);
    let (content, is_error) = only_result(&response.context.messages);
    assert!(is_error && content.contains("token limit"), "{content}");
    assert_paired(&response.context.messages);
}

#[tokio::test]
async fn a_child_may_have_a_tighter_limit_of_its_own() {
    let (lead, lead_model, child_model) = lead(
        RunLimits::default().output_tokens(1000),
        RunLimits::default().output_tokens(10),
    );
    let response = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(child_model.call_count(), 1);
    assert_eq!(lead_model.call_count(), 2);
}

#[tokio::test]
async fn a_resumed_run_keeps_what_it_had_spent() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("a", "guarded", json!({}))]).with_usage(usage(100, 10)),
        Turn::text("never asked"),
    ]));
    let guarded = FunctionTool::new("guarded", "Needs approval.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("ok"))
    })
    .with_approval(Approval::Always);
    let agent = Agent::builder("helper", model.clone())
        .instructions("Help.")
        .tool(guarded)
        .limits(RunLimits::default().output_tokens(10))
        .build()
        .unwrap();
    let paused = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);

    // The pause survives serialisation with its spend.
    let saved = serde_json::to_string(&paused.context).unwrap();
    let context: Context = serde_json::from_str(&saved).unwrap();
    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    let done = agent.resume(context, answers).await.unwrap();

    assert_eq!(done.finish_reason, FinishReason::TokenLimit);
    assert_eq!(model.call_count(), 1);
    assert_paired(&done.context.messages);
}

/// A server that reports usage and then ends a reply whose tool arguments are not JSON.
struct Malformed(std::sync::atomic::AtomicUsize);

#[async_trait::async_trait]
impl ChatModel for Malformed {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
        Err(ModelError::InvalidRequest("streaming only".into()))
    }

    async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        let (tx, stream) = ChannelStream::channel(8);
        for event in [
            StreamEvent::ContentStart {
                index: 0,
                block: BlockStart::ToolCall {
                    id: "a".into(),
                    name: "noop".into(),
                },
            },
            StreamEvent::ContentDelta {
                index: 0,
                delta: BlockDelta::ToolArguments("{".into()),
            },
            StreamEvent::Usage(usage(100, 10)),
            StreamEvent::MessageStop {
                finish_reason: FinishReason::ToolUse,
            },
        ] {
            tx.try_send(Ok(event)).unwrap();
        }
        Ok(stream.boxed())
    }
}

#[tokio::test]
async fn a_malformed_reply_spends_against_the_limit() {
    let model = Arc::new(Malformed(std::sync::atomic::AtomicUsize::new(0)));
    let agent = Agent::builder("helper", model.clone())
        .instructions("Help.")
        .tool(noop())
        .tool_repair(ToolRepairPolicy::new(3))
        .limits(RunLimits::default().output_tokens(10))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(model.0.load(Ordering::SeqCst), 1);
    assert_eq!(response.usage, usage(100, 10));
}

/// Holds a run before its model call until another run has spent, after saying it got there.
struct Wait {
    entered: Arc<Notify>,
    spent: Arc<Notify>,
}

#[async_trait::async_trait]
impl Hook for Wait {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::BeforeModelCall { .. }) {
            self.entered.notify_one();
            self.spent.notified().await;
        }
        Ok(HookOutcome::Continue)
    }
}

/// Waits for the other run to be about to call, then spends and says so.
struct Signal {
    entered: Arc<Notify>,
    spent: Arc<Notify>,
}

#[async_trait::async_trait]
impl Hook for Signal {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        match event.kind {
            HookKind::BeforeModelCall { .. } => self.entered.notified().await,
            HookKind::AfterModelCall { .. } => self.spent.notify_one(),
            _ => {}
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn a_child_still_waiting_to_call_does_not_call_once_a_sibling_has_spent_the_limit() {
    let entered = Arc::new(Notify::new());
    let spent = Arc::new(Notify::new());
    let reply = || {
        Arc::new(MockModel::new(
            [Turn::text("ok").with_usage(usage(100, 10))],
        ))
    };
    let (slow_model, fast_model) = (reply(), reply());
    let slow = Agent::builder("slow", slow_model.clone())
        .instructions("Work.")
        .hook(Wait {
            entered: entered.clone(),
            spent: spent.clone(),
        })
        .build()
        .unwrap();
    let fast = Agent::builder("fast", fast_model.clone())
        .instructions("Work.")
        .hook(Signal { entered, spent })
        .build()
        .unwrap();
    let tool = DelegateTool::builder(DelegateBudget::new(1, 20))
        .specialist("slow", "Works.", &slow)
        .specialist("fast", "Works.", &fast)
        .build()
        .unwrap();
    let delegate =
        |id: &str, role: &str| ToolCall::new(id, "delegate", json!({"role": role, "task": "work"}));
    let lead_model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        delegate("s", "slow"),
        delegate("f", "fast"),
    ])
    .with_usage(usage(100, 10))]));
    let lead = Agent::builder("lead", lead_model)
        .instructions("You lead.")
        .tool(tool)
        .limits(RunLimits::default().output_tokens(20))
        .build()
        .unwrap();
    let response = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(fast_model.call_count(), 1);
    assert_eq!(slow_model.call_count(), 0);
}

fn delegate(id: &str, role: &str) -> ToolCall {
    ToolCall::new(id, "delegate", json!({"role": role, "task": "work"}))
}

/// Holds a retry until another run has spent, after saying it got there.
struct HoldRetry {
    entered: Arc<Notify>,
    spent: Arc<Notify>,
}

#[async_trait::async_trait]
impl RetryObserver for HoldRetry {
    async fn on_retry(&self, _: &RetryEvent) -> RetryControl {
        self.entered.notify_one();
        self.spent.notified().await;
        RetryControl::Continue
    }
}

#[tokio::test]
async fn a_retry_does_not_call_once_a_sibling_has_spent_the_limit() {
    let entered = Arc::new(Notify::new());
    let spent = Arc::new(Notify::new());
    let slow_model = Arc::new(MockModel::new([
        Turn::error(ModelError::Transport("reset".into())),
        Turn::text("ok").with_usage(usage(100, 10)),
    ]));
    let retrying = Retry::builder(slow_model.clone())
        .policy(RetryPolicy::default().with_initial_delay(Duration::from_millis(1)))
        .observer(Arc::new(HoldRetry {
            entered: entered.clone(),
            spent: spent.clone(),
        }))
        .build()
        .unwrap();
    let fast_model = Arc::new(MockModel::new(
        [Turn::text("ok").with_usage(usage(100, 10))],
    ));
    let slow = Agent::builder("slow", Arc::new(retrying))
        .instructions("Work.")
        .build()
        .unwrap();
    let fast = Agent::builder("fast", fast_model.clone())
        .instructions("Work.")
        .hook(Signal { entered, spent })
        .build()
        .unwrap();
    let tool = DelegateTool::builder(DelegateBudget::new(1, 20))
        .specialist("slow", "Works.", &slow)
        .specialist("fast", "Works.", &fast)
        .build()
        .unwrap();
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        delegate("1", "slow"),
        delegate("2", "fast"),
    ])]));
    let agent = Agent::builder("lead", model)
        .instructions("Lead.")
        .tool(tool)
        .limits(RunLimits::default().output_tokens(10))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(fast_model.call_count(), 1);
    assert_eq!(slow_model.call_count(), 1, "the retry was not made");
}

#[tokio::test]
async fn a_blocked_call_gives_its_delegation_turn_back() {
    let entered = Arc::new(Notify::new());
    let spent = Arc::new(Notify::new());
    let reply = || {
        Arc::new(MockModel::new(
            [Turn::text("ok").with_usage(usage(100, 10))],
        ))
    };
    let slow = Agent::builder("slow", reply())
        .instructions("Work.")
        .max_iterations(1)
        .hook(Wait {
            entered: entered.clone(),
            spent: spent.clone(),
        })
        .build()
        .unwrap();
    let fast = Agent::builder("fast", reply())
        .instructions("Work.")
        .max_iterations(1)
        .hook(Signal { entered, spent })
        .build()
        .unwrap();
    let leaves = DelegateTool::builder(DelegateBudget::new(2, 6))
        .specialist("slow", "Works.", &slow)
        .specialist("fast", "Works.", &fast)
        .build()
        .unwrap();
    let mid_model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        delegate("1", "slow"),
        delegate("2", "fast"),
    ])]));
    let mid = Agent::builder("mid", mid_model)
        .instructions("Split the work.")
        .tool(leaves)
        .limits(RunLimits::default().output_tokens(10))
        .build()
        .unwrap();
    let top = DelegateTool::builder(DelegateBudget::new(2, 6))
        .specialist("mid", "Works.", &mid)
        .build()
        .unwrap();
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("a", "mid")]),
        Turn::tool_calls(vec![ToolCall::new("b", "noop", json!({}))]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("lead", model.clone())
        .instructions("Lead.")
        .tool(top)
        .tool(noop())
        .build()
        .unwrap();
    agent.run("go", Context::new()).await.unwrap();

    // Six turns: lead 3, mid 1, fast 1. Had the blocked call kept its turn, the lead's
    // third would be its last and offer no tools.
    assert!(!model.requests()[2].tools.is_empty());
}

/// Reports its usage, then never finishes.
struct Hangs;

#[async_trait::async_trait]
impl ChatModel for Hangs {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
        unreachable!("the loop streams")
    }

    async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
        let (tx, stream) = ChannelStream::channel(2);
        tx.try_send(Ok(StreamEvent::Usage(usage(100, 10)))).unwrap();
        tokio::spawn(async move { tx.closed().await });
        Ok(stream.boxed())
    }
}

#[tokio::test]
async fn usage_reported_before_a_cancel_is_counted() {
    let agent = Agent::builder("helper", Arc::new(Hangs))
        .instructions("Help.")
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let mut stream = agent.run_stream_with_cancel("go", Context::new(), cancel.clone());
    let mut response = None;
    while let Some(event) = poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await {
        match event {
            AgentEvent::Model(StreamEvent::Usage(_)) => cancel.cancel(),
            AgentEvent::Done(done) => response = Some(done),
            _ => {}
        }
    }
    let response = response.unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.usage, usage(100, 10));
    assert_eq!(response.context.usage, usage(100, 10));
}

/// A model that holds the endpoint until told to go, then answers with usage.
struct Slowly {
    holding: Arc<Notify>,
    go: Arc<Notify>,
}

#[async_trait::async_trait]
impl ChatModel for Slowly {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
        unreachable!("the loop streams")
    }

    async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
        self.holding.notify_one();
        self.go.notified().await;
        // The sibling is now queued behind this call.
        tokio::time::sleep(Duration::from_millis(30)).await;
        let (tx, stream) = ChannelStream::channel(8);
        for event in [
            StreamEvent::ContentStart {
                index: 0,
                block: BlockStart::Text,
            },
            StreamEvent::ContentDelta {
                index: 0,
                delta: BlockDelta::Text("ok".into()),
            },
            StreamEvent::Usage(usage(100, 10)),
            StreamEvent::MessageStop {
                finish_reason: FinishReason::EndTurn,
            },
        ] {
            tx.try_send(Ok(event)).unwrap();
        }
        Ok(stream.boxed())
    }
}

/// Runs before the model call, once the other run holds the endpoint, and says it is queued.
struct Queue {
    holding: Arc<Notify>,
    go: Arc<Notify>,
}

#[async_trait::async_trait]
impl Hook for Queue {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::BeforeModelCall { .. }) {
            self.holding.notified().await;
            self.go.notify_one();
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn a_call_queued_for_the_endpoint_does_not_call_once_the_holder_has_spent_the_limit() {
    let holding = Arc::new(Notify::new());
    let go = Arc::new(Notify::new());
    let endpoint = ConcurrencyLimit::new(1);
    let queued_backend = Arc::new(MockModel::new(
        [Turn::text("ok").with_usage(usage(100, 10))],
    ));
    let holder = Retry::builder(Arc::new(Slowly {
        holding: holding.clone(),
        go: go.clone(),
    }))
    .limit(endpoint.clone())
    .build()
    .unwrap();
    let queued = Retry::builder(queued_backend.clone())
        .limit(endpoint)
        .build()
        .unwrap();
    let first = Agent::builder("first", Arc::new(holder))
        .instructions("Work.")
        .build()
        .unwrap();
    let second = Agent::builder("second", Arc::new(queued))
        .instructions("Work.")
        .hook(Queue { holding, go })
        .build()
        .unwrap();
    let tool = DelegateTool::builder(DelegateBudget::new(1, 20))
        .specialist("first", "Works.", &first)
        .specialist("second", "Works.", &second)
        .build()
        .unwrap();
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![
        delegate("1", "first"),
        delegate("2", "second"),
    ])]));
    let agent = Agent::builder("lead", model)
        .instructions("Lead.")
        .tool(tool)
        .limits(RunLimits::default().output_tokens(10))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(
        queued_backend.call_count(),
        0,
        "it was admitted after the wait"
    );
}

/// Reports usage, then waits for the caller's first output; there is none.
struct UsageThenSilence;

#[async_trait::async_trait]
impl ChatModel for UsageThenSilence {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
        unreachable!("the loop streams")
    }

    async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
        let (tx, stream) = ChannelStream::channel(2);
        tx.try_send(Ok(StreamEvent::Usage(usage(100, 10)))).unwrap();
        tokio::spawn(async move { tx.closed().await });
        Ok(stream.boxed())
    }
}

/// Cancels the run when the model call has been going for a moment.
struct CancelSoon(CancellationToken);

#[async_trait::async_trait]
impl Hook for CancelSoon {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::BeforeModelCall { .. }) {
            let token = self.0.clone();
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_millis(50)).await;
                token.cancel();
            });
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn usage_read_by_a_retry_before_a_cancel_is_counted() {
    let cancel = CancellationToken::new();
    let agent = Agent::builder("helper", Arc::new(Retry::new(Arc::new(UsageThenSilence))))
        .instructions("Help.")
        .hook(CancelSoon(cancel.clone()))
        .build()
        .unwrap();
    let response = agent
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.usage, usage(100, 10));
}

// ------------------------------------------------------------------ live (opt-in)
//
// Budget exhaustion on a real model: set `TATI_LIVE_OLLAMA_MODEL` or
// `TATI_LIVE_LLAMA_SERVER_MODEL` (each with an optional `_URL`) to run. A tiny
// total-token limit must stop the run after the crossing reply's tools ran.

#[derive(Deserialize, schemars::JsonSchema)]
struct AddArgs {
    a: i64,
    b: i64,
}

async fn live_token_limit(
    model_var: &str,
    url_var: &str,
    preset: fn(&str) -> tati::model::OpenAiCompatBuilder,
) {
    let Some(model) = std::env::var(model_var).ok().filter(|m| !m.is_empty()) else {
        return;
    };
    common::assert_only_live_backend(model_var);
    let runs: usize = std::env::var("TATI_LIVE_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mut limited = 0;
    for _ in 0..runs {
        let mut builder = preset(&model);
        if let Ok(url) = std::env::var(url_var)
            && !url.is_empty()
        {
            builder = builder.base_url(url);
        }
        let client: Arc<dyn ChatModel> =
            Arc::new(builder.timeout(Duration::from_secs(180)).build().unwrap());
        let add = FunctionTool::new(
            "add",
            "Add two integers a and b.",
            |args: AddArgs, _: tati::tool::ToolContext| async move {
                Ok(ToolOutput::new((args.a + args.b).to_string()))
            },
        );
        let agent = Agent::builder("live", client)
            .instructions("Use the add tool for arithmetic.")
            .tool(add)
            .limits(RunLimits::default().total_tokens(100))
            .build()
            .unwrap();
        let response = agent
            .run("What is 17 plus 25? Use the add tool.", Context::new())
            .await
            .unwrap();
        assert!(response.error.is_none(), "{response:?}");
        assert!(!response.summary.usage_incomplete, "{response:?}");
        assert_paired(&response.context.messages);
        if response.finish_reason == FinishReason::TokenLimit {
            limited += 1;
        }
    }
    println!("{model_var}: token limit stopped {limited}/{runs} runs");
    // A structural budget check should not pass on a single lucky run.
    assert!(limited * 2 > runs, "token limit did not stop most runs");
}

#[tokio::test]
async fn live_ollama_token_limit_stops_the_run() {
    live_token_limit(
        "TATI_LIVE_OLLAMA_MODEL",
        "TATI_LIVE_OLLAMA_URL",
        tati::model::OpenAiCompatClient::ollama,
    )
    .await;
}

#[tokio::test]
async fn live_llama_server_token_limit_stops_the_run() {
    live_token_limit(
        "TATI_LIVE_LLAMA_SERVER_MODEL",
        "TATI_LIVE_LLAMA_SERVER_URL",
        tati::model::OpenAiCompatClient::llama_server,
    )
    .await;
}
