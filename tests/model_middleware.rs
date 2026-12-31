//! Seam: `Agent::run` with model middleware and plugins, over a `MockModel`. A middleware
//! sees the request, may change it, answer alone, call the rest of the chain again or change
//! the reply, and hooks fire once per model call of the loop whatever it does.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tati::agent::{Agent, AgentBuilder, Context, Plugin};
use tati::error::ModelError;
use tati::message::{Message, Usage};
use tati::model::{
    Candidate, ChatRequest, ChatResponse, ChatStream, FinishReason, ModelContext, ModelMiddleware,
    Next, Retry, RetryPolicy, Router, map_reply, map_request, reply_stream,
};
use tati::runtime::{
    ContextBudget, ContextPolicy, Hook, HookError, HookEvent, HookKind, HookOutcome,
};
use tati::testing::{ManualClock, MockModel, Turn};
use tokio_util::sync::CancellationToken;

type Log = Arc<Mutex<Vec<String>>>;

fn note(log: &Log, text: impl Into<String>) {
    log.lock().unwrap().push(text.into());
}

fn agent(model: &Arc<MockModel>) -> AgentBuilder {
    Agent::builder("helper", model.clone()).instructions("Be brief.")
}

fn system_of(request: &ChatRequest) -> String {
    request.messages[0].content().to_owned()
}

/// Counts the model calls the loop makes, as the hooks see them.
struct Counting(Log);

#[async_trait]
impl Hook for Counting {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        match event.kind {
            HookKind::BeforeModelCall { .. } => note(&self.0, "before"),
            HookKind::AfterModelCall { .. } => note(&self.0, "after"),
            _ => {}
        }
        Ok(HookOutcome::Continue)
    }
}

/// Notes before and after, under its own name.
struct Around(&'static str, Log);

#[async_trait]
impl ModelMiddleware for Around {
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        note(&self.1, format!("{} before", self.0));
        let stream = next.run(ctx.request).await;
        note(&self.1, format!("{} after", self.0));
        stream
    }
}

#[tokio::test]
async fn without_middleware_a_call_goes_straight_to_the_model() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(response.text(), "ok");
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn a_middleware_can_change_the_request() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    agent(&model)
        .model_middleware(map_request(|mut request| {
            if let Message::System { content } = &mut request.messages[0] {
                content.push_str(" Always answer in French.");
            }
            request
        }))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(
        system_of(&model.requests()[0]),
        "Be brief. Always answer in French."
    );
}

/// Answers every call itself, once the first has been answered by the model.
struct Cache(Mutex<Option<ChatResponse>>);

#[async_trait]
impl ModelMiddleware for Cache {
    fn usage_tracked(&self) -> bool {
        true
    }

    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        if let Some(hit) = self.0.lock().unwrap().clone() {
            return Ok(reply_stream(&hit));
        }
        let mut stream = next.run(ctx.request).await?;
        let mut reply = tati::model::StreamAccumulator::new();
        while let Some(event) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            reply.push(&event?);
        }
        let response = reply.finish()?;
        *self.0.lock().unwrap() = Some(response.clone());
        Ok(reply_stream(&response))
    }
}

#[tokio::test]
async fn a_middleware_can_answer_without_calling_the_model() {
    let usage = Usage {
        input_tokens: 9,
        output_tokens: 3,
        cached_tokens: 1,
    };
    let model = Arc::new(MockModel::new([Turn::text("fresh").with_usage(usage)]));
    let agent = agent(&model)
        .model_middleware(Cache(Mutex::new(None)))
        .build()
        .unwrap();

    let first = agent.run("go", Context::new()).await.unwrap();
    let second = agent.run("go again", Context::new()).await.unwrap();

    assert_eq!(first.text(), "fresh");
    assert_eq!(second.text(), "fresh");
    assert_eq!(first.usage, usage);
    assert_eq!(second.usage, Usage::default());
    assert!(!first.summary.usage_incomplete && !second.summary.usage_incomplete);
    assert_eq!(model.call_count(), 1, "the second call came from the cache");
}

#[tokio::test]
async fn a_cache_hit_still_counts_against_a_context_budget() {
    let model = Arc::new(MockModel::from_texts(["fresh"]));
    let agent = agent(&model)
        .context_policy(ContextPolicy::new(ContextBudget::below_floor(2_000, 0)))
        .model_middleware(Cache(Mutex::new(None)))
        .build()
        .unwrap();
    agent.run("go", Context::new()).await.unwrap();
    let hit = agent.run("again", Context::new()).await.unwrap();
    assert_eq!(hit.text(), "fresh");
    assert_eq!(model.call_count(), 1);
}

/// Asks the rest of the chain twice, throws the first reply away before any event leaves, and
/// returns the second.
struct AskTwice;

#[async_trait]
impl ModelMiddleware for AskTwice {
    fn usage_tracked(&self) -> bool {
        true
    }

    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        drop(next.run(ctx.request.clone()).await?);
        next.run(ctx.request).await
    }
}

#[tokio::test]
async fn hooks_fire_once_per_call_when_a_middleware_calls_the_model_again() {
    let model = Arc::new(MockModel::from_texts(["first", "second"]));
    let log: Log = Arc::default();
    let response = agent(&model)
        .hook(Counting(log.clone()))
        .model_middleware(AskTwice)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(response.text(), "second");
    assert!(response.summary.usage_incomplete);
    assert_eq!(model.call_count(), 2);
    assert_eq!(*log.lock().unwrap(), ["before", "after"]);
}

#[tokio::test]
async fn the_reply_can_be_changed() {
    let model = Arc::new(MockModel::from_texts(["quiet"]));
    let response = agent(&model)
        .model_middleware(map_reply(|mut reply| {
            reply.message = Message::assistant(reply.message.content().to_uppercase());
            reply
        }))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(response.text(), "QUIET");
}

struct Provides(Log);

impl Plugin for Provides {
    fn name(&self) -> &str {
        "provides"
    }

    fn model_middleware(&self) -> Vec<Arc<dyn ModelMiddleware>> {
        vec![Arc::new(Around("plugin", self.0.clone()))]
    }
}

#[tokio::test]
async fn middleware_runs_in_registration_order_and_a_plugins_comes_after_the_agents() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let log: Log = Arc::default();
    agent(&model)
        .model_middleware(Around("outer", log.clone()))
        .plugin(Provides(log.clone()))
        .model_middleware(Around("late", log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(
        *log.lock().unwrap(),
        [
            "outer before",
            "plugin before",
            "late before",
            "late after",
            "plugin after",
            "outer after"
        ]
    );
}

struct NoModel;

#[async_trait]
impl Hook for NoModel {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        match event.kind {
            HookKind::BeforeModelCall { .. } => Err(HookError::new("not allowed")),
            _ => Ok(HookOutcome::Continue),
        }
    }
}

#[tokio::test]
async fn a_hook_that_refuses_the_call_means_no_middleware_runs() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let log: Log = Arc::default();
    let error = agent(&model)
        .hook(NoModel)
        .model_middleware(Around("m", log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap_err();
    assert!(matches!(error, tati::Error::Hook(_)), "{error:?}");
    assert!(log.lock().unwrap().is_empty());
    assert_eq!(model.call_count(), 0);
}

/// Never answers, and tells when its future is dropped.
struct Stuck(Arc<AtomicBool>, Arc<tokio::sync::Notify>);

struct Dropped(Arc<AtomicBool>);

impl Drop for Dropped {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[async_trait]
impl ModelMiddleware for Stuck {
    fn usage_tracked(&self) -> bool {
        true
    }

    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        let _guard = Dropped(self.0.clone());
        let mut stream = next.run(ctx.request).await?;
        while let Some(event) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            if matches!(event?, tati::model::StreamEvent::Usage(_)) {
                break;
            }
        }
        self.1.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn cancelling_the_run_drops_the_middleware() {
    let usage = Usage {
        input_tokens: 4,
        output_tokens: 2,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new([Turn::text("spent").with_usage(usage)]));
    let dropped = Arc::new(AtomicBool::new(false));
    let started = Arc::new(tokio::sync::Notify::new());
    let agent = agent(&model)
        .model_middleware(Stuck(dropped.clone(), started.clone()))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        started.notified().await;
        trigger.cancel();
    });

    let response = tokio::time::timeout(
        Duration::from_secs(5),
        agent.run_with_cancel("go", Context::new(), cancel),
    )
    .await
    .expect("cancellation must not wait for the middleware")
    .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.usage, usage);
    assert!(response.summary.usage_incomplete);
    assert!(dropped.load(Ordering::SeqCst));
}

struct Refuses;

#[async_trait]
impl ModelMiddleware for Refuses {
    async fn call(&self, _: ModelContext, _: Next<'_>) -> Result<ChatStream, ModelError> {
        Err(ModelError::Auth("no key".into()))
    }
}

#[tokio::test]
async fn an_error_before_the_first_event_is_a_model_error() {
    let model = Arc::new(MockModel::from_texts(["unused"]));
    let log: Log = Arc::default();
    let result = agent(&model)
        .hook(Counting(log.clone()))
        .model_middleware(Refuses)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    // The loop's normal handling: the run ends with the model error.
    assert_eq!(result.finish_reason, FinishReason::Error);
    assert_eq!(result.error, Some(ModelError::Auth("no key".into())));
    assert_eq!(model.call_count(), 0);
    assert_eq!(*log.lock().unwrap(), ["before", "after"]);
}

/// Sends a request built from nothing but the messages, as a careless middleware would.
struct FromScratch;

#[async_trait]
impl ModelMiddleware for FromScratch {
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        next.run(ChatRequest::new(ctx.request.messages)).await
    }
}

struct StopAtRetry;

#[async_trait]
impl Hook for StopAtRetry {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        match event.kind {
            HookKind::Retry(_) => Err(HookError::new("stop")),
            _ => Ok(HookOutcome::Continue),
        }
    }
}

#[tokio::test]
async fn a_hook_veto_still_stops_a_router_fallback_through_a_rebuilt_request() {
    let flaky = Arc::new(MockModel::new([
        Turn::error(ModelError::Transport("down".into())),
        Turn::text("retry"),
    ]));
    let retry = Retry::builder(flaky.clone())
        .policy(RetryPolicy::default().with_max_attempts(3))
        .clock(Arc::new(ManualClock::new()))
        .build()
        .unwrap();
    let spare = Arc::new(MockModel::from_texts(["never"]));
    let router = Router::fallback([
        Candidate::new("flaky", Arc::new(retry)),
        Candidate::new("spare", spare.clone()),
    ])
    .unwrap();

    let error = Agent::builder("helper", Arc::new(router))
        .instructions("Be brief.")
        .hook(StopAtRetry)
        .model_middleware(FromScratch)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap_err();

    assert!(matches!(error, tati::Error::Hook(_)), "{error:?}");
    assert_eq!(spare.call_count(), 0, "the veto stopped the fallback");
}

#[tokio::test]
async fn map_output_changes_every_tool_result_the_model_sees() {
    use serde::Deserialize;
    use tati::message::ToolCall;
    use tati::tool::{FunctionTool, ToolOutput, map_output};

    #[derive(Deserialize, schemars::JsonSchema)]
    struct NoArgs {}

    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c1", "work", serde_json::json!({}))]),
        Turn::text("done"),
    ]));
    let work = FunctionTool::new("work", "Works.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("raw"))
    });
    let response = agent(&model)
        .tool(work)
        .tool_middleware(map_output(|mut output| {
            output.content = output.content.to_uppercase();
            output
        }))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    let result = response
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap();
    assert_eq!(result.content(), "RAW");
}

/// Asks again after the first answer failed, whatever the reason.
struct AskAgainAfterError;

#[async_trait]
impl ModelMiddleware for AskAgainAfterError {
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        match next.run(ctx.request.clone()).await {
            Ok(stream) => Ok(stream),
            Err(_) => next.run(ctx.request).await,
        }
    }
}

#[tokio::test]
async fn a_second_try_after_a_hook_veto_does_not_reach_the_model_again() {
    let flaky = Arc::new(MockModel::new([
        Turn::error(ModelError::Transport("down".into())),
        Turn::text("would answer"),
    ]));
    let retry = Retry::builder(flaky.clone())
        .policy(RetryPolicy::default().with_max_attempts(3))
        .clock(Arc::new(ManualClock::new()))
        .build()
        .unwrap();

    let error = Agent::builder("helper", Arc::new(retry))
        .instructions("Be brief.")
        .hook(StopAtRetry)
        .model_middleware(AskAgainAfterError)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap_err();

    assert!(matches!(error, tati::Error::Hook(_)), "{error:?}");
    assert_eq!(flaky.call_count(), 1, "the veto ended the call");
}

/// Reports its usage, then fails before the reply is complete.
struct UsageThenFail;

#[async_trait]
impl tati::model::ChatModel for UsageThenFail {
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
        Err(ModelError::Transport("cut".into()))
    }

    async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
        use tati::message::Usage;
        use tati::model::{ChannelStream, StreamEvent};
        let (tx, stream) = ChannelStream::channel(4);
        let usage = Usage {
            input_tokens: 11,
            output_tokens: 3,
            cached_tokens: 0,
        };
        tx.try_send(Ok(StreamEvent::MessageStart { model: None }))
            .unwrap();
        tx.try_send(Ok(StreamEvent::Usage(usage))).unwrap();
        tx.try_send(Err(ModelError::Transport("cut".into())))
            .unwrap();
        Ok(stream.boxed())
    }
}

#[tokio::test]
async fn map_reply_keeps_the_usage_of_a_reply_that_fails_midway() {
    for mapped in [false, true] {
        let builder = Agent::builder("helper", Arc::new(UsageThenFail)).instructions("Be brief.");
        let builder = if mapped {
            builder.model_middleware(map_reply(|reply| reply))
        } else {
            builder
        };
        let response = builder
            .build()
            .unwrap()
            .run("go", Context::new())
            .await
            .unwrap();
        assert_eq!(response.finish_reason, FinishReason::Error);
        assert_eq!(response.error, Some(ModelError::Transport("cut".into())));
        assert_eq!(
            response.usage.input_tokens, 11,
            "usage is counted (middleware: {mapped})"
        );
    }
}

struct DrainThenAsk;

#[async_trait]
impl ModelMiddleware for DrainThenAsk {
    fn usage_tracked(&self) -> bool {
        true
    }

    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        let mut first = next.run(ctx.request.clone()).await?;
        while let Some(event) = std::future::poll_fn(|cx| first.as_mut().poll_next(cx)).await {
            event?;
        }
        next.run(ctx.request).await
    }
}

#[tokio::test]
async fn fully_read_discarded_calls_are_counted_once() {
    let first = Usage {
        input_tokens: 11,
        output_tokens: 2,
        cached_tokens: 1,
    };
    let second = Usage {
        input_tokens: 5,
        output_tokens: 3,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new([
        Turn::text("discarded").with_usage(first),
        Turn::text("kept").with_usage(second),
    ]));
    let response = agent(&model)
        .model_middleware(DrainThenAsk)
        .model_middleware(map_reply(|reply| reply))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(response.text(), "kept");
    assert_eq!(response.usage, first + second);
    assert!(!response.summary.usage_incomplete);
}

#[tokio::test]
async fn discarded_reply_spends_budget_before_next_call() {
    let spent = Usage {
        input_tokens: 11,
        output_tokens: 2,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new([Turn::text("discarded").with_usage(spent)]));
    let log: Log = Arc::default();
    let response = agent(&model)
        .hook(ObserveLimitUsage(log.clone()))
        .model_middleware(DrainThenAsk)
        .limits(tati::agent::RunLimits::default().output_tokens(2))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(model.call_count(), 1);
    assert_eq!(response.usage, spent);
    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(*log.lock().unwrap(), ["11"]);
}

struct ObserveLimitUsage(Log);

#[async_trait]
impl Hook for ObserveLimitUsage {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if let HookKind::AfterModelCall {
            finish_reason: Some(FinishReason::TokenLimit),
            usage,
            ..
        } = &event.kind
        {
            note(&self.0, usage.input_tokens.to_string());
        }
        Ok(HookOutcome::Continue)
    }
}

struct CancelAtRetry(CancellationToken);

#[async_trait]
impl Hook for CancelAtRetry {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::Retry(_)) {
            self.0.cancel();
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn cancelling_during_retry_keeps_usage_buffered_below_middleware() {
    let model = Retry::builder(Arc::new(UsageThenFail)).build().unwrap();
    let cancel = CancellationToken::new();
    let response = Agent::builder("helper", Arc::new(model))
        .instructions("Be brief.")
        .model_middleware(map_request(|request| request))
        .hook(CancelAtRetry(cancel.clone()))
        .build()
        .unwrap()
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 11,
            output_tokens: 3,
            cached_tokens: 0
        }
    );
    assert!(response.summary.usage_incomplete);
}

#[tokio::test]
async fn dropping_a_retry_stream_keeps_its_buffered_usage() {
    let model = Retry::builder(Arc::new(UsageThenFail))
        .policy(RetryPolicy::default().with_max_attempts(1))
        .build()
        .unwrap();
    let response = Agent::builder("helper", Arc::new(model))
        .instructions("Be brief.")
        .model_middleware(AskTwice)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    assert_eq!(
        response.usage,
        Usage {
            input_tokens: 22,
            output_tokens: 6,
            cached_tokens: 0
        }
    );
    assert!(response.summary.usage_incomplete);
}
