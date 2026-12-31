//! Test helpers for code built on tati. [`MockModel`] is a scripted [`ChatModel`] that
//! replays a fixed list of turns and records every request it receives, so agent loops can
//! be exercised fast and deterministically without a server.

use std::collections::VecDeque;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use async_trait::async_trait;

use crate::error::ModelError;
use crate::message::{Message, ToolCall, Usage};
use crate::model::{
    ChannelStream, CharTokenEstimator, ChatModel, ChatRequest, ChatResponse, ChatStream, Clock,
    FinishReason, JitterSource, ModelInfo, TokenCount, request_tokens, response_to_events,
};

pub mod conformance;

/// One scripted model reply: either a response or an error.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    outcome: Result<Reply, ModelError>,
}

#[derive(Debug, Clone, PartialEq)]
struct Reply {
    content: String,
    reasoning: Option<String>,
    tool_calls: Vec<ToolCall>,
    usage: Usage,
    finish_reason: Option<FinishReason>,
    stream_failure: Option<ModelError>,
}

impl Turn {
    fn reply(content: String, tool_calls: Vec<ToolCall>) -> Self {
        Self {
            outcome: Ok(Reply {
                content,
                reasoning: None,
                tool_calls,
                usage: Usage::default(),
                finish_reason: None,
                stream_failure: None,
            }),
        }
    }

    /// A plain text answer. Finishes with `EndTurn`.
    pub fn text(content: impl Into<String>) -> Self {
        Self::reply(content.into(), Vec::new())
    }

    /// An assistant turn that requests tools and has no text. Finishes with `ToolUse`.
    pub fn tool_calls(calls: Vec<ToolCall>) -> Self {
        Self::reply(String::new(), calls)
    }

    /// A turn that fails with `error`.
    pub fn error(error: ModelError) -> Self {
        Self {
            outcome: Err(error),
        }
    }

    /// Attach thinking text. Ignored on error turns.
    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        if let Ok(reply) = &mut self.outcome {
            reply.reasoning = Some(reasoning.into());
        }
        self
    }

    /// Attach token usage. Ignored on error turns.
    pub fn with_usage(mut self, usage: Usage) -> Self {
        if let Ok(reply) = &mut self.outcome {
            reply.usage = usage;
        }
        self
    }

    /// Override the finish reason. Ignored on error turns.
    pub fn with_finish_reason(mut self, finish_reason: FinishReason) -> Self {
        if let Ok(reply) = &mut self.outcome {
            reply.finish_reason = Some(finish_reason);
        }
        self
    }
}

impl Turn {
    /// Make a successful turn fail partway. `chat_stream` emits the turn's content events,
    /// then `error` as an `Err` item with no usage and no message stop. `chat` fails with
    /// `error` and the content is lost. Ignored on error turns.
    pub fn fail_mid_stream(mut self, error: ModelError) -> Self {
        if let Ok(reply) = &mut self.outcome {
            reply.stream_failure = Some(error);
        }
        self
    }
}

impl From<ModelError> for Turn {
    fn from(error: ModelError) -> Self {
        Turn::error(error)
    }
}

/// A scripted [`ChatModel`]. Each call to `chat` (or `chat_stream`) consumes the next turn
/// and records the request. Streaming uses the trait's default replay, so a streamed turn
/// rebuilds to the same response. When the script runs out, calls fail with
/// `ModelError::InvalidRequest` naming the exhausted script.
#[derive(Debug)]
pub struct MockModel {
    name: String,
    turns: Mutex<VecDeque<Turn>>,
    requests: Mutex<Vec<ChatRequest>>,
    count: Option<TokenCount>,
    info: ModelInfo,
}

impl MockModel {
    /// A model that replays `turns` in order.
    pub fn new(turns: impl IntoIterator<Item = Turn>) -> Self {
        Self {
            name: "mock".into(),
            turns: Mutex::new(turns.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
            count: None,
            info: ModelInfo::default(),
        }
    }

    /// Shorthand for a script of plain text answers.
    pub fn from_texts<S: Into<String>>(texts: impl IntoIterator<Item = S>) -> Self {
        Self::new(texts.into_iter().map(Turn::text))
    }

    /// Set the model name reported in responses (default `mock`).
    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Answer every `count_tokens` with `count` (default: an estimate of the request).
    pub fn with_token_count(mut self, count: TokenCount) -> Self {
        self.count = Some(count);
        self
    }

    /// Answer every `model_info` with `info` (default: nothing known).
    pub fn with_model_info(mut self, info: ModelInfo) -> Self {
        self.info = info;
        self
    }

    /// Every request received so far, oldest first.
    pub fn requests(&self) -> Vec<ChatRequest> {
        lock(&self.requests).clone()
    }

    /// How many requests were received.
    pub fn call_count(&self) -> usize {
        lock(&self.requests).len()
    }

    /// How many scripted turns are still unused.
    pub fn remaining(&self) -> usize {
        lock(&self.turns).len()
    }
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl MockModel {
    /// Record the request and consume the next turn.
    fn next_turn(
        &self,
        request: ChatRequest,
    ) -> Result<(ChatResponse, Option<ModelError>), ModelError> {
        lock(&self.requests).push(request);
        let turn = lock(&self.turns)
            .pop_front()
            .ok_or_else(|| ModelError::InvalidRequest("MockModel script exhausted".into()))?;
        let reply = turn.outcome?;
        let finish_reason = reply
            .finish_reason
            .unwrap_or(if reply.tool_calls.is_empty() {
                FinishReason::EndTurn
            } else {
                FinishReason::ToolUse
            });
        let response = ChatResponse {
            message: Message::Assistant {
                opaque_reasoning: None,
                content: reply.content,
                reasoning: reply.reasoning,
                tool_calls: reply.tool_calls,
                usage: Some(reply.usage),
            },
            usage: reply.usage,
            model: self.name.clone(),
            finish_reason,
            timing: None,
        };
        Ok((response, reply.stream_failure))
    }
}

#[async_trait]
impl ChatModel for MockModel {
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError> {
        Ok(self.count.unwrap_or_else(|| {
            TokenCount::Estimated(request_tokens(
                &CharTokenEstimator::default(),
                request,
                true,
            ))
        }))
    }

    async fn model_info(&self) -> Result<ModelInfo, ModelError> {
        Ok(self.info)
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        match self.next_turn(request)? {
            (_, Some(error)) => Err(error),
            (response, None) => Ok(response),
        }
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let (response, failure) = self.next_turn(request)?;
        let mut events = response_to_events(&response);
        if failure.is_some() {
            // Cut the reply short: no usage, no message stop, then the failure.
            events.truncate(events.len().saturating_sub(2));
        }
        let (tx, stream) = ChannelStream::channel(events.len() + 1);
        for event in events {
            // The channel holds every event, so this cannot block or fail.
            let _ = tx.try_send(Ok(event));
        }
        if let Some(error) = failure {
            let _ = tx.try_send(Err(error));
        }
        Ok(stream.boxed())
    }
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;
    use std::sync::Arc;

    use serde_json::json;

    use super::*;
    use crate::model::StreamAccumulator;

    fn req(text: &str) -> ChatRequest {
        ChatRequest::new(vec![Message::user(text)])
    }

    #[tokio::test]
    async fn turns_replay_in_order() {
        let model = MockModel::from_texts(["one", "two"]);
        assert_eq!(model.chat(req("a")).await.unwrap().message.content(), "one");
        assert_eq!(model.chat(req("b")).await.unwrap().message.content(), "two");
        assert_eq!(model.remaining(), 0);
    }

    #[tokio::test]
    async fn requests_are_recorded() {
        let model = MockModel::from_texts(["x", "y"]);
        model.chat(req("first")).await.unwrap();
        model.chat(req("second")).await.unwrap();
        assert_eq!(model.call_count(), 2);
        let seen = model.requests();
        assert_eq!(seen[0].messages, vec![Message::user("first")]);
        assert_eq!(seen[1].messages, vec![Message::user("second")]);
    }

    #[tokio::test]
    async fn tool_call_turn_finishes_with_tool_use() {
        let call = ToolCall::new("c1", "add", json!({"a": 1}));
        let model = MockModel::new([Turn::tool_calls(vec![call.clone()])]);
        let resp = model.chat(req("go")).await.unwrap();
        assert_eq!(resp.message.tool_calls(), &[call]);
        assert_eq!(resp.message.content(), "");
        assert_eq!(resp.finish_reason, FinishReason::ToolUse);
    }

    #[tokio::test]
    async fn text_reasoning_usage_and_finish_reason_are_carried() {
        let usage = Usage {
            input_tokens: 3,
            output_tokens: 4,
            cached_tokens: 1,
        };
        let model = MockModel::new([Turn::text("hi")
            .with_reasoning("thinking")
            .with_usage(usage)
            .with_finish_reason(FinishReason::MaxTokens)])
        .with_name("fake-1");
        let resp = model.chat(req("go")).await.unwrap();
        assert_eq!(resp.usage, usage);
        assert_eq!(resp.model, "fake-1");
        assert_eq!(resp.finish_reason, FinishReason::MaxTokens);
        match resp.message {
            Message::Assistant {
                content, reasoning, ..
            } => {
                assert_eq!(content, "hi");
                assert_eq!(reasoning.as_deref(), Some("thinking"));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[tokio::test]
    async fn scripted_errors_surface_and_script_continues() {
        let model = MockModel::new([
            Turn::error(ModelError::Auth("bad key".into())),
            ModelError::ContextOverflow("too long".into()).into(),
            Turn::text("ok"),
        ]);
        assert_eq!(
            model.chat(req("a")).await.unwrap_err(),
            ModelError::Auth("bad key".into())
        );
        assert_eq!(
            model.chat(req("b")).await.unwrap_err(),
            ModelError::ContextOverflow("too long".into())
        );
        assert_eq!(model.chat(req("c")).await.unwrap().message.content(), "ok");
        assert_eq!(model.call_count(), 3);
    }

    #[tokio::test]
    async fn exhausted_script_is_an_error_and_still_records() {
        let model = MockModel::new([]);
        let err = model.chat(req("a")).await.unwrap_err();
        assert!(matches!(err, ModelError::InvalidRequest(m) if m.contains("exhausted")));
        assert_eq!(model.call_count(), 1);
    }

    #[tokio::test]
    async fn streaming_rebuilds_to_the_scripted_response() {
        let call = ToolCall::new("c1", "add", json!({"a": 1}));
        let model: Arc<dyn ChatModel> = Arc::new(MockModel::new([Turn::tool_calls(vec![
            call.clone(),
        ])
        .with_reasoning("hmm")]));
        let mut stream = model.chat_stream(req("go")).await.unwrap();
        let mut acc = StreamAccumulator::new();
        while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            acc.push(&event.unwrap());
        }
        let resp = acc.finish().unwrap();
        assert_eq!(resp.message.tool_calls(), &[call]);
        assert_eq!(resp.finish_reason, FinishReason::ToolUse);
    }

    #[tokio::test]
    async fn an_extra_call_after_a_one_turn_script_fails_explicitly() {
        let model = MockModel::from_texts(["only"]);
        model.chat(req("a")).await.unwrap();
        let err = model.chat(req("b")).await.unwrap_err();
        assert!(matches!(err, ModelError::InvalidRequest(m) if m.contains("exhausted")));
        let err = model.chat_stream(req("c")).await.err().unwrap();
        assert!(matches!(err, ModelError::InvalidRequest(m) if m.contains("exhausted")));
        assert_eq!(model.call_count(), 3);
    }

    #[tokio::test]
    async fn a_turn_can_emit_deltas_then_fail_mid_stream() {
        let model = MockModel::new([
            Turn::text("par").fail_mid_stream(ModelError::Transport("cut".into())),
            Turn::text("whole"),
        ]);
        let mut stream = model.chat_stream(req("a")).await.unwrap();
        let mut events = Vec::new();
        while let Some(item) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            events.push(item);
        }
        assert!(events.iter().any(|e| matches!(
            e,
            Ok(crate::model::StreamEvent::ContentDelta { delta: crate::model::BlockDelta::Text(t), .. }) if t == "par"
        )));
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, Ok(crate::model::StreamEvent::MessageStop { .. })))
        );
        assert_eq!(
            events.last(),
            Some(&Err(ModelError::Transport("cut".into())))
        );
        // The script continues with the next turn.
        assert_eq!(
            model.chat(req("b")).await.unwrap().message.content(),
            "whole"
        );
    }

    #[tokio::test]
    async fn a_mid_stream_failure_turn_fails_a_plain_chat_call() {
        let model =
            MockModel::new(
                [Turn::text("par").fail_mid_stream(ModelError::Transport("cut".into()))],
            );
        assert_eq!(
            model.chat(req("a")).await.unwrap_err(),
            ModelError::Transport("cut".into())
        );
    }

    #[tokio::test]
    async fn streaming_surfaces_scripted_error_up_front() {
        let model = MockModel::new([Turn::error(ModelError::Transport("down".into()))]);
        let err = model.chat_stream(req("a")).await.err().unwrap();
        assert_eq!(err, ModelError::Transport("down".into()));
    }
}

/// A [`Clock`] that never waits: `sleep` records the requested duration and advances the
/// clock by it, so retry backoff runs instantly and can be asserted exactly.
#[derive(Debug, Default)]
pub struct ManualClock {
    state: Mutex<(Duration, Vec<Duration>)>,
}

impl ManualClock {
    /// A clock at time zero with no sleeps recorded.
    pub fn new() -> Self {
        Self::default()
    }

    /// Move time forward without recording a sleep (for example to simulate a slow call).
    pub fn advance(&self, by: Duration) {
        lock(&self.state).0 += by;
    }

    /// Every requested sleep, oldest first.
    pub fn sleeps(&self) -> Vec<Duration> {
        lock(&self.state).1.clone()
    }
}

#[async_trait]
impl Clock for ManualClock {
    fn now(&self) -> Duration {
        lock(&self.state).0
    }

    async fn sleep(&self, duration: Duration) {
        let mut state = lock(&self.state);
        state.0 += duration;
        state.1.push(duration);
    }
}

/// A [`JitterSource`] that always returns the same sample.
#[derive(Debug, Clone, Copy)]
pub struct FixedJitter(pub f64);

impl JitterSource for FixedJitter {
    fn sample(&self) -> f64 {
        self.0
    }
}
