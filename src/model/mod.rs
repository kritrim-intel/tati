//! Model layer: the [`ChatModel`] trait and its request, response and stream types.

mod capabilities;
mod client;
mod correction;
mod dialect;
mod embedding;
mod estimate;
mod llama_server;
#[cfg(feature = "tracing")]
mod logged;
mod middleware;
mod ollama;
mod ollama_wire;
mod openai;
mod openai_wire;
mod prompt_tools;
mod retry;
mod retry_after;
mod router;
mod stream;
mod transport;
mod types;
mod wire;

use async_trait::async_trait;

pub use capabilities::ModelCapabilities;
pub use client::{ConfiguredClient, ToolCallMode};
pub(crate) use dialect::refuses_thinking_off;
pub use dialect::{
    Dialect, GenericDialect, LlamaServerDialect, OllamaDialect, standard_sampling,
    standard_tool_choice,
};
pub use embedding::{
    EmbeddingModel, EmbeddingResponse, OpenAiCompatEmbedder, OpenAiCompatEmbedderBuilder,
};
#[cfg(test)]
pub(crate) use estimate::IMAGE_TOKENS;
pub use estimate::{CharTokenEstimator, TokenEstimator};
pub(crate) use estimate::{
    block_tokens, fixed_tokens, history_tokens, message_tokens, request_tokens,
};
pub use llama_server::{LlamaServerBuilder, LlamaServerClient};
#[cfg(feature = "tracing")]
pub use logged::Logged;
pub(crate) use middleware::Wrapped;
pub use middleware::{ModelContext, ModelMiddleware, Next, map_reply, map_request, reply_stream};
pub use ollama::{OLLAMA_NATIVE_URL, OllamaBuilder, OllamaClient};
pub use openai::{LLAMA_SERVER_URL, OLLAMA_URL, OpenAiCompatBuilder, OpenAiCompatClient};
pub(crate) use retry::Gate;
pub use retry::{
    Clock, ConcurrencyLimit, JitterMode, JitterSource, RequestObserver, Retry, RetryBuilder,
    RetryControl, RetryEvent, RetryObserver, RetryPolicy, RetryPolicyError, SystemClock,
    SystemJitter,
};
pub use router::{
    Candidate, Classified, Fallback, RouteEvent, Router, RouterBuilder, RouterError,
    RoutingStrategy,
};
pub use stream::{
    BlockDelta, BlockStart, ChannelStream, ChatStream, EventSender, StreamAccumulator, StreamEvent,
    response_to_events,
};
pub use types::{
    ChatRequest, ChatResponse, FinishReason, GenerationOptions, ModelInfo, ResponseFormat,
    ServerTiming, Thinking, Timing, TokenCount, ToolChoice, ToolSpec, WindowShrink,
};

use crate::error::ModelError;

/// A language-model backend, local or remote. Object-safe: hold it as
/// `Arc<dyn ChatModel>` or `Box<dyn ChatModel>` and wrap it with retry or logging types.
#[async_trait]
pub trait ChatModel: Send + Sync {
    /// Send a request and wait for the complete reply.
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError>;

    /// Tokens this request costs as sent: system prompt, tools, history and template. The
    /// answer says whether the server counted it ([`TokenCount::Exact`]) or the client
    /// estimated it. A failure is an error, never a zero. A wrapper forwards to the model it
    /// wraps.
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError>;

    /// What the server says about the model; facts it does not give are `None`. A wrapper
    /// forwards to the model it wraps.
    async fn model_info(&self) -> Result<ModelInfo, ModelError>;

    /// The request as this model puts it on the wire, at message level: a client that
    /// carries tools in the prompt returns the request with the protocol text added and the
    /// native tools removed. The agent loop shows this view to hooks and counts it against
    /// the context budget; the request actually sent is unchanged. The default is the request
    /// itself; a wrapper forwards to the model it wraps. That includes anything the model adds
    /// on its own, such as client default options, so a wrapper that does not forward hides
    /// them from hooks.
    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        Ok(request.clone())
    }

    /// Compute the largest projected request cost according to the supplied estimator.
    /// Wrappers with fallback routes must include each route they may dispatch.
    #[cfg(feature = "orchestration")]
    fn max_wire_request_cost(
        &self,
        request: &ChatRequest,
        cost: &dyn Fn(&ChatRequest, bool) -> usize,
    ) -> Result<usize, ModelError> {
        self.wire_request(request)
            .map(|wire| cost(&wire, self.sends_reasoning()))
    }

    /// Whether the reasoning of earlier assistant turns goes back to the server, which makes
    /// it count against the context budget. The default says yes, which can only count too
    /// much; a wrapper forwards to the model it wraps.
    fn sends_reasoning(&self) -> bool {
        true
    }

    /// A smaller context window this request could run in, for a second try after
    /// [`ModelError::OutOfMemory`]. The default says there is none. Only a client that sets
    /// the window itself can offer one; a wrapper forwards to the model it wraps.
    fn smaller_window(&self, _request: &ChatRequest) -> Option<WindowShrink> {
        None
    }

    /// Send a request and stream the reply as granular events.
    ///
    /// The default calls [`chat`](ChatModel::chat) and replays the result as events, so a
    /// backend without native streaming still works. Errors before the first event are
    /// returned directly; later failures arrive as `Err` items in the stream.
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let response = self.chat(request).await?;
        let events = response_to_events(&response);
        let (tx, stream) = ChannelStream::channel(events.len().max(1));
        for event in events {
            // The channel holds every event, so this cannot block or fail.
            let _ = tx.try_send(Ok(event));
        }
        Ok(stream.boxed())
    }
}

#[cfg(test)]
mod tests {
    use std::future::poll_fn;
    use std::sync::Arc;

    use super::*;
    use crate::message::{Message, Usage};

    struct Fixed;

    #[async_trait]
    impl ChatModel for Fixed {
        async fn count_tokens(
            &self,
            _request: &crate::model::ChatRequest,
        ) -> Result<crate::model::TokenCount, crate::error::ModelError> {
            Ok(crate::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<crate::model::ModelInfo, crate::error::ModelError> {
            Ok(crate::model::ModelInfo::default())
        }

        async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
            if request.messages.is_empty() {
                return Err(ModelError::InvalidRequest("no messages".into()));
            }
            Ok(ChatResponse {
                message: Message::assistant("pong"),
                usage: Usage {
                    input_tokens: 1,
                    output_tokens: 1,
                    cached_tokens: 0,
                },
                model: "fixed".into(),
                finish_reason: FinishReason::EndTurn,
                timing: None,
            })
        }
    }

    #[tokio::test]
    async fn usable_as_dyn_chat_model() {
        let model: Arc<dyn ChatModel> = Arc::new(Fixed);
        let resp = model
            .chat(ChatRequest::new(vec![Message::user("ping")]))
            .await
            .unwrap();
        assert_eq!(resp.message.content(), "pong");
        assert_eq!(resp.finish_reason, FinishReason::EndTurn);
    }

    #[tokio::test]
    async fn default_chat_stream_replays_chat_as_events() {
        let model: Box<dyn ChatModel> = Box::new(Fixed);
        let mut stream = model
            .chat_stream(ChatRequest::new(vec![Message::user("ping")]))
            .await
            .unwrap();
        let mut acc = StreamAccumulator::new();
        while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            acc.push(&event.unwrap());
        }
        let resp = acc.finish().unwrap();
        assert_eq!(resp.message.content(), "pong");
        assert_eq!(resp.model, "fixed");
    }

    #[tokio::test]
    async fn default_chat_stream_surfaces_chat_errors_up_front() {
        let model: Box<dyn ChatModel> = Box::new(Fixed);
        let err = model
            .chat_stream(ChatRequest::default())
            .await
            .err()
            .unwrap();
        assert_eq!(err, ModelError::InvalidRequest("no messages".into()));
    }
}
