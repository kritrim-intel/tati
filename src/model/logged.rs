//! [`Logged`]: a `tracing` span around the calls of any [`ChatModel`].

use super::types::WindowShrink;
use super::types::{ModelInfo, TokenCount};
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use async_trait::async_trait;
use futures_core::Stream;

use super::{ChatModel, ChatRequest, ChatResponse, ChatStream, StreamEvent};
use crate::error::ModelError;
use crate::telemetry::Span;

/// Gives each call of the wrapped model a `chat` span with its usage, timing and finish
/// reason, never its content. An agent already does this for its own calls, so wrap a model
/// for the calls you make yourself; a wrapped model in an agent still gets one span a call.
///
/// ```
/// use std::sync::Arc;
/// use tati::model::{Logged, OpenAiCompatClient};
///
/// let client = OpenAiCompatClient::ollama_openai("qwen3.5:4b").build()?;
/// let model = Logged::new(Arc::new(client));
/// # Ok::<(), tati::error::ModelError>(())
/// ```
pub struct Logged {
    inner: Arc<dyn ChatModel>,
}

impl Logged {
    /// Wrap `inner`.
    pub fn new(inner: Arc<dyn ChatModel>) -> Self {
        Self { inner }
    }
}

impl fmt::Debug for Logged {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Logged").finish_non_exhaustive()
    }
}

#[async_trait]
impl ChatModel for Logged {
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError> {
        self.inner.count_tokens(request).await
    }

    async fn model_info(&self) -> Result<ModelInfo, ModelError> {
        self.inner.model_info().await
    }

    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        self.inner.wire_request(request)
    }

    #[cfg(feature = "orchestration")]
    fn max_wire_request_cost(
        &self,
        request: &ChatRequest,
        cost: &dyn Fn(&ChatRequest, bool) -> usize,
    ) -> Result<usize, ModelError> {
        self.inner.max_wire_request_cost(request, cost)
    }

    fn sends_reasoning(&self) -> bool {
        self.inner.sends_reasoning()
    }

    fn smaller_window(&self, request: &ChatRequest) -> Option<WindowShrink> {
        self.inner.smaller_window(request)
    }

    async fn chat(&self, mut request: ChatRequest) -> Result<ChatResponse, ModelError> {
        if request.observer.is_traced() {
            return self.inner.chat(request).await;
        }
        request.observer.mark_traced();
        let span = Span::chat();
        let reply = span.instrument(self.inner.chat(request)).await;
        match &reply {
            Ok(reply) => span.reply(reply),
            Err(error) => span.failed(error),
        }
        reply
    }

    async fn chat_stream(&self, mut request: ChatRequest) -> Result<ChatStream, ModelError> {
        if request.observer.is_traced() {
            return self.inner.chat_stream(request).await;
        }
        request.observer.mark_traced();
        let span = Span::chat();
        match span.instrument(self.inner.chat_stream(request)).await {
            Ok(inner) => Ok(Box::pin(Watched { inner, span })),
            Err(error) => {
                span.failed(&error);
                Err(error)
            }
        }
    }
}

/// A stream that records on its span what passes through. The span closes with it.
struct Watched {
    inner: ChatStream,
    span: Span,
}

impl Stream for Watched {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = self.inner.as_mut().poll_next(cx);
        if let Poll::Ready(Some(item)) = &item {
            match item {
                Ok(StreamEvent::MessageStart { model: Some(model) }) => self.span.model(model),
                Ok(StreamEvent::Usage(usage)) => self.span.usage(*usage),
                Ok(StreamEvent::Timing(timing)) => self.span.timing(timing),
                Ok(StreamEvent::MessageStop { finish_reason }) => {
                    self.span.finish_reason(finish_reason);
                }
                Err(error) => self.span.failed(error),
                Ok(_) => {}
            }
        }
        item
    }
}
