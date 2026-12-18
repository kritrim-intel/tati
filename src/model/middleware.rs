//! Model middleware: code around every model call an agent makes.

use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;

use super::{
    ChannelStream, ChatModel, ChatRequest, ChatResponse, ChatStream, RequestObserver,
    StreamAccumulator, response_to_events,
};
use crate::error::ModelError;

/// What a [`ModelMiddleware`] is given about the call. A struct, so that it can grow without
/// breaking a middleware that exists.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ModelContext {
    /// The request about to be sent. It carries the call's observer; see [`Next::run`].
    pub request: ChatRequest,
}

/// Wraps every model call of an agent: time it, cache it, shape the request, fall back to
/// another model, or answer without calling a model.
///
/// Register one with
/// [`AgentBuilder::model_middleware`](crate::agent::AgentBuilder::model_middleware), or ship it
/// in a [`Plugin`](crate::agent::Plugin). The first one registered is the outermost, in the order
/// the builder calls were made, a plugin's where `plugin(..)` was called. Tati ships none: the
/// option is the feature.
///
/// Streaming is the base case, because the agent loop streams every call. A middleware
/// receives the request and returns the reply stream: the stream of the rest of the chain,
/// changed, or one it made itself. For the common cases see [`map_request`] and [`map_reply`].
///
/// For one call the order is: before-call hooks (and approval), then the middleware, then the
/// model, then after-call hooks. A hook that denies the call means no middleware runs. The
/// hooks fire once per call of the loop, however many times a middleware calls
/// [`Next::run`], and see the request as the loop built it and the reply as the middleware
/// returned it. The context budget was applied before the middleware runs, so a middleware that
/// makes the request larger is responsible for what it adds.
///
/// A middleware may call `next.run` again, to retry or to try another request, only before it
/// has returned a stream to its caller: once an event is on its way out, the reply is
/// committed. It runs inside the call, so cancelling the run drops its future, as for a tool.
/// The wrapper sits outside a [`Router`](crate::model::Router) and a
/// [`Retry`](crate::model::Retry) of the agent's model, so their fallbacks and retries are one
/// call to the middleware. The model the context summarizer uses is not wrapped.
///
/// ```ignore
/// struct Timing;
///
/// #[async_trait]
/// impl ModelMiddleware for Timing {
///     async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
///         let started = std::time::Instant::now();
///         let stream = next.run(ctx.request).await;
///         println!("model call opened in {:?}", started.elapsed());
///         stream
///     }
/// }
/// ```
#[async_trait]
pub trait ModelMiddleware: Send + Sync {
    /// Handle one call. Call `next.run(request)` to run the rest of the chain and the model,
    /// or return a stream without doing so. An error before the first event is the call's
    /// error, handled as the loop handles any model error.
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError>;
}

/// The rest of the chain: the middleware after this one, then the model. It can be run more
/// than once, to retry or to try another request.
#[derive(Clone, Copy)]
pub struct Next<'a> {
    rest: &'a [Arc<dyn ModelMiddleware>],
    model: &'a Arc<dyn ChatModel>,
    /// The observer of the call, put back on every request that goes on.
    observer: &'a RequestObserver,
}

impl<'a> Next<'a> {
    /// Run the rest of the chain and the model with `request`, and return the reply stream.
    ///
    /// The call's observer is put back on `request`, so a request built from scratch still
    /// lets a hook veto stop a fallback and a spent token limit stop a retry.
    pub fn run(
        &self,
        mut request: ChatRequest,
    ) -> Pin<Box<dyn Future<Output = Result<ChatStream, ModelError>> + Send + 'a>> {
        let this = *self;
        request.observer = this.observer.clone();
        Box::pin(async move {
            // A second try must not go on after a hook gave up on the call or the run's token
            // limit was spent while the middleware waited.
            if request.observer.vetoed() || request.observer.limit_spent() {
                return Err(ModelError::InvalidRequest(
                    "the call was stopped: a hook gave up on it or the run's token limit is spent"
                        .into(),
                ));
            }
            match this.rest.split_first() {
                Some((first, rest)) => {
                    let next = Next { rest, ..this };
                    first.call(ModelContext { request }, next).await
                }
                None => this.model.chat_stream(request).await,
            }
        })
    }
}

/// The agent's model with middleware around it.
pub(crate) struct Wrapped {
    model: Arc<dyn ChatModel>,
    middleware: Vec<Arc<dyn ModelMiddleware>>,
}

impl Wrapped {
    pub(crate) fn new(
        model: Arc<dyn ChatModel>,
        middleware: Vec<Arc<dyn ModelMiddleware>>,
    ) -> Self {
        Self { model, middleware }
    }
}

#[async_trait]
impl ChatModel for Wrapped {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let mut stream = self.chat_stream(request).await?;
        let mut reply = StreamAccumulator::new();
        while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            reply.push(&event?);
        }
        reply.finish()
    }

    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        self.model.wire_request(request)
    }

    fn sends_reasoning(&self) -> bool {
        self.model.sends_reasoning()
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let observer = request.observer.clone();
        // Middleware may call the model repeatedly or discard a stream and its usage.
        // Its external behavior cannot establish run-wide usage completeness.
        if !self.middleware.is_empty() {
            observer.mark_usage_incomplete();
        }
        Next {
            rest: &self.middleware,
            model: &self.model,
            observer: &observer,
        }
        .run(request)
        .await
    }
}

/// A reply as a stream, for a middleware that answers by itself.
pub fn reply_stream(response: &ChatResponse) -> ChatStream {
    let events = response_to_events(response);
    let (tx, stream) = ChannelStream::channel(events.len().max(1));
    for event in events {
        // The channel holds every event, so this cannot block or fail.
        let _ = tx.try_send(Ok(event));
    }
    stream.boxed()
}

struct MapRequest<F>(F);

#[async_trait]
impl<F> ModelMiddleware for MapRequest<F>
where
    F: Fn(ChatRequest) -> ChatRequest + Send + Sync,
{
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        next.run((self.0)(ctx.request)).await
    }
}

/// A middleware that changes the request of every call with `change`, and nothing else.
pub fn map_request(
    change: impl Fn(ChatRequest) -> ChatRequest + Send + Sync + 'static,
) -> impl ModelMiddleware {
    MapRequest(change)
}

struct MapReply<F>(F);

#[async_trait]
impl<F> ModelMiddleware for MapReply<F>
where
    F: Fn(ChatResponse) -> ChatResponse + Send + Sync,
{
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        let mut stream = next.run(ctx.request).await?;
        let mut reply = StreamAccumulator::new();
        let mut seen = Vec::new();
        let mut failure = None;
        while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            match event {
                Ok(event) => {
                    reply.push(&event);
                    seen.push(event);
                }
                Err(error) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        // A reply that cannot be completed goes on as it came, events and error, so that the
        // usage already seen is still counted.
        let failure = match failure {
            Some(error) => Some(error),
            None => match reply.finish() {
                Ok(response) => return Ok(reply_stream(&(self.0)(response))),
                Err(error) => Some(error),
            },
        };
        let (tx, stream) = ChannelStream::channel(seen.len() + 1);
        for event in seen {
            let _ = tx.try_send(Ok(event));
        }
        if let Some(error) = failure {
            let _ = tx.try_send(Err(error));
        }
        Ok(stream.boxed())
    }
}

/// A middleware that changes the final reply of every call with `change`.
///
/// The whole reply is collected first and replayed, so a call through it does not stream, and
/// an error while collecting reaches the loop after the events seen so far. For a reply that streams, write a
/// [`ModelMiddleware`].
pub fn map_reply(
    change: impl Fn(ChatResponse) -> ChatResponse + Send + Sync + 'static,
) -> impl ModelMiddleware {
    MapReply(change)
}
