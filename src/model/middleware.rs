//! Model middleware: code around every model call an agent makes.

use super::estimate::{CharTokenEstimator, request_tokens};
use super::types::WindowShrink;
use super::types::{ModelInfo, TokenCount};
use std::collections::VecDeque;
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use futures_core::Stream;

use super::{
    ChannelStream, ChatModel, ChatRequest, ChatResponse, ChatStream, RequestObserver,
    StreamAccumulator, StreamEvent, response_to_events,
};
use crate::error::ModelError;
use crate::message::Usage;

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
    /// Whether all model calls made by this middleware go through this call's [`Next`].
    /// Return true for logging, request mapping, or a cache that makes no other model calls.
    /// Consume or drop downstream streams within this call and its returned stream.
    /// The default leaves usage incomplete because calls outside the chain cannot be observed.
    fn usage_tracked(&self) -> bool {
        false
    }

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
    usage: &'a Arc<Mutex<Usage>>,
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
            if request.observer.vetoed() || request.observer.middleware_limit_spent() {
                return Err(ModelError::InvalidRequest(
                    "the call was stopped: a hook gave up on it or the run's token limit is spent"
                        .into(),
                ));
            }
            match this.rest.split_first() {
                Some((first, rest)) => {
                    let next = Next { rest, ..this };
                    if !first.usage_tracked() {
                        this.observer.mark_usage_incomplete();
                    }
                    first.call(ModelContext { request }, next).await
                }
                None => {
                    let mut completion = Completion {
                        observer: this.observer.clone(),
                        complete: false,
                    };
                    let mut stream = this.model.chat_stream(request).await?;
                    this.observer.dispatched();
                    let usage = this.usage.clone();
                    let mut seen_usage = false;
                    let mut stopped = false;
                    Ok(from_poll(move |cx| {
                        let completion = &mut completion;
                        let item = stream.as_mut().poll_next(cx);
                        match &item {
                            std::task::Poll::Ready(Some(Ok(StreamEvent::Usage(delta)))) => {
                                seen_usage = true;
                                *usage.lock().unwrap_or_else(PoisonError::into_inner) += *delta;
                                completion.observer.add_middleware_usage(*delta);
                            }
                            std::task::Poll::Ready(Some(Ok(StreamEvent::MessageStop {
                                ..
                            }))) => {
                                stopped = true;
                            }
                            std::task::Poll::Ready(Some(
                                Ok(StreamEvent::UsageIncomplete) | Err(_),
                            )) => {
                                completion.observer.mark_usage_incomplete();
                            }
                            std::task::Poll::Ready(None) => {
                                completion.complete = stopped && seen_usage;
                                if !completion.complete {
                                    completion.observer.mark_usage_incomplete();
                                }
                            }
                            _ => {}
                        }
                        item
                    }))
                }
            }
        })
    }
}

// A cancelled open or a stream dropped before EOF may hide provider usage.
struct Completion {
    observer: RequestObserver,
    complete: bool,
}

impl Drop for Completion {
    fn drop(&mut self) {
        if !self.complete {
            self.observer.mark_usage_incomplete();
        }
    }
}

type ModelItem = Result<StreamEvent, ModelError>;

fn from_poll(
    mut poll: impl FnMut(&mut std::task::Context<'_>) -> std::task::Poll<Option<ModelItem>>
    + Send
    + Unpin
    + 'static,
) -> ChatStream {
    struct PollStream<F>(F);

    impl<F> Stream for PollStream<F>
    where
        F: FnMut(&mut std::task::Context<'_>) -> std::task::Poll<Option<ModelItem>> + Unpin,
    {
        type Item = ModelItem;

        fn poll_next(
            mut self: Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<Option<Self::Item>> {
            (self.0)(cx)
        }
    }

    Box::pin(PollStream(move |cx: &mut std::task::Context<'_>| poll(cx)))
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
    /// Only ever an estimate, made here: a middleware may change or redact a request, so the
    /// model behind it is not sent one that no middleware has seen.
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError> {
        let wire = self.model.wire_request(request)?;
        Ok(TokenCount::Estimated(request_tokens(
            &CharTokenEstimator::default(),
            &wire,
            self.model.sends_reasoning(),
        )))
    }

    async fn model_info(&self) -> Result<ModelInfo, ModelError> {
        self.model.model_info().await
    }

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

    #[cfg(feature = "orchestration")]
    fn max_wire_request_cost(
        &self,
        request: &ChatRequest,
        cost: &dyn Fn(&ChatRequest, bool) -> usize,
    ) -> Result<usize, ModelError> {
        self.model.max_wire_request_cost(request, cost)
    }

    fn sends_reasoning(&self) -> bool {
        self.model.sends_reasoning()
    }

    fn smaller_window(&self, request: &ChatRequest) -> Option<WindowShrink> {
        self.model.smaller_window(request)
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let observer = request.observer.clone();
        let gate = observer.gate();
        let usage = gate.as_ref().map_or_else(Arc::default, |gate| {
            gate.middleware_metered.store(true, Ordering::Relaxed);
            gate.middleware_usage.clone()
        });
        let mut stream = Next {
            rest: &self.middleware,
            model: &self.model,
            observer: &observer,
            usage: &usage,
        }
        .run(request)
        .await?;
        // Reply middleware can replay historical or edited usage. Replace it with
        // the total from the model streams, keeping text and tool events streaming.
        let mut stop = None;
        let mut tail = VecDeque::new();
        let mut ended = false;
        Ok(from_poll(move |cx| {
            use std::task::Poll;
            if let Some(item) = tail.pop_front() {
                return Poll::Ready(Some(item));
            }
            if ended {
                return Poll::Ready(None);
            }
            loop {
                match std::task::ready!(stream.as_mut().poll_next(cx)) {
                    Some(Ok(StreamEvent::Usage(_) | StreamEvent::UsageIncomplete)) => {}
                    Some(Ok(event @ StreamEvent::MessageStop { .. })) => stop = Some(event),
                    item @ (Some(Err(_)) | None) => {
                        ended = true;
                        let total = *usage.lock().unwrap_or_else(PoisonError::into_inner);
                        if item.is_some() && total == Usage::default() {
                            return Poll::Ready(item);
                        }
                        if gate
                            .as_ref()
                            .is_some_and(|gate| gate.usage_incomplete.load(Ordering::Relaxed))
                        {
                            tail.push_back(Ok(StreamEvent::UsageIncomplete));
                        }
                        tail.extend(item.or_else(|| stop.take().map(Ok)));
                        return Poll::Ready(Some(Ok(StreamEvent::Usage(total))));
                    }
                    Some(item) => return Poll::Ready(Some(item)),
                }
            }
        }))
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
    fn usage_tracked(&self) -> bool {
        true
    }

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
    fn usage_tracked(&self) -> bool {
        true
    }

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
