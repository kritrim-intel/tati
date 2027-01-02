//! [`Router`]: several models behind one [`ChatModel`], with fallback.
//!
//! A router is a model, so the agent loop does not change: give the agent a `Router` where it
//! takes a model. It holds named candidates and a [`RoutingStrategy`] that says which to try,
//! in what order. [`Fallback`] tries them in the order they were added; [`Classified`] picks
//! the first by looking at the request.
//!
//! Each candidate adapts the request itself, so a native-tool model and a prompt-JSON model
//! can stand side by side. A candidate that cannot do what a request needs (tools, structured
//! output) is declared so and is skipped, not tried. A call falls back only on an error the
//! strategy accepts, and a stream only before its first event reached the caller.

use super::types::WindowShrink;
use super::types::{ModelInfo, TokenCount};
use std::collections::HashSet;
use std::fmt;
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use async_trait::async_trait;
use futures_core::Stream;
use thiserror::Error;

use super::{ChatModel, ChatRequest, ChatResponse, ChatStream, StreamEvent};
use crate::error::ModelError;

/// A model the router may use, with what it cannot do.
#[derive(Clone)]
pub struct Candidate {
    name: String,
    model: Arc<dyn ChatModel>,
    tools: bool,
    structured: bool,
}

impl Candidate {
    /// A candidate that can do everything.
    pub fn new(name: impl Into<String>, model: Arc<dyn ChatModel>) -> Self {
        Self {
            name: name.into(),
            model,
            tools: true,
            structured: true,
        }
    }

    /// This candidate cannot call tools: a request with tools skips it.
    pub fn without_tools(mut self) -> Self {
        self.tools = false;
        self
    }

    /// This candidate cannot constrain its output (a response format): a request with one
    /// skips it.
    pub fn without_structured_output(mut self) -> Self {
        self.structured = false;
        self
    }

    /// The name given to the candidate.
    pub fn name(&self) -> &str {
        &self.name
    }

    fn can_serve(&self, request: &ChatRequest) -> bool {
        (self.tools || request.tools.is_empty())
            && (self.structured || request.response_format.is_none())
    }
}

impl fmt::Debug for Candidate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Candidate")
            .field("name", &self.name)
            .field("tools", &self.tools)
            .field("structured", &self.structured)
            .finish_non_exhaustive()
    }
}

/// Decides which candidates to try for a request, and when to go on to the next.
pub trait RoutingStrategy: Send + Sync {
    /// The indexes of `names` to try, first choice first. Candidates that cannot serve the
    /// request are removed afterwards, and an index out of range or repeated is ignored.
    fn order(&self, request: &ChatRequest, names: &[&str]) -> Vec<usize>;

    /// Whether to go on to the next candidate after `error`. The default does for outages and
    /// limits (transport, rate limit, server errors, 408, authentication) and for a context
    /// window that was too small. It does not for a request the server called invalid, a limit
    /// that was reached, or a reply that arrived but could not be decoded (the model already
    /// ran, so sending the same request on would pay for it twice).
    fn falls_back_on(&self, error: &ModelError) -> bool {
        match error {
            ModelError::Transport(_)
            | ModelError::RateLimit { .. }
            | ModelError::Auth(_)
            | ModelError::ContextOverflow(_) => true,
            ModelError::Api { status, .. } => *status >= 500 || *status == 408,
            _ => false,
        }
    }
}

/// Try the candidates in the order they were added.
#[derive(Debug, Clone, Copy, Default)]
pub struct Fallback;

impl RoutingStrategy for Fallback {
    fn order(&self, _: &ChatRequest, names: &[&str]) -> Vec<usize> {
        (0..names.len()).collect()
    }
}

/// Pick the first candidate by looking at the request, for example the small model for short
/// questions and the large one otherwise. The others follow in order as fallbacks, unless
/// [`without_fallback`](Classified::without_fallback) was called. A name that matches no
/// candidate means the order they were added.
pub struct Classified {
    pick: Box<dyn Fn(&ChatRequest) -> String + Send + Sync>,
    fall_back: bool,
}

impl Classified {
    /// Route by the name `pick` returns for each request.
    pub fn new(pick: impl Fn(&ChatRequest) -> String + Send + Sync + 'static) -> Self {
        Self {
            pick: Box::new(pick),
            fall_back: true,
        }
    }

    /// Try only the picked candidate.
    pub fn without_fallback(mut self) -> Self {
        self.fall_back = false;
        self
    }
}

impl RoutingStrategy for Classified {
    fn order(&self, request: &ChatRequest, names: &[&str]) -> Vec<usize> {
        let wanted = (self.pick)(request);
        match names.iter().position(|n| *n == wanted) {
            Some(first) if self.fall_back => std::iter::once(first)
                .chain((0..names.len()).filter(|i| *i != first))
                .collect(),
            Some(first) => vec![first],
            // Strictly one candidate: a name that matches none is an error, not a guess.
            None if !self.fall_back => Vec::new(),
            None => (0..names.len()).collect(),
        }
    }
}

/// What the router did, for logs and tests.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum RouteEvent {
    /// A candidate failed and the router goes on or gives up.
    Failed {
        /// The candidate.
        candidate: String,
        /// The error.
        error: ModelError,
        /// Whether another candidate will be tried.
        falling_back: bool,
    },
    /// A candidate answered (a stream counts when its first event arrived).
    Answered {
        /// The candidate.
        candidate: String,
    },
}

/// A router could not be built.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RouterError {
    /// No candidates.
    #[error("a router needs at least one candidate")]
    Empty,
    /// A candidate has no name.
    #[error("candidate names must not be empty")]
    EmptyName,
    /// Two candidates share a name.
    #[error("duplicate candidate name `{0}`")]
    Duplicate(String),
}

type Listener = Arc<dyn Fn(&RouteEvent) + Send + Sync>;

/// Several models behind one [`ChatModel`]. See the module docs.
pub struct Router {
    candidates: Vec<Candidate>,
    strategy: Arc<dyn RoutingStrategy>,
    listener: Option<Listener>,
}

/// Builds a [`Router`].
pub struct RouterBuilder {
    candidates: Vec<Candidate>,
    strategy: Arc<dyn RoutingStrategy>,
    listener: Option<Listener>,
}

impl RouterBuilder {
    /// Add a candidate.
    pub fn candidate(mut self, candidate: Candidate) -> Self {
        self.candidates.push(candidate);
        self
    }

    /// Call `listener` for every [`RouteEvent`]. It must not block.
    pub fn on_route(mut self, listener: impl Fn(&RouteEvent) + Send + Sync + 'static) -> Self {
        self.listener = Some(Arc::new(listener));
        self
    }

    /// Check and build.
    pub fn build(self) -> Result<Router, RouterError> {
        if self.candidates.is_empty() {
            return Err(RouterError::Empty);
        }
        let mut seen = HashSet::new();
        for candidate in &self.candidates {
            if candidate.name.trim().is_empty() {
                return Err(RouterError::EmptyName);
            }
            if !seen.insert(candidate.name.clone()) {
                return Err(RouterError::Duplicate(candidate.name.clone()));
            }
        }
        Ok(Router {
            candidates: self.candidates,
            strategy: self.strategy,
            listener: self.listener,
        })
    }
}

impl Router {
    /// Start a router with `strategy`.
    pub fn builder(strategy: impl RoutingStrategy + 'static) -> RouterBuilder {
        RouterBuilder {
            candidates: Vec::new(),
            strategy: Arc::new(strategy),
            listener: None,
        }
    }

    /// A router that tries `candidates` in order ([`Fallback`]).
    pub fn fallback(
        candidates: impl IntoIterator<Item = Candidate>,
    ) -> Result<Router, RouterError> {
        let mut builder = Router::builder(Fallback);
        for candidate in candidates {
            builder = builder.candidate(candidate);
        }
        builder.build()
    }

    fn tell(&self, event: RouteEvent) {
        if let Some(listener) = &self.listener {
            // A listener that panics must not lose a reply the model already paid for.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| listener(&event)));
        }
    }

    /// The candidates to try for `request`, in order.
    fn plan(&self, request: &ChatRequest) -> Vec<&Candidate> {
        let names: Vec<&str> = self.candidates.iter().map(|c| c.name.as_str()).collect();
        let mut used = HashSet::new();
        self.strategy
            .order(request, &names)
            .into_iter()
            .filter(|i| *i < self.candidates.len() && used.insert(*i))
            .map(|i| &self.candidates[i])
            .filter(|c| c.can_serve(request))
            .collect()
    }

    fn nobody() -> ModelError {
        ModelError::InvalidRequest(
            "no router candidate can serve this request (none is chosen for it, or it needs \
             tools or structured output that they lack)"
                .into(),
        )
    }

    /// Why no further candidate may be tried, from state the agent shares with the request.
    fn halted(request: &ChatRequest) -> Option<ModelError> {
        if request.observer.limit_spent() {
            return Some(ModelError::InvalidRequest(
                "the run's token limit is spent".into(),
            ));
        }
        None
    }
}

impl fmt::Debug for Router {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Router")
            .field("candidates", &self.candidates)
            .finish_non_exhaustive()
    }
}

/// How big a request is on the wire, roughly: enough to tell which candidate adds the most.
fn weight(request: &ChatRequest) -> usize {
    let text: usize = request.messages.iter().map(|m| m.content().len()).sum();
    let tools: usize = request
        .tools
        .iter()
        .map(|t| t.name.len() + t.description.len() + t.parameters.to_string().len())
        .sum();
    let calls: usize = request
        .messages
        .iter()
        .flat_map(|m| m.tool_calls())
        .map(|c| c.name.len() + c.arguments.to_string().len())
        .sum();
    let format = request
        .response_format
        .as_ref()
        .map_or(0, |f| serde_json::to_string(f).map_or(0, |s| s.len()));
    text + tools + calls + format
}

/// Whether two models both have a feature: `false` if either lacks it.
fn both(a: Option<bool>, b: Option<bool>) -> Option<bool> {
    match (a, b) {
        (Some(false), _) | (_, Some(false)) => Some(false),
        (Some(true), Some(true)) => Some(true),
        _ => None,
    }
}

#[async_trait]
impl ChatModel for Router {
    /// The largest count among the candidates that may serve the request, exact only when
    /// every one of them counted it.
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError> {
        let mut largest = None;
        let mut exact = true;
        for candidate in self.plan(request) {
            let count = candidate.model.count_tokens(request).await?;
            exact &= matches!(count, TokenCount::Exact(_));
            largest = largest.max(Some(count.tokens()));
        }
        let tokens = largest.ok_or_else(Self::nobody)?;
        Ok(if exact {
            TokenCount::Exact(tokens)
        } else {
            TokenCount::Estimated(tokens)
        })
    }

    /// What holds whichever candidate answers: the smallest window, unknown if any is
    /// unknown, and a feature only if every candidate has it.
    async fn model_info(&self) -> Result<ModelInfo, ModelError> {
        let mut all: Option<ModelInfo> = None;
        for candidate in &self.candidates {
            let info = candidate.model.model_info().await?;
            all = Some(match all {
                None => info,
                Some(a) => ModelInfo {
                    context_window: a
                        .context_window
                        .zip(info.context_window)
                        .map(|(a, b)| a.min(b)),
                    vision: both(a.vision, info.vision),
                    thinking: both(a.thinking, info.thinking),
                    tools: both(a.tools, info.tools),
                },
            });
        }
        all.ok_or_else(Self::nobody)
    }

    /// The request as the candidate that adds the most to it puts it on the wire, so the
    /// context budget holds whichever candidate answers.
    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        let mut largest: Option<ChatRequest> = None;
        let mut first_error = None;
        for candidate in self.plan(request) {
            match candidate.model.wire_request(request) {
                Ok(wire) => {
                    if largest.as_ref().is_none_or(|l| weight(&wire) > weight(l)) {
                        largest = Some(wire);
                    }
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        match (largest, first_error) {
            (Some(wire), _) => Ok(wire),
            (None, Some(error)) => Err(error),
            (None, None) => Ok(request.clone()),
        }
    }

    #[cfg(feature = "orchestration")]
    fn max_wire_request_cost(
        &self,
        request: &ChatRequest,
        cost: &dyn Fn(&ChatRequest, bool) -> usize,
    ) -> Result<usize, ModelError> {
        let mut largest = None;
        let mut first_error = None;
        for candidate in self.plan(request) {
            match candidate.model.max_wire_request_cost(request, cost) {
                Ok(value) => {
                    largest = Some(largest.map_or(value, |current: usize| current.max(value)))
                }
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        largest.ok_or_else(|| first_error.unwrap_or_else(Self::nobody))
    }

    /// Whether any candidate sends reasoning back: counting too much is safe.
    fn sends_reasoning(&self) -> bool {
        self.candidates.iter().any(|c| c.model.sends_reasoning())
    }

    /// Only if every candidate that may serve the request can shrink: the smallest of
    /// their windows, so that it holds whichever candidate answers.
    fn smaller_window(&self, request: &ChatRequest) -> Option<WindowShrink> {
        let mut all: Option<WindowShrink> = None;
        for candidate in self.plan(request) {
            let next = candidate.model.smaller_window(request)?;
            all = Some(all.map_or(next, |a| WindowShrink {
                from: a.from.min(next.from),
                to: a.to.min(next.to),
            }));
        }
        all.filter(|shrink| shrink.to < shrink.from)
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let plan = self.plan(&request);
        let mut failures = Failures::default();
        for (index, candidate) in plan.iter().enumerate() {
            if let Some(halt) = Self::halted(&request) {
                return Err(halt);
            }
            match candidate.model.chat(request.clone()).await {
                Ok(response) => {
                    self.tell(RouteEvent::Answered {
                        candidate: candidate.name.clone(),
                    });
                    return Ok(response);
                }
                Err(error) => {
                    request.observer.mark_usage_incomplete();
                    let more = index + 1 < plan.len();
                    let go_on = self.go_on(candidate, &error, more, &request);
                    failures.add(error.clone());
                    if !go_on {
                        return Err(failures.into_final(error, more));
                    }
                }
            }
        }
        Err(failures.into_error().unwrap_or_else(Self::nobody))
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let plan = self.plan(&request);
        let mut failures = Failures::default();
        for (index, candidate) in plan.iter().enumerate() {
            if let Some(halt) = Self::halted(&request) {
                return Err(halt);
            }
            let attempt: Result<(), ModelError> =
                match candidate.model.chat_stream(request.clone()).await {
                    Ok(mut stream) => {
                        // The first event decides: once one reaches the caller there is no
                        // going back, because the caller would see two models' words.
                        match poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
                            Some(Ok(first)) => {
                                self.tell(RouteEvent::Answered {
                                    candidate: candidate.name.clone(),
                                });
                                return Ok(Box::pin(Prefixed {
                                    first: Some(first),
                                    rest: stream,
                                }));
                            }
                            Some(Err(error)) => Err(error),
                            None => Err(ModelError::Transport(
                                "the stream ended before its first event".into(),
                            )),
                        }
                    }
                    Err(error) => Err(error),
                };
            let Err(error) = attempt else { unreachable!() };
            request.observer.mark_usage_incomplete();
            let more = index + 1 < plan.len();
            let go_on = self.go_on(candidate, &error, more, &request);
            failures.add(error.clone());
            if !go_on {
                return Err(failures.into_final(error, more));
            }
        }
        Err(failures.into_error().unwrap_or_else(Self::nobody))
    }
}

impl Router {
    /// Report a failed attempt and say whether the next candidate may be tried. Not after
    /// the agent's observer gave up on the call, nor once the run's token limit is spent.
    fn go_on(
        &self,
        candidate: &Candidate,
        error: &ModelError,
        more: bool,
        request: &ChatRequest,
    ) -> bool {
        let falling_back = more
            && self.strategy.falls_back_on(error)
            && !request.observer.vetoed()
            && !request.observer.limit_spent();
        self.tell(RouteEvent::Failed {
            candidate: candidate.name.clone(),
            error: error.clone(),
            falling_back,
        });
        falling_back
    }
}

/// The errors of the attempts that were passed over. If the last attempt fails too, an
/// earlier "the window was too small" is the error that matters: the agent can answer it by
/// shrinking the request, which it cannot do for an outage.
#[derive(Default)]
struct Failures {
    overflow: Option<ModelError>,
    last: Option<ModelError>,
}

impl Failures {
    fn add(&mut self, error: ModelError) {
        if matches!(error, ModelError::ContextOverflow(_)) {
            self.overflow.get_or_insert(error.clone());
        }
        self.last = Some(error);
    }

    /// The error to return when the router stops. A candidate that was passed over for a
    /// window that was too small decides it, unless the router stopped early for a reason
    /// of its own (a veto or a spent limit, which `more` and the strategy do not explain).
    fn into_final(self, error: ModelError, _more: bool) -> ModelError {
        match self.overflow {
            Some(overflow) if !matches!(error, ModelError::InvalidRequest(_)) => overflow,
            _ => error,
        }
    }

    fn into_error(self) -> Option<ModelError> {
        self.overflow.or(self.last)
    }
}

/// A stream with its first event already read.
struct Prefixed {
    first: Option<StreamEvent>,
    rest: ChatStream,
}

impl Stream for Prefixed {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if let Some(first) = self.first.take() {
            return Poll::Ready(Some(Ok(first)));
        }
        self.rest.as_mut().poll_next(cx)
    }
}
