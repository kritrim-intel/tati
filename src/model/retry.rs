//! [`Retry`]: a [`ChatModel`] wrapper that retries transient failures with capped
//! exponential backoff, and [`ConcurrencyLimit`], the per-endpoint admission gate it can
//! share across agents.
//!
//! Time and randomness are injected ([`Clock`], [`JitterSource`]) so backoff is
//! deterministic in tests. Cancellation needs no extra plumbing: the agent loop drops the
//! model future when a run is cancelled, which drops the pending backoff sleep.

use super::types::WindowShrink;
use super::types::{ModelInfo, TokenCount};
use std::future::{Future, poll_fn};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use futures_core::Stream;
use thiserror::Error;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use super::{
    BlockStart, ChannelStream, ChatModel, ChatRequest, ChatResponse, ChatStream, StreamEvent,
};
use crate::error::ModelError;
use crate::message::Usage;
use crate::tool::usage::UsageSink;

type StreamItem = Result<StreamEvent, ModelError>;

/// A source of monotonic time and sleeping. Inject a fake to test backoff without waiting.
#[async_trait]
pub trait Clock: Send + Sync {
    /// Time elapsed since an arbitrary fixed origin. Only differences matter.
    fn now(&self) -> Duration;

    /// Wait for `duration`.
    async fn sleep(&self, duration: Duration);
}

/// The real clock, backed by `tokio::time`.
#[derive(Debug, Clone)]
pub struct SystemClock {
    origin: Instant,
}

impl SystemClock {
    /// A clock whose origin is now.
    pub fn new() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Clock for SystemClock {
    fn now(&self) -> Duration {
        self.origin.elapsed()
    }

    async fn sleep(&self, duration: Duration) {
        tokio::time::sleep(duration).await;
    }
}

/// A source of random samples in `[0, 1)` for backoff jitter.
pub trait JitterSource: Send + Sync {
    /// The next sample.
    fn sample(&self) -> f64;
}

/// A small non-cryptographic generator seeded from the system time.
#[derive(Debug)]
pub struct SystemJitter {
    state: AtomicU64,
}

impl SystemJitter {
    /// A generator seeded from the current time.
    pub fn new() -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x9E37_79B9_7F4A_7C15);
        Self {
            state: AtomicU64::new(nanos),
        }
    }
}

impl Default for SystemJitter {
    fn default() -> Self {
        Self::new()
    }
}

impl JitterSource for SystemJitter {
    fn sample(&self) -> f64 {
        // splitmix64 over an atomic counter: cheap, lock-free, good enough for jitter.
        let mut z = self
            .state
            .fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed)
            .wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// How the computed backoff delay is randomized.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum JitterMode {
    /// Use the exact delay.
    None,
    /// A uniform delay in `[0, delay]`.
    Full,
    /// Half the delay plus a uniform share of the other half.
    #[default]
    Equal,
}

/// Why a [`RetryPolicy`] was rejected.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum RetryPolicyError {
    /// `max_attempts` is zero.
    #[error("max_attempts must be at least 1")]
    ZeroAttempts,
    /// The multiplier is below 1 or not finite.
    #[error("multiplier must be a finite number of at least 1, got {0}")]
    BadMultiplier(f64),
    /// The first delay is longer than the cap.
    #[error("initial_delay must not exceed max_delay")]
    InitialAboveMax,
}

/// When and how long to retry.
#[derive(Debug, Clone, PartialEq)]
pub struct RetryPolicy {
    /// Total tries including the first (default 4).
    pub max_attempts: u32,
    /// Delay before the first retry (default 500ms).
    pub initial_delay: Duration,
    /// Cap on a computed delay (default 8s).
    pub max_delay: Duration,
    /// Growth factor per retry (default 2.0).
    pub multiplier: f64,
    /// Randomization of the computed delay (default [`JitterMode::Equal`]).
    pub jitter: JitterMode,
    /// Overall budget from the first attempt; a wait that would pass it gives up
    /// instead (default 60s, `None` for no deadline).
    pub deadline: Option<Duration>,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 4,
            initial_delay: Duration::from_millis(500),
            max_delay: Duration::from_secs(8),
            multiplier: 2.0,
            jitter: JitterMode::default(),
            deadline: Some(Duration::from_secs(60)),
        }
    }
}

impl RetryPolicy {
    /// Set the total number of tries.
    pub fn with_max_attempts(mut self, max_attempts: u32) -> Self {
        self.max_attempts = max_attempts;
        self
    }

    /// Set the delay before the first retry.
    pub fn with_initial_delay(mut self, delay: Duration) -> Self {
        self.initial_delay = delay;
        self
    }

    /// Set the cap on a computed delay.
    pub fn with_max_delay(mut self, delay: Duration) -> Self {
        self.max_delay = delay;
        self
    }

    /// Set the growth factor.
    pub fn with_multiplier(mut self, multiplier: f64) -> Self {
        self.multiplier = multiplier;
        self
    }

    /// Set the jitter mode.
    pub fn with_jitter(mut self, jitter: JitterMode) -> Self {
        self.jitter = jitter;
        self
    }

    /// Set the overall deadline.
    pub fn with_deadline(mut self, deadline: Duration) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// Remove the overall deadline.
    pub fn without_deadline(mut self) -> Self {
        self.deadline = None;
        self
    }

    /// Check the policy is usable.
    pub fn validate(&self) -> Result<(), RetryPolicyError> {
        if self.max_attempts == 0 {
            return Err(RetryPolicyError::ZeroAttempts);
        }
        if !self.multiplier.is_finite() || self.multiplier < 1.0 {
            return Err(RetryPolicyError::BadMultiplier(self.multiplier));
        }
        if self.initial_delay > self.max_delay {
            return Err(RetryPolicyError::InitialAboveMax);
        }
        Ok(())
    }

    /// Whether `error` is worth another try: transport failures, rate limits and server
    /// errors (5xx, which covers overload and a model still loading) and 408 request timeouts. Everything else
    /// (auth, invalid request, context overflow, decode) will fail the same way again.
    pub fn is_retryable(error: &ModelError) -> bool {
        match error {
            ModelError::Transport(_) | ModelError::RateLimit { .. } => true,
            ModelError::Api { status, .. } => *status == 408 || *status >= 500,
            _ => false,
        }
    }

    /// The wait before retry number `retry` (1 for the first retry), given a jitter
    /// `sample` in `[0, 1)`. Pure: no clock, no randomness.
    pub fn delay(&self, retry: u32, sample: f64) -> Duration {
        if self.initial_delay.is_zero() {
            return Duration::ZERO;
        }
        let exponent = i32::try_from(retry.saturating_sub(1)).unwrap_or(i32::MAX);
        let grown = self.initial_delay.as_secs_f64() * self.multiplier.powi(exponent);
        let capped = grown.min(self.max_delay.as_secs_f64());
        let sample = sample.clamp(0.0, 1.0);
        let jittered = match self.jitter {
            JitterMode::None => capped,
            JitterMode::Full => capped * sample,
            JitterMode::Equal => capped / 2.0 + capped / 2.0 * sample,
        };
        Duration::try_from_secs_f64(jittered).unwrap_or(self.max_delay)
    }
}

/// One failed attempt that [`Retry`] is about to wait out before trying again. Final failures
/// are not reported here: they surface as the model call's error.
#[derive(Debug, Clone, PartialEq)]
pub struct RetryEvent {
    /// The attempt that failed (1 for the first try).
    pub attempt: u32,
    /// How long `Retry` waits before the next attempt.
    pub delay: Duration,
    /// Why the attempt failed.
    pub error: ModelError,
}

/// What a [`RetryObserver`] tells [`Retry`] to do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum RetryControl {
    /// Wait and try again (the usual answer).
    #[default]
    Continue,
    /// Stop retrying and return the error of the failed attempt.
    GiveUp,
}

/// Watches the backoffs of a [`Retry`], either one injected with
/// [`RetryBuilder::observer`] or one carried by the request itself
/// ([`ChatRequest::with_observer`]; the agent loop uses this to feed its hooks).
///
/// [`Retry`] awaits the answer before it waits or tries again, with no endpoint permit held,
/// so the observer may do slow work, even call the same endpoint.
#[async_trait]
pub trait RetryObserver: Send + Sync {
    /// A failed attempt will be retried after `event.delay` unless this answers `GiveUp`.
    async fn on_retry(&self, event: &RetryEvent) -> RetryControl;
}

/// Stops a wrapper from reaching the model once the run's token limit is spent. The agent
/// loop makes one per call.
#[derive(Debug, Default)]
pub(crate) struct Gate {
    meter: UsageSink,
    sent: AtomicBool,
    pub(crate) middleware_metered: AtomicBool,
    pub(crate) usage_incomplete: AtomicBool,
    pub(crate) middleware_usage: Arc<Mutex<Usage>>,
    blocked: AtomicBool,
    /// Usage a wrapper has read from the attempt in progress but not yet handed on.
    noted: Mutex<Usage>,
}

impl Gate {
    pub(crate) fn new(meter: UsageSink) -> Self {
        Self {
            meter,
            ..Self::default()
        }
    }

    /// Whether an attempt may reach the model now. A refusal is remembered.
    fn admit(&self) -> bool {
        let open = !self.meter.exhausted();
        if open {
            *self.noted.lock().unwrap_or_else(PoisonError::into_inner) = Usage::default();
        } else {
            self.blocked.store(true, Ordering::SeqCst);
        }
        open
    }

    /// An attempt came back from the model. A refusal by a wrapper further in does not
    /// count: nothing reached the model then.
    fn dispatched(&self) {
        if !self.blocked() {
            self.sent.store(true, Ordering::SeqCst);
        }
    }

    fn note(&self, usage: Usage) {
        *self.noted.lock().unwrap_or_else(PoisonError::into_inner) += usage;
    }

    /// Usage read from an attempt that the caller never received.
    pub(crate) fn noted(&self) -> Usage {
        *self.noted.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the limit is spent right now.
    fn exhausted(&self) -> bool {
        self.meter.exhausted()
    }

    /// Whether an attempt was refused.
    pub(crate) fn blocked(&self) -> bool {
        self.blocked.load(Ordering::SeqCst)
    }

    /// Whether an attempt reached the model.
    pub(crate) fn sent(&self) -> bool {
        self.sent.load(Ordering::SeqCst)
    }
}

/// The observer a request carries, if any. It travels with the request through every
/// wrapper, so it follows the call, not the task that polls it. It is not part of the
/// request's identity: equality and serialization ignore it.
#[derive(Clone, Default)]
pub struct RequestObserver {
    observer: Option<Arc<dyn RetryObserver>>,
    /// The token limit of the run that sends the request.
    gate: Option<Arc<Gate>>,
    /// The agent's observer gave up on the call: no other model may be tried either.
    vetoed: Arc<AtomicBool>,
    /// The call already has its `tracing` span.
    #[cfg(feature = "tracing")]
    traced: bool,
}

impl RequestObserver {
    pub(crate) fn add_middleware_usage(&self, usage: Usage) {
        if let Some(gate) = &self.gate {
            gate.meter.add(usage);
        }
    }

    pub(crate) fn mark_usage_incomplete(&self) {
        if let Some(gate) = &self.gate {
            gate.usage_incomplete.store(true, Ordering::Relaxed);
            gate.meter.mark_incomplete();
        }
    }
    /// An observer for one request.
    pub fn new(observer: Arc<dyn RetryObserver>) -> Self {
        Self {
            observer: Some(observer),
            gate: None,
            vetoed: Arc::default(),
            #[cfg(feature = "tracing")]
            traced: false,
        }
    }

    pub(crate) fn get(&self) -> Option<&Arc<dyn RetryObserver>> {
        self.observer.as_ref()
    }

    pub(crate) fn set_observer(&mut self, observer: Arc<dyn RetryObserver>) {
        self.observer = Some(observer);
    }

    pub(crate) fn set_gate(&mut self, gate: Arc<Gate>) {
        self.gate = Some(gate);
    }

    pub(crate) fn gate(&self) -> Option<Arc<Gate>> {
        self.gate.clone()
    }

    fn veto(&self) {
        self.vetoed.store(true, Ordering::SeqCst);
    }

    /// Whether the agent's observer gave up on this call.
    pub(crate) fn vetoed(&self) -> bool {
        self.vetoed.load(Ordering::SeqCst)
    }

    /// Whether the run's token limit forbids another attempt now.
    pub(crate) fn limit_spent(&self) -> bool {
        self.gate
            .as_ref()
            .is_some_and(|gate| gate.blocked() || gate.exhausted())
    }

    pub(crate) fn middleware_limit_spent(&self) -> bool {
        self.gate.as_ref().is_some_and(|gate| {
            if gate.exhausted() {
                gate.blocked.store(true, Ordering::SeqCst);
            }
            gate.blocked()
        })
    }

    /// Refuse an attempt the run's token limit no longer allows.
    fn admit(&self) -> Result<(), ModelError> {
        match &self.gate {
            // Not retryable, so it ends the retry loop. The agent loop reports the limit.
            Some(gate) if !gate.admit() => Err(ModelError::InvalidRequest(
                "the run's token limit is spent".into(),
            )),
            _ => Ok(()),
        }
    }

    pub(crate) fn dispatched(&self) {
        if let Some(gate) = &self.gate {
            gate.dispatched();
        }
    }

    fn note(&self, usage: Usage) {
        if let Some(gate) = &self.gate {
            gate.note(usage);
        }
    }

    #[cfg(feature = "tracing")]
    pub(crate) fn is_traced(&self) -> bool {
        self.traced
    }

    #[cfg(feature = "tracing")]
    pub(crate) fn mark_traced(&mut self) {
        self.traced = true;
    }
}

impl std::fmt::Debug for RequestObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(if self.observer.is_some() {
            "RequestObserver(set)"
        } else {
            "RequestObserver(none)"
        })
    }
}

impl PartialEq for RequestObserver {
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

/// A cap on concurrent model calls to one endpoint. Cloning shares the same permits, so
/// give every agent that talks to one server a clone of one limit.
#[derive(Debug, Clone)]
pub struct ConcurrencyLimit {
    semaphore: Arc<Semaphore>,
}

impl ConcurrencyLimit {
    /// Allow at most `max` calls at once (zero is treated as 1, and a value above the semaphore's limit is clamped to it).
    pub fn new(max: usize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(max.clamp(1, Semaphore::MAX_PERMITS))),
        }
    }

    /// How many calls could start right now.
    pub fn available(&self) -> usize {
        self.semaphore.available_permits()
    }

    async fn acquire(&self) -> Result<OwnedSemaphorePermit, ModelError> {
        self.semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ModelError::Transport("concurrency limit closed".into()))
    }
}

/// Builder for [`Retry`]. `build()` validates the policy.
pub struct RetryBuilder {
    inner: Arc<dyn ChatModel>,
    policy: RetryPolicy,
    clock: Arc<dyn Clock>,
    jitter: Arc<dyn JitterSource>,
    limit: Option<ConcurrencyLimit>,
    observer: Option<Arc<dyn RetryObserver>>,
}

impl RetryBuilder {
    /// The retry policy (default [`RetryPolicy::default`]).
    pub fn policy(mut self, policy: RetryPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// The clock used for backoff and the deadline (default [`SystemClock`]).
    pub fn clock(mut self, clock: Arc<dyn Clock>) -> Self {
        self.clock = clock;
        self
    }

    /// The jitter source (default [`SystemJitter`]).
    pub fn jitter(mut self, jitter: Arc<dyn JitterSource>) -> Self {
        self.jitter = jitter;
        self
    }

    /// Gate every attempt through a shared endpoint limit. The permit is held only while
    /// an attempt (or an open stream) is in flight, never during backoff.
    pub fn limit(mut self, limit: ConcurrencyLimit) -> Self {
        self.limit = Some(limit);
        self
    }

    /// Watch every backoff of this wrapper. An agent run also sees them as hook events
    /// without any setup.
    pub fn observer(mut self, observer: Arc<dyn RetryObserver>) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Validate the policy and build the wrapper.
    pub fn build(self) -> Result<Retry, RetryPolicyError> {
        self.policy.validate()?;
        Ok(Retry {
            inner: self.inner,
            policy: self.policy,
            clock: self.clock,
            jitter: self.jitter,
            limit: self.limit,
            observer: self.observer,
        })
    }
}

/// A [`ChatModel`] that retries transient failures of the model it wraps.
///
/// `chat` retries the whole call. `chat_stream` retries only while nothing has reached the
/// caller: a failure to open, or an error before the first content event (a leading
/// `MessageStart` is held back until then). After that, errors flow through untouched, so
/// the caller never sees duplicated output.
pub struct Retry {
    inner: Arc<dyn ChatModel>,
    policy: RetryPolicy,
    clock: Arc<dyn Clock>,
    jitter: Arc<dyn JitterSource>,
    limit: Option<ConcurrencyLimit>,
    observer: Option<Arc<dyn RetryObserver>>,
}

struct Opened {
    permit: Option<OwnedSemaphorePermit>,
    held: Vec<StreamItem>,
    stream: ChatStream,
    /// The upstream already returned `None`; it must not be polled again.
    ended: bool,
}

impl Retry {
    /// Start building a wrapper around `inner`.
    pub fn builder(inner: Arc<dyn ChatModel>) -> RetryBuilder {
        RetryBuilder {
            inner,
            policy: RetryPolicy::default(),
            clock: Arc::new(SystemClock::new()),
            jitter: Arc::new(SystemJitter::new()),
            limit: None,
            observer: None,
        }
    }

    /// Wrap `inner` with the default policy.
    pub fn new(inner: Arc<dyn ChatModel>) -> Self {
        Self::builder(inner)
            .build()
            .expect("the default policy is valid")
    }

    fn attempts(&self) -> Attempts {
        Attempts {
            made: 1,
            started: self.clock.now(),
            last_error: None,
        }
    }

    /// Time left before the overall deadline (`None` when there is no deadline).
    fn remaining(&self, state: &Attempts) -> Option<Duration> {
        self.policy.deadline.map(|deadline| {
            let spent = self.clock.now().saturating_sub(state.started);
            deadline.saturating_sub(spent)
        })
    }

    /// Run one attempt (permit wait included) bounded by the time left before the
    /// deadline. A timeout ends the whole retry with the last error seen.
    async fn bounded<T>(
        &self,
        state: &mut Attempts,
        attempt: impl Future<Output = Result<T, ModelError>>,
    ) -> Result<T, ModelError> {
        let Some(remaining) = self.remaining(state) else {
            return attempt.await;
        };
        match tokio::time::timeout(remaining, attempt).await {
            Ok(result) => result,
            Err(_) => Err(state.last_error.take().unwrap_or_else(|| {
                ModelError::Transport("retry deadline exceeded before the call finished".into())
            })),
        }
    }

    /// Decide what follows a failed attempt: sleep and return `Ok` to try again, or give
    /// the error back when it is permanent, attempts are spent, or the wait would pass the
    /// deadline.
    async fn backoff(
        &self,
        state: &mut Attempts,
        request_observer: &RequestObserver,
        error: ModelError,
    ) -> Result<(), ModelError> {
        if !RetryPolicy::is_retryable(&error) || state.made >= self.policy.max_attempts {
            return Err(error);
        }
        let computed = self.policy.delay(state.made, self.jitter.sample());
        let wait = match &error {
            ModelError::RateLimit {
                retry_after: Some(hint),
                ..
            }
            | ModelError::Api {
                retry_after: Some(hint),
                ..
            } => computed.max(*hint),
            _ => computed,
        };
        if let Some(remaining) = self.remaining(state)
            && wait > remaining
        {
            return Err(error);
        }
        let event = RetryEvent {
            attempt: state.made,
            delay: wait,
            error,
        };
        // Observers run before the wait, after the failed attempt released its permit.
        let mut control = RetryControl::Continue;
        for observer in self.observer.iter() {
            if observer.on_retry(&event).await == RetryControl::GiveUp {
                control = RetryControl::GiveUp;
            }
        }
        // The agent's observer giving up is a veto of the whole call, not of this model only.
        if let Some(observer) = request_observer.get()
            && observer.on_retry(&event).await == RetryControl::GiveUp
        {
            control = RetryControl::GiveUp;
            request_observer.veto();
        }
        if control == RetryControl::GiveUp {
            return Err(event.error);
        }
        crate::telemetry::retry(event.attempt, event.delay, &event.error);
        state.last_error = Some(event.error);
        self.clock.sleep(wait).await;
        state.made += 1;
        Ok(())
    }

    async fn chat_once(&self, request: &ChatRequest) -> Result<ChatResponse, ModelError> {
        let _permit = self.permit().await?;
        // After the wait for a permit: a sibling run may have spent meanwhile.
        request.observer.admit()?;
        let reply = self.inner.chat(request.clone()).await;
        if reply.is_err() {
            request.observer.mark_usage_incomplete();
        }
        request.observer.dispatched();
        reply
    }

    async fn permit(&self) -> Result<Option<OwnedSemaphorePermit>, ModelError> {
        match &self.limit {
            Some(limit) => limit.acquire().await.map(Some),
            None => Ok(None),
        }
    }

    /// Open the stream and read up to the first output. `seen` keeps the usage read on the
    /// way, so a failure that ends the retries can still report it.
    async fn open_once(
        &self,
        request: &ChatRequest,
        seen: &Mutex<Option<Usage>>,
    ) -> Result<Opened, ModelError> {
        *seen.lock().unwrap_or_else(PoisonError::into_inner) = None;
        let permit = self.permit().await?;
        request.observer.admit()?;
        let opened = self.inner.chat_stream(request.clone()).await;
        request.observer.dispatched();
        let mut stream = opened?;
        let mut held = Vec::new();
        let mut ended = false;
        loop {
            match next(&mut stream).await {
                None => {
                    ended = true;
                    break;
                }
                Some(Err(error)) => return Err(error),
                Some(Ok(event)) if is_preamble(&event) => {
                    if let StreamEvent::Usage(usage) = &event {
                        let mut seen = seen.lock().unwrap_or_else(PoisonError::into_inner);
                        *seen = Some(seen.unwrap_or_default() + *usage);
                        request.observer.note(*usage);
                    }
                    held.push(Ok(event));
                }
                Some(Ok(event)) => {
                    held.push(Ok(event));
                    break;
                }
            }
        }
        Ok(Opened {
            permit,
            held,
            stream,
            ended,
        })
    }
}

/// The stream a caller gets. It holds the endpoint permit until the caller has read the end
/// or dropped it, so the next call is admitted only after the usage of this one was read.
struct Permitted {
    inner: ChatStream,
    permit: Option<OwnedSemaphorePermit>,
    usage: RetryUsage,
}

impl Stream for Permitted {
    type Item = StreamItem;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let item = self.inner.as_mut().poll_next(cx);
        if let Poll::Ready(Some(Ok(StreamEvent::Usage(reported)))) = &item {
            self.usage.forwarded(*reported);
        }
        if matches!(item, Poll::Ready(None)) {
            self.permit = None;
        }
        item
    }
}

// A Retry can read provider usage before handing a stream to middleware. If
// that preamble is never handed on, settle its known usage here.
struct RetryUsage {
    seen: Mutex<Option<Usage>>,
    observer: RequestObserver,
}

impl RetryUsage {
    fn take(&self) -> Option<Usage> {
        self.seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
    }

    fn forwarded(&self, reported: Usage) {
        if let Some(pending) = self
            .seen
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .as_mut()
        {
            pending.input_tokens = pending.input_tokens.saturating_sub(reported.input_tokens);
            pending.output_tokens = pending.output_tokens.saturating_sub(reported.output_tokens);
            pending.cached_tokens = pending.cached_tokens.saturating_sub(reported.cached_tokens);
        }
    }

    fn settle(&self) {
        if let Some(gate) = self.observer.gate()
            && gate.middleware_metered.load(Ordering::Relaxed)
            && let Some(usage) = self.take()
        {
            *gate
                .middleware_usage
                .lock()
                .unwrap_or_else(PoisonError::into_inner) += usage;
            gate.meter.add(usage);
        }
    }
}

impl Drop for RetryUsage {
    fn drop(&mut self) {
        self.settle();
    }
}

/// What a failed open gives the caller: the error, behind the usage the failed reply cost
/// when the server reported any.
fn failed_open(error: ModelError, usage: Option<Usage>) -> Result<ChatStream, ModelError> {
    let Some(usage) = usage.filter(|u| *u != Usage::default()) else {
        return Err(error);
    };
    let (tx, stream) = ChannelStream::channel(2);
    let _ = tx.try_send(Ok(StreamEvent::Usage(usage)));
    let _ = tx.try_send(Err(error));
    Ok(stream.boxed())
}

/// Events that carry no output the caller could see twice: the message start, usage
/// counters and the opening of a text or reasoning block.
fn is_preamble(event: &StreamEvent) -> bool {
    matches!(
        event,
        StreamEvent::MessageStart { .. }
            | StreamEvent::OpaqueReasoning(_)
            | StreamEvent::Usage(_)
            | StreamEvent::UsageIncomplete
            | StreamEvent::Timing(_)
            | StreamEvent::ContentStart {
                block: BlockStart::Text | BlockStart::Reasoning,
                ..
            }
    )
}

struct Attempts {
    made: u32,
    started: Duration,
    last_error: Option<ModelError>,
}

async fn next(stream: &mut ChatStream) -> Option<StreamItem> {
    poll_fn(|cx| Pin::new(&mut *stream).poll_next(cx)).await
}

#[async_trait]
impl ChatModel for Retry {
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

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let mut state = self.attempts();
        loop {
            match self.bounded(&mut state, self.chat_once(&request)).await {
                Ok(response) => return Ok(response),
                Err(error) => self.backoff(&mut state, &request.observer, error).await?,
            }
        }
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let mut state = self.attempts();
        let usage = RetryUsage {
            seen: Mutex::new(None),
            observer: request.observer.clone(),
        };
        let opened = loop {
            match self
                .bounded(&mut state, self.open_once(&request, &usage.seen))
                .await
            {
                Ok(opened) => break opened,
                Err(error) => {
                    request.observer.mark_usage_incomplete();
                    if let Err(error) = self.backoff(&mut state, &request.observer, error).await {
                        // No attempt follows: the usage of this one is all there is.
                        let seen = *usage.seen.lock().unwrap_or_else(PoisonError::into_inner);
                        return Ok(Box::pin(Permitted {
                            inner: failed_open(error, seen)?,
                            permit: None,
                            usage,
                        }));
                    }
                    usage.settle();
                }
            }
        };
        let Opened {
            permit,
            held,
            mut stream,
            ended,
        } = opened;
        let (tx, out) = ChannelStream::channel(held.len().max(1) + 16);
        // The pump ends when the consumer drops the stream or the upstream finishes. The
        // permit stays with the stream the caller reads.
        tokio::spawn(async move {
            for item in held {
                if tx.send(item).await.is_err() {
                    return;
                }
            }
            if ended {
                return;
            }
            loop {
                let item = tokio::select! {
                    () = tx.closed() => return,
                    item = next(&mut stream) => item,
                };
                let Some(item) = item else { return };
                if tx.send(item).await.is_err() {
                    return;
                }
            }
        });
        Ok(Box::pin(Permitted {
            inner: out.boxed(),
            permit,
            usage,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> RetryPolicy {
        RetryPolicy::default()
            .with_initial_delay(Duration::from_millis(100))
            .with_max_delay(Duration::from_millis(500))
            .with_jitter(JitterMode::None)
    }

    #[test]
    fn delay_doubles_then_caps() {
        let p = policy();
        let ms: Vec<u128> = (1..=5).map(|n| p.delay(n, 0.0).as_millis()).collect();
        assert_eq!(ms, [100, 200, 400, 500, 500]);
    }

    #[test]
    fn jitter_modes_scale_the_delay() {
        let full = policy().with_jitter(JitterMode::Full);
        let equal = policy().with_jitter(JitterMode::Equal);
        assert_eq!(full.delay(2, 0.25).as_millis(), 50);
        assert_eq!(equal.delay(2, 0.0).as_millis(), 100);
        assert_eq!(equal.delay(2, 1.0).as_millis(), 200);
    }

    #[test]
    fn huge_retry_counts_do_not_overflow() {
        assert_eq!(policy().delay(u32::MAX, 0.5), Duration::from_millis(500));
    }

    #[test]
    fn only_transient_errors_retry() {
        let api = |status| ModelError::Api {
            status,
            body: String::new(),
            retry_after: None,
        };
        assert!(RetryPolicy::is_retryable(&ModelError::Transport(
            "x".into()
        )));
        assert!(RetryPolicy::is_retryable(&ModelError::RateLimit {
            retry_after: None,
            message: String::new()
        }));
        assert!(RetryPolicy::is_retryable(&api(503)));
        assert!(RetryPolicy::is_retryable(&api(408)));
        assert!(!RetryPolicy::is_retryable(&api(418)));
        assert!(!RetryPolicy::is_retryable(&ModelError::OutOfMemory(
            "x".into()
        )));
        assert!(!RetryPolicy::is_retryable(&ModelError::Auth("x".into())));
        assert!(!RetryPolicy::is_retryable(&ModelError::ContextOverflow(
            "x".into()
        )));
        assert!(!RetryPolicy::is_retryable(&ModelError::Decode("x".into())));
        assert!(!RetryPolicy::is_retryable(&ModelError::InvalidToolCall {
            message: "x".into(),
            reply: "y".into(),
        }));
    }

    #[test]
    fn system_jitter_stays_in_range() {
        let source = SystemJitter::new();
        assert!(
            (0..1000)
                .map(|_| source.sample())
                .all(|s| (0.0..1.0).contains(&s))
        );
    }

    /// A model that reports usage and then fails.
    struct UsageThenFail;

    #[async_trait]
    impl ChatModel for UsageThenFail {
        async fn count_tokens(
            &self,
            _request: &crate::model::ChatRequest,
        ) -> Result<crate::model::TokenCount, crate::error::ModelError> {
            Ok(crate::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<crate::model::ModelInfo, crate::error::ModelError> {
            Ok(crate::model::ModelInfo::default())
        }

        async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
            Err(ModelError::Transport("cut".into()))
        }

        async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
            let (tx, stream) = ChannelStream::channel(4);
            let usage = Usage {
                input_tokens: 7,
                output_tokens: 3,
                cached_tokens: 0,
            };
            tx.try_send(Ok(StreamEvent::Usage(usage))).unwrap();
            tx.try_send(Err(ModelError::Transport("cut".into())))
                .unwrap();
            Ok(stream.boxed())
        }
    }

    #[tokio::test]
    async fn the_usage_of_a_last_failed_attempt_is_reported_behind_the_error() {
        let retry = Retry::builder(Arc::new(UsageThenFail))
            .policy(policy().with_max_attempts(1))
            .build()
            .unwrap();
        let request = ChatRequest::new(vec![crate::message::Message::user("hi")]);
        let mut stream = retry.chat_stream(request).await.unwrap();
        let first = next(&mut stream).await;
        assert!(matches!(first, Some(Ok(StreamEvent::Usage(u))) if u.output_tokens == 3));
        let second = next(&mut stream).await;
        assert!(matches!(second, Some(Err(ModelError::Transport(_)))));
    }

    #[tokio::test]
    async fn an_outer_retry_does_not_mark_a_call_sent_that_an_inner_one_refused() {
        use crate::runtime::RunLimits;
        use crate::testing::{MockModel, Turn};

        let meter = UsageSink::run(
            None,
            RunLimits::default().output_tokens(10),
            Usage::default(),
        );
        let gate = Arc::new(Gate::new(meter.clone()));
        let backend = Arc::new(MockModel::new([Turn::text("never asked for")]));
        let limit = ConcurrencyLimit::new(1);
        let inner = Retry::builder(backend.clone())
            .limit(limit.clone())
            .build()
            .unwrap();
        let outer = Arc::new(Retry::new(Arc::new(inner)));
        let held = limit.acquire().await.unwrap();

        let mut request = ChatRequest::new(vec![crate::message::Message::user("hi")]);
        request.observer.set_gate(gate.clone());
        let queued = tokio::spawn({
            let outer = outer.clone();
            async move { outer.chat_stream(request).await.map(|_| ()) }
        });
        tokio::task::yield_now().await;
        // A sibling spends the limit while the call waits for the endpoint.
        meter.add(Usage {
            input_tokens: 1,
            output_tokens: 10,
            cached_tokens: 0,
        });
        drop(held);

        assert!(queued.await.unwrap().is_err());
        assert!(gate.blocked());
        assert!(!gate.sent(), "nothing reached the model");
        assert_eq!(backend.call_count(), 0);
    }
}
