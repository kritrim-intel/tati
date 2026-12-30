//! Seam: `Retry` wrapping an injected `ChatModel`, driven directly and through
//! `Agent::run`, against the stub HTTP server (and scripted models where the failure
//! cannot be produced over HTTP). Time and jitter are injected, so nothing really sleeps.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use futures_core::Stream;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{
    BlockDelta, BlockStart, ChannelStream, ChatModel, ChatRequest, ChatResponse, ChatStream, Clock,
    ConcurrencyLimit, FinishReason, JitterMode, OpenAiCompatClient, Retry, RetryPolicy,
    StreamEvent,
};
use tati::testing::{FixedJitter, ManualClock, MockModel, Turn};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

use common::{StubReply, StubServer, chunk, completion};

fn client(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(&stub.base_url(), "m")
            .build()
            .unwrap(),
    )
}

fn overload() -> StubReply {
    StubReply::status(
        503,
        json!({"error": {"message": "server is loading the model"}}),
    )
}

fn ok_text(text: &str) -> StubReply {
    StubReply::json(completion("m", text, "stop", (5, 1)))
}

fn sse_text(text: &str) -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": text}), None),
        chunk("m", json!({}), Some("stop")),
    ])
}

fn policy() -> RetryPolicy {
    RetryPolicy::default()
        .with_max_attempts(5)
        .with_initial_delay(Duration::from_millis(100))
        .with_max_delay(Duration::from_millis(300))
        .with_multiplier(2.0)
        .with_jitter(JitterMode::None)
}

fn retry(inner: Arc<dyn ChatModel>, clock: Arc<ManualClock>) -> Retry {
    Retry::builder(inner)
        .policy(policy())
        .clock(clock)
        .jitter(Arc::new(FixedJitter(0.5)))
        .build()
        .unwrap()
}

fn request() -> ChatRequest {
    ChatRequest::new(vec![Message::user("hi")])
}

fn ms(n: u64) -> Duration {
    Duration::from_millis(n)
}

// ---------------------------------------------------------------- chat

#[tokio::test]
async fn overload_then_success_returns_the_answer() {
    let stub = StubServer::start(vec![overload(), overload(), ok_text("done")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = retry(client(&stub), clock.clone());

    let reply = model.chat(request()).await.unwrap();

    assert_eq!(reply.message.content(), "done");
    assert_eq!(stub.requests().len(), 3);
    assert_eq!(clock.sleeps(), vec![ms(100), ms(200)]);
}

#[tokio::test]
async fn backoff_grows_exponentially_and_is_capped() {
    let boom = || Turn::error(ModelError::Transport("refused".into()));
    let mock = Arc::new(MockModel::new([
        boom(),
        boom(),
        boom(),
        boom(),
        Turn::text("ok"),
    ]));
    let clock = Arc::new(ManualClock::new());
    let model = retry(mock.clone(), clock.clone());

    model.chat(request()).await.unwrap();

    assert_eq!(mock.call_count(), 5);
    assert_eq!(clock.sleeps(), vec![ms(100), ms(200), ms(300), ms(300)]);
}

#[tokio::test]
async fn attempts_run_out_and_the_last_error_is_returned() {
    let stub = StubServer::start(vec![overload(), overload(), overload()]).await;
    let clock = Arc::new(ManualClock::new());
    let model = Retry::builder(client(&stub))
        .policy(policy().with_max_attempts(3))
        .clock(clock.clone())
        .build()
        .unwrap();

    let err = model.chat(request()).await.unwrap_err();

    assert!(
        matches!(err, ModelError::Api { status: 503, .. }),
        "{err:?}"
    );
    assert_eq!(stub.requests().len(), 3);
    assert_eq!(clock.sleeps().len(), 2);
}

#[tokio::test]
async fn permanent_errors_are_not_retried() {
    for reply in [
        StubReply::status(401, json!({"error": {"message": "bad key"}})),
        StubReply::status(400, json!({"error": {"message": "bad request"}})),
        StubReply::status(
            400,
            json!({"error": {"message": "maximum context length exceeded"}}),
        ),
    ] {
        let stub = StubServer::start(vec![reply, ok_text("never")]).await;
        let clock = Arc::new(ManualClock::new());
        let model = retry(client(&stub), clock.clone());

        assert!(model.chat(request()).await.is_err());
        assert_eq!(stub.requests().len(), 1);
        assert!(clock.sleeps().is_empty());
    }
}

#[tokio::test]
async fn jitter_scales_the_delay_with_the_injected_sample() {
    let boom = || Turn::error(ModelError::Transport("refused".into()));
    let mock = Arc::new(MockModel::new([boom(), boom(), Turn::text("ok")]));
    let clock = Arc::new(ManualClock::new());
    let model = Retry::builder(mock)
        .policy(policy().with_jitter(JitterMode::Full))
        .clock(clock.clone())
        .jitter(Arc::new(FixedJitter(0.5)))
        .build()
        .unwrap();

    model.chat(request()).await.unwrap();

    assert_eq!(clock.sleeps(), vec![ms(50), ms(100)]);
}

#[tokio::test]
async fn retry_after_header_is_honored() {
    let limited = StubReply::status(429, json!({"error": {"message": "slow down"}}))
        .with_header("retry-after", "2");
    let stub = StubServer::start(vec![limited, ok_text("ok")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = retry(client(&stub), clock.clone());

    model.chat(request()).await.unwrap();

    assert_eq!(clock.sleeps(), vec![Duration::from_secs(2)]);
}

#[tokio::test]
async fn a_wait_that_would_pass_the_deadline_returns_the_error_without_sleeping() {
    let limited = StubReply::status(429, json!({"error": {"message": "slow down"}}))
        .with_header("retry-after", "30");
    let stub = StubServer::start(vec![limited, ok_text("never")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = Retry::builder(client(&stub))
        .policy(policy().with_deadline(Duration::from_secs(10)))
        .clock(clock.clone())
        .build()
        .unwrap();

    let err = model.chat(request()).await.unwrap_err();

    assert!(matches!(err, ModelError::RateLimit { .. }), "{err:?}");
    assert_eq!(stub.requests().len(), 1);
    assert!(clock.sleeps().is_empty());
}

#[tokio::test]
async fn the_deadline_counts_time_already_spent_waiting() {
    let boom = || Turn::error(ModelError::Transport("refused".into()));
    let mock = Arc::new(MockModel::new([
        boom(),
        boom(),
        boom(),
        Turn::text("never"),
    ]));
    let clock = Arc::new(ManualClock::new());
    // Waits are 100 + 200 = 300ms; the third (300ms) would end at 600ms, past 500ms.
    let model = Retry::builder(mock.clone())
        .policy(policy().with_deadline(ms(500)))
        .clock(clock.clone())
        .build()
        .unwrap();

    let err = model.chat(request()).await.unwrap_err();

    assert!(matches!(err, ModelError::Transport(_)));
    assert_eq!(mock.call_count(), 3);
    assert_eq!(clock.sleeps(), vec![ms(100), ms(200)]);
}

#[test]
fn invalid_policies_are_rejected_when_built() {
    let inner: Arc<dyn ChatModel> = Arc::new(MockModel::from_texts(["x"]));
    for bad in [
        policy().with_max_attempts(0),
        policy().with_multiplier(0.5),
        policy().with_multiplier(f64::NAN),
        policy().with_initial_delay(Duration::from_secs(5)),
    ] {
        assert!(
            Retry::builder(inner.clone()).policy(bad).build().is_err(),
            "accepted a bad policy"
        );
    }
}

// ---------------------------------------------------------------- agent

#[tokio::test]
async fn an_agent_run_survives_overload_through_the_wrapper() {
    let stub = StubServer::start(vec![overload(), sse_text("hello")]).await;
    let clock = Arc::new(ManualClock::new());
    let model: Arc<dyn ChatModel> = Arc::new(retry(client(&stub), clock.clone()));
    let agent = Agent::builder("a", model)
        .instructions("i")
        .build()
        .unwrap();

    let response = agent.run("hi", Context::new()).await.unwrap();

    assert_eq!(response.message.as_ref().unwrap().content(), "hello");
    assert_eq!(stub.requests().len(), 2);
    assert_eq!(clock.sleeps(), vec![ms(100)]);
}

/// A clock whose sleeps never finish, so a run stays inside backoff until it is cancelled.
struct StuckClock {
    sleeping: Notify,
    sleeps: AtomicUsize,
}

#[async_trait]
impl Clock for StuckClock {
    fn now(&self) -> Duration {
        Duration::ZERO
    }

    async fn sleep(&self, _duration: Duration) {
        self.sleeps.fetch_add(1, Ordering::SeqCst);
        self.sleeping.notify_one();
        std::future::pending::<()>().await;
    }
}

fn stuck() -> Arc<StuckClock> {
    Arc::new(StuckClock {
        sleeping: Notify::new(),
        sleeps: AtomicUsize::new(0),
    })
}

#[tokio::test]
async fn cancelling_a_run_aborts_the_backoff() {
    let stub = StubServer::start(vec![overload(), ok_text("never")]).await;
    let clock = stuck();
    let model: Arc<dyn ChatModel> = Arc::new(
        Retry::builder(client(&stub))
            .policy(policy())
            .clock(clock.clone())
            .build()
            .unwrap(),
    );
    let agent = Agent::builder("a", model)
        .instructions("i")
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { agent.run_with_cancel("hi", Context::new(), cancel).await }
    });

    clock.sleeping.notified().await;
    cancel.cancel();
    let response = tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .expect("run must end promptly")
        .unwrap()
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(stub.requests().len(), 1, "no attempt after the cancel");
}

// ---------------------------------------------------------------- admission

#[tokio::test]
async fn the_permit_is_free_while_a_call_waits_in_backoff() {
    let stub = StubServer::start(vec![overload(), ok_text("never")]).await;
    let clock = stuck();
    let limit = ConcurrencyLimit::new(1);
    let model = Arc::new(
        Retry::builder(client(&stub))
            .policy(policy())
            .clock(clock.clone())
            .limit(limit.clone())
            .build()
            .unwrap(),
    );
    let call = tokio::spawn({
        let model = model.clone();
        async move { model.chat(request()).await }
    });

    clock.sleeping.notified().await;

    assert_eq!(limit.available(), 1, "backoff must not hold the endpoint");
    call.abort();
}

#[tokio::test]
async fn the_limit_caps_calls_in_flight_across_wrappers_sharing_it() {
    let slow = ok_text("a").delayed(ms(150));
    let stub = StubServer::start(vec![slow, ok_text("b")]).await;
    let limit = ConcurrencyLimit::new(1);
    let make = || {
        Arc::new(
            Retry::builder(client(&stub))
                .limit(limit.clone())
                .build()
                .unwrap(),
        )
    };
    let (a, b) = (make(), make());

    let first = tokio::spawn(async move { a.chat(request()).await });
    while stub.requests().is_empty() {
        tokio::time::sleep(ms(5)).await;
    }
    let second = tokio::spawn(async move { b.chat(request()).await });
    tokio::time::sleep(ms(50)).await;
    assert_eq!(
        stub.requests().len(),
        1,
        "second call must wait for the permit"
    );

    first.await.unwrap().unwrap();
    second.await.unwrap().unwrap();
    assert_eq!(stub.requests().len(), 2);
    assert_eq!(limit.available(), 1);
}

#[tokio::test]
async fn dropping_a_stream_releases_the_permit() {
    let stalled = StubReply::sse_stalled(
        vec![
            format!(
                "data: {}\n\n",
                chunk(
                    "m",
                    json!({"role": "assistant", "content": "partial"}),
                    None
                )
            )
            .into_bytes(),
        ],
        Duration::from_secs(30),
    );
    let stub = StubServer::start(vec![stalled]).await;
    let limit = ConcurrencyLimit::new(1);
    let model = Retry::builder(client(&stub))
        .limit(limit.clone())
        .build()
        .unwrap();

    let stream = model.chat_stream(request()).await.unwrap();
    assert_eq!(limit.available(), 0, "an open stream holds the permit");
    drop(stream);

    let mut waited = 0;
    while limit.available() == 0 {
        assert!(waited < 200, "permit never released");
        tokio::time::sleep(ms(10)).await;
        waited += 1;
    }
}

// ---------------------------------------------------------------- streams

async fn collect(mut stream: ChatStream) -> Vec<Result<StreamEvent, ModelError>> {
    let mut items = Vec::new();
    while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        items.push(item);
    }
    items
}

#[tokio::test]
async fn a_stream_that_fails_to_open_is_retried() {
    let stub = StubServer::start(vec![overload(), sse_text("hi")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = retry(client(&stub), clock.clone());

    let items = collect(model.chat_stream(request()).await.unwrap()).await;

    assert!(items.iter().all(Result::is_ok));
    assert!(items.iter().any(|i| matches!(
        i,
        Ok(StreamEvent::ContentDelta { delta: BlockDelta::Text(t), .. }) if t == "hi"
    )));
    assert_eq!(stub.requests().len(), 2);
    assert_eq!(clock.sleeps(), vec![ms(100)]);
}

/// Streams scripted item lists, one list per call.
struct ScriptedStreams {
    scripts: std::sync::Mutex<Vec<Vec<Result<StreamEvent, ModelError>>>>,
    calls: AtomicUsize,
}

impl ScriptedStreams {
    fn new(mut scripts: Vec<Vec<Result<StreamEvent, ModelError>>>) -> Arc<Self> {
        scripts.reverse();
        Arc::new(Self {
            scripts: std::sync::Mutex::new(scripts),
            calls: AtomicUsize::new(0),
        })
    }
}

#[async_trait]
impl ChatModel for ScriptedStreams {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse, ModelError> {
        Err(ModelError::InvalidRequest("stream only".into()))
    }

    async fn chat_stream(&self, _request: ChatRequest) -> Result<ChatStream, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let items = self.scripts.lock().unwrap().pop().unwrap_or_default();
        let (tx, stream) = ChannelStream::channel(items.len().max(1));
        for item in items {
            tx.try_send(item).unwrap();
        }
        Ok(stream.boxed())
    }
}

fn start() -> Result<StreamEvent, ModelError> {
    Ok(StreamEvent::MessageStart { model: None })
}

fn text_start() -> Result<StreamEvent, ModelError> {
    Ok(StreamEvent::ContentStart {
        index: 0,
        block: BlockStart::Text,
    })
}

fn lost() -> Result<StreamEvent, ModelError> {
    Err(ModelError::Transport("connection reset".into()))
}

#[tokio::test]
async fn a_failure_before_any_content_event_is_retried_even_after_message_start() {
    let scripted = ScriptedStreams::new(vec![
        vec![start(), lost()],
        vec![
            start(),
            text_start(),
            Ok(StreamEvent::MessageStop {
                finish_reason: FinishReason::EndTurn,
            }),
        ],
    ]);
    let clock = Arc::new(ManualClock::new());
    let model = retry(scripted.clone(), clock.clone());

    let items = collect(model.chat_stream(request()).await.unwrap()).await;

    assert!(items.iter().all(Result::is_ok), "{items:?}");
    assert_eq!(items.len(), 3, "no duplicated MessageStart");
    assert_eq!(scripted.calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn a_failure_after_partial_output_is_not_retried() {
    let scripted = ScriptedStreams::new(vec![
        vec![
            start(),
            text_start(),
            Ok(StreamEvent::ContentDelta {
                index: 0,
                delta: BlockDelta::Text("part".into()),
            }),
            lost(),
        ],
        vec![start()],
    ]);
    let clock = Arc::new(ManualClock::new());
    let model = retry(scripted.clone(), clock.clone());

    let items = collect(model.chat_stream(request()).await.unwrap()).await;

    assert_eq!(items.len(), 4);
    assert!(matches!(items[3], Err(ModelError::Transport(_))));
    assert_eq!(scripted.calls.load(Ordering::SeqCst), 1);
    assert!(clock.sleeps().is_empty());
}

// ---------------------------------------------------------------- review fixes

#[tokio::test]
async fn a_5xx_retry_after_header_is_honored() {
    let loading = overload().with_header("retry-after", "3");
    let stub = StubServer::start(vec![loading, ok_text("ok")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = retry(client(&stub), clock.clone());

    model.chat(request()).await.unwrap();

    assert_eq!(clock.sleeps(), vec![Duration::from_secs(3)]);
}

#[tokio::test]
async fn a_slow_attempt_cannot_run_past_the_deadline() {
    let slow = ok_text("late").delayed(Duration::from_secs(5));
    let stub = StubServer::start(vec![overload(), slow]).await;
    let model = Retry::builder(client(&stub))
        .policy(
            policy()
                .with_initial_delay(ms(10))
                .with_jitter(JitterMode::None)
                .with_deadline(ms(400)),
        )
        .build()
        .unwrap();

    let started = std::time::Instant::now();
    let err = tokio::time::timeout(Duration::from_secs(3), model.chat(request()))
        .await
        .expect("the deadline must bound the call")
        .unwrap_err();

    assert!(started.elapsed() < Duration::from_secs(2));
    assert!(
        matches!(err, ModelError::Api { status: 503, .. }),
        "{err:?}"
    );
}

#[tokio::test]
async fn waiting_for_a_permit_counts_against_the_deadline() {
    let stub = StubServer::start(vec![ok_text("never")]).await;
    let limit = ConcurrencyLimit::new(1);
    let _held = limit.clone();
    let model = Retry::builder(client(&stub))
        .policy(policy().with_deadline(ms(200)))
        .limit(limit.clone())
        .build()
        .unwrap();
    // Take the only permit through a stream that never ends.
    let stalled = StubReply::sse_stalled(
        vec![
            format!(
                "data: {}\n\n",
                chunk("m", json!({"role": "assistant", "content": "x"}), None)
            )
            .into_bytes(),
        ],
        Duration::from_secs(30),
    );
    let busy_stub = StubServer::start(vec![stalled]).await;
    let busy = Retry::builder(client(&busy_stub))
        .limit(limit.clone())
        .build()
        .unwrap();
    let _stream = busy.chat_stream(request()).await.unwrap();

    let result = tokio::time::timeout(Duration::from_secs(3), model.chat(request()))
        .await
        .expect("permit wait must be bounded by the deadline");

    assert!(result.is_err());
    assert!(stub.requests().is_empty());
}

#[tokio::test]
async fn usage_before_content_does_not_block_a_retry() {
    let usage = || {
        Ok(StreamEvent::Usage(tati::message::Usage {
            input_tokens: 5,
            output_tokens: 0,
            cached_tokens: 0,
        }))
    };
    let scripted = ScriptedStreams::new(vec![
        vec![start(), usage(), lost()],
        vec![start(), text_start(), stop()],
    ]);
    let clock = Arc::new(ManualClock::new());
    let model = retry(scripted.clone(), clock.clone());

    let items = collect(model.chat_stream(request()).await.unwrap()).await;

    assert!(items.iter().all(Result::is_ok), "{items:?}");
    assert_eq!(scripted.calls.load(Ordering::SeqCst), 2);
}

fn stop() -> Result<StreamEvent, ModelError> {
    Ok(StreamEvent::MessageStop {
        finish_reason: FinishReason::EndTurn,
    })
}

/// A stream that panics if polled again after it ended.
struct StrictStream {
    items: Vec<Result<StreamEvent, ModelError>>,
    ended: bool,
    violated: Arc<std::sync::atomic::AtomicBool>,
}

impl Stream for StrictStream {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.ended {
            self.violated.store(true, Ordering::SeqCst);
        }
        if self.items.is_empty() {
            self.ended = true;
            return std::task::Poll::Ready(None);
        }
        std::task::Poll::Ready(Some(self.items.remove(0)))
    }
}

struct StrictModel(
    std::sync::Mutex<Option<Vec<Result<StreamEvent, ModelError>>>>,
    Arc<std::sync::atomic::AtomicBool>,
);

#[async_trait]
impl ChatModel for StrictModel {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse, ModelError> {
        Err(ModelError::InvalidRequest("stream only".into()))
    }

    async fn chat_stream(&self, _request: ChatRequest) -> Result<ChatStream, ModelError> {
        let items = self.0.lock().unwrap().take().unwrap_or_default();
        Ok(Box::pin(StrictStream {
            items,
            ended: false,
            violated: self.1.clone(),
        }))
    }
}

#[tokio::test]
async fn an_ended_upstream_is_never_polled_again_and_frees_the_permit() {
    for items in [vec![start()], vec![start(), text_start(), stop()]] {
        let limit = ConcurrencyLimit::new(1);
        let violated = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let strict = StrictModel(std::sync::Mutex::new(Some(items)), violated.clone());
        let model = Retry::builder(Arc::new(strict))
            .limit(limit.clone())
            .build()
            .unwrap();

        let stream = model.chat_stream(request()).await.unwrap();
        let items = collect(stream).await;

        assert!(items.iter().all(Result::is_ok), "{items:?}");
        assert!(
            !violated.load(Ordering::SeqCst),
            "upstream polled after end"
        );
        let mut waited = 0;
        while limit.available() == 0 {
            assert!(waited < 100, "permit not released at end of stream");
            tokio::time::sleep(ms(10)).await;
            waited += 1;
        }
    }
}

#[test]
fn an_oversized_limit_does_not_panic() {
    let limit = ConcurrencyLimit::new(usize::MAX);
    assert!(limit.available() > 0);
}

#[test]
fn zero_initial_delay_stays_zero_even_with_a_huge_multiplier() {
    let p = RetryPolicy::default()
        .with_initial_delay(Duration::ZERO)
        .with_multiplier(1e300)
        .with_jitter(JitterMode::None);
    assert_eq!(p.delay(400, 0.5), Duration::ZERO);
    let grown = p.clone().with_initial_delay(ms(1));
    assert_eq!(grown.delay(400, 0.5), grown.max_delay);
}

// ---------------------------------------------------------------- 408 and Retry-After dates

#[tokio::test]
async fn a_request_timeout_408_is_retried() {
    let timeout = StubReply::status(408, json!({"error": {"message": "request timeout"}}));
    let stub = StubServer::start(vec![timeout, ok_text("ok")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = retry(client(&stub), clock.clone());

    model.chat(request()).await.unwrap();

    assert_eq!(stub.requests().len(), 2);
    assert_eq!(clock.sleeps().len(), 1);
}

#[tokio::test]
async fn a_retry_after_http_date_in_the_past_waits_only_the_backoff() {
    let limited = StubReply::status(429, json!({"error": {"message": "slow down"}}))
        .with_header("retry-after", "Sun, 06 Nov 1994 08:49:37 GMT");
    let stub = StubServer::start(vec![limited, ok_text("ok")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = retry(client(&stub), clock.clone());

    model.chat(request()).await.unwrap();

    assert_eq!(clock.sleeps().len(), 1);
    assert!(clock.sleeps()[0] <= Duration::from_millis(300));
}

#[tokio::test]
async fn a_retry_after_http_date_far_ahead_is_bounded_by_the_deadline() {
    let limited = StubReply::status(503, json!({"error": {"message": "loading"}}))
        .with_header("retry-after", "Fri, 01 Jan 2100 00:00:00 GMT");
    let stub = StubServer::start(vec![limited, ok_text("never")]).await;
    let clock = Arc::new(ManualClock::new());
    let model = Retry::builder(client(&stub))
        .policy(policy().with_deadline(Duration::from_secs(10)))
        .clock(clock.clone())
        .build()
        .unwrap();

    let err = model.chat(request()).await.unwrap_err();

    assert!(
        matches!(err, ModelError::Api { status: 503, .. }),
        "{err:?}"
    );
    assert_eq!(stub.requests().len(), 1);
    assert!(clock.sleeps().is_empty());
}
