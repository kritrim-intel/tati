//! Seam: `Router` as a `ChatModel`, alone and inside an agent.

use std::future::pending;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::message::{Message, ToolCall};
use tati::model::{
    Candidate, ChannelStream, ChatModel, ChatRequest, ChatResponse, ChatStream, Classified,
    ResponseFormat, RouteEvent, Router, RouterError, StreamEvent, ToolSpec,
};
use tati::model::{RequestObserver, Retry, RetryControl, RetryEvent, RetryObserver, RetryPolicy};
use tati::testing::{ManualClock, MockModel, Turn};

fn transport(text: &str) -> Turn {
    Turn::error(ModelError::Transport(text.into()))
}

fn mock(turns: impl IntoIterator<Item = Turn>) -> Arc<MockModel> {
    Arc::new(MockModel::new(turns))
}

fn request() -> ChatRequest {
    ChatRequest::new(vec![Message::user("hi")])
}

fn with_tools() -> ChatRequest {
    let mut r = request();
    r.tools.push(ToolSpec {
        name: "look".into(),
        description: "Looks.".into(),
        parameters: json!({"type": "object", "properties": {}}),
    });
    r
}

fn log() -> (
    Arc<Mutex<Vec<RouteEvent>>>,
    impl Fn(&RouteEvent) + Send + Sync,
) {
    let events: Arc<Mutex<Vec<RouteEvent>>> = Arc::default();
    let sink = events.clone();
    (events, move |e: &RouteEvent| {
        sink.lock().unwrap().push(e.clone())
    })
}

#[tokio::test]
async fn the_next_candidate_answers_when_the_first_is_down() {
    let (events, listener) = log();
    let (a, b) = (mock([transport("down")]), mock([Turn::text("from b")]));
    let router = Router::builder(tati::model::Fallback)
        .candidate(Candidate::new("a", a.clone()))
        .candidate(Candidate::new("b", b.clone()))
        .on_route(listener)
        .build()
        .unwrap();

    let reply = router.chat(request()).await.unwrap();
    assert_eq!(reply.message.content(), "from b");
    assert_eq!((a.call_count(), b.call_count()), (1, 1));
    let events = events.lock().unwrap();
    assert!(matches!(
        &events[0],
        RouteEvent::Failed { candidate, falling_back: true, .. } if candidate == "a"
    ));
    assert_eq!(
        events[1],
        RouteEvent::Answered {
            candidate: "b".into()
        }
    );
}

#[tokio::test]
async fn a_request_the_server_calls_invalid_does_not_fall_back() {
    let (a, b) = (
        mock([Turn::error(ModelError::InvalidRequest("bad".into()))]),
        mock([Turn::text("never")]),
    );
    let router =
        Router::fallback([Candidate::new("a", a), Candidate::new("b", b.clone())]).unwrap();
    assert!(matches!(
        router.chat(request()).await,
        Err(ModelError::InvalidRequest(_))
    ));
    assert_eq!(b.call_count(), 0);
}

#[tokio::test]
async fn when_every_candidate_fails_the_last_error_comes_back() {
    let router = Router::fallback([
        Candidate::new("a", mock([transport("first")])),
        Candidate::new("b", mock([transport("second")])),
    ])
    .unwrap();
    let error = router.chat(request()).await.unwrap_err();
    assert_eq!(error, ModelError::Transport("second".into()));
}

#[tokio::test]
async fn a_window_that_was_too_small_moves_on_to_a_bigger_one() {
    let router = Router::fallback([
        Candidate::new(
            "small",
            mock([Turn::error(ModelError::ContextOverflow("8k".into()))]),
        ),
        Candidate::new("big", mock([Turn::text("fits")])),
    ])
    .unwrap();
    assert_eq!(
        router.chat(request()).await.unwrap().message.content(),
        "fits"
    );
}

#[tokio::test]
async fn candidates_that_cannot_do_the_job_are_skipped_not_tried() {
    let (plain, capable) = (mock([Turn::text("plain")]), mock([Turn::text("capable")]));
    let router = Router::fallback([
        Candidate::new("plain", plain.clone())
            .without_tools()
            .without_structured_output(),
        Candidate::new("capable", capable.clone()),
    ])
    .unwrap();

    assert_eq!(
        router.chat(with_tools()).await.unwrap().message.content(),
        "capable"
    );
    assert_eq!(plain.call_count(), 0);
    let mut structured = request();
    structured.response_format = Some(ResponseFormat::JsonObject);
    let capable2 = mock([Turn::text("x")]);
    let only_plain = Router::fallback([
        Candidate::new("plain", mock([Turn::text("p")])).without_structured_output()
    ])
    .unwrap();
    assert!(matches!(
        only_plain.chat(structured).await,
        Err(ModelError::InvalidRequest(_))
    ));
    drop(capable2);
    // Without needs, the first candidate answers.
    assert_eq!(
        router.chat(request()).await.unwrap().message.content(),
        "plain"
    );
}

#[tokio::test]
async fn a_classifier_picks_first_and_the_rest_are_fallbacks() {
    let (small, big) = (
        mock([Turn::text("small"), transport("down")]),
        mock([Turn::text("big"), Turn::text("big again")]),
    );
    let strategy = |long: usize| {
        Classified::new(move |r: &ChatRequest| {
            if r.messages[0].content().len() > long {
                "big"
            } else {
                "small"
            }
            .to_owned()
        })
    };
    let router = Router::builder(strategy(10))
        .candidate(Candidate::new("small", small.clone()))
        .candidate(Candidate::new("big", big.clone()))
        .build()
        .unwrap();

    assert_eq!(
        router.chat(request()).await.unwrap().message.content(),
        "small"
    );
    let long = ChatRequest::new(vec![Message::user("a much longer question than ten")]);
    assert_eq!(router.chat(long).await.unwrap().message.content(), "big");
    // The picked one is down: the other answers.
    assert_eq!(
        router.chat(request()).await.unwrap().message.content(),
        "big again"
    );
    assert_eq!(small.call_count(), 2);

    let strict = Router::builder(strategy(10).without_fallback())
        .candidate(Candidate::new("small", mock([transport("down")])))
        .candidate(Candidate::new("big", mock([Turn::text("never")])))
        .build()
        .unwrap();
    assert!(strict.chat(request()).await.is_err());
}

#[test]
fn a_router_needs_named_candidates() {
    let m = || -> Arc<dyn ChatModel> { mock([Turn::text("x")]) };
    assert_eq!(Router::fallback([]).unwrap_err(), RouterError::Empty);
    assert_eq!(
        Router::fallback([Candidate::new(" ", m())]).unwrap_err(),
        RouterError::EmptyName
    );
    assert_eq!(
        Router::fallback([Candidate::new("a", m()), Candidate::new("a", m())]).unwrap_err(),
        RouterError::Duplicate("a".into())
    );
}

// ------------------------------------------------------------------ streams

/// A model whose stream begins as told.
struct Streams {
    open_error: Option<ModelError>,
    items: Vec<Result<StreamEvent, ModelError>>,
    calls: Mutex<usize>,
}

impl Streams {
    fn new(items: Vec<Result<StreamEvent, ModelError>>) -> Arc<Self> {
        Arc::new(Self {
            open_error: None,
            items,
            calls: Mutex::new(0),
        })
    }
    fn calls(&self) -> usize {
        *self.calls.lock().unwrap()
    }
}

#[async_trait]
impl ChatModel for Streams {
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
        unreachable!("only streams are used")
    }

    async fn chat_stream(&self, _: ChatRequest) -> Result<ChatStream, ModelError> {
        *self.calls.lock().unwrap() += 1;
        if let Some(error) = &self.open_error {
            return Err(error.clone());
        }
        let (tx, stream) = ChannelStream::channel(self.items.len().max(1));
        for item in self.items.clone() {
            let _ = tx.try_send(item);
        }
        Ok(stream.boxed())
    }
}

fn text_event(model: &str) -> StreamEvent {
    StreamEvent::MessageStart {
        model: Some(model.to_owned()),
    }
}

async fn drain(mut stream: ChatStream) -> Vec<Result<StreamEvent, ModelError>> {
    let mut out = Vec::new();
    while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        out.push(item);
    }
    out
}

#[tokio::test]
async fn a_stream_falls_back_only_before_its_first_event() {
    let down = ModelError::Transport("down".into());
    // Fails when opened.
    let opens_badly = Arc::new(Streams {
        open_error: Some(down.clone()),
        items: vec![],
        calls: Mutex::new(0),
    });
    // Opens, then fails on the first item.
    let dies_first = Streams::new(vec![Err(down.clone())]);
    // Gives one event, then fails.
    let dies_later = Streams::new(vec![Ok(text_event("partial")), Err(down.clone())]);
    let good = Streams::new(vec![Ok(text_event("good"))]);

    for early in [
        opens_badly.clone() as Arc<dyn ChatModel>,
        dies_first.clone(),
    ] {
        let router = Router::fallback([
            Candidate::new("early", early),
            Candidate::new("good", good.clone()),
        ])
        .unwrap();
        let items = drain(router.chat_stream(request()).await.unwrap()).await;
        assert_eq!(items, [Ok(text_event("good"))]);
    }

    let (second_calls_before, router) = (
        good.calls(),
        Router::fallback([
            Candidate::new("late", dies_later),
            Candidate::new("good", good.clone()),
        ])
        .unwrap(),
    );
    let items = drain(router.chat_stream(request()).await.unwrap()).await;
    assert_eq!(items, [Ok(text_event("partial")), Err(down)]);
    assert_eq!(
        good.calls(),
        second_calls_before,
        "no second model after output began"
    );
}

// ------------------------------------------------------------------ cancellation, wire view

struct Hangs(Mutex<usize>);

#[async_trait]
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
        *self.0.lock().unwrap() += 1;
        pending().await
    }
}

#[tokio::test]
async fn dropping_a_call_does_not_start_the_next_candidate() {
    let (hang, other) = (Arc::new(Hangs(Mutex::new(0))), mock([Turn::text("never")]));
    let router = Router::fallback([
        Candidate::new("hang", hang.clone()),
        Candidate::new("other", other.clone()),
    ])
    .unwrap();
    let outcome = tokio::time::timeout(Duration::from_millis(50), router.chat(request())).await;
    assert!(outcome.is_err(), "timed out");
    assert_eq!(*hang.0.lock().unwrap(), 1);
    assert_eq!(other.call_count(), 0);
}

/// A model that adds `extra` characters of protocol text to every request.
struct Pads {
    extra: usize,
    reasoning: bool,
}

#[async_trait]
impl ChatModel for Pads {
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
        unreachable!()
    }
    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        let mut wire = request.clone();
        wire.messages
            .insert(0, Message::system("p".repeat(self.extra)));
        Ok(wire)
    }
    fn sends_reasoning(&self) -> bool {
        self.reasoning
    }
}

#[test]
fn the_budget_sees_the_candidate_that_adds_the_most() {
    let router = Router::fallback([
        Candidate::new(
            "native",
            Arc::new(Pads {
                extra: 0,
                reasoning: false,
            }),
        ),
        Candidate::new(
            "prompt",
            Arc::new(Pads {
                extra: 500,
                reasoning: false,
            }),
        ),
        Candidate::new(
            "small",
            Arc::new(Pads {
                extra: 20,
                reasoning: true,
            }),
        ),
    ])
    .unwrap();
    let wire = router.wire_request(&request()).unwrap();
    assert_eq!(wire.messages[0].content().len(), 500);
    assert!(router.sends_reasoning(), "one candidate does");
}

// ------------------------------------------------------------------ in an agent

#[tokio::test]
async fn an_agent_runs_on_a_router_and_survives_a_dead_first_model() {
    let (dead, alive) = (
        mock([transport("down"), transport("down")]),
        mock([
            Turn::tool_calls(vec![ToolCall::new("1", "nothing", json!({}))]),
            Turn::text("answer"),
        ]),
    );
    let router = Router::fallback([
        Candidate::new("dead", dead.clone()),
        Candidate::new("alive", alive.clone()),
    ])
    .unwrap();
    let agent = Agent::builder("helper", Arc::new(router))
        .instructions("Be brief.")
        .build()
        .unwrap();
    let response = agent.run("hi", Context::new()).await.unwrap();
    assert_eq!(response.text(), "answer");
    assert!(dead.call_count() >= 1);
}

struct GiveUp;

#[async_trait]
impl RetryObserver for GiveUp {
    async fn on_retry(&self, _: &RetryEvent) -> RetryControl {
        RetryControl::GiveUp
    }
}

#[tokio::test]
async fn a_hook_that_vetoes_a_retry_stops_the_whole_call() {
    let first = Retry::builder(mock([transport("down"), Turn::text("retry")]))
        .policy(RetryPolicy::default().with_max_attempts(3))
        .clock(Arc::new(ManualClock::new()))
        .build()
        .unwrap();
    let second = mock([Turn::text("never")]);
    let router = Router::fallback([
        Candidate::new("a", Arc::new(first)),
        Candidate::new("b", second.clone()),
    ])
    .unwrap();
    let mut req = request();
    req.observer = RequestObserver::new(Arc::new(GiveUp));
    assert!(router.chat(req).await.is_err());
    assert_eq!(second.call_count(), 0);
}

#[tokio::test]
async fn an_earlier_overflow_is_not_hidden_by_a_later_outage() {
    let router = Router::fallback([
        Candidate::new(
            "small",
            mock([Turn::error(ModelError::ContextOverflow("8k".into()))]),
        ),
        Candidate::new("down", mock([transport("down")])),
    ])
    .unwrap();
    assert!(matches!(
        router.chat(request()).await,
        Err(ModelError::ContextOverflow(_))
    ));
}

#[tokio::test]
async fn a_panicking_listener_does_not_lose_the_reply() {
    let router = Router::builder(tati::model::Fallback)
        .candidate(Candidate::new("a", mock([Turn::text("kept")])))
        .on_route(|_| panic!("listener bug"))
        .build()
        .unwrap();
    assert_eq!(
        router.chat(request()).await.unwrap().message.content(),
        "kept"
    );
}

#[tokio::test]
async fn a_decode_failure_is_not_replayed_on_another_model() {
    let b = mock([Turn::text("never")]);
    let router = Router::fallback([
        Candidate::new("a", mock([Turn::error(ModelError::Decode("junk".into()))])),
        Candidate::new("b", b.clone()),
    ])
    .unwrap();
    assert!(matches!(
        router.chat(request()).await,
        Err(ModelError::Decode(_))
    ));
    assert_eq!(b.call_count(), 0);
}

#[tokio::test]
async fn a_strict_classifier_with_an_unknown_name_sends_nothing() {
    let a = mock([Turn::text("never")]);
    let router = Router::builder(Classified::new(|_| "typo".to_owned()).without_fallback())
        .candidate(Candidate::new("a", a.clone()))
        .build()
        .unwrap();
    assert!(matches!(
        router.chat(request()).await,
        Err(ModelError::InvalidRequest(_))
    ));
    assert_eq!(a.call_count(), 0);
}
