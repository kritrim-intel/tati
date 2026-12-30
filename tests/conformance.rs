//! The OpenAI wire passes the public conformance checks against a stub server, and every
//! wrapper passes counting and model facts through.

mod common;

use std::sync::Arc;
use std::time::Duration;

use common::{StubReply, StubServer};
use serde_json::{Value, json};
use tati::{
    error::ModelError,
    message::Message,
    model::{
        Candidate, ChatModel, ChatRequest, ModelInfo, OpenAiCompatClient, Retry, Router,
        TokenCount, ToolChoice,
    },
    testing::{
        MockModel,
        conformance::{
            self, CALL_IDS, CUT_TEXT, INPUT_TOKENS, OUTPUT_TOKENS, REASONING, Scenario, TEXT, TOOL,
        },
    },
};

fn call(id: Option<&str>, arguments: &str) -> Value {
    let mut call = json!({"type": "function", "function": {"name": TOOL, "arguments": arguments}});
    if let Some(id) = id {
        call["id"] = json!(id);
    }
    call
}

/// The message, finish reason and usage of one scenario.
fn parts(scenario: Scenario) -> (Value, &'static str, Option<Value>) {
    let usage = Some(json!({"prompt_tokens": INPUT_TOKENS, "completion_tokens": OUTPUT_TOKENS}));
    let text = json!({"content": TEXT});
    let one = |id, args: &str| json!({"content": "", "tool_calls": [call(id, args)]});
    let first = r#"{"a": 2, "b": 3}"#;
    match scenario {
        Scenario::Thinking => (
            json!({"content": TEXT, "reasoning_content": REASONING}),
            "stop",
            usage,
        ),
        Scenario::ToolCall => (one(Some(CALL_IDS[0]), first), "tool_calls", usage),
        Scenario::ToolCallWithoutId => (one(None, first), "tool_calls", usage),
        Scenario::TwoToolCalls => (
            json!({"content": "", "tool_calls": [
                call(Some(CALL_IDS[0]), first), call(Some(CALL_IDS[1]), r#"{"a": 4, "b": 5}"#)]}),
            "tool_calls",
            usage,
        ),
        Scenario::BrokenToolArguments => {
            (one(Some(CALL_IDS[0]), r#"{"a": 2,"#), "tool_calls", usage)
        }
        Scenario::CutAtLimit => (json!({"content": CUT_TEXT}), "length", usage),
        Scenario::UnfinishedReply => (one(Some(CALL_IDS[0]), first), "tool_calls", usage),
        Scenario::NoUsage => (text, "stop", None),
        Scenario::PartialUsage => (text, "stop", Some(json!({"prompt_tokens": INPUT_TOKENS}))),
        _ => (text, "stop", usage),
    }
}

fn too_long() -> StubReply {
    StubReply::Body {
        status: 400,
        headers: Vec::new(),
        body: json!({"error": {"type": "exceed_context_size_error",
            "message": "the request exceeds the available context size"}})
        .to_string(),
    }
}

fn whole(scenario: Scenario) -> StubReply {
    if scenario == Scenario::PromptTooLong {
        return too_long();
    }
    let (message, finish, usage) = parts(scenario);
    let mut body =
        json!({"model": "m", "choices": [{"message": message, "finish_reason": finish}]});
    if let Some(usage) = usage {
        body["usage"] = usage;
    }
    let mut body = body.to_string();
    if scenario == Scenario::UnfinishedReply {
        body.truncate(body.len() / 2);
    }
    StubReply::Body {
        status: 200,
        headers: Vec::new(),
        body,
    }
}

/// The same reply as server-sent events, cut into packets of `size` bytes.
fn streamed(scenario: Scenario, size: usize) -> StubReply {
    if scenario == Scenario::PromptTooLong {
        return too_long();
    }
    let (mut message, finish, usage) = parts(scenario);
    if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (index, call) in calls.iter_mut().enumerate() {
            call["index"] = json!(index);
        }
    }
    let chunk = |v: Value| format!("data: {v}\n\n");
    let mut sse = chunk(json!({"model": "m", "choices": [{"delta": message}]}));
    if scenario != Scenario::UnfinishedReply {
        sse += &chunk(json!({"choices": [{"delta": {}, "finish_reason": finish}]}));
        if let Some(usage) = usage {
            sse += &chunk(json!({"choices": [], "usage": usage}));
        }
        sse += "data: [DONE]\n\n";
    }
    StubReply::Sse {
        packets: sse.into_bytes().chunks(size).map(<[u8]>::to_vec).collect(),
        gap: Duration::ZERO,
    }
}

fn client(stub: &StubServer) -> OpenAiCompatClient {
    OpenAiCompatClient::builder(&stub.base_url(), "m")
        .build()
        .unwrap()
}

#[tokio::test]
async fn openai_wire_conforms_however_the_stream_is_cut() {
    // One packet, and packets small enough to cut inside every multi-byte character.
    for size in [usize::MAX, 7, 1] {
        for scenario in Scenario::ALL {
            let stub = StubServer::start(vec![whole(scenario), streamed(scenario, size)]).await;
            conformance::check(&client(&stub), scenario)
                .await
                .unwrap_or_else(|e| panic!("packets of {size}: {e}"));
        }
    }
}

#[tokio::test]
async fn openai_wire_estimates_and_knows_no_facts() {
    let stub = StubServer::start(Vec::new()).await;
    let client = client(&stub);
    conformance::check_count_and_info(&client).await.unwrap();
    let count = client.count_tokens(&conformance::request()).await.unwrap();
    assert!(matches!(count, TokenCount::Estimated(_)));
    assert_eq!(client.model_info().await.unwrap(), ModelInfo::default());
    assert!(stub.requests().is_empty());
}

#[tokio::test]
async fn a_failing_check_is_reported() {
    let failures = conformance::run(|_| Arc::new(MockModel::from_texts(["nope", "nope"]))).await;
    assert_eq!(failures.len(), Scenario::ALL.len());
}

fn model(count: TokenCount, window: Option<usize>, vision: Option<bool>) -> MockModel {
    let mut info = ModelInfo::default();
    info.context_window = window;
    info.vision = vision;
    info.tools = Some(true);
    MockModel::new([])
        .with_token_count(count)
        .with_model_info(info)
}

fn router(a: MockModel, b: MockModel) -> Router {
    Router::fallback([
        Candidate::new("a", Arc::new(a)),
        Candidate::new("b", Arc::new(b)),
    ])
    .unwrap()
}

#[tokio::test]
async fn a_router_reports_the_largest_count_and_the_smallest_window() {
    let request = ChatRequest::new(vec![Message::user("hi")]);
    let router = router(
        model(TokenCount::Exact(10), Some(8_192), Some(true)),
        model(TokenCount::Exact(12), Some(4_096), Some(false)),
    );
    assert_eq!(
        router.count_tokens(&request).await,
        Ok(TokenCount::Exact(12))
    );
    let info = router.model_info().await.unwrap();
    assert_eq!(info.context_window, Some(4_096));
    assert_eq!(info.vision, Some(false));
    assert_eq!(info.tools, Some(true));
    assert_eq!(info.thinking, None);
}

#[tokio::test]
async fn a_router_is_only_as_sure_as_its_least_sure_route() {
    let request = ChatRequest::new(vec![Message::user("hi")]);
    let router = router(
        model(TokenCount::Estimated(30), Some(8_192), Some(true)),
        model(TokenCount::Exact(12), None, None),
    );
    assert_eq!(
        router.count_tokens(&request).await,
        Ok(TokenCount::Estimated(30))
    );
    let info = router.model_info().await.unwrap();
    assert_eq!((info.context_window, info.vision), (None, None));
}

#[tokio::test]
async fn retry_passes_counting_and_facts_through() {
    let retry = Retry::builder(Arc::new(model(TokenCount::Exact(5), Some(2_048), None)))
        .build()
        .unwrap();
    let request = ChatRequest::new(vec![Message::user("hi")]);
    assert_eq!(retry.count_tokens(&request).await, Ok(TokenCount::Exact(5)));
    assert_eq!(
        retry.model_info().await.map(|i| i.context_window),
        Ok::<_, ModelError>(Some(2_048))
    );
}

#[tokio::test]
async fn a_request_that_cannot_be_sent_has_no_count() {
    let stub = StubServer::start(Vec::new()).await;
    let mut request = conformance::request();
    request.tool_choice = Some(ToolChoice::Tool("missing".into()));
    let count = client(&stub).count_tokens(&request).await;
    assert!(
        matches!(count, Err(ModelError::InvalidRequest(_))),
        "{count:?}"
    );
}
