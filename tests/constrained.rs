//! Seam: the client and `Agent` against the stub HTTP server, for constrained output:
//! `OutputConstraint`, `ModelCapabilities`, `extra` precedence and typed decoding.

mod common;

use std::future::poll_fn;
use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{
    ChatModel, ChatRequest, FinishReason, ModelCapabilities, OpenAiCompatClient, StreamAccumulator,
};
use tati::output::{OutputConstraint, OutputError};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

use common::{StubReply, StubServer, chunk, completion};

#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
struct Verdict {
    label: String,
    score: u32,
}

fn client(stub: &StubServer, caps: Option<ModelCapabilities>) -> OpenAiCompatClient {
    let mut b = OpenAiCompatClient::builder(&stub.base_url(), "m");
    if let Some(c) = caps {
        b = b.capabilities(c);
    }
    b.build().unwrap()
}

fn constraint() -> OutputConstraint {
    OutputConstraint::for_type::<Verdict>("verdict").unwrap()
}

fn request() -> ChatRequest {
    ChatRequest::new(vec![Message::user("rate it")])
}

const GOOD: &str = r#"{"label":"ok","score":7}"#;

#[tokio::test]
async fn schema_constraint_is_sent_as_response_format() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", GOOD, "stop", (5, 5)))]).await;
    let mut req = request();
    req.response_format = Some(constraint().response_format());
    client(&stub, None).chat(req).await.unwrap();

    let rf = &stub.requests()[0].body["response_format"];
    assert_eq!(rf["type"], "json_schema");
    assert_eq!(rf["json_schema"]["name"], "verdict");
    assert_eq!(rf["json_schema"]["strict"], true);
    let schema = &rf["json_schema"]["schema"];
    assert_eq!(schema["type"], "object");
    assert_eq!(schema["additionalProperties"], false);
    assert!(schema["properties"]["score"].is_object());
}

#[tokio::test]
async fn extra_may_not_overwrite_typed_fields() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", GOOD, "stop", (1, 1)))]).await;
    let c = client(&stub, None);
    for key in [
        "response_format",
        "temperature",
        "messages",
        "model",
        "tools",
        "stream",
    ] {
        let req = request().with_extra(key, json!("x"));
        let err = c.chat(req.clone()).await.unwrap_err();
        assert!(
            matches!(&err, ModelError::InvalidRequest(m) if m.contains(key)),
            "{key}: {err:?}"
        );
        let err = c.chat_stream(req).await.err().unwrap();
        assert!(matches!(err, ModelError::InvalidRequest(_)), "{key}");
    }
    assert!(
        stub.requests().is_empty(),
        "a colliding request must not be sent"
    );

    // Fields tati does not model still pass through.
    c.chat(request().with_extra("top_k", json!(40)))
        .await
        .unwrap();
    assert_eq!(stub.requests()[0].body["top_k"], 40);
}

#[tokio::test]
async fn unsupported_constraint_is_an_error_not_a_silent_noop() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", GOOD, "stop", (1, 1)))]).await;
    let caps = ModelCapabilities {
        json_schema: false,
        ..ModelCapabilities::default()
    };
    let c = client(&stub, Some(caps));
    let mut req = request();
    req.response_format = Some(constraint().response_format());
    let err = c.chat(req.clone()).await.unwrap_err();
    assert!(
        matches!(&err, ModelError::InvalidRequest(m) if m.contains("json_schema")),
        "{err:?}"
    );
    assert!(matches!(
        c.chat_stream(req).await.err().unwrap(),
        ModelError::InvalidRequest(_)
    ));
    assert!(stub.requests().is_empty());

    // json_object is still allowed on this server.
    let mut req = request();
    req.response_format = Some(OutputConstraint::json_object().response_format());
    c.chat(req).await.unwrap();
}

#[tokio::test]
async fn strict_schema_needs_the_strict_capability() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", GOOD, "stop", (1, 1)))]).await;
    let caps = ModelCapabilities {
        strict_schema: false,
        ..ModelCapabilities::default()
    };
    let c = client(&stub, Some(caps));
    let mut req = request();
    req.response_format = Some(constraint().response_format());
    assert!(c.chat(req.clone()).await.is_err());

    req.response_format = Some(constraint().strict(false).response_format());
    c.chat(req).await.unwrap();
    assert_eq!(
        stub.requests()[0].body["response_format"]["json_schema"]["strict"],
        false
    );
}

#[tokio::test]
async fn text_only_capabilities_reject_every_constraint_and_allow_plain_text() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "hi", "stop", (1, 1)))]).await;
    let c = client(&stub, Some(ModelCapabilities::text_only()));
    let mut req = request();
    req.response_format = Some(OutputConstraint::json_object().response_format());
    assert!(c.chat(req).await.is_err());
    c.chat(request()).await.unwrap();
}

#[test]
fn decode_returns_typed_data() {
    let v: Verdict = constraint().decode(GOOD).unwrap();
    assert_eq!(
        v,
        Verdict {
            label: "ok".into(),
            score: 7
        }
    );
    // Models often wrap JSON in a markdown fence.
    let v: Verdict = constraint()
        .decode(&format!("```json\n{GOOD}\n```"))
        .unwrap();
    assert_eq!(v.score, 7);
}

#[test]
fn decode_rejects_invalid_output() {
    let c = constraint();
    assert!(matches!(
        c.decode::<Verdict>("sure! here you go"),
        Err(OutputError::NotJson(_))
    ));
    assert!(matches!(c.decode::<Verdict>("  "), Err(OutputError::Empty)));
    match c.decode::<Verdict>(r#"{"label":"ok","score":"high"}"#) {
        Err(OutputError::Schema(e)) => assert!(e.problems[0].contains("/score"), "{e}"),
        other => panic!("{other:?}"),
    }
    match c.decode::<Verdict>(r#"{"label":"ok"}"#) {
        Err(OutputError::Schema(e)) => assert!(e.to_string().contains("score"), "{e}"),
        other => panic!("{other:?}"),
    }
    // Valid against the schema but not the Rust type.
    let loose = OutputConstraint::json_schema("v", json!({"type": "object"})).unwrap();
    assert!(matches!(
        loose.decode::<Verdict>("{}"),
        Err(OutputError::Decode(_))
    ));
}

#[tokio::test]
async fn chat_response_decodes_and_truncation_is_reported() {
    let stub = StubServer::start(vec![
        StubReply::json(completion("m", GOOD, "stop", (1, 1))),
        StubReply::json(completion("m", r#"{"label":"o"#, "length", (1, 1))),
    ])
    .await;
    let c = client(&stub, None);
    let mut req = request();
    req.response_format = Some(constraint().response_format());

    let resp = c.chat(req.clone()).await.unwrap();
    let v: Verdict = constraint().decode_chat(&resp).unwrap();
    assert_eq!(v.label, "ok");

    let resp = c.chat(req).await.unwrap();
    assert_eq!(resp.finish_reason, FinishReason::MaxTokens);
    assert_eq!(
        constraint().decode_chat::<Verdict>(&resp).unwrap_err(),
        OutputError::Truncated
    );
}

#[tokio::test]
async fn streamed_constrained_output_decodes() {
    let stub = StubServer::start(vec![StubReply::sse(vec![
        chunk(
            "m",
            json!({"role": "assistant", "content": r#"{"label":"#}),
            None,
        ),
        chunk("m", json!({"content": r#""ok","score":"#}), None),
        chunk("m", json!({"content": "7}"}), None),
        chunk("m", json!({}), Some("stop")),
    ])])
    .await;
    let mut req = request();
    req.response_format = Some(constraint().response_format());
    let mut stream = client(&stub, None).chat_stream(req).await.unwrap();
    let mut acc = StreamAccumulator::new();
    while let Some(ev) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        acc.push(&ev.unwrap());
    }
    let v: Verdict = constraint().decode_chat(&acc.finish().unwrap()).unwrap();
    assert_eq!(
        v,
        Verdict {
            label: "ok".into(),
            score: 7
        }
    );

    let body = &stub.requests()[0].body;
    assert_eq!(body["stream"], true);
    assert_eq!(body["response_format"]["type"], "json_schema");
}

#[tokio::test]
async fn agent_applies_the_constraint_and_decodes_the_final_answer() {
    let stub = StubServer::start(vec![StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": GOOD}), None),
        chunk("m", json!({}), Some("stop")),
    ])])
    .await;
    let model: Arc<dyn ChatModel> = Arc::new(client(&stub, None));
    let agent = Agent::builder("judge", model)
        .instructions("Rate the input.")
        .output(constraint())
        .build()
        .unwrap();
    let response = agent.run("rate it", Context::new()).await.unwrap();

    let v: Verdict = response.decode_output(&constraint()).unwrap();
    assert_eq!(v.score, 7);
    assert_eq!(
        stub.requests()[0].body["response_format"]["json_schema"]["name"],
        "verdict"
    );
}

#[tokio::test]
async fn agent_run_reports_an_unsupported_constraint_without_calling_the_server() {
    let stub = StubServer::start(vec![]).await;
    let model: Arc<dyn ChatModel> = Arc::new(client(&stub, Some(ModelCapabilities::text_only())));
    let agent = Agent::builder("judge", model)
        .instructions("Rate the input.")
        .output(constraint())
        .build()
        .unwrap();
    let response = agent.run("rate it", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidRequest(_))
    ));
    assert!(stub.requests().is_empty());
    assert!(matches!(
        response.decode_output::<Verdict>(&constraint()),
        Err(OutputError::Model(_))
    ));
}

#[tokio::test]
async fn agent_decode_rejects_invalid_and_truncated_answers() {
    let stub = StubServer::start(vec![
        StubReply::sse(vec![
            chunk(
                "m",
                json!({"role": "assistant", "content": "not json"}),
                None,
            ),
            chunk("m", json!({}), Some("stop")),
        ]),
        StubReply::sse(vec![
            chunk(
                "m",
                json!({"role": "assistant", "content": r#"{"label""#}),
                None,
            ),
            chunk("m", json!({}), Some("length")),
        ]),
    ])
    .await;
    let model: Arc<dyn ChatModel> = Arc::new(client(&stub, None));
    let agent = Agent::builder("judge", model)
        .instructions("Rate the input.")
        .output(constraint())
        .build()
        .unwrap();

    let r = agent.run("a", Context::new()).await.unwrap();
    assert!(matches!(
        r.decode_output::<Verdict>(&constraint()),
        Err(OutputError::NotJson(_))
    ));
    let r = agent.run("b", Context::new()).await.unwrap();
    assert_eq!(
        r.decode_output::<Verdict>(&constraint()).unwrap_err(),
        OutputError::Truncated
    );
}

// Live check, opt-in: set TATI_LIVE_LLAMA_SERVER_MODEL (and optionally
// TATI_LIVE_LLAMA_SERVER_URL). Asserts structure only, never wording.
#[tokio::test]
async fn live_llama_server_constrained_output() {
    let Some(model) = std::env::var("TATI_LIVE_LLAMA_SERVER_MODEL")
        .ok()
        .filter(|m| !m.is_empty())
    else {
        return;
    };
    common::assert_only_live_backend("TATI_LIVE_LLAMA_SERVER_MODEL");
    let mut b = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, &model)
        .dialect(tati::model::LlamaServerDialect);
    if let Ok(url) = std::env::var("TATI_LIVE_LLAMA_SERVER_URL")
        && !url.is_empty()
    {
        b = b.base_url(url);
    }
    let model: Arc<dyn ChatModel> = Arc::new(b.build().unwrap());
    let agent = Agent::builder("judge", model)
        .instructions("Rate the sentence. Reply as JSON.")
        .output(constraint())
        .build()
        .unwrap();
    let response = agent
        .run("The movie was fine.", Context::new())
        .await
        .unwrap();
    let v: Verdict = response.decode_output(&constraint()).unwrap();
    assert!(!v.label.is_empty());
}

// ---- review fixes

#[test]
fn decode_enforces_numeric_bounds_and_exactly_one_of() {
    let c = OutputConstraint::json_schema(
        "n",
        json!({"type": "object", "properties": {
            "n": {"type": "integer", "minimum": 10, "maximum": 20},
            "m": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1}},
            "required": ["n"]}),
    )
    .unwrap();
    let v: Value = c.decode(r#"{"n": 10, "m": 0.5}"#).unwrap();
    assert_eq!(v["n"], 10);
    for bad in [
        r#"{"n": 1}"#,
        r#"{"n": 21}"#,
        r#"{"n": 15, "m": 0}"#,
        r#"{"n": 15, "m": 1}"#,
    ] {
        assert!(
            matches!(c.decode::<Value>(bad), Err(OutputError::Schema(_))),
            "{bad}"
        );
    }
    let one = OutputConstraint::json_schema(
        "o",
        json!({"oneOf": [{"type": "integer"}, {"type": "number"}]}),
    )
    .unwrap();
    // 3 matches both branches, so oneOf fails; 2.5 matches only one.
    assert!(matches!(
        one.decode::<Value>("3"),
        Err(OutputError::Schema(_))
    ));
    assert!(one.decode::<Value>("2.5").is_ok());
}

#[test]
fn explicit_additional_properties_true_is_preserved() {
    let c = OutputConstraint::json_schema(
        "open",
        json!({"type": "object", "properties": {"a": {"type": "string"}},
               "additionalProperties": true}),
    )
    .unwrap();
    match c.response_format() {
        tati::model::ResponseFormat::JsonSchema { schema, .. } => {
            assert_eq!(schema["additionalProperties"], true);
        }
        other => panic!("{other:?}"),
    }
    let v: Value = c.decode(r#"{"a": "x", "extra": 1}"#).unwrap();
    assert_eq!(v["extra"], 1);
    // Absent still defaults to closed.
    let closed = OutputConstraint::json_schema("c", json!({"type": "object"})).unwrap();
    assert!(closed.decode::<Value>(r#"{"x": 1}"#).is_err());
}

struct Noop;

#[async_trait]
impl Tool for Noop {
    fn name(&self) -> &str {
        "noop"
    }
    fn description(&self) -> &str {
        "Does nothing."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("done"))
    }
}

fn tool_call_reply() -> StubReply {
    StubReply::sse(vec![
        chunk(
            "m",
            json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                   "function": {"name": "noop", "arguments": "{}"}}]}),
            None,
        ),
        chunk("m", json!({}), Some("tool_calls")),
    ])
}

#[tokio::test]
async fn truncated_final_turn_stays_truncated_under_finalize_on_exhaustion() {
    // The finalizing turn is cut off but its prefix is valid JSON.
    let stub = StubServer::start(vec![
        tool_call_reply(),
        StubReply::sse(vec![
            chunk(
                "m",
                json!({"role": "assistant", "content": r#"{"label":"ok","score":7}"#}),
                None,
            ),
            chunk("m", json!({}), Some("length")),
        ]),
    ])
    .await;
    let model: Arc<dyn ChatModel> = Arc::new(client(&stub, None));
    let agent = Agent::builder("judge", model)
        .instructions("Rate.")
        .tool(Noop)
        .max_iterations(2)
        .finalize_on_exhaustion(true)
        .output(constraint())
        .build()
        .unwrap();
    let r = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(
        r.decode_output::<Verdict>(&constraint()).unwrap_err(),
        OutputError::Truncated
    );
}

#[tokio::test]
async fn finalized_and_cancelled_runs_do_not_decode_as_completed_answers() {
    let stub = StubServer::start(vec![
        tool_call_reply(),
        StubReply::sse(vec![
            chunk("m", json!({"role": "assistant", "content": GOOD}), None),
            chunk("m", json!({}), Some("stop")),
        ]),
    ])
    .await;
    let model: Arc<dyn ChatModel> = Arc::new(client(&stub, None));
    let agent = Agent::builder("judge", model)
        .instructions("Rate.")
        .tool(Noop)
        .max_iterations(2)
        .finalize_on_exhaustion(true)
        .output(constraint())
        .build()
        .unwrap();
    let r = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(r.finish_reason, FinishReason::IterationLimit);
    assert_eq!(
        r.decode_output::<Verdict>(&constraint()).unwrap_err(),
        OutputError::Incomplete(FinishReason::IterationLimit)
    );

    // A cancel message is text, not an answer.
    let stub = StubServer::start(vec![]).await;
    let model: Arc<dyn ChatModel> = Arc::new(client(&stub, None));
    let agent = Agent::builder("judge", model)
        .instructions("Rate.")
        .cancel_message(GOOD)
        .output(constraint())
        .build()
        .unwrap();
    let cancel = tokio_util::sync::CancellationToken::new();
    cancel.cancel();
    let r = agent
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();
    assert_eq!(r.finish_reason, FinishReason::Cancelled);
    assert_eq!(
        r.decode_output::<Verdict>(&constraint()).unwrap_err(),
        OutputError::Incomplete(FinishReason::Cancelled)
    );
}

#[tokio::test]
async fn string_length_bounds_are_enforced() {
    let c = OutputConstraint::json_schema(
        "v",
        json!({"type": "object", "properties": {
            "code": {"type": "string", "minLength": 3, "maxLength": 5}},
            "required": ["code"]}),
    )
    .unwrap();
    assert!(c.decode::<Value>(r#"{"code":"abc"}"#).is_ok());
    for bad in [r#"{"code":"ab"}"#, r#"{"code":"abcdef"}"#] {
        assert!(
            matches!(c.decode::<Value>(bad), Err(OutputError::Schema(_))),
            "{bad}"
        );
    }
}

#[test]
fn a_schema_using_pattern_is_rejected_at_construction() {
    let nested = json!({"type": "object", "properties": {
        "tags": {"type": "array", "items": {"type": "string", "pattern": "^[a-z]+$"}}}});
    for schema in [json!({"type": "string", "pattern": "^x$"}), nested] {
        let err = OutputConstraint::json_schema("v", schema).unwrap_err();
        assert!(matches!(err, OutputError::UnsupportedKeyword(ref k) if k == "pattern"));
        assert!(err.to_string().contains("pattern"), "{err}");
    }
    // A property merely *named* pattern is data, not the keyword.
    let named = json!({"type": "object", "properties": {"pattern": {"type": "string"}}});
    assert!(OutputConstraint::json_schema("v", named).is_ok());
}

// ---- M2.7: bounded integers

#[allow(dead_code)]
#[derive(Debug, Deserialize, JsonSchema)]
struct Sized {
    a: u8,
    b: u16,
    c: u32,
    d: u64,
    e: i8,
    f: i16,
    g: i32,
    h: i64,
    maybe: Option<u8>,
    plain: i32,
}

#[test]
fn sized_integers_get_bounds_from_their_format() {
    let c = OutputConstraint::for_type::<Sized>("sized").unwrap();
    let schema = match c.response_format() {
        tati::model::ResponseFormat::JsonSchema { schema, .. } => schema,
        other => panic!("{other:?}"),
    };
    let p = &schema["properties"];
    let bounds = |k: &str| (p[k]["minimum"].clone(), p[k]["maximum"].clone());
    // (field, minimum, maximum)
    let cases = [
        ("a", json!(0), json!(255)),
        ("b", json!(0), json!(65_535)),
        ("c", json!(0), json!(4_294_967_295_u64)),
        ("d", json!(0), json!(u64::MAX)),
        ("e", json!(-128), json!(127)),
        ("f", json!(-32_768), json!(32_767)),
        ("g", json!(-2_147_483_648_i64), json!(2_147_483_647)),
        ("h", json!(i64::MIN), json!(i64::MAX)),
    ];
    for (field, min, max) in cases {
        assert_eq!(bounds(field), (min, max), "{field}");
    }
    // Option<u8> is nullable: the bound still reaches the integer branch.
    assert_eq!(bounds("maybe").1, json!(255));
}

#[test]
fn derived_bounds_make_out_of_range_values_fail_decoding() {
    let c = OutputConstraint::for_type::<Sized>("sized").unwrap();
    let ok = r#"{"a":1,"b":1,"c":1,"d":1,"e":1,"f":1,"g":1,"h":1,"maybe":null,"plain":1}"#;
    assert!(c.decode::<Value>(ok).is_ok());
    let too_big = ok.replacen(r#""a":1"#, r#""a":256"#, 1);
    assert!(matches!(
        c.decode::<Value>(&too_big),
        Err(OutputError::Schema(_))
    ));
    let runaway = ok.replacen(r#""c":1"#, r#""c":4500000000000000"#, 1);
    assert!(matches!(
        c.decode::<Value>(&runaway),
        Err(OutputError::Schema(_))
    ));
    let neg = ok.replacen(r#""e":1"#, r#""e":-129"#, 1);
    assert!(matches!(
        c.decode::<Value>(&neg),
        Err(OutputError::Schema(_))
    ));
}

#[test]
fn explicit_bounds_are_not_overridden_and_plain_integers_stay_open() {
    let c = OutputConstraint::json_schema(
        "n",
        json!({"type": "object", "properties": {
            "n": {"type": "integer", "format": "uint8", "minimum": 10, "maximum": 20},
            "free": {"type": "integer"}}}),
    )
    .unwrap();
    let schema = match c.response_format() {
        tati::model::ResponseFormat::JsonSchema { schema, .. } => schema,
        other => panic!("{other:?}"),
    };
    assert_eq!(schema["properties"]["n"]["minimum"], 10);
    assert_eq!(schema["properties"]["n"]["maximum"], 20);
    assert!(schema["properties"]["free"].get("maximum").is_none());
}

#[tokio::test]
async fn the_bounded_schema_reaches_the_server_and_the_reply_decodes() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", GOOD, "stop", (5, 5)))]).await;
    let mut req = request();
    req.response_format = Some(constraint().response_format());
    client(&stub, None).chat(req).await.unwrap();
    let score =
        &stub.requests()[0].body["response_format"]["json_schema"]["schema"]["properties"]["score"];
    assert_eq!(score["minimum"], 0);
    assert_eq!(score["maximum"], 4_294_967_295_u64);
}

#[test]
fn sixty_four_bit_values_beyond_2_pow_53_are_valid() {
    let c = OutputConstraint::for_type::<Sized>("sized").unwrap();
    let ok = r#"{"a":1,"b":1,"c":1,"d":9007199254740992,"e":1,"f":1,"g":1,"h":-9007199254740993,"maybe":null,"plain":1}"#;
    assert!(c.decode::<Value>(ok).is_ok());
}

#[test]
fn bounds_are_not_inferred_next_to_schema_composition() {
    let c = OutputConstraint::json_schema(
        "n",
        json!({"type": "object", "properties": {
            "n": {"type": "integer", "format": "uint8",
                  "allOf": [{"maximum": 300}]},
            "m": {"type": "integer", "format": "uint8",
                  "anyOf": [{"maximum": 300}, {"minimum": 1000}]}}}),
    )
    .unwrap();
    let v: Value = c.decode(r#"{"n": 280, "m": 290}"#).unwrap();
    assert_eq!(v["n"], 280);
}
