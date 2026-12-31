//! Seam 2: `OpenAiCompatClient` against a local stub OpenAI-compatible server.

mod common;

use std::future::poll_fn;
use std::sync::Arc;
use std::time::Duration;

use serde_json::json;
use tati::error::ModelError;
use tati::message::{Message, ToolCall, Usage};
use tati::model::{
    ChatModel, ChatRequest, ChatStream, Dialect, FinishReason, GenerationOptions, GenericDialect,
    LlamaServerDialect, OllamaDialect, OpenAiCompatClient, ResponseFormat, StreamAccumulator,
    StreamEvent, Thinking, ToolCallMode, ToolChoice, ToolSpec, standard_sampling,
    standard_tool_choice,
};

use common::{StubReply, StubServer, chunk, completion};

async fn client_for(stub: &StubServer) -> OpenAiCompatClient {
    OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .build()
        .unwrap()
}

fn ask(text: &str) -> ChatRequest {
    ChatRequest::new(vec![Message::user(text)])
}

async fn collect(mut stream: ChatStream) -> Vec<Result<StreamEvent, ModelError>> {
    let mut out = Vec::new();
    while let Some(item) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        out.push(item);
    }
    out
}

// ---------------------------------------------------------------- non-streaming chat

#[tokio::test]
async fn chat_returns_text_usage_model_and_finish_reason() {
    let stub = StubServer::start(vec![StubReply::json(completion(
        "served-model",
        "pong",
        "stop",
        (11, 3),
    ))])
    .await;
    let client = client_for(&stub).await;

    let resp = client.chat(ask("ping")).await.unwrap();

    assert_eq!(resp.message.content(), "pong");
    assert!(matches!(resp.message, Message::Assistant { .. }));
    assert_eq!(
        resp.usage,
        Usage {
            input_tokens: 11,
            output_tokens: 3,
            cached_tokens: 0
        }
    );
    assert_eq!(resp.model, "served-model");
    assert_eq!(resp.finish_reason, FinishReason::EndTurn);
}

#[tokio::test]
async fn chat_posts_to_chat_completions_with_wire_format_messages() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "ok", "stop", (1, 1)))]).await;
    let client = client_for(&stub).await;
    let request = ChatRequest::new(vec![
        Message::system("be brief"),
        Message::user("add 2 and 3"),
        Message::assistant_with_tools(
            "",
            vec![ToolCall::new("c1", "add", json!({"a": 2, "b": 3}))],
        ),
        Message::tool("c1", "add", "5"),
    ])
    .with_tools(vec![ToolSpec {
        name: "add".into(),
        description: "Add numbers".into(),
        parameters: json!({"type": "object", "properties": {"a": {"type": "number"}}}),
    }])
    .with_options(GenerationOptions {
        temperature: Some(0.5),
        max_tokens: Some(64),
        stop: vec!["END".into()],
        seed: Some(7),
        ..Default::default()
    })
    .with_response_format(ResponseFormat::JsonObject)
    .with_extra("keep_alive", json!("5m"));

    client.chat(request).await.unwrap();

    let reqs = stub.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].method, "POST");
    assert_eq!(reqs[0].path, "/v1/chat/completions");
    assert_eq!(
        reqs[0].body,
        json!({
            "model": "test-model",
            "stream": false,
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "add 2 and 3"},
                {"role": "assistant", "content": null, "tool_calls": [{
                    "id": "c1", "type": "function",
                    "function": {"name": "add", "arguments": "{\"a\":2,\"b\":3}"}
                }]},
                {"role": "tool", "tool_call_id": "c1", "content": "5"},
            ],
            "tools": [{"type": "function", "function": {
                "name": "add", "description": "Add numbers",
                "parameters": {"type": "object", "properties": {"a": {"type": "number"}}}
            }}],
            "temperature": 0.5,
            "max_tokens": 64,
            "stop": ["END"],
            "seed": 7,
            "response_format": {"type": "json_object"},
            "keep_alive": "5m",
        })
    );
}

async fn client_with(stub: &StubServer, dialect: impl Dialect + 'static) -> OpenAiCompatClient {
    OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .dialect(dialect)
        .build()
        .unwrap()
}

fn thinking(t: Thinking) -> ChatRequest {
    ask("hi").with_options(GenerationOptions {
        thinking: Some(t),
        ..Default::default()
    })
}

#[tokio::test]
async fn sampling_fields_reach_the_wire() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "ok", "stop", (1, 1)))]).await;
    let client = client_for(&stub).await;
    client
        .chat(ask("hi").with_options(GenerationOptions {
            top_k: Some(20),
            min_p: Some(0.0),
            presence_penalty: Some(1.5),
            frequency_penalty: Some(0.5),
            ..Default::default()
        }))
        .await
        .unwrap();
    let b = &stub.requests()[0].body;
    assert_eq!(b["top_k"], 20);
    assert_eq!(b["min_p"], 0.0);
    assert_eq!(b["presence_penalty"], 1.5);
    assert_eq!(b["frequency_penalty"], 0.5);
}

#[tokio::test]
async fn client_default_options_apply_and_a_request_field_wins() {
    let stub = StubServer::start(vec![
        StubReply::json(completion("m", "ok", "stop", (1, 1))),
        StubReply::json(completion("m", "ok", "stop", (1, 1))),
        StubReply::sse(vec![chunk("m", json!({"content": "ok"}), Some("stop"))]),
    ])
    .await;
    let client = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "test-model")
        .dialect(tati::model::LlamaServerDialect)
        .base_url(stub.base_url())
        .default_options(GenerationOptions {
            temperature: Some(0.7),
            top_k: Some(20),
            stop: vec!["END".into()],
            thinking: Some(Thinking::Off),
            ..Default::default()
        })
        .build()
        .unwrap();

    client.chat(ask("hi")).await.unwrap();
    client
        .chat(ask("hi").with_options(GenerationOptions {
            temperature: Some(0.1),
            stop: vec!["STOP".into()],
            thinking: Some(Thinking::On),
            ..Default::default()
        }))
        .await
        .unwrap();
    collect(client.chat_stream(ask("hi")).await.unwrap()).await;

    let reqs = stub.requests();
    let (a, b, c) = (&reqs[0].body, &reqs[1].body, &reqs[2].body);
    assert_eq!(a["temperature"], 0.7);
    assert_eq!(a["top_k"], 20);
    assert_eq!(a["stop"], json!(["END"]));
    assert_eq!(a["chat_template_kwargs"], json!({"enable_thinking": false}));
    // The request's own fields win; unset ones still come from the client.
    assert_eq!(b["temperature"], 0.1);
    assert_eq!(b["top_k"], 20);
    assert_eq!(b["stop"], json!(["STOP"]));
    assert_eq!(b["chat_template_kwargs"], json!({"enable_thinking": true}));
    // Streaming uses the same defaults.
    assert_eq!(c["temperature"], 0.7);
}

/// The body one request puts on the wire through `dialect`.
async fn body_for(dialect: impl Dialect + 'static, request: ChatRequest) -> serde_json::Value {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "ok", "stop", (1, 1)))]).await;
    let client = client_with(&stub, dialect).await;
    client.chat(request).await.unwrap();
    stub.requests()[0].body.clone()
}

#[tokio::test]
async fn each_dialect_spells_thinking_its_own_way() {
    for (mode, effort, enabled) in [
        (Thinking::Off, "none", false),
        (Thinking::On, "medium", true),
    ] {
        let ollama = body_for(OllamaDialect, thinking(mode)).await;
        assert_eq!(ollama["reasoning_effort"], effort);
        assert!(ollama.get("chat_template_kwargs").is_none());

        let llama = body_for(LlamaServerDialect, thinking(mode)).await;
        assert_eq!(
            llama["chat_template_kwargs"],
            json!({"enable_thinking": enabled})
        );
        // Off is also said as an effort, which some chat templates read instead.
        assert_eq!(
            llama.get("reasoning_effort"),
            (!enabled).then(|| json!("none")).as_ref()
        );
    }
}

#[tokio::test]
async fn the_generic_dialect_refuses_thinking_before_the_network() {
    for mode in [Thinking::Off, Thinking::On] {
        let stub = StubServer::start(vec![]).await;
        let client = client_with(&stub, GenericDialect).await;
        let err = client.chat(thinking(mode)).await.unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidRequest(_)),
            "{mode:?}: {err:?}"
        );
        assert!(stub.requests().is_empty());
    }
}

/// A provider tati does not ship: it renames one field and refuses another.
#[derive(Debug)]
struct StrictProvider;

impl Dialect for StrictProvider {
    fn sampling(
        &self,
        options: &GenerationOptions,
        body: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), ModelError> {
        if options.temperature.is_some() {
            return Err(ModelError::InvalidRequest("no temperature".into()));
        }
        standard_sampling(options, body);
        if let Some(limit) = body.remove("max_tokens") {
            body.insert("max_completion_tokens".into(), limit);
        }
        Ok(())
    }
}

#[tokio::test]
async fn a_caller_can_add_a_provider_dialect_without_changing_tati() {
    let options = |temperature| {
        ask("hi").with_options(GenerationOptions {
            temperature,
            max_tokens: Some(64),
            top_p: Some(0.9),
            ..Default::default()
        })
    };

    let body = body_for(StrictProvider, options(None)).await;
    assert_eq!(body["max_completion_tokens"], 64);
    assert!(body.get("max_tokens").is_none());
    assert_eq!(body["top_p"], 0.9);

    let stub = StubServer::start(vec![]).await;
    let client = client_with(&stub, StrictProvider).await;
    let err = client.chat(options(Some(0.5))).await.unwrap_err();
    assert!(matches!(err, ModelError::InvalidRequest(_)), "{err:?}");
    assert!(stub.requests().is_empty());
}

#[tokio::test]
async fn presets_choose_their_dialect() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "ok", "stop", (1, 1)))]).await;
    let client = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "m")
        .dialect(tati::model::LlamaServerDialect)
        .base_url(stub.base_url())
        .build()
        .unwrap();
    client.chat(thinking(Thinking::Off)).await.unwrap();
    assert_eq!(
        stub.requests()[0].body["chat_template_kwargs"],
        json!({"enable_thinking": false})
    );
}

#[tokio::test]
async fn unset_sampling_fields_and_thinking_stay_off_the_wire() {
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "ok", "stop", (1, 1)))]).await;
    let client = client_for(&stub).await;
    client.chat(ask("hi")).await.unwrap();
    let body = &stub.requests()[0].body;
    for key in [
        "top_k",
        "min_p",
        "presence_penalty",
        "frequency_penalty",
        "chat_template_kwargs",
        "reasoning_effort",
    ] {
        assert!(body.get(key).is_none(), "{key} leaked");
    }
}

#[tokio::test]
async fn extra_cannot_override_a_set_sampling_field() {
    let stub = StubServer::start(vec![]).await;
    let client = client_for(&stub).await;
    let request = ask("hi")
        .with_options(GenerationOptions {
            top_k: Some(20),
            ..Default::default()
        })
        .with_extra("top_k", json!(40));
    let err = client.chat(request).await.unwrap_err();
    assert!(matches!(err, ModelError::InvalidRequest(_)), "{err:?}");
    assert!(stub.requests().is_empty());
}

// ---------------------------------------------------------------- tool choice

fn choose(choice: ToolChoice) -> ChatRequest {
    ask("hi")
        .with_tools(vec![ToolSpec {
            name: "add".into(),
            description: "Add.".into(),
            parameters: json!({"type": "object"}),
        }])
        .with_tool_choice(choice)
}

/// A server that enforces the choice, as OpenAI does.
#[derive(Debug)]
struct Enforcing;

impl Dialect for Enforcing {
    fn tool_choice(
        &self,
        choice: &ToolChoice,
        body: &mut serde_json::Map<String, serde_json::Value>,
    ) -> Result<(), ModelError> {
        standard_tool_choice(choice, body);
        Ok(())
    }
}

async fn refusal(dialect: impl Dialect + 'static, request: ChatRequest) -> String {
    let stub = StubServer::start(vec![]).await;
    let client = client_with(&stub, dialect).await;
    let error = client.chat(request).await.unwrap_err();
    assert!(stub.requests().is_empty(), "refused before the network");
    match error {
        ModelError::InvalidRequest(message) => message,
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn auto_tool_choice_needs_nothing_on_the_wire() {
    let body = body_for(OllamaDialect, choose(ToolChoice::Auto)).await;
    assert!(body.get("tool_choice").is_none());
    assert_eq!(body["tools"][0]["function"]["name"], "add");
}

#[tokio::test]
async fn a_forced_tool_choice_is_refused_where_it_is_not_enforced() {
    let named = || ToolChoice::Tool("add".into());
    for choice in [ToolChoice::Any, named()] {
        for message in [
            refusal(GenericDialect, choose(choice.clone())).await,
            refusal(OllamaDialect, choose(choice.clone())).await,
            refusal(LlamaServerDialect, choose(choice.clone())).await,
        ] {
            assert!(message.contains("tool choice"), "{message}");
        }
    }
}

#[tokio::test]
async fn an_enforcing_dialect_sends_the_standard_spelling() {
    let any = body_for(Enforcing, choose(ToolChoice::Any)).await;
    assert_eq!(any["tool_choice"], "required");
    let named = body_for(Enforcing, choose(ToolChoice::Tool("add".into()))).await;
    assert_eq!(
        named["tool_choice"],
        json!({"type": "function", "function": {"name": "add"}})
    );
}

#[tokio::test]
async fn a_choice_no_offered_tool_can_satisfy_is_refused() {
    let unknown = refusal(Enforcing, choose(ToolChoice::Tool("sub".into()))).await;
    assert!(unknown.contains("`sub`"), "{unknown}");
    let none = refusal(Enforcing, ask("hi").with_tool_choice(ToolChoice::Any)).await;
    assert!(none.contains("no tool is offered"), "{none}");
}

/// One finished exchange, then a new task part way through its tool loop.
fn thinking_history() -> ChatRequest {
    let turn = |reasoning: &str, id: &str| Message::Assistant {
        opaque_reasoning: None,
        content: String::new(),
        reasoning: Some(reasoning.into()),
        tool_calls: vec![ToolCall::new(id, "add", json!({}))],
        usage: None,
    };
    ChatRequest::new(vec![
        Message::user("old task"),
        turn("old plan", "a"),
        Message::tool("a", "add", "1"),
        Message::user("task"),
        turn("first plan", "b"),
        Message::tool("b", "add", "2"),
        turn("second plan", "c"),
        Message::tool("c", "add", "3"),
    ])
}

#[tokio::test]
async fn reasoning_of_the_current_turn_goes_back_under_the_servers_name() {
    for (body, key) in [
        (
            body_for(OllamaDialect, thinking_history()).await,
            "reasoning",
        ),
        (
            body_for(LlamaServerDialect, thinking_history()).await,
            "reasoning_content",
        ),
    ] {
        let sent: Vec<_> = body["messages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|m| m["role"] == "assistant")
            .map(|m| m.get(key).and_then(|v| v.as_str()))
            .collect();
        assert_eq!(sent, [None, Some("first plan"), Some("second plan")]);
    }
}

#[tokio::test]
async fn an_unknown_server_gets_no_reasoning() {
    let body = body_for(GenericDialect, thinking_history()).await;

    assert!(!body.to_string().contains("plan"), "{body}");
}

#[tokio::test]
async fn chat_parses_tool_calls_and_reasoning() {
    let stub = StubServer::start(vec![StubReply::json(json!({
        "model": "m",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "reasoning_content": "need the tool",
                "tool_calls": [
                    {"id": "call_a", "type": "function",
                     "function": {"name": "add", "arguments": "{\"a\":1,\"b\":2}"}},
                    {"type": "function",
                     "function": {"name": "now", "arguments": {"tz": "UTC"}}},
                ],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 2,
                  "prompt_tokens_details": {"cached_tokens": 4}},
    }))])
    .await;
    let client = client_for(&stub).await;

    let resp = client.chat(ask("go")).await.unwrap();

    assert_eq!(resp.finish_reason, FinishReason::ToolUse);
    assert_eq!(resp.usage.cached_tokens, 4);
    let Message::Assistant {
        content,
        reasoning,
        tool_calls,
        ..
    } = &resp.message
    else {
        panic!("expected assistant message");
    };
    assert_eq!(content, "");
    assert_eq!(reasoning.as_deref(), Some("need the tool"));
    assert_eq!(
        tool_calls[0],
        ToolCall::new("call_a", "add", json!({"a": 1, "b": 2}))
    );
    assert_eq!(tool_calls[1].name, "now");
    assert_eq!(tool_calls[1].arguments, json!({"tz": "UTC"}));
    assert!(!tool_calls[1].id.is_empty(), "a missing id is generated");
}

#[tokio::test]
async fn chat_reports_tool_use_when_server_says_stop_but_calls_exist() {
    let stub = StubServer::start(vec![StubReply::json(json!({
        "model": "m",
        "choices": [{
            "message": {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
            "finish_reason": "stop",
        }],
    }))])
    .await;
    let resp = client_for(&stub).await.chat(ask("go")).await.unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolUse);
}

#[tokio::test]
async fn chat_with_unparseable_body_is_a_decode_error() {
    let stub = StubServer::start(vec![StubReply::text(200, "not json")]).await;
    let err = client_for(&stub).await.chat(ask("x")).await.unwrap_err();
    assert!(matches!(err, ModelError::Decode(_)), "{err:?}");
}

#[tokio::test]
async fn chat_with_bad_tool_arguments_is_an_invalid_tool_call() {
    let stub = StubServer::start(vec![StubReply::json(json!({
        "model": "m",
        "choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "x", "arguments": "{oops"}}]},
            "finish_reason": "tool_calls"}],
    }))])
    .await;
    let err = client_for(&stub).await.chat(ask("x")).await.unwrap_err();
    assert!(matches!(err, ModelError::InvalidToolCall { .. }), "{err:?}");
}

// ---------------------------------------------------------------- error mapping

async fn chat_error(reply: StubReply) -> ModelError {
    let stub = StubServer::start(vec![reply]).await;
    client_for(&stub).await.chat(ask("x")).await.unwrap_err()
}

#[tokio::test]
async fn http_429_is_rate_limit_with_retry_after() {
    let err = chat_error(
        StubReply::status(429, json!({"error": {"message": "slow down"}}))
            .with_header("retry-after", "7"),
    )
    .await;
    assert_eq!(
        err,
        ModelError::RateLimit {
            retry_after: Some(Duration::from_secs(7)),
            message: "slow down".into()
        }
    );
}

#[tokio::test]
async fn http_401_is_auth() {
    let err = chat_error(StubReply::status(
        401,
        json!({"error": {"message": "bad key", "code": "invalid_api_key"}}),
    ))
    .await;
    assert_eq!(err, ModelError::Auth("bad key".into()));
}

#[tokio::test]
async fn http_404_unknown_model_is_invalid_request() {
    let err = chat_error(StubReply::status(
        404,
        json!({"error": {"message": "model 'nope' not found"}}),
    ))
    .await;
    assert_eq!(
        err,
        ModelError::InvalidRequest("model 'nope' not found".into())
    );
}

#[tokio::test]
async fn context_overflow_is_its_own_variant() {
    let err = chat_error(StubReply::status(
        400,
        json!({"error": {"message": "the request exceeds the available context size",
                         "type": "exceed_context_size_error"}}),
    ))
    .await;
    assert!(matches!(err, ModelError::ContextOverflow(_)), "{err:?}");
}

#[tokio::test]
async fn http_503_is_api_error_with_status_and_body() {
    let err = chat_error(StubReply::text(503, "loading model")).await;
    assert_eq!(
        err,
        ModelError::Api {
            status: 503,
            body: "loading model".into(),
            retry_after: None,
        }
    );
}

#[tokio::test]
async fn connection_refused_is_transport() {
    // Port 1 (tcpmux) is privileged and never bound by another test, so the refusal cannot
    // race with a freed port being reused.
    let client = OpenAiCompatClient::builder("http://127.0.0.1:1/v1", "m")
        .build()
        .unwrap();
    let err = client.chat(ask("x")).await.unwrap_err();
    assert!(matches!(err, ModelError::Transport(_)), "{err:?}");
}

#[tokio::test]
async fn slow_server_trips_the_timeout_as_transport() {
    let stub = StubServer::start(vec![
        StubReply::json(completion("m", "late", "stop", (1, 1))).delayed(Duration::from_secs(2)),
    ])
    .await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .timeout(Duration::from_millis(100))
        .build()
        .unwrap();
    let err = client.chat(ask("x")).await.unwrap_err();
    assert!(matches!(err, ModelError::Transport(_)), "{err:?}");
}

#[tokio::test]
async fn errors_before_the_first_event_are_returned_by_chat_stream() {
    let stub = StubServer::start(vec![StubReply::status(
        401,
        json!({"error": {"message": "bad key"}}),
    )])
    .await;
    let err = client_for(&stub)
        .await
        .chat_stream(ask("x"))
        .await
        .err()
        .unwrap();
    assert_eq!(err, ModelError::Auth("bad key".into()));
}

// ---------------------------------------------------------------- configuration

#[tokio::test]
async fn api_key_is_sent_as_bearer_and_absent_by_default() {
    let stub = StubServer::start(vec![
        StubReply::json(completion("m", "a", "stop", (1, 1))),
        StubReply::json(completion("m", "b", "stop", (1, 1))),
    ])
    .await;
    let keyed = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .api_key("sk-test")
        .build()
        .unwrap();
    keyed.chat(ask("x")).await.unwrap();
    client_for(&stub).await.chat(ask("x")).await.unwrap();

    let reqs = stub.requests();
    assert_eq!(
        reqs[0].headers.get("authorization").unwrap(),
        "Bearer sk-test"
    );
    assert!(!reqs[1].headers.contains_key("authorization"));
}

#[tokio::test]
async fn api_key_can_come_from_an_environment_variable() {
    // Cargo sets CARGO_PKG_NAME ("tati") for test binaries, so no process state is mutated.
    let stub = StubServer::start(vec![StubReply::json(completion("m", "a", "stop", (1, 1)))]).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .api_key_env("CARGO_PKG_NAME")
        .build()
        .unwrap();
    client.chat(ask("x")).await.unwrap();
    assert_eq!(
        stub.requests()[0].headers.get("authorization").unwrap(),
        "Bearer tati"
    );
}

#[test]
fn debug_output_never_contains_the_api_key() {
    let client = OpenAiCompatClient::builder("http://x/v1", "m")
        .api_key("sk-secret")
        .build()
        .unwrap();
    assert!(!format!("{client:?}").contains("sk-secret"));
}

#[test]
fn presets_use_the_local_default_urls_and_can_be_overridden() {
    let ollama = OpenAiCompatClient::ollama_openai("llama3").build().unwrap();
    assert_eq!(ollama.base_url(), "http://localhost:11434/v1");
    assert_eq!(ollama.model(), "llama3");

    let llama = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "qwen")
        .dialect(tati::model::LlamaServerDialect)
        .build()
        .unwrap();
    assert_eq!(llama.base_url(), "http://localhost:8080/v1");

    let moved = OpenAiCompatClient::ollama_openai("m")
        .base_url("http://gpu-box:11434/v1/")
        .build()
        .unwrap();
    assert_eq!(moved.base_url(), "http://gpu-box:11434/v1");
}

#[test]
fn build_rejects_empty_model_or_url() {
    assert!(matches!(
        OpenAiCompatClient::ollama_openai("").build().unwrap_err(),
        ModelError::InvalidRequest(_)
    ));
    assert!(matches!(
        OpenAiCompatClient::builder(" ", "m").build().unwrap_err(),
        ModelError::InvalidRequest(_)
    ));
}

#[tokio::test]
async fn an_injected_reqwest_client_is_used() {
    let stub = StubServer::start(vec![StubReply::json(completion("m", "a", "stop", (1, 1)))]).await;
    let http = reqwest::Client::builder()
        .user_agent("tati-test-agent")
        .build()
        .unwrap();
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .http_client(http)
        .build()
        .unwrap();
    client.chat(ask("x")).await.unwrap();
    assert_eq!(
        stub.requests()[0].headers.get("user-agent").unwrap(),
        "tati-test-agent"
    );
}

#[tokio::test]
async fn client_is_usable_as_a_dyn_chat_model() {
    let stub = StubServer::start(vec![StubReply::json(completion(
        "m",
        "dyn",
        "stop",
        (1, 1),
    ))])
    .await;
    let model: std::sync::Arc<dyn ChatModel> = std::sync::Arc::new(client_for(&stub).await);
    assert_eq!(model.chat(ask("x")).await.unwrap().message.content(), "dyn");
}

// ---------------------------------------------------------------- streaming

#[tokio::test]
async fn stream_yields_granular_events_that_accumulate_to_the_response() {
    let stub = StubServer::start(vec![StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": ""}), None),
        chunk("m", json!({"reasoning_content": "hmm"}), None),
        chunk("m", json!({"content": "Hel"}), None),
        chunk("m", json!({"content": "lo"}), None),
        chunk("m", json!({}), Some("stop")),
        json!({"model": "m", "choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 2}}),
    ])])
    .await;
    let stream = client_for(&stub)
        .await
        .chat_stream(ask("hi"))
        .await
        .unwrap();
    let events: Vec<StreamEvent> = collect(stream)
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();

    assert_eq!(
        events.first(),
        Some(&StreamEvent::MessageStart {
            model: Some("m".into())
        })
    );
    assert_eq!(
        events.last(),
        Some(&StreamEvent::MessageStop {
            finish_reason: FinishReason::EndTurn
        })
    );
    assert!(events.contains(&StreamEvent::Usage(Usage {
        input_tokens: 9,
        output_tokens: 2,
        cached_tokens: 0
    })));
    let mut acc = StreamAccumulator::new();
    events.iter().for_each(|e| acc.push(e));
    let resp = acc.finish().unwrap();
    assert_eq!(resp.message.content(), "Hello");
    let Message::Assistant { reasoning, .. } = &resp.message else {
        panic!("assistant expected")
    };
    assert_eq!(reasoning.as_deref(), Some("hmm"));
    assert_eq!(resp.usage.input_tokens, 9);
    assert_eq!(stub.requests()[0].body["stream"], json!(true));
    assert_eq!(
        stub.requests()[0].body["stream_options"],
        json!({"include_usage": true})
    );
}

#[tokio::test]
async fn sse_lines_split_across_packets_are_reassembled() {
    let full = format!(
        "data: {}\n\ndata: {}\n\ndata: {}\n\ndata: [DONE]\n\n",
        chunk("m", json!({"content": "héllo "}), None),
        chunk("m", json!({"content": "wörld"}), None),
        chunk("m", json!({}), Some("stop")),
    )
    .into_bytes();
    // Cut every 7 bytes: lands inside JSON, inside "data:", between CR/LF pairs and inside
    // a multibyte character.
    let packets: Vec<Vec<u8>> = full.chunks(7).map(<[u8]>::to_vec).collect();
    let stub = StubServer::start(vec![StubReply::sse_raw(packets)]).await;

    let stream = client_for(&stub).await.chat_stream(ask("x")).await.unwrap();
    let mut acc = StreamAccumulator::new();
    for item in collect(stream).await {
        acc.push(&item.unwrap());
    }
    assert_eq!(acc.finish().unwrap().message.content(), "héllo wörld");
}

#[tokio::test]
async fn crlf_line_endings_and_comments_are_tolerated() {
    let body = format!(
        ": keep-alive\r\n\r\ndata:{}\r\n\r\ndata: {}\r\n\r\ndata: [DONE]\r\n\r\n",
        chunk("m", json!({"content": "ok"}), None),
        chunk("m", json!({}), Some("stop")),
    );
    let stub = StubServer::start(vec![StubReply::sse_raw(vec![body.into_bytes()])]).await;
    let stream = client_for(&stub).await.chat_stream(ask("x")).await.unwrap();
    let mut acc = StreamAccumulator::new();
    for item in collect(stream).await {
        acc.push(&item.unwrap());
    }
    assert_eq!(acc.finish().unwrap().message.content(), "ok");
}

#[tokio::test]
async fn tool_call_fragments_are_merged_by_index() {
    let frag = |index: u64, id: Option<&str>, name: Option<&str>, args: &str| {
        let mut call = json!({"index": index, "type": "function", "function": {"arguments": args}});
        if let Some(id) = id {
            call["id"] = json!(id);
        }
        if let Some(name) = name {
            call["function"]["name"] = json!(name);
        }
        chunk("m", json!({"tool_calls": [call]}), None)
    };
    let stub = StubServer::start(vec![StubReply::sse(vec![
        chunk("m", json!({"content": "Let me check. "}), None),
        frag(0, Some("call_a"), Some("add"), ""),
        frag(0, None, None, "{\"a\":"),
        frag(0, None, None, "1,\"b\":2}"),
        frag(1, Some("call_b"), Some("now"), "{\"tz\":\"UTC\"}"),
        chunk("m", json!({}), Some("tool_calls")),
    ])])
    .await;
    let stream = client_for(&stub).await.chat_stream(ask("x")).await.unwrap();
    let events: Vec<StreamEvent> = collect(stream)
        .await
        .into_iter()
        .map(Result::unwrap)
        .collect();

    // Arguments stream as raw JSON text fragments before they are merged.
    let fragments: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ContentDelta {
                delta: tati::model::BlockDelta::ToolArguments(t),
                ..
            } => Some(t.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(fragments, ["{\"a\":", "1,\"b\":2}", "{\"tz\":\"UTC\"}"]);

    let mut acc = StreamAccumulator::new();
    events.iter().for_each(|e| acc.push(e));
    let resp = acc.finish().unwrap();
    assert_eq!(resp.finish_reason, FinishReason::ToolUse);
    assert_eq!(resp.message.content(), "Let me check. ");
    assert_eq!(
        resp.message.tool_calls(),
        [
            ToolCall::new("call_a", "add", json!({"a": 1, "b": 2})),
            ToolCall::new("call_b", "now", json!({"tz": "UTC"})),
        ]
    );
}

#[tokio::test]
async fn streamed_and_non_streamed_replies_have_the_same_shape() {
    let call = json!({"id": "c1", "type": "function",
                      "function": {"name": "add", "arguments": "{\"a\":1}"}});
    let stub = StubServer::start(vec![
        StubReply::json(json!({"model": "m", "choices": [{"message": {
            "role": "assistant", "content": "hi", "tool_calls": [call.clone()]},
            "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4}})),
        StubReply::sse(vec![
            chunk("m", json!({"content": "hi"}), None),
            chunk("m", json!({"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                "function": {"name": "add", "arguments": "{\"a\":1}"}}]}), None),
            chunk("m", json!({}), Some("tool_calls")),
            json!({"model": "m", "choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 4}}),
        ]),
    ])
    .await;
    let client = client_for(&stub).await;
    let direct = client.chat(ask("x")).await.unwrap();
    let mut acc = StreamAccumulator::new();
    for item in collect(client.chat_stream(ask("x")).await.unwrap()).await {
        acc.push(&item.unwrap());
    }
    assert_eq!(acc.finish().unwrap(), direct);
}

#[tokio::test]
async fn stream_cut_before_a_finish_reason_ends_with_a_decode_error() {
    let stub = StubServer::start(vec![StubReply::sse_raw(vec![
        format!("data: {}\n\n", chunk("m", json!({"content": "par"}), None)).into_bytes(),
    ])])
    .await;
    let items = collect(client_for(&stub).await.chat_stream(ask("x")).await.unwrap()).await;
    assert!(
        matches!(items.last(), Some(Err(ModelError::Decode(_)))),
        "{items:?}"
    );
}

#[tokio::test]
async fn error_payload_inside_the_stream_is_classified() {
    let stub = StubServer::start(vec![StubReply::sse(vec![json!({
        "error": {"message": "Rate limit reached", "code": "rate_limit_exceeded"}
    })])])
    .await;
    let items = collect(client_for(&stub).await.chat_stream(ask("x")).await.unwrap()).await;
    assert!(
        matches!(items.last(), Some(Err(ModelError::RateLimit { .. }))),
        "{items:?}"
    );
}

async fn stream_response(
    events: Vec<serde_json::Value>,
) -> Result<tati::model::ChatResponse, ModelError> {
    let stub = StubServer::start(vec![StubReply::sse(events)]).await;
    let mut acc = StreamAccumulator::new();
    for item in collect(client_for(&stub).await.chat_stream(ask("x")).await.unwrap()).await {
        acc.push(&item?);
    }
    acc.finish()
}

#[tokio::test]
async fn usage_on_the_finish_chunk_is_reported() {
    let mut finish = chunk("m", json!({}), Some("stop"));
    finish["usage"] = json!({"prompt_tokens": 7, "completion_tokens": 3});
    let resp = stream_response(vec![chunk("m", json!({"content": "hi"}), None), finish])
        .await
        .unwrap();
    assert_eq!((resp.usage.input_tokens, resp.usage.output_tokens), (7, 3));
}

#[tokio::test]
async fn usage_on_a_later_empty_choices_chunk_is_reported() {
    let usage_only = json!({
        "model": "m", "choices": [],
        "usage": {"prompt_tokens": 9, "completion_tokens": 2},
    });
    let resp = stream_response(vec![
        chunk("m", json!({"content": "hi"}), None),
        chunk("m", json!({}), Some("stop")),
        usage_only,
    ])
    .await
    .unwrap();
    assert_eq!((resp.usage.input_tokens, resp.usage.output_tokens), (9, 2));
}

#[tokio::test]
async fn missing_usage_is_zero_not_an_error() {
    let resp = stream_response(vec![
        chunk("m", json!({"content": "hi"}), None),
        chunk("m", json!({}), Some("stop")),
    ])
    .await
    .unwrap();
    assert_eq!(resp.usage, Usage::default());
    assert_eq!(resp.message.content(), "hi");
}

#[tokio::test]
async fn stream_usage_can_be_turned_off() {
    let stub = StubServer::start(vec![StubReply::sse(vec![chunk(
        "m",
        json!({"content": "x"}),
        Some("stop"),
    )])])
    .await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .stream_usage(false)
        .build()
        .unwrap();
    collect(client.chat_stream(ask("x")).await.unwrap()).await;
    let body = &stub.requests()[0].body;
    assert_eq!(body["stream"], true);
    assert!(body.get("stream_options").is_none(), "{body}");
}

#[tokio::test]
async fn error_payload_after_partial_text_is_surfaced_after_the_text() {
    let stub = StubServer::start(vec![StubReply::sse(vec![
        chunk("m", json!({"content": "par"}), None),
        json!({"error": {"message": "server fell over"}}),
    ])])
    .await;
    let items = collect(client_for(&stub).await.chat_stream(ask("x")).await.unwrap()).await;
    assert!(
        items
            .iter()
            .any(|i| matches!(i, Ok(StreamEvent::ContentDelta { .. })))
    );
    assert!(
        matches!(items.last(), Some(Err(ModelError::Api { .. }))),
        "{items:?}"
    );
    assert!(
        !items
            .iter()
            .any(|i| matches!(i, Ok(StreamEvent::MessageStop { .. })))
    );
}

fn truncated_tool_chunks(finish: &str) -> Vec<serde_json::Value> {
    vec![
        chunk(
            "m",
            json!({"tool_calls": [{"index": 0, "id": "c1", "function": {
                "name": "add", "arguments": "{\"a\": 1, \"b"}}]}),
            None,
        ),
        chunk("m", json!({}), Some(finish)),
    ]
}

#[tokio::test]
async fn streamed_tool_call_cut_by_the_token_limit_keeps_max_tokens() {
    let resp = stream_response(truncated_tool_chunks("length"))
        .await
        .unwrap();
    assert_eq!(resp.finish_reason, FinishReason::MaxTokens);
    assert!(resp.message.tool_calls().is_empty());
}

#[tokio::test]
async fn streamed_truncated_tool_call_with_tool_finish_is_an_invalid_tool_call() {
    let err = stream_response(truncated_tool_chunks("tool_calls"))
        .await
        .unwrap_err();
    assert!(matches!(err, ModelError::InvalidToolCall { .. }), "{err:?}");
}

fn truncated_completion(finish: &str) -> serde_json::Value {
    json!({
        "model": "m",
        "choices": [{"index": 0, "finish_reason": finish, "message": {
            "role": "assistant", "content": null,
            "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "add", "arguments": "{\"a\": 1, \"b"}}],
        }}],
    })
}

#[tokio::test]
async fn non_streamed_tool_call_cut_by_the_token_limit_keeps_max_tokens() {
    let stub = StubServer::start(vec![StubReply::json(truncated_completion("length"))]).await;
    let resp = client_for(&stub).await.chat(ask("x")).await.unwrap();
    assert_eq!(resp.finish_reason, FinishReason::MaxTokens);
    assert!(resp.message.tool_calls().is_empty());
}

#[tokio::test]
async fn non_streamed_truncated_tool_call_with_tool_finish_is_an_invalid_tool_call() {
    let stub = StubServer::start(vec![StubReply::json(truncated_completion("tool_calls"))]).await;
    let err = client_for(&stub).await.chat(ask("x")).await.unwrap_err();
    assert!(matches!(err, ModelError::InvalidToolCall { .. }), "{err:?}");
}

async fn wait_for_disconnect(stub: &StubServer) {
    for _ in 0..100 {
        if stub.disconnects() > 0 {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the client never closed the connection");
}

#[tokio::test]
async fn dropping_a_stalled_stream_aborts_the_request() {
    let stub = StubServer::start(vec![StubReply::sse_stalled(
        vec![format!("data: {}\n\n", chunk("m", json!({"content": "a"}), None)).into_bytes()],
        Duration::from_secs(30),
    )])
    .await;
    let mut stream = client_for(&stub).await.chat_stream(ask("x")).await.unwrap();
    let first = poll_fn(|cx| stream.as_mut().poll_next(cx)).await;
    assert!(matches!(first, Some(Ok(StreamEvent::MessageStart { .. }))));
    drop(stream);
    wait_for_disconnect(&stub).await;
}

#[tokio::test]
async fn dropping_the_call_before_headers_aborts_the_request() {
    let stub = StubServer::start(vec![
        StubReply::sse(vec![]).delayed(Duration::from_secs(30)),
    ])
    .await;
    let client = client_for(&stub).await;
    let pending = tokio::time::timeout(Duration::from_millis(150), client.chat_stream(ask("x")));
    assert!(pending.await.is_err(), "the server should still be silent");
    wait_for_disconnect(&stub).await;
}

#[tokio::test]
async fn dropping_a_non_streaming_call_aborts_the_request() {
    let stub = StubServer::start(vec![
        StubReply::json(completion("m", "late", "stop", (1, 1))).delayed(Duration::from_secs(30)),
    ])
    .await;
    let client = client_for(&stub).await;
    let pending = tokio::time::timeout(Duration::from_millis(150), client.chat(ask("x")));
    assert!(pending.await.is_err());
    wait_for_disconnect(&stub).await;
}

#[tokio::test]
async fn dropping_the_stream_is_safe_and_stops_the_reader() {
    let events: Vec<_> = (0..200)
        .map(|i| chunk("m", json!({"content": format!("t{i} ")}), None))
        .collect();
    let stub = StubServer::start(vec![StubReply::sse(events)]).await;
    let mut stream = client_for(&stub).await.chat_stream(ask("x")).await.unwrap();
    let first = poll_fn(|cx| stream.as_mut().poll_next(cx)).await;
    assert!(matches!(first, Some(Ok(StreamEvent::MessageStart { .. }))));
    drop(stream);
    tokio::time::sleep(Duration::from_millis(50)).await;
}

// ---------------------------------------------------------------- live (opt-in)
//
// Skipped unless the endpoint variable is set, so `cargo test` passes with no model
// running. Variables:
//   TATI_LIVE_OLLAMA_MODEL        model name; TATI_LIVE_OLLAMA_URL optional (default preset)
//   TATI_LIVE_LLAMA_SERVER_MODEL  model name; TATI_LIVE_LLAMA_SERVER_URL optional
// Assertions check structure, never exact model wording.

fn live_client(
    model_var: &str,
    url_var: &str,
    preset: fn(&str) -> common::LiveBuilder,
) -> Option<Arc<dyn ChatModel>> {
    let model = std::env::var(model_var).ok().filter(|m| !m.is_empty())?;
    common::assert_only_live_backend(model_var);
    let mut builder = preset(&model);
    if let Ok(url) = std::env::var(url_var)
        && !url.is_empty()
    {
        builder = builder.base_url(url);
    }
    Some(builder.timeout(Duration::from_secs(180)).build().unwrap())
}

async fn live_checks(client: Arc<dyn ChatModel>) {
    let request = ChatRequest::new(vec![Message::user("Reply with the single word: pong")])
        .with_options(GenerationOptions {
            max_tokens: Some(512),
            temperature: Some(0.0),
            ..Default::default()
        });

    let resp = client.chat(request.clone()).await.unwrap();
    assert!(matches!(resp.message, Message::Assistant { .. }));
    assert!(
        !resp.message.content().is_empty() || resp.message.tool_calls().is_empty(),
        "expected an answer"
    );
    assert!(resp.usage.input_tokens > 0, "usage reported: {resp:?}");

    let stream = client.chat_stream(request).await.unwrap();
    let mut acc = StreamAccumulator::new();
    for item in collect(stream).await {
        acc.push(&item.unwrap());
    }
    let streamed = acc.finish().unwrap();
    assert!(matches!(streamed.message, Message::Assistant { .. }));
    assert!(
        streamed.usage.input_tokens > 0,
        "stream usage: {streamed:?}"
    );

    // Thinking off must produce no reasoning, on the same prompt, on either backend.
    let quiet = ChatRequest::new(vec![Message::user("What is 17*3? Answer with the number.")])
        .with_options(GenerationOptions {
            max_tokens: Some(700),
            temperature: Some(0.0),
            thinking: Some(Thinking::Off),
            ..Default::default()
        });
    let resp = client.chat(quiet).await.unwrap();
    let Message::Assistant {
        content, reasoning, ..
    } = &resp.message
    else {
        panic!("expected an assistant message: {resp:?}");
    };
    assert!(reasoning.is_none(), "thinking off still reasoned: {resp:?}");
    assert!(content.contains("51"), "answer: {content:?}");
}

#[tokio::test]
async fn live_ollama() {
    let Some(client) = live_client(
        "TATI_LIVE_OLLAMA_MODEL",
        "TATI_LIVE_OLLAMA_URL",
        common::live_ollama,
    ) else {
        return;
    };
    live_checks(client).await;
}

#[tokio::test]
async fn live_llama_server() {
    let Some(client) = live_client(
        "TATI_LIVE_LLAMA_SERVER_MODEL",
        "TATI_LIVE_LLAMA_SERVER_URL",
        common::live_llama_server,
    ) else {
        return;
    };
    live_checks(client).await;
}

#[test]
fn only_a_client_that_sends_reasoning_is_charged_for_it() {
    let ollama = OpenAiCompatClient::ollama_openai("m").build().unwrap();
    let llama = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "m")
        .dialect(tati::model::LlamaServerDialect)
        .build()
        .unwrap();
    let prompted = OpenAiCompatClient::ollama_openai("m")
        .tool_call_mode(ToolCallMode::PromptJson)
        .build()
        .unwrap();
    let unknown = OpenAiCompatClient::builder("http://localhost:1", "m")
        .build()
        .unwrap();

    assert!(ollama.sends_reasoning() && llama.sends_reasoning());
    assert!(!prompted.sends_reasoning() && !unknown.sends_reasoning());
}

#[tokio::test]
async fn ollama_refuses_top_k_and_min_p_before_any_request() {
    for options in [
        GenerationOptions {
            top_k: Some(20),
            ..Default::default()
        },
        GenerationOptions {
            min_p: Some(0.1),
            ..Default::default()
        },
    ] {
        let stub = StubServer::start(vec![]).await;
        let client = OpenAiCompatClient::ollama_openai("m")
            .base_url(stub.base_url())
            .default_options(options)
            .build()
            .unwrap();
        let err = client.chat(ask("hi")).await.unwrap_err();
        assert!(matches!(err, ModelError::InvalidRequest(_)), "{err:?}");
        assert!(stub.requests().is_empty());
    }
}

#[derive(Debug)]
struct OpaqueTestDialect;
impl Dialect for OpaqueTestDialect {
    fn read_opaque_reasoning(&self, message: &serde_json::Value) -> Option<serde_json::Value> {
        message.get("opaque").cloned()
    }

    fn provider_id(&self) -> Option<&str> {
        Some("test-provider")
    }
    fn opaque_reasoning(
        &self,
        data: &serde_json::Value,
        message: &mut serde_json::Map<String, serde_json::Value>,
    ) {
        message.insert("opaque".into(), data.clone());
    }
}

#[tokio::test]
async fn opaque_reasoning_is_sent_only_to_matching_origin() {
    use tati::message::OpaqueReasoning;
    let stub =
        StubServer::start(vec![StubReply::json(completion("m", "ok", "stop", (1, 1)))]).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .dialect(OpaqueTestDialect)
        .build()
        .unwrap();
    let make = |provider: &str, model: &str| {
        let mut message = Message::assistant("prior");
        if let Message::Assistant {
            opaque_reasoning, ..
        } = &mut message
        {
            *opaque_reasoning = Some(Box::new(OpaqueReasoning {
                provider: provider.into(),
                model: model.into(),
                data: json!({"signature":"secret"}),
            }));
        }
        message
    };
    let mut rewritten = make("test-provider", "test-model");
    if let Message::Assistant { reasoning, .. } = &mut rewritten {
        *reasoning = Some("text excluded by this dialect".into());
    }
    let request = ChatRequest::new(vec![
        Message::user("hi"),
        make("test-provider", "test-model"),
        make("other", "test-model"),
        make("test-provider", "other"),
        rewritten,
    ]);
    let projection = client.wire_request(&request).unwrap();
    assert!(matches!(
        projection.messages[1],
        Message::Assistant {
            opaque_reasoning: Some(_),
            ..
        }
    ));
    assert!(matches!(
        projection.messages[2],
        Message::Assistant {
            opaque_reasoning: None,
            ..
        }
    ));
    assert!(matches!(
        projection.messages[3],
        Message::Assistant {
            opaque_reasoning: None,
            ..
        }
    ));
    assert!(matches!(
        projection.messages[4],
        Message::Assistant {
            opaque_reasoning: None,
            ..
        }
    ));
    client.chat(request).await.unwrap();
    let requests = stub.requests();
    let body = &requests[0].body;
    assert_eq!(body["messages"][1]["opaque"], json!({"signature":"secret"}));
    assert!(body["messages"][2].get("opaque").is_none());
    assert!(body["messages"][3].get("opaque").is_none());
    assert!(body["messages"][4].get("opaque").is_none());
}

#[tokio::test]
async fn opaque_reasoning_is_captured_from_response() {
    let mut body = completion("served-alias", "ok", "stop", (1, 1));
    body["choices"][0]["message"]["opaque"] = json!({"signature":"opaque"});
    let stub = StubServer::start(vec![StubReply::json(body)]).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .dialect(OpaqueTestDialect)
        .build()
        .unwrap();
    let response = client.chat(ask("hi")).await.unwrap();
    assert!(
        matches!(response.message, Message::Assistant { opaque_reasoning: Some(ref r), .. } if r.provider == "test-provider" && r.model == "test-model" && r.data == json!({"signature":"opaque"}))
    );
}

#[tokio::test]
async fn opaque_reasoning_is_captured_from_stream() {
    let stub = StubServer::start(vec![StubReply::sse(vec![
        chunk("served-alias", json!({"content":"ok"}), None),
        chunk(
            "served-alias",
            json!({"opaque":{"signature":"opaque"}}),
            Some("stop"),
        ),
    ])])
    .await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .dialect(OpaqueTestDialect)
        .build()
        .unwrap();
    let events = collect(client.chat_stream(ask("hi")).await.unwrap()).await;
    let opaque = events
        .iter()
        .position(|event| matches!(event, Ok(StreamEvent::OpaqueReasoning(_))))
        .unwrap();
    let stop = events
        .iter()
        .position(|event| matches!(event, Ok(StreamEvent::MessageStop { .. })))
        .unwrap();
    assert!(opaque < stop);
    let mut acc = StreamAccumulator::new();
    for event in events {
        acc.push(&event.unwrap());
    }
    let response = acc.finish().unwrap();
    assert!(
        matches!(response.message, Message::Assistant { opaque_reasoning: Some(ref r), .. } if r.provider == "test-provider" && r.model == "test-model" && r.data == json!({"signature":"opaque"}))
    );
}

#[tokio::test]
async fn opaque_reasoning_is_dropped_when_truncated_calls_are_discarded() {
    let mut body = truncated_completion("length");
    body["choices"][0]["message"]["opaque"] = json!({"signature":"opaque"});
    let stub = StubServer::start(vec![StubReply::json(body)]).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .dialect(OpaqueTestDialect)
        .build()
        .unwrap();
    let response = client.chat(ask("hi")).await.unwrap();
    assert!(matches!(
        response.message,
        Message::Assistant {
            opaque_reasoning: None,
            ..
        }
    ));
}

#[tokio::test]
async fn raw_stream_rejects_duplicate_opaque_payloads() {
    let mut first = chunk("m", json!({"opaque":{"signature":"one"}}), None);
    first["usage"] = json!({"prompt_tokens": 3, "completion_tokens": 4});
    let stub = StubServer::start(vec![StubReply::sse(vec![
        first,
        chunk("m", json!({"opaque":{"signature":"two"}}), Some("stop")),
    ])])
    .await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .dialect(OpaqueTestDialect)
        .build()
        .unwrap();
    let events = collect(client.chat_stream(ask("hi")).await.unwrap()).await;
    assert!(
        matches!(events.last(), Some(Err(ModelError::Decode(message)))
        if message.contains("multiple opaque reasoning payloads"))
    );
    assert!(events.iter().any(|event| matches!(event, Ok(StreamEvent::Usage(usage)) if usage.input_tokens == 3 && usage.output_tokens == 4)));
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, Ok(StreamEvent::MessageStop { .. })))
    );
}

#[test]
#[allow(deprecated)]
fn the_old_preset_names_still_build_what_they_did() {
    let ollama = OpenAiCompatClient::ollama("m").build().unwrap();
    let llama = OpenAiCompatClient::llama_server("m").build().unwrap();
    assert_eq!(ollama.base_url(), tati::model::OLLAMA_URL);
    assert_eq!(llama.base_url(), tati::model::LLAMA_SERVER_URL);
}
