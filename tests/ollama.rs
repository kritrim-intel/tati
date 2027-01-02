//! The native Ollama client against replies recorded from a real server, and the requests it
//! sends.

mod common;

use std::future::poll_fn;
use std::time::Duration;

use common::{StubReply, StubServer};
use serde_json::{Value, json};
use tati::{
    agent::{Agent, Context},
    error::ModelError,
    message::{
        ContentBlock, DocumentFormat, DocumentSource, ImageFormat, ImageSource, Message, ToolCall,
    },
    model::{
        ChatModel, ChatRequest, ChatResponse, FinishReason, GenerationOptions, ModelInfo,
        OllamaBuilder, OllamaClient, ResponseFormat, StreamAccumulator, StreamEvent, Thinking,
        ToolChoice, ToolSpec,
    },
    runtime::{ContextBudget, ContextPolicy},
};

fn builder(stub: &StubServer) -> OllamaBuilder {
    OllamaClient::builder("qwen3.5:4b")
        .context_size(4_096)
        .base_url(stub.base_url().trim_end_matches("/v1"))
}

fn client(stub: &StubServer) -> OllamaClient {
    builder(stub).build().unwrap()
}

fn hi() -> ChatRequest {
    ChatRequest::new(vec![Message::user("hi")])
}

/// A recorded stream, cut into small packets.
fn lines(fixture: &str) -> StubReply {
    StubReply::Sse {
        packets: fixture.as_bytes().chunks(17).map(<[u8]>::to_vec).collect(),
        gap: Duration::ZERO,
    }
}

fn lines_of(text: String) -> StubReply {
    StubReply::sse_raw(vec![text.into_bytes()])
}

fn body(status: u16, text: &str) -> StubReply {
    StubReply::Body {
        status,
        headers: Vec::new(),
        body: text.to_owned(),
    }
}

async fn streamed(fixture: &str) -> Result<ChatResponse, ModelError> {
    let stub = StubServer::start(vec![lines(fixture)]).await;
    let mut stream = client(&stub).chat_stream(hi()).await?;
    let mut reply = StreamAccumulator::new();
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        reply.push(&event?);
    }
    reply.finish()
}

async fn whole(status: u16, text: &str) -> Result<ChatResponse, ModelError> {
    let stub = StubServer::start(vec![body(status, text)]).await;
    client(&stub).chat(hi()).await
}

fn assistant(reply: &ChatResponse) -> (&str, Option<&str>, &[ToolCall]) {
    let Message::Assistant {
        content,
        reasoning,
        tool_calls,
        ..
    } = &reply.message
    else {
        panic!("{:?}", reply.message);
    };
    (content, reasoning.as_deref(), tool_calls)
}

#[tokio::test]
async fn a_recorded_stream_is_text_with_usage_and_timing() {
    let reply = streamed(include_str!("fixtures/ollama/text.ndjson"))
        .await
        .unwrap();
    assert!(!assistant(&reply).0.is_empty());
    assert_eq!(reply.finish_reason, FinishReason::EndTurn);
    assert_eq!(
        (reply.usage.input_tokens, reply.usage.output_tokens),
        (16, 28)
    );
    let server = reply.timing.unwrap().server.unwrap();
    assert!(server.generation.is_some() && server.output_tokens_per_second.is_some());
}

#[tokio::test]
async fn recorded_thinking_stays_out_of_the_answer() {
    let reply = streamed(include_str!("fixtures/ollama/think.ndjson"))
        .await
        .unwrap();
    let (content, reasoning, _) = assistant(&reply);
    assert_eq!(content, "2 + 3 = 5");
    assert!(reasoning.unwrap().starts_with("Thinking"));
}

#[tokio::test]
async fn recorded_tool_calls_keep_their_ids_and_end_as_tool_use() {
    let reply = streamed(include_str!("fixtures/ollama/tool.ndjson"))
        .await
        .unwrap();
    let calls = assistant(&reply).2;
    let found: Vec<_> = calls
        .iter()
        .map(|c| (c.id.as_str(), c.name.as_str(), c.arguments.clone()))
        .collect();
    assert_eq!(
        found,
        [
            ("call_3clg9wsi", "get_weather", json!({"city": "Paris"})),
            ("call_glerkzcs", "get_weather", json!({"city": "Rome"})),
        ]
    );
    assert_eq!(reply.finish_reason, FinishReason::ToolUse);

    let reply = whole(200, include_str!("fixtures/ollama/tool.json"))
        .await
        .unwrap();
    assert_eq!(assistant(&reply).2[0].id, "call_fbzfh5o0");
    assert_eq!(reply.finish_reason, FinishReason::ToolUse);
}

#[tokio::test]
async fn a_recorded_cut_is_max_tokens() {
    let reply = streamed(include_str!("fixtures/ollama/length.ndjson"))
        .await
        .unwrap();
    assert_eq!(reply.finish_reason, FinishReason::MaxTokens);
}

#[tokio::test]
async fn recorded_refusals_are_typed_errors() {
    let overflow = include_str!("fixtures/ollama/overflow.json");
    let error = whole(400, overflow).await.unwrap_err();
    assert!(matches!(error, ModelError::ContextOverflow(_)), "{error}");
    let missing = include_str!("fixtures/ollama/missing.json");
    let error = whole(404, missing).await.unwrap_err();
    assert!(matches!(error, ModelError::InvalidRequest(_)), "{error}");
}

#[tokio::test]
async fn running_out_of_memory_is_typed_in_a_body_and_in_a_stream() {
    let line = r#"{"error":"llama runner process has terminated: out of memory"}"#;
    let error = whole(500, line).await.unwrap_err();
    assert!(matches!(error, ModelError::OutOfMemory(_)), "{error}");
    let error = streamed(&format!("{line}\n")).await.unwrap_err();
    assert!(matches!(error, ModelError::OutOfMemory(_)), "{error}");
}

#[tokio::test]
async fn an_error_line_or_a_missing_end_is_never_a_reply() {
    let text = include_str!("fixtures/ollama/text.ndjson");
    let first = text.lines().next().unwrap();
    let error = format!("{first}\n{{\"error\":\"model runner stopped\"}}\n");
    let error = streamed(&error).await.unwrap_err().to_string();
    assert!(error.contains("model runner stopped"), "{error}");
    let bare = format!("{first}\n{{\"done\":true}}\n");
    assert!(matches!(streamed(&bare).await, Err(ModelError::Decode(_))));
    assert!(matches!(
        streamed(&format!("{first}\n")).await,
        Err(ModelError::Decode(_))
    ));
    assert!(whole(200, first).await.is_err());
}

/// The body of one call.
async fn sent(client: OllamaClient, stub: &StubServer, request: ChatRequest) -> Value {
    client.chat(request).await.unwrap();
    assert_eq!(stub.requests()[0].path, "/api/chat");
    stub.requests()[0].body.clone()
}

fn format_reply() -> StubReply {
    body(200, include_str!("fixtures/ollama/format.json"))
}

#[tokio::test]
async fn a_request_is_spelled_as_the_server_reads_it() {
    let stub = StubServer::start(vec![format_reply()]).await;
    let client = builder(&stub)
        .keep_alive(Duration::from_secs(90))
        .build()
        .unwrap();
    let mut request = hi().with_options(GenerationOptions {
        temperature: Some(0.0),
        top_p: Some(0.5),
        top_k: Some(20),
        max_tokens: Some(64),
        seed: Some(7),
        thinking: Some(Thinking::Off),
        ..GenerationOptions::default()
    });
    let schema = json!({"type": "object"});
    request.response_format = Some(ResponseFormat::JsonSchema {
        name: "person".into(),
        schema: schema.clone(),
        strict: true,
    });
    request.tools = vec![ToolSpec {
        name: "f".into(),
        description: "d".into(),
        parameters: schema.clone(),
    }];
    assert_eq!(
        sent(client, &stub, request).await,
        json!({
            "model": "qwen3.5:4b",
            "stream": false,
            "messages": [{"role": "user", "content": "hi"}],
            "options": {"num_ctx": 4096, "temperature": 0.0, "top_p": 0.5, "top_k": 20,
                "num_predict": 64, "seed": 7},
            "truncate": false,
            "shift": false,
            "think": false,
            "format": schema,
            "keep_alive": 90,
            "tools": [{"type": "function",
                "function": {"name": "f", "description": "d", "parameters": schema}}],
        })
    );
}

#[tokio::test]
async fn a_tool_turn_goes_back_with_objects_names_thinking_and_images() {
    let stub = StubServer::start(vec![format_reply()]).await;
    let image = ContentBlock::Image {
        format: ImageFormat::Png,
        source: ImageSource::Base64("aGk=".into()),
    };
    let turn = |reasoning: &str| Message::Assistant {
        content: String::new(),
        reasoning: Some(reasoning.into()),
        opaque_reasoning: None,
        tool_calls: vec![ToolCall::new("call_a", "look", json!({"at": "it"}))],
        usage: None,
    };
    let result = Message::Tool {
        call_id: "call_a".into(),
        tool_name: "look".into(),
        content: String::new(),
        is_error: false,
        blocks: vec![image],
    };
    let request = ChatRequest::new(vec![
        Message::user("first"),
        turn("old"),
        Message::tool("call_a", "look", "seen"),
        Message::user("again"),
        turn("new"),
        result,
    ]);
    let body = sent(client(&stub), &stub, request).await;
    let messages = body["messages"].as_array().unwrap();
    assert_eq!(messages[1].get("thinking"), None);
    assert_eq!(
        messages[4],
        json!({"role": "assistant", "content": "", "thinking": "new",
            "tool_calls": [{"id": "call_a",
                "function": {"index": 0, "name": "look", "arguments": {"at": "it"}}}]})
    );
    assert_eq!(
        messages[5],
        json!({"role": "tool", "content": "(the result is the attached image)",
            "tool_name": "look", "tool_call_id": "call_a"})
    );
    assert_eq!(
        messages[6],
        json!({"role": "user", "content": "Images from tool call call_a (look):",
            "images": ["aGk="]})
    );
}

#[tokio::test]
async fn what_cannot_be_sent_is_refused_before_any_call() {
    let stub = StubServer::start(Vec::new()).await;
    let client = client(&stub);

    let mut url = Message::tool("c", "look", "");
    if let Message::Tool { blocks, .. } = &mut url {
        blocks.push(ContentBlock::Image {
            format: ImageFormat::Png,
            source: ImageSource::Url("https://example.com/a.png".into()),
        });
    }
    let mut forced = hi().with_tool_choice(ToolChoice::Any);
    forced.tools = vec![ToolSpec {
        name: "f".into(),
        description: "d".into(),
        parameters: json!({"type": "object"}),
    }];
    let extras = ["truncate", "max_tokens", "num_ctx", "temperature"].map(|key| {
        let mut request = hi();
        request.extra.insert(key.into(), json!(1));
        request
    });

    for request in [ChatRequest::new(vec![url]), forced]
        .into_iter()
        .chain(extras)
    {
        let error = client.chat(request).await.unwrap_err();
        assert!(matches!(error, ModelError::InvalidRequest(_)), "{error}");
    }
    assert!(stub.requests().is_empty());
}

#[test]
fn a_missing_window_or_a_v1_address_fails_at_build() {
    let native = || OllamaClient::builder("m").context_size(4_096);
    assert_eq!(
        native().build().unwrap().base_url(),
        "http://localhost:11434"
    );
    for (builder, names) in [
        (OllamaClient::builder("m"), "context_size"),
        (OllamaClient::builder("m").context_size(0), "context_size"),
        (
            native().base_url("http://host:11434/v1/"),
            "`http://host:11434`",
        ),
    ] {
        let error = builder.build().unwrap_err().to_string();
        assert!(error.contains(names), "{error}");
    }
}

#[tokio::test]
async fn facts_the_server_leaves_out_stay_unknown() {
    let stub = StubServer::start(vec![StubReply::json(json!({}))]).await;
    let mut expected = ModelInfo::default();
    expected.context_window = Some(4_096);
    assert_eq!(client(&stub).model_info().await, Ok(expected));
}

#[tokio::test]
async fn a_binary_document_that_is_not_sent_is_not_counted() {
    let stub = StubServer::start(Vec::new()).await;
    let client = client(&stub);
    let count = async |block: ContentBlock| {
        let result = Message::Tool {
            call_id: "c".into(),
            tool_name: "read".into(),
            content: "done".into(),
            is_error: false,
            blocks: vec![block],
        };
        let request = ChatRequest::new(vec![Message::user("go"), result]);
        client.count_tokens(&request).await.unwrap()
    };

    let pdf = |data: String| ContentBlock::Document {
        name: "a.pdf".into(),
        format: DocumentFormat::Pdf,
        source: DocumentSource::Base64(data),
    };
    let note = ContentBlock::text("[document `a.pdf` not shown: this model cannot read it]");
    let noted = count(note).await;
    assert_eq!(count(pdf("AAAA".into())).await, noted);
    assert_eq!(count(pdf("A".repeat(1 << 20))).await, noted);
}

/// A reply whose server reports a prompt of `prompt` tokens.
fn counted(prompt: u64) -> String {
    format!(
        "{}\n",
        json!({"model": "qwen3.5:4b", "done": true, "done_reason": "stop",
               "message": {"role": "assistant", "content": "ready"},
               "prompt_eval_count": prompt, "eval_count": 2})
    )
}

/// The MLX runner reads a prompt past `num_ctx` instead of refusing it.
#[tokio::test]
async fn a_prompt_counted_past_the_window_is_an_overflow() {
    let error = whole(200, &counted(4_097)).await.unwrap_err();
    assert!(matches!(error, ModelError::ContextOverflow(_)), "{error}");
    assert!(whole(200, &counted(4_096)).await.is_ok());

    let stub = StubServer::start(vec![lines_of(counted(4_097))]).await;
    let mut stream = client(&stub).chat_stream(hi()).await.unwrap();
    let mut input = 0;
    let mut failure = None;
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        match event {
            Ok(StreamEvent::Usage(usage)) => input = usage.input_tokens,
            Ok(_) => {}
            Err(error) => failure = Some(error),
        }
    }
    assert!(matches!(failure, Some(ModelError::ContextOverflow(_))));
    // The server spent the tokens.
    assert_eq!(input, 4_097);
}

#[tokio::test]
async fn the_window_a_request_asks_for_is_the_one_that_bounds_it() {
    let stub = StubServer::start(vec![body(200, &counted(3_000))]).await;
    let mut request = hi();
    request.context_window = Some(2_048);
    let error = client(&stub).chat(request).await.unwrap_err();
    assert!(matches!(error, ModelError::ContextOverflow(_)), "{error}");
}

/// Found only after the server answered, so the agent does not try again.
#[tokio::test]
async fn an_agent_ends_a_run_whose_reply_was_past_the_window() {
    for (policy, finish) in [
        (
            Some(ContextPolicy::new(ContextBudget::new(4_096, 512))),
            FinishReason::ContextWindowExceeded,
        ),
        (None, FinishReason::Error),
    ] {
        let stub = StubServer::start(vec![lines_of(counted(4_097))]).await;
        let mut builder =
            Agent::builder("helper", std::sync::Arc::new(client(&stub))).instructions("Be brief.");
        if let Some(policy) = policy {
            builder = builder.context_policy(policy);
        }

        let agent = builder.build().unwrap();
        let response = agent.run("hi", Context::new()).await.unwrap();

        assert_eq!(response.finish_reason, finish);
        assert_eq!(response.usage.input_tokens, 4_097);
        assert_eq!(stub.requests().len(), 1);
    }
}
