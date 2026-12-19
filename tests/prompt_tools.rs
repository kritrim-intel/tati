//! Seam: `Agent::run` / `run_stream` (and the client) in `ToolCallMode::PromptJson`
//! against the stub OpenAI-compatible server. The stub models a server whose template has
//! no native tool support: tools travel in the prompt, calls come back as JSON text.

mod common;

use std::future::poll_fn;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, Context, RunLimits};
use tati::error::ModelError;
use tati::message::{Message, ToolCall};
use tati::model::{
    ChatModel, ChatRequest, FinishReason, OpenAiCompatClient, Retry, StreamAccumulator,
    StreamEvent, ToolCallMode, ToolSpec,
};
use tati::runtime::ToolRepairPolicy;
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

use common::{StubReply, StubServer, chunk, completion};

fn client_for(stub: &StubServer) -> OpenAiCompatClient {
    OpenAiCompatClient::builder(&stub.base_url(), "m")
        .tool_call_mode(ToolCallMode::PromptJson)
        .build()
        .unwrap()
}

fn model_for(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(client_for(stub))
}

struct Add;

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let a = args["a"].as_i64().unwrap_or(0);
        let b = args["b"].as_i64().unwrap_or(0);
        Ok(ToolOutput::new((a + b).to_string()))
    }
}

fn add_agent(stub: &StubServer) -> Agent {
    Agent::builder("helper", model_for(stub))
        .instructions("Be brief.")
        .tool(Add)
        .build()
        .unwrap()
}

/// A streamed text reply (the agent always streams).
fn sse_text(text: &str, finish: &str) -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": text}), None),
        chunk("m", json!({}), Some(finish)),
        json!({"model": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
    ])
}

/// A streamed text reply cut into small pieces, to prove the envelope is buffered.
fn sse_pieces(text: &str) -> StubReply {
    let chars: Vec<char> = text.chars().collect();
    let mut events: Vec<Value> = chars
        .chunks(7)
        .map(|c| chunk("m", json!({"content": c.iter().collect::<String>()}), None))
        .collect();
    events.push(chunk("m", json!({}), Some("stop")));
    events.push(json!({"model": "m", "choices": [],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 2}}));
    StubReply::sse(events)
}

fn json_text(text: &str, finish: &str) -> StubReply {
    StubReply::json(completion("m", text, finish, (10, 2)))
}

// ---------------------------------------------------------------- the loop

#[tokio::test]
async fn a_text_envelope_call_runs_the_tool_and_the_result_goes_back_as_an_ordinary_message() {
    let stub = StubServer::start(vec![
        sse_text(
            r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}"#,
            "stop",
        ),
        sse_text(r#"{"answer":"The sum is 5."}"#, "stop"),
    ])
    .await;

    let response = add_agent(&stub)
        .run("add 2 and 3", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "The sum is 5.");
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.iterations, 2);

    // Canonical history keeps real ToolCalls and Tool results with a stable id.
    let history = &response.context.messages;
    assert_eq!(
        history[1].tool_calls(),
        &[ToolCall::new("call_0", "add", json!({"a": 2, "b": 3}))]
    );
    assert_eq!(
        history[2],
        Message::tool("call_0", "add", "5"),
        "the tool ran with the decoded arguments"
    );

    let reqs = stub.requests();
    // First request: no native tools, protocol and tool schema in the system prompt.
    let first = &reqs[0].body;
    assert!(first.get("tools").is_none(), "no native tools field");
    let system = first["messages"][0]["content"].as_str().unwrap();
    assert!(system.starts_with("Be brief."));
    assert!(system.contains("tool_calls"));
    assert!(system.contains("answer"));
    assert!(system.contains("add"));
    assert!(system.contains("Add two integers."));
    assert!(system.contains("\"required\""));

    // Second request: history projected into plain roles only.
    let second = &reqs[1].body;
    assert!(second.get("tools").is_none());
    let messages = second["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 4);
    assert_eq!(
        messages[1],
        json!({"role": "user", "content": "add 2 and 3"})
    );
    assert_eq!(messages[2]["role"], "assistant");
    assert!(messages[2].get("tool_calls").is_none());
    let echoed: Value = serde_json::from_str(messages[2]["content"].as_str().unwrap()).unwrap();
    assert_eq!(
        echoed,
        json!({"tool_calls": [{"name": "add", "arguments": {"a": 2, "b": 3}}]})
    );
    assert_eq!(messages[3]["role"], "user");
    let result = messages[3]["content"].as_str().unwrap();
    assert!(result.contains("call_0") && result.contains("add") && result.contains('5'));
}

#[tokio::test]
async fn multi_turn_history_is_projected_with_parallel_results_merged_into_one_user_message() {
    let stub = StubServer::start(vec![
        sse_text(
            r#"{"tool_calls":[{"name":"add","arguments":{"a":1,"b":1}},{"name":"add","arguments":{"a":2,"b":2}}]}"#,
            "stop",
        ),
        sse_text(
            r#"{"tool_calls":[{"name":"add","arguments":{"a":10,"b":5}}]}"#,
            "stop",
        ),
        sse_text(r#"{"answer":"done"}"#, "stop"),
    ])
    .await;

    let response = add_agent(&stub).run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "done");
    let history = &response.context.messages;
    assert_eq!(
        history[1]
            .tool_calls()
            .iter()
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>(),
        vec!["call_0", "call_1"]
    );

    let third = stub.requests()[2].body["messages"].clone();
    let roles: Vec<&str> = third
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(
        roles,
        vec!["system", "user", "assistant", "user", "assistant", "user"],
        "strict alternation: two parallel results share one user message"
    );
    let merged = third[3]["content"].as_str().unwrap();
    assert!(merged.contains("call_0") && merged.contains("call_1"));
    assert!(merged.contains('2') && merged.contains('4'));
}

#[tokio::test]
async fn a_failed_tool_call_is_projected_as_an_error_the_model_can_read() {
    let stub = StubServer::start(vec![
        sse_text(r#"{"tool_calls":[{"name":"nope","arguments":{}}]}"#, "stop"),
        sse_text(r#"{"answer":"sorry"}"#, "stop"),
    ])
    .await;

    let response = add_agent(&stub).run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "sorry");
    let second = &stub.requests()[1].body["messages"];
    let result = second[3]["content"].as_str().unwrap().to_lowercase();
    assert!(result.contains("error") && result.contains("nope"));
}

#[tokio::test]
async fn an_envelope_split_over_many_stream_chunks_is_buffered_until_complete() {
    let stub = StubServer::start(vec![
        sse_pieces(r#"{"tool_calls":[{"name":"add","arguments":{"a":4,"b":5}}]}"#),
        sse_text(r#"{"answer":"9"}"#, "stop"),
    ])
    .await;

    let mut stream = add_agent(&stub).run_stream("go", Context::new());
    let mut raw_text_events = 0;
    let mut done = None;
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::Model(StreamEvent::ContentDelta {
                delta: tati::model::BlockDelta::Text(_),
                ..
            }) => raw_text_events += 1,
            AgentEvent::Done(r) => done = Some(*r),
            _ => {}
        }
    }
    let response = done.unwrap();
    assert_eq!(response.text(), "9");
    assert_eq!(
        response.context.messages[2],
        Message::tool("call_0", "add", "9")
    );
    // The envelope never leaks as text deltas; only the final answer is replayed.
    assert_eq!(raw_text_events, 1);
}

#[tokio::test]
async fn code_fences_around_the_envelope_are_tolerated() {
    let stub = StubServer::start(vec![
        sse_text(
            "```json\n{\"tool_calls\":[{\"name\":\"add\",\"arguments\":{\"a\":1,\"b\":2}}]}\n```",
            "stop",
        ),
        sse_text(r#"{"answer":"3"}"#, "stop"),
    ])
    .await;

    let response = add_agent(&stub).run("go", Context::new()).await.unwrap();
    assert_eq!(response.text(), "3");
    assert_eq!(
        response.context.messages[2],
        Message::tool("call_0", "add", "3")
    );
}

// ---------------------------------------------------------------- tool-free turns

#[tokio::test]
async fn a_tool_free_final_turn_gets_no_protocol_and_its_reply_is_plain_text() {
    let stub = StubServer::start(vec![
        sse_text(
            r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}"#,
            "stop",
        ),
        sse_text("The answer is 5.", "stop"),
    ])
    .await;
    let agent = Agent::builder("helper", model_for(&stub))
        .instructions("Be brief.")
        .tool(Add)
        .max_iterations(2)
        .finalize_on_exhaustion(true)
        .build()
        .unwrap();

    let response = agent.run("add", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::IterationLimit);
    assert_eq!(response.text(), "The answer is 5.");
    let last = &stub.requests()[1].body;
    assert!(last.get("tools").is_none());
    assert_eq!(
        last["messages"][0],
        json!({"role": "system", "content": "Be brief."}),
        "no envelope instructions on a tool-free turn"
    );
    // The earlier call and result are still visible, as ordinary messages.
    let rest: Vec<&str> = last["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(rest, vec!["system", "user", "assistant", "user"]);
    let call_line = last["messages"][2]["content"].as_str().unwrap();
    assert!(call_line.contains("add") && !call_line.contains("tool_calls"));
}

#[tokio::test]
async fn a_request_without_tools_and_without_history_passes_through_untouched() {
    let stub = StubServer::start(vec![json_text("hello", "stop")]).await;
    let client = client_for(&stub);

    let reply = client
        .chat(ChatRequest::new(vec![
            Message::system("sys"),
            Message::user("hi"),
        ]))
        .await
        .unwrap();

    assert_eq!(reply.message.content(), "hello");
    assert_eq!(
        stub.requests()[0].body["messages"],
        json!([{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}])
    );
}

// ---------------------------------------------------------------- parity

fn request_with_tool() -> ChatRequest {
    ChatRequest::new(vec![Message::user("add")]).with_tools(vec![ToolSpec {
        name: "add".into(),
        description: "Add".into(),
        parameters: json!({"type": "object"}),
    }])
}

async fn streamed(client: &OpenAiCompatClient, request: ChatRequest) -> tati::model::ChatResponse {
    let mut stream = client.chat_stream(request).await.unwrap();
    let mut acc = StreamAccumulator::new();
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        acc.push(&event.unwrap());
    }
    acc.finish().unwrap()
}

#[tokio::test]
async fn stream_and_non_stream_decode_the_same_envelopes_identically() {
    let call = r#"{"tool_calls":[{"name":"add","arguments":{"a":1,"b":2}},{"name":"add","arguments":{"a":3,"b":4}}]}"#;
    let answer = r#"{"answer":"three"}"#;
    for text in [call, answer, "just prose"] {
        let plain = StubServer::start(vec![json_text(text, "stop")]).await;
        let sse = StubServer::start(vec![sse_pieces(text)]).await;

        let a = client_for(&plain).chat(request_with_tool()).await.unwrap();
        let b = streamed(&client_for(&sse), request_with_tool()).await;

        assert_eq!(a.message.tool_calls(), b.message.tool_calls(), "{text}");
        assert_eq!(a.message.content(), b.message.content(), "{text}");
        assert_eq!(a.finish_reason, b.finish_reason, "{text}");
    }

    let stub = StubServer::start(vec![json_text(call, "stop")]).await;
    let reply = client_for(&stub).chat(request_with_tool()).await.unwrap();
    assert_eq!(reply.finish_reason, FinishReason::ToolUse);
    assert_eq!(reply.message.content(), "");
    assert_eq!(
        reply
            .message
            .tool_calls()
            .iter()
            .map(|c| c.id.as_str())
            .collect::<Vec<_>>(),
        vec!["call_0", "call_1"]
    );
}

// ---------------------------------------------------------------- malformed envelopes

#[tokio::test]
async fn plain_prose_without_an_envelope_is_a_plain_answer() {
    let stub = StubServer::start(vec![json_text("It is 5.", "stop")]).await;
    let reply = client_for(&stub).chat(request_with_tool()).await.unwrap();
    assert_eq!(reply.message.content(), "It is 5.");
    assert!(reply.message.tool_calls().is_empty());
    assert_eq!(reply.finish_reason, FinishReason::EndTurn);
}

#[tokio::test]
async fn a_malformed_envelope_is_a_decode_error_and_dispatches_nothing() {
    for bad in [
        r#"{"tool_calls":[{"name":"add","arguments":{"a":1"#,
        r#"{"foo":1}"#,
        r#"{"tool_calls":[{"arguments":{}}]}"#,
    ] {
        let stub = StubServer::start(vec![json_text(bad, "stop")]).await;
        let err = client_for(&stub)
            .chat(request_with_tool())
            .await
            .unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidToolCall { .. }),
            "{bad}: {err:?}"
        );

        let stub = StubServer::start(vec![sse_text(bad, "stop")]).await;
        // The reply was charged for, so its usage comes first, then the error and nothing
        // the model generated.
        let mut stream = client_for(&stub)
            .chat_stream(request_with_tool())
            .await
            .unwrap();
        let first = poll_fn(|cx| stream.as_mut().poll_next(cx)).await;
        assert!(
            matches!(first, Some(Ok(StreamEvent::Usage(_)))),
            "{bad}: {first:?}"
        );
        let second = poll_fn(|cx| stream.as_mut().poll_next(cx)).await;
        let err = second.unwrap().unwrap_err();
        assert!(
            matches!(err, ModelError::InvalidToolCall { .. }),
            "{bad}: {err:?}"
        );
    }

    let stub = StubServer::start(vec![sse_text(r#"{"foo":1}"#, "stop")]).await;
    let response = add_agent(&stub).run("go", Context::new()).await.unwrap();
    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidToolCall { .. })
    ));
    assert_eq!(response.context.messages, vec![Message::user("go")]);
}

#[tokio::test]
async fn a_truncated_envelope_keeps_max_tokens_and_dispatches_nothing() {
    let cut = r#"{"tool_calls":[{"name":"add","arguments":{"a":1"#;
    let stub = StubServer::start(vec![json_text(cut, "length")]).await;
    let reply = client_for(&stub).chat(request_with_tool()).await.unwrap();
    assert_eq!(reply.finish_reason, FinishReason::MaxTokens);
    assert!(reply.message.tool_calls().is_empty());

    let stub = StubServer::start(vec![sse_text(cut, "length")]).await;
    let response = add_agent(&stub).run("go", Context::new()).await.unwrap();
    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(response.error, None);
}

#[tokio::test]
async fn reasoning_text_is_never_parsed_as_a_prompt_json_envelope() {
    // Both backends stream thinking separately from content (`reasoning` on
    // Ollama, `reasoning_content` on llama-server). A fake envelope inside the
    // reasoning must not dispatch; only the content envelope is decoded.
    let stub = StubServer::start(vec![
        StubReply::sse(vec![
            chunk(
                "m",
                json!({"reasoning_content": r#"{"tool_calls":[{"name":"multiply","arguments":{"a":9,"b":9}}]}"#}),
                None,
            ),
            chunk(
                "m",
                json!({"content": r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}"#}),
                None,
            ),
            chunk("m", json!({}), Some("stop")),
            json!({"model": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
        ]),
        sse_text("5", "stop"),
    ])
    .await;
    let response = add_agent(&stub).run("go", Context::new()).await.unwrap();

    assert_eq!(
        response.finish_reason,
        FinishReason::EndTurn,
        "{response:?}"
    );
    assert_eq!(response.text(), "5");
    let names: Vec<&str> = response
        .context
        .messages
        .iter()
        .flat_map(Message::tool_calls)
        .map(|call| call.name.as_str())
        .collect();
    assert_eq!(names, ["add"]);
    let reasoning = response
        .context
        .messages
        .iter()
        .filter_map(|message| match message {
            Message::Assistant { reasoning, .. } => reasoning.as_deref(),
            _ => None,
        })
        .find(|r| r.contains("multiply"));
    assert!(reasoning.is_some(), "{:?}", response.context.messages);
}

// ---------------------------------------------------------------- review fixes

#[tokio::test]
async fn resuming_after_a_stop_tool_run_keeps_roles_alternating() {
    let stub = StubServer::start(vec![
        sse_text(
            r#"{"tool_calls":[{"name":"add","arguments":{"a":1,"b":1}}]}"#,
            "stop",
        ),
        sse_text(r#"{"answer":"ok"}"#, "stop"),
    ])
    .await;
    let agent = Agent::builder("helper", model_for(&stub))
        .instructions("Be brief.")
        .tool(Add)
        .stop_at_tools(["add"])
        .build()
        .unwrap();
    let first = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(first.iterations, 1);

    agent.run("and now?", first.context).await.unwrap();

    let messages = stub.requests()[1].body["messages"].clone();
    let roles: Vec<&str> = messages
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, vec!["system", "user", "assistant", "user"]);
    let last = messages[3]["content"].as_str().unwrap();
    assert!(last.contains("call_0") && last.contains("and now?"));
}

#[tokio::test]
async fn a_forced_tool_choice_is_refused_in_prompt_mode() {
    let stub = StubServer::start(vec![]).await;
    let client = client_for(&stub);
    let request = request_with_tool().with_tool_choice(tati::model::ToolChoice::Any);

    let err = client.chat(request).await.unwrap_err();

    assert!(matches!(err, ModelError::InvalidRequest(_)), "{err:?}");
    assert!(stub.requests().is_empty(), "nothing reaches the server");
}

#[tokio::test]
async fn a_response_format_cannot_be_combined_with_tools_in_prompt_mode() {
    let stub = StubServer::start(vec![json_text(r#"{"answer":"x"}"#, "stop")]).await;
    let client = client_for(&stub);
    let request = request_with_tool().with_response_format(tati::model::ResponseFormat::JsonObject);

    let err = client.chat(request.clone()).await.unwrap_err();
    assert!(matches!(err, ModelError::InvalidRequest(_)), "{err:?}");
    let err = client.chat_stream(request.clone()).await.err().unwrap();
    assert!(matches!(err, ModelError::InvalidRequest(_)), "{err:?}");
    assert!(stub.requests().is_empty(), "nothing reaches the server");

    // A tool-free turn may still constrain its output.
    let mut tool_free = request;
    tool_free.tools.clear();
    client.chat(tool_free).await.unwrap();
    assert_eq!(
        stub.requests()[0].body["response_format"],
        json!({"type": "json_object"})
    );
}

#[tokio::test]
async fn a_cut_off_inner_argument_string_keeps_max_tokens_and_dispatches_nothing() {
    let cut = r#"{"tool_calls":[{"name":"add","arguments":"{\"a\":1"}]}"#;
    let stub = StubServer::start(vec![json_text(cut, "length")]).await;
    let reply = client_for(&stub).chat(request_with_tool()).await.unwrap();
    assert_eq!(reply.finish_reason, FinishReason::MaxTokens);
    assert!(reply.message.tool_calls().is_empty());

    let stub = StubServer::start(vec![sse_text(cut, "length")]).await;
    let reply = streamed(&client_for(&stub), request_with_tool()).await;
    assert_eq!(reply.finish_reason, FinishReason::MaxTokens);
    assert!(reply.message.tool_calls().is_empty());
}

#[tokio::test]
async fn an_answer_sent_alongside_calls_stays_in_the_projected_history() {
    let stub = StubServer::start(vec![json_text(r#"{"answer":"ok"}"#, "stop")]).await;
    let history = vec![
        Message::user("go"),
        Message::assistant_with_tools(
            "Let me add.",
            vec![ToolCall::new("call_0", "add", json!({"a": 1, "b": 2}))],
        ),
        Message::tool("call_0", "add", "3"),
    ];
    let request = ChatRequest::new(history).with_tools(request_with_tool().tools);

    client_for(&stub).chat(request).await.unwrap();

    let sent = stub.requests()[0].body["messages"][2]["content"].clone();
    let echoed: Value = serde_json::from_str(sent.as_str().unwrap()).unwrap();
    assert_eq!(echoed["answer"], "Let me add.");
    assert_eq!(echoed["tool_calls"][0]["name"], "add");
}

#[tokio::test]
async fn replay_does_not_invent_a_model_name_or_usage_the_provider_omitted() {
    let envelope = r#"{"answer":"hi"}"#;
    let plain = StubServer::start(vec![StubReply::json(json!({
        "choices": [{"message": {"role": "assistant", "content": envelope},
                     "finish_reason": "stop"}]
    }))])
    .await;
    let sse = StubServer::start(vec![StubReply::sse(vec![
        json!({"choices": [{"index": 0, "delta": {"content": envelope}, "finish_reason": null}]}),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
    ])])
    .await;

    let a = client_for(&plain).chat(request_with_tool()).await.unwrap();
    let mut stream = client_for(&sse)
        .chat_stream(request_with_tool())
        .await
        .unwrap();
    let mut acc = StreamAccumulator::new();
    let mut events = Vec::new();
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        let event = event.unwrap();
        acc.push(&event);
        events.push(event);
    }
    let b = acc.finish().unwrap();

    assert_eq!(a.model, "m", "non-stream falls back to the requested model");
    assert_eq!(a, b);
    assert!(!events.iter().any(|e| matches!(e, StreamEvent::Usage(_))));
    assert!(!events.iter().any(|e| matches!(
        e,
        StreamEvent::MessageStart { model: Some(m) } if m.is_empty()
    )));
}

#[tokio::test]
async fn a_malformed_envelope_spends_against_the_token_limit() {
    // With and without the `Retry` wrapper, which holds a stream back until it has output.
    for wrapped in [false, true] {
        let stub = StubServer::start(vec![
            sse_text(r#"{"tool_calls": ["#, "stop"),
            sse_text(r#"{"answer":"never asked for"}"#, "stop"),
        ])
        .await;
        let model: Arc<dyn ChatModel> = if wrapped {
            Arc::new(Retry::new(model_for(&stub)))
        } else {
            model_for(&stub)
        };
        let agent = Agent::builder("helper", model)
            .instructions("Be brief.")
            .tool(Add)
            .tool_repair(ToolRepairPolicy::new(3))
            .limits(RunLimits::default().output_tokens(2))
            .build()
            .unwrap();

        let response = agent.run("add", Context::new()).await.unwrap();

        assert_eq!(response.finish_reason, FinishReason::TokenLimit);
        assert_eq!(response.usage.output_tokens, 2, "wrapped: {wrapped}");
    }
}
