//! Sanitized SSE fixtures captured from real Ollama and llama-server streams
//! (synthetic prompts only; see `docs/guide/6-quality/03-qualification.md` for the
//! capture commands). Offline: fixtures are replayed through a stub server, so
//! these tests prove the client accumulates both backends' wire shapes —
//! fragmented tool arguments, reasoning deltas, late usage after the finish
//! chunk — and that an agent never dispatches from an incomplete stream.

mod common;

use std::future::poll_fn;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::message::Message;
use tati::model::{
    ChatModel, ChatRequest, ChatResponse, FinishReason, OpenAiCompatClient, StreamAccumulator,
};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

use common::{StubReply, StubServer, chunk};

const OLLAMA_TOOL_CALL: &str = include_str!("fixtures/streaming/ollama-tool-call.sse");
const OLLAMA_TWO_TOOLS: &str = include_str!("fixtures/streaming/ollama-two-tools.sse");
const OLLAMA_TEXT: &str = include_str!("fixtures/streaming/ollama-text.sse");
const OLLAMA_TRUNCATED: &str = include_str!("fixtures/streaming/ollama-truncated.sse");
const LLAMA_TOOL_CALL: &str = include_str!("fixtures/streaming/llama-server-tool-call.sse");
const LLAMA_TWO_TOOLS: &str = include_str!("fixtures/streaming/llama-server-two-tools.sse");
const LLAMA_TEXT: &str = include_str!("fixtures/streaming/llama-server-text.sse");
const LLAMA_TRUNCATED: &str = include_str!("fixtures/streaming/llama-server-truncated.sse");

async fn accumulate(body: &str) -> ChatResponse {
    let stub = StubServer::start(vec![StubReply::sse_raw(vec![body.as_bytes().to_vec()])]).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .build()
        .unwrap();
    let mut stream = client
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap();
    let mut acc = StreamAccumulator::new();
    while let Some(item) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        acc.push(&item.unwrap());
    }
    acc.finish().unwrap()
}

fn only_tool_call(response: &ChatResponse) -> (String, Value) {
    let calls = response.message.tool_calls();
    assert_eq!(calls.len(), 1, "{response:?}");
    (calls[0].name.clone(), calls[0].arguments.clone())
}

#[tokio::test]
async fn captured_tool_call_fixtures_accumulate_to_one_add_call() {
    for body in [OLLAMA_TOOL_CALL, LLAMA_TOOL_CALL] {
        let response = accumulate(body).await;
        assert_eq!(
            response.finish_reason,
            FinishReason::ToolUse,
            "{response:?}"
        );
        assert_eq!(
            only_tool_call(&response),
            ("add".into(), json!({"a": 17, "b": 25}))
        );
        // Usage arrives in a chunk after the finish chunk on both backends.
        assert!(response.usage.input_tokens > 0, "{response:?}");
        assert!(response.usage.output_tokens > 0, "{response:?}");
        // Thinking was on during capture: reasoning stays out of the content.
        let Message::Assistant {
            content, reasoning, ..
        } = &response.message
        else {
            panic!("assistant expected");
        };
        assert!(content.is_empty(), "{content:?}");
        assert!(
            reasoning.as_ref().is_some_and(|r| !r.is_empty()),
            "{response:?}"
        );
    }
}

#[tokio::test]
async fn captured_two_tool_fixtures_start_with_add() {
    for body in [OLLAMA_TWO_TOOLS, LLAMA_TWO_TOOLS] {
        let response = accumulate(body).await;
        assert_eq!(
            response.finish_reason,
            FinishReason::ToolUse,
            "{response:?}"
        );
        assert_eq!(
            only_tool_call(&response),
            ("add".into(), json!({"a": 3, "b": 4}))
        );
    }
}

#[tokio::test]
async fn captured_text_fixtures_keep_reasoning_out_of_content() {
    for body in [OLLAMA_TEXT, LLAMA_TEXT] {
        let response = accumulate(body).await;
        assert_eq!(
            response.finish_reason,
            FinishReason::EndTurn,
            "{response:?}"
        );
        assert!(response.message.tool_calls().is_empty(), "{response:?}");
        let Message::Assistant {
            content, reasoning, ..
        } = &response.message
        else {
            panic!("assistant expected");
        };
        assert!(!content.is_empty(), "{response:?}");
        let reasoning = reasoning.as_ref().expect("captured thinking");
        assert!(
            !reasoning.is_empty() && reasoning != content,
            "{response:?}"
        );
        assert!(response.usage.output_tokens > 0, "{response:?}");
    }
}

#[tokio::test]
async fn captured_truncated_fixtures_end_at_max_tokens_without_tool_calls() {
    for body in [OLLAMA_TRUNCATED, LLAMA_TRUNCATED] {
        let response = accumulate(body).await;
        assert_eq!(
            response.finish_reason,
            FinishReason::MaxTokens,
            "{response:?}"
        );
        assert!(response.message.tool_calls().is_empty(), "{response:?}");
    }
}

#[tokio::test]
async fn a_fixture_split_mid_line_across_packets_still_accumulates() {
    // llama-server fragments tool arguments across many chunks; splitting the
    // raw bytes inside a line exercises the SSE decoder's carry-over.
    let bytes = LLAMA_TOOL_CALL.as_bytes();
    let stub = StubServer::start(vec![StubReply::sse_raw(vec![
        bytes[..1000].to_vec(),
        bytes[1000..].to_vec(),
    ])])
    .await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .build()
        .unwrap();
    let mut stream = client
        .chat_stream(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap();
    let mut acc = StreamAccumulator::new();
    while let Some(item) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        acc.push(&item.unwrap());
    }
    let response = acc.finish().unwrap();
    assert_eq!(
        only_tool_call(&response),
        ("add".into(), json!({"a": 17, "b": 25}))
    );
}

/// Every executed `add` call's arguments, in order.
#[derive(Clone, Default)]
struct AddSpy {
    calls: Arc<Mutex<Vec<Value>>>,
}

#[async_trait]
impl Tool for AddSpy {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers a and b."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let total = args["a"].as_i64().unwrap_or(0) + args["b"].as_i64().unwrap_or(0);
        self.calls.lock().unwrap().push(args);
        Ok(ToolOutput::new(total.to_string()))
    }
}

fn agent_for(stub: &StubServer, spy: AddSpy) -> Agent {
    let client = OpenAiCompatClient::builder(&stub.base_url(), "test-model")
        .build()
        .unwrap();
    Agent::builder("fixtures", Arc::new(client))
        .instructions("Use the add tool for arithmetic.")
        .tool(spy)
        .build()
        .unwrap()
}

#[tokio::test]
async fn a_complete_captured_stream_dispatches_its_tool_call_once() {
    let spy = AddSpy::default();
    let stub = StubServer::start(vec![
        StubReply::sse_raw(vec![OLLAMA_TOOL_CALL.as_bytes().to_vec()]),
        StubReply::sse(vec![chunk("m", json!({"content": "42"}), Some("stop"))]),
    ])
    .await;
    let response = agent_for(&stub, spy.clone())
        .run("What is 17 + 25? Use the add tool.", Context::new())
        .await
        .unwrap();

    assert_eq!(
        spy.calls.lock().unwrap().clone(),
        [json!({"a": 17, "b": 25})]
    );
    assert_eq!(
        response.finish_reason,
        FinishReason::EndTurn,
        "{response:?}"
    );
    assert_eq!(response.text(), "42");
}

/// The captured events up to (but excluding) the chunk carrying the finish
/// reason, with no `[DONE]`: the stream simply ends mid-reply.
fn cut_before_finish(body: &str) -> String {
    let mut kept = String::new();
    for block in body.split("\n\n") {
        if block.contains("\"finish_reason\": \"tool_calls\"")
            || block.contains("\"finish_reason\":\"tool_calls\"")
            || block.contains("[DONE]")
        {
            break;
        }
        if !block.is_empty() {
            kept.push_str(block);
            kept.push_str("\n\n");
        }
    }
    kept
}

#[tokio::test]
async fn a_stream_cut_before_its_finish_chunk_dispatches_nothing() {
    let spy = AddSpy::default();
    let stub = StubServer::start(vec![StubReply::sse_raw(vec![
        cut_before_finish(OLLAMA_TOOL_CALL).into_bytes(),
    ])])
    .await;
    let response = agent_for(&stub, spy.clone())
        .run("What is 17 + 25? Use the add tool.", Context::new())
        .await
        .unwrap();

    assert!(spy.calls.lock().unwrap().is_empty());
    assert!(response.error.is_some(), "{response:?}");
    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(
        response.context.messages,
        [Message::user("What is 17 + 25? Use the add tool.")]
    );
}
