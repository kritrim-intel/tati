//! Core types tour: messages, a tiny `ChatModel`, streaming events and error classification.
//!
//! Run with `cargo run --example core_types`. No server or environment variables needed.

use std::future::poll_fn;

use async_trait::async_trait;
use tati::{
    error::ModelError,
    message::{Message, ToolCall, Usage},
    model::{ChatModel, ChatRequest, ChatResponse, FinishReason, StreamAccumulator, StreamEvent},
};

/// A model that always asks for the `add` tool.
struct ToolCaller;

#[async_trait]
impl ChatModel for ToolCaller {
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
        let call = ToolCall::new("call_1", "add", serde_json::json!({"a": 2, "b": 3}));
        Ok(ChatResponse {
            message: Message::assistant_with_tools("", vec![call]),
            usage: Usage {
                input_tokens: 12,
                output_tokens: 8,
                cached_tokens: 0,
            },
            model: "demo".into(),
            finish_reason: FinishReason::ToolUse,
            timing: None,
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let model: Box<dyn ChatModel> = Box::new(ToolCaller);
    let request = ChatRequest::new(vec![Message::system("Use tools."), Message::user("2 + 3?")]);

    // Streaming: print each event, then rebuild the full reply.
    let mut stream = model.chat_stream(request).await?;
    let mut acc = StreamAccumulator::new();
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        let event: StreamEvent = event?;
        println!("{event:?}");
        acc.push(&event);
    }
    let response = acc.finish()?;
    println!("tool calls: {:?}", response.message.tool_calls());
    println!("finish: {}", response.finish_reason);

    // Messages serialize with a lowercase role tag.
    println!(
        "{}",
        serde_json::to_string(&Message::tool("call_1", "add", "5")).unwrap_or_default()
    );

    // Error classification from a real llama-server error body.
    let body = r#"{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error"}}"#;
    println!("{}", ModelError::from_http(400, body, None));
    Ok(())
}
