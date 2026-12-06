//! MockModel tour: script a tool-calling turn and a final answer, then inspect the requests.
//!
//! Run with `cargo run --example mock_model`. No server or environment variables needed.

use tati::{
    error::ModelError,
    message::{Message, ToolCall, Usage},
    model::{ChatModel, ChatRequest},
    testing::{MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), ModelError> {
    let call = ToolCall::new("call_1", "add", serde_json::json!({"a": 2, "b": 3}));
    let model = MockModel::new([
        Turn::tool_calls(vec![call]).with_reasoning("I should add the numbers."),
        Turn::text("2 + 3 = 5").with_usage(Usage {
            input_tokens: 20,
            output_tokens: 6,
            cached_tokens: 0,
        }),
        Turn::error(ModelError::Transport("connection reset".into())),
    ]);

    let first = model
        .chat(ChatRequest::new(vec![Message::user("2 + 3?")]))
        .await?;
    println!(
        "turn 1: {:?} ({})",
        first.message.tool_calls(),
        first.finish_reason
    );

    let second = model
        .chat(ChatRequest::new(vec![
            Message::user("2 + 3?"),
            first.message,
            Message::tool("call_1", "add", "5"),
        ]))
        .await?;
    println!(
        "turn 2: {} ({})",
        second.message.content(),
        second.finish_reason
    );

    let failed = model.chat(ChatRequest::default()).await;
    println!("turn 3: {failed:?}");

    println!("requests recorded: {}", model.call_count());
    Ok(())
}
