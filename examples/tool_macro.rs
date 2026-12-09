//! `#[tool]`: a tool from a plain async function.
//!
//! Run with `cargo run --example tool_macro --features macros`. A scripted `MockModel` calls the
//! tools, so no server is needed. With `TATI_MODEL=qwen3.5:9b` (a local Ollama; `TATI_BACKEND` and
//! `TATI_BASE_URL` as in `small_model_eval`) a real model chooses the calls. Pass `--help` for this text.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::ToolCall;
use tati::model::{ChatModel, OpenAiCompatClient};
use tati::testing::{MockModel, Turn};
use tati::tool;
use tati::tool::{Tool, ToolContext, ToolError};

/// Add two whole numbers and return the sum.
#[tool]
async fn add(
    /// The first number.
    a: i64,
    /// The second number.
    b: i64,
) -> i64 {
    a + b
}

/// Current weather of a city.
///
/// # Notes
///
/// A heading ends the description the model sees, so this stays in the source only.
#[tool]
async fn get_weather(
    /// The city, for example Oslo.
    city: String,
    /// `celsius` (the default) or `fahrenheit`.
    unit: Option<String>,
    #[tool(context)] ctx: &ToolContext,
) -> Result<String, ToolError> {
    if city.trim().is_empty() {
        return Err(ToolError::msg("give a city"));
    }
    let unit = unit.unwrap_or_else(|| "celsius".into());
    Ok(format!("{city}: 7 degrees {unit} (call {})", ctx.call_id))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|a| a == "--help" || a == "-h") {
        println!(
            "{}",
            include_str!("tool_macro.rs")
                .lines()
                .take(6)
                .collect::<Vec<_>>()
                .join("\n")
        );
        return Ok(());
    }

    // What the model is told about `get_weather`, taken from the function and its doc comments.
    let weather = GetWeather;
    println!("{}: {}", weather.name(), weather.description());
    println!("{}\n", serde_json::to_string_pretty(&weather.parameters())?);

    let model: Arc<dyn ChatModel> = match std::env::var("TATI_MODEL") {
        Ok(name) => {
            let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
                Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
                _ => OpenAiCompatClient::ollama(&name),
            }
            .api_key_env("TATI_API_KEY");
            if let Ok(url) = std::env::var("TATI_BASE_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        Err(_) => Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new("1", "add", json!({"a": 17, "b": 25}))]),
            Turn::tool_calls(vec![ToolCall::new(
                "2",
                "get_weather",
                json!({"city": "Oslo"}),
            )]),
            Turn::text("17 + 25 is 42, and Oslo is mild."),
        ])),
    };
    let agent = Agent::builder("helper", model)
        .instructions("Answer briefly.")
        .tool(Add)
        .tool(GetWeather)
        .build()?;
    let response = agent
        .run("Add 17 and 25, then the weather in Oslo.", Context::new())
        .await?;
    for message in &response.context.messages {
        println!("{message:?}");
    }
    println!("\n{}", response.text());
    Ok(())
}
