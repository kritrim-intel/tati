//! Opt-in live checks of the configured context window, part of the qualification run
//! (`docs/guide/6-quality/03-qualification.md`). Set `TATI_LIVE_LLAMA_SERVER_MODEL` or `TATI_LIVE_OLLAMA_MODEL`
//! (each with an optional `_URL`); the server must serve the window specified by `TATI_CTX`.

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, Context, ContextBudget, ContextPolicy};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{
    ChatModel, FinishReason, GenerationOptions, OpenAiCompatBuilder, OpenAiCompatClient, Thinking,
};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

fn context_budget() -> ContextBudget {
    fn setting(name: &str, default: usize) -> usize {
        match std::env::var(name) {
            Ok(value) => value
                .parse()
                .unwrap_or_else(|_| panic!("invalid {name}: {value}")),
            Err(std::env::VarError::NotPresent) => default,
            Err(error) => panic!("invalid {name}: {error}"),
        }
    }
    let window = setting("TATI_CTX", 32_768);
    let reserve = setting("TATI_RESERVE", 4_096);
    assert!(reserve >= 256 && reserve < window);
    let budget = ContextBudget::new(window, reserve)
        .with_protocol_overhead(ContextBudget::default().protocol_overhead());
    assert!(budget.available() > 0, "window leaves no input budget");
    budget
}

struct Lookup;

#[async_trait]
impl Tool for Lookup {
    fn name(&self) -> &str {
        "lookup_order"
    }
    fn description(&self) -> &str {
        "Look up an order by its id and return its status, items and shipping address."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object",
               "properties": {"order_id": {"type": "string"},
                              "include_items": {"type": "boolean"}},
               "required": ["order_id"]})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("shipped"))
    }
}

fn client(
    model_var: &str,
    url_var: &str,
    preset: fn(&str) -> OpenAiCompatBuilder,
) -> Option<Arc<dyn ChatModel>> {
    let model = std::env::var(model_var).ok().filter(|m| !m.is_empty())?;
    common::assert_only_live_backend(model_var);
    let mut builder = preset(&model).default_options(GenerationOptions {
        max_tokens: Some(256),
        temperature: Some(0.0),
        seed: Some(0),
        thinking: Some(Thinking::Off),
        ..Default::default()
    });
    if let Ok(url) = std::env::var(url_var)
        && !url.is_empty()
    {
        builder = builder.base_url(url);
    }
    Some(Arc::new(
        builder.timeout(Duration::from_secs(600)).build().unwrap(),
    ))
}

fn llama_server() -> Option<Arc<dyn ChatModel>> {
    client(
        "TATI_LIVE_LLAMA_SERVER_MODEL",
        "TATI_LIVE_LLAMA_SERVER_URL",
        OpenAiCompatClient::llama_server,
    )
}

fn ollama() -> Option<Arc<dyn ChatModel>> {
    client(
        "TATI_LIVE_OLLAMA_MODEL",
        "TATI_LIVE_OLLAMA_URL",
        OpenAiCompatClient::ollama,
    )
}

/// `turns` exchanges of log-like text, which costs more tokens per character than prose.
fn history(turns: usize) -> Context {
    let mut messages = Vec::new();
    for i in 0..turns {
        let row = format!("order A-{i:05} total 1{i:03}.50 EUR status=shipped; ");
        messages.push(Message::user(format!("Record: {}", row.repeat(12))));
        messages.push(Message::assistant(format!("Noted record {i}.")));
    }
    Context::with_messages(messages)
}

/// Far more history than fits: the policy must trim it to a request the server accepts whole.
async fn near_limit(model: Arc<dyn ChatModel>, label: &str) {
    let budget = context_budget();
    let input_budget = (budget.context_window() - budget.generation_reserve()) as u64;
    let response = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(Lookup)
        .context_policy(ContextPolicy::new(budget))
        .build()
        .unwrap()
        .run("Reply with the single word: ready.", history(600))
        .await
        .unwrap();
    println!(
        "{label} near limit: finish={:?} input_tokens={} budget={} error={:?}",
        response.finish_reason, response.usage.input_tokens, input_budget, response.error
    );
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert!(
        response.text().trim().eq_ignore_ascii_case("ready"),
        "{response:?}"
    );
    assert!(response.usage.input_tokens <= input_budget);
    assert!(
        response.usage.input_tokens > input_budget / 2,
        "not near the limit"
    );
}

/// Without a policy the oversized request reaches the server.
async fn overflow(model: Arc<dyn ChatModel>, label: &str) -> (Option<ModelError>, u64) {
    // Each exchange costs about 295 Qwen3.5 tokens. A few times the window is
    // enough to trigger overflow and keeps Ollama's template fitting work bounded.
    let turns = context_budget().context_window().div_ceil(128);
    let response = Agent::builder("helper", model)
        .instructions("Be brief.")
        .build()
        .unwrap()
        .run("Reply with the single word: ready.", history(turns))
        .await
        .unwrap();
    println!(
        "{label} overflow: finish={:?} input_tokens={} error={:?}",
        response.finish_reason, response.usage.input_tokens, response.error
    );
    (response.error, response.usage.input_tokens)
}

#[tokio::test]
async fn live_llama_server_near_limit() {
    if let Some(model) = llama_server() {
        near_limit(model, "llama-server").await;
    }
}

#[tokio::test]
async fn live_llama_server_overflow() {
    let Some(model) = llama_server() else {
        return;
    };
    let (error, _) = overflow(model, "llama-server").await;
    assert!(
        matches!(error, Some(ModelError::ContextOverflow(_))),
        "{error:?}"
    );
}

#[tokio::test]
async fn live_ollama_near_limit() {
    if let Some(model) = ollama() {
        near_limit(model, "ollama").await;
    }
}

#[tokio::test]
async fn live_ollama_overflow() {
    let Some(model) = ollama() else {
        return;
    };
    // Ollama may truncate instead of refusing, so either is accepted; the line printed by
    // `overflow` says which.
    let (error, input_tokens) = overflow(model, "ollama").await;
    assert!(
        matches!(error, Some(ModelError::ContextOverflow(_)))
            || (error.is_none()
                && (1..=context_budget().context_window() as u64).contains(&input_tokens)),
        "{error:?} {input_tokens}"
    );
}
