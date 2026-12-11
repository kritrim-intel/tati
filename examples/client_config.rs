//! Configure a client once at init and use it directly, with no agent: defaults, a
//! per-request override, and streaming.
//!
//! Run with `TATI_MODEL=<model> cargo run --example client_config`. Optional variables:
//! `TATI_BACKEND` (`ollama`, the default, or `llama-server`), `TATI_BASE_URL`, `TATI_API_KEY`.
//! `top_k` is set for llama-server only; tati refuses it for Ollama, which ignores it.

use std::future::poll_fn;
use std::time::Duration;

use tati::{
    message::Message,
    model::{
        BlockDelta, ChatModel, ChatRequest, GenerationOptions, ModelCapabilities,
        OpenAiCompatClient, StreamEvent, Thinking, ToolCallMode,
    },
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(model) = std::env::var("TATI_MODEL") else {
        eprintln!("set TATI_MODEL to a model your server has, for example TATI_MODEL=qwen3.5:4b");
        return Ok(());
    };

    // The preset picks the default URL and the provider dialect (how thinking is spelled).
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(&model),
        _ => OpenAiCompatClient::ollama(&model),
    };
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }

    // Everything set here applies to every request this client sends.
    let client = builder
        .api_key_env("TATI_API_KEY")
        .timeout(Duration::from_secs(120))
        .tool_call_mode(ToolCallMode::Native)
        .capabilities(ModelCapabilities::default())
        .default_options(GenerationOptions {
            temperature: Some(0.7),
            top_p: Some(0.8),
            top_k: matches!(std::env::var("TATI_BACKEND").as_deref(), Ok("llama-server"))
                .then_some(20),
            presence_penalty: Some(1.5),
            max_tokens: Some(1024),
            thinking: Some(Thinking::Off),
            ..Default::default()
        })
        .build()?;
    println!("talking to {} ({})", client.base_url(), client.model());

    let ask = || ChatRequest::new(vec![Message::user("What is 17 * 3? Give the number.")]);

    // 1. Plain request: the client's defaults apply.
    let reply = client.chat(ask()).await?;
    println!("defaults:   {:?}", reply.message.content());

    // 2. A request sets only what it changes; the rest still comes from the client.
    let override_thinking = ask().with_options(GenerationOptions {
        thinking: Some(Thinking::On),
        ..Default::default()
    });
    let reply = client.chat(override_thinking.clone()).await?;
    let reasoning = match &reply.message {
        Message::Assistant { reasoning, .. } => reasoning.as_deref().map_or(0, str::len),
        _ => 0,
    };
    println!(
        "thinking on: {:?} ({reasoning} reasoning chars)",
        reply.message.content()
    );

    // The request as the client will send it, with the defaults merged in.
    let sent = client.wire_request(&override_thinking)?;
    println!(
        "merged options: temperature {:?}, top_k {:?}, thinking {:?}",
        sent.options.temperature, sent.options.top_k, sent.options.thinking
    );

    // 3. Streaming uses the same defaults.
    print!("stream:     ");
    let mut stream = client.chat_stream(ask()).await?;
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        if let StreamEvent::ContentDelta {
            delta: BlockDelta::Text(text),
            ..
        } = event?
        {
            print!("{text}");
        }
    }
    println!();
    Ok(())
}
