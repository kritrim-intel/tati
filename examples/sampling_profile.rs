//! Set a Qwen-style sampling profile once on the client, then override thinking per request.
//!
//! Run with `TATI_MODEL=<model> cargo run --example sampling_profile`. Optional variables:
//! `TATI_BACKEND` (`ollama`, the default, or `llama-server`) and `TATI_BASE_URL`.
//! `top_k` is set for llama-server only; tati refuses it for Ollama, which ignores it.

use tati::{
    message::Message,
    model::{ChatModel, ChatRequest, GenerationOptions, OpenAiCompatClient, Thinking},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(model) = std::env::var("TATI_MODEL") else {
        eprintln!("set TATI_MODEL to a model your server has, for example TATI_MODEL=qwen3.5:4b");
        return Ok(());
    };
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(&model),
        _ => OpenAiCompatClient::ollama(&model),
    };
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    // The profile lives on the client; every request it sends uses it.
    let client = builder
        .default_options(GenerationOptions {
            temperature: Some(0.7),
            top_p: Some(0.8),
            top_k: matches!(std::env::var("TATI_BACKEND").as_deref(), Ok("llama-server"))
                .then_some(20),
            presence_penalty: Some(1.5),
            max_tokens: Some(1024),
            ..Default::default()
        })
        .build()?;

    // A request sets only what it changes; the rest comes from the client.
    for thinking in [Thinking::Off, Thinking::On] {
        let request = ChatRequest::new(vec![Message::user("What is 17 * 3? Give the number.")])
            .with_options(GenerationOptions {
                thinking: Some(thinking),
                ..Default::default()
            });
        let reply = client.chat(request).await?;
        let reasoning = match &reply.message {
            Message::Assistant { reasoning, .. } => reasoning.as_deref().map_or(0, str::len),
            _ => 0,
        };
        println!(
            "thinking {thinking:?}: answer {:?}, reasoning chars {reasoning}",
            reply.message.content()
        );
    }
    Ok(())
}
