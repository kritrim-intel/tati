//! Chat with a local model through the shared OpenAI-compatible client, non-streaming and
//! streaming.
//!
//! Run with `TATI_MODEL=<model> cargo run --example openai_client`. Optional variables:
//! `TATI_BACKEND` (`ollama`, the default, or `llama-server`), `TATI_BASE_URL` to override
//! the preset URL and `TATI_API_KEY` for servers that need one.

use std::future::poll_fn;

use tati::{
    message::Message,
    model::{BlockDelta, ChatModel, ChatRequest, OpenAiCompatClient, StreamEvent},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(model) = std::env::var("TATI_MODEL") else {
        eprintln!("set TATI_MODEL to a model your server has, for example TATI_MODEL=qwen3.5:9b");
        return Ok(());
    };
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(&model),
        _ => OpenAiCompatClient::ollama(&model),
    }
    .api_key_env("TATI_API_KEY");
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    let client = builder.build()?;
    println!("talking to {} ({})", client.base_url(), client.model());

    let request = ChatRequest::new(vec![
        Message::system("Answer in one short sentence."),
        Message::user("Why is the sky blue?"),
    ]);

    let reply = client.chat(request.clone()).await?;
    println!("chat: {}", reply.message.content());
    println!("usage: {:?}, finish: {}", reply.usage, reply.finish_reason);

    print!("stream: ");
    let mut stream = client.chat_stream(request).await?;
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
