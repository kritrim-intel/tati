//! Context budgeting: a long history is trimmed to the model's window per request, an
//! oversized tool result is shortened, and a server overflow gets one smaller retry. The
//! full history is never changed.
//!
//! Run with `cargo run --example context_management`. With `TATI_MODEL=<model>` it talks to
//! a local Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint) and
//! `TATI_CTX` sets the window you serve it with (default 4096); without it a scripted
//! `MockModel` plays the server, including one context-overflow error.

use std::sync::Arc;

use tati::{
    agent::{Agent, AgentEvent, Context, ContextBudget, ContextPolicy},
    error::ModelError,
    message::Message,
    model::{ChatModel, OpenAiCompatClient},
    testing::{MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mock = Arc::new(MockModel::new([
        Turn::error(ModelError::ContextOverflow("too long".into())),
        Turn::text("Noted."),
    ]));
    let (model, window): (Arc<dyn ChatModel>, usize) = match std::env::var("TATI_MODEL") {
        Ok(name) => {
            let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
                Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
                _ => OpenAiCompatClient::ollama(&name),
            }
            .api_key_env("TATI_API_KEY");
            if let Ok(url) = std::env::var("TATI_BASE_URL") {
                builder = builder.base_url(url);
            }
            // Without TATI_CTX use the 32k default; only an explicit value may go below it.
            let window = std::env::var("TATI_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(ContextBudget::MIN_CONTEXT_WINDOW);
            (Arc::new(builder.build()?), window)
        }
        Err(_) => {
            eprintln!("(no TATI_MODEL set: using a scripted MockModel, window 1000)");
            (mock.clone(), 1000)
        }
    };

    // Window as the server runs it, 256 tokens kept free for the reply. `below_floor` opts out
    // of the 32k minimum so the demo can trim with a small window (the scripted run, or an
    // explicit TATI_CTX below 32k); `new` would refuse it at build time. Real use keeps 32k.
    let policy = ContextPolicy::new(if window < ContextBudget::MIN_CONTEXT_WINDOW {
        ContextBudget::below_floor(window, 256)
    } else {
        ContextBudget::new(window, 256)
    });
    let agent = Agent::builder("notes", model)
        .instructions("You keep short notes.")
        .context_policy(policy)
        .build()?;

    // An old conversation far larger than the window.
    let filler = "lorem ipsum ".repeat(40);
    let old: Vec<Message> = (0..30)
        .flat_map(|i| {
            [
                Message::user(format!("question {i}: {filler}")),
                Message::assistant(format!("answer {i}: {filler}")),
            ]
        })
        .collect();
    println!("history before: {} messages", old.len());

    let mut stream = agent.run_stream("Note that the meeting moved.", Context::with_messages(old));
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::ContextTrimmed {
                dropped_messages,
                shortened_results,
                ..
            } => println!("trimmed: {dropped_messages} dropped, {shortened_results} shortened"),
            AgentEvent::Done(response) => {
                println!("answer: {}", response.text());
                println!("finish: {}", response.finish_reason);
                println!(
                    "history after: {} messages (nothing removed)",
                    response.context.messages.len()
                );
            }
            _ => {}
        }
    }
    for (i, request) in mock.requests().iter().enumerate() {
        println!("mock request {i}: {} messages", request.messages.len());
    }
    Ok(())
}
