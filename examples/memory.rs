//! Bounded memory recall: write facts, recall the relevant ones into a request.
//!
//! Run with `cargo run --example memory`. With `TATI_MODEL=<model>` it talks to a local Ollama
//! (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it a scripted
//! `MockModel` answers. Either way the example prints the system prompt the model received,
//! which holds the recalled block, and shows that the history does not.

use std::sync::Arc;

use tati::{
    agent::{Agent, Context},
    memory::{InMemoryStore, Memory, MemoryScope, RecallPolicy},
    message::Message,
    model::{ChatModel, OpenAiCompatClient},
    testing::MockModel,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mock = Arc::new(MockModel::from_texts(["Every Monday."]));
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
        Err(_) => {
            eprintln!("(no TATI_MODEL set: using a scripted MockModel)");
            mock.clone()
        }
    };

    // Explicit writes, one scope per user.
    let store = Arc::new(InMemoryStore::new());
    let alice = MemoryScope::new("alice");
    store
        .write(&alice, "The deploy key rotates every Monday.")
        .await?;
    store.write(&alice, "Alice prefers short answers.").await?;
    store
        .write(&MemoryScope::new("bob"), "Bob's deploy key never rotates.")
        .await?;

    // Opt in to recall: Alice's scope, at most 3 entries and 200 tokens.
    let agent = Agent::builder("helper", model)
        .instructions("Answer from the notes when they apply.")
        .recall(
            store,
            RecallPolicy::new(alice)
                .with_max_entries(3)
                .with_max_tokens(200),
        )
        .build()?;

    let response = agent
        .run("When does the deploy key rotate?", Context::new())
        .await?;
    println!("answer: {}", response.text());

    if let Some(request) = mock.requests().first() {
        println!(
            "--- system prompt the model saw ---\n{}",
            request.messages[0].content()
        );
    }
    println!("--- history (no recalled text) ---");
    for message in &response.context.messages {
        let role = match message {
            Message::User { .. } => "user",
            _ => "assistant",
        };
        println!("{role}: {}", message.content());
    }
    Ok(())
}
