//! Context summaries: old turns are summarised once instead of dropped.
//!
//! Run with `cargo run --example context_summary`. It uses scripted `MockModel`s, so no server
//! is needed. A real application would give `with_summarizer` a small local model.

use std::sync::Arc;

use tati::agent::{Agent, AgentEvent, Context};
use tati::message::Message;
use tati::runtime::{ContextBudget, ContextPolicy, SummaryPolicy};
use tati::testing::{MockModel, Turn};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Twelve earlier exchanges of about 100 tokens each.
    let mut history = Vec::new();
    for i in 0..12 {
        history.push(Message::user(format!("question {i} {}", "x".repeat(400))));
        history.push(Message::assistant(format!(
            "answer {i} {}",
            "y".repeat(400)
        )));
    }

    let summarizer = Arc::new(MockModel::new([Turn::text(
        "The user asked twelve questions. Their favourite colour is blue.",
    )]));
    // Summarise above 600 estimated tokens and come down to about 300.
    let policy = ContextPolicy::new(ContextBudget::below_floor(4_000, 0)).with_summarizer(
        summarizer,
        SummaryPolicy::new(600, 300).with_max_summary_tokens(60),
    );
    let agent = Agent::builder("helper", Arc::new(MockModel::from_texts(["Blue."])))
        .instructions("Answer briefly.")
        .context_policy(policy)
        .build()?;

    let mut stream = agent.run_stream(
        "What is my favourite colour?",
        Context::with_messages(history),
    );
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::ContextSummarized {
                summarised_messages,
                summary_tokens,
                ..
            } => println!(
                "summarised {summarised_messages} messages into about {summary_tokens} tokens"
            ),
            AgentEvent::RequestSized {
                estimated_tokens,
                available,
                ..
            } => println!("request: about {estimated_tokens} of {available} tokens"),
            AgentEvent::Done(response) => {
                let summary = response.context.summary.as_ref();
                println!("answer: {}", response.text());
                println!(
                    "history kept whole: {} messages; summary covers {}",
                    response.context.messages.len(),
                    summary.map_or(0, |s| s.covers)
                );
            }
            _ => {}
        }
    }
    Ok(())
}
