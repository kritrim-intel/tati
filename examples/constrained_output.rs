//! Constrained output: ask for JSON of a known shape and decode it into a Rust type.
//!
//! Run with `cargo run --example constrained_output`. With `TATI_MODEL=<model>` it talks to
//! a local Ollama (`TATI_BACKEND=llama-server` and `TATI_BASE_URL` select and override the
//! endpoint); without it a scripted `MockModel` plays the model. The agent has no tools, so
//! its one answer is the final, constrained output.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use tati::{
    agent::{Agent, Context},
    model::{ChatModel, ModelCapabilities, OpenAiCompatClient},
    output::OutputConstraint,
    testing::{MockModel, Turn},
};

#[derive(Debug, Deserialize, JsonSchema)]
struct Review {
    /// One of: positive, neutral, negative.
    sentiment: String,
    /// Confidence from 0 to 100.
    confidence: u32,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model: Arc<dyn ChatModel> = match std::env::var("TATI_MODEL") {
        Ok(name) => {
            let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
                Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
                _ => OpenAiCompatClient::ollama(&name),
            }
            // Declare what this server supports; unsupported constraints become errors.
            .capabilities(ModelCapabilities::default());
            if let Ok(url) = std::env::var("TATI_BASE_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        // The scripted model gets the type wrong first, so the check asks it again.
        Err(_) => Arc::new(MockModel::new(vec![
            Turn::text(r#"{"sentiment":"positive","confidence":"high"}"#),
            Turn::text(r#"{"sentiment":"positive","confidence":90}"#),
        ])),
    };

    let constraint = OutputConstraint::for_type::<Review>("review")?;
    let agent = Agent::builder("reviewer", model)
        .instructions("Classify the sentiment of the user's text.")
        // Check the answer inside the run and let the model correct it up to twice.
        .output_checked(constraint.clone(), 2)
        .build()?;

    let response = agent.run("I love this library.", Context::new()).await?;
    match response.decode_output::<Review>(&constraint) {
        Ok(review) => println!("{} ({}%)", review.sentiment, review.confidence),
        Err(e) => println!("could not decode the answer: {e}\nraw: {}", response.text()),
    }
    Ok(())
}
