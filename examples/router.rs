//! Routing and fallback: a small model first, a larger one when it fails.
//!
//! Run with `cargo run --example router`. Scripted `MockModel`s stand in for real ones.

use std::sync::Arc;

use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::model::{Candidate, Classified, RouteEvent, Router};
use tati::testing::{MockModel, Turn};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // The small model is down on its second question; the large one is always there.
    let small = Arc::new(MockModel::new([
        Turn::text("small: Paris."),
        Turn::error(ModelError::Transport("connection refused".into())),
    ]));
    let large = Arc::new(MockModel::new([Turn::text("large: a careful answer.")]));

    // Short questions go to the small model first; the large one is the fallback.
    let router = Router::builder(Classified::new(|_request| "small".to_owned()))
        .candidate(Candidate::new("small", small))
        .candidate(Candidate::new("large", large))
        .on_route(|event| match event {
            RouteEvent::Failed {
                candidate,
                error,
                falling_back,
            } => println!("  {candidate} failed ({error}); falling back: {falling_back}"),
            RouteEvent::Answered { candidate } => println!("  {candidate} answered"),
            _ => {}
        })
        .build()?;

    let agent = Agent::builder("helper", Arc::new(router))
        .instructions("Answer briefly.")
        .build()?;

    for question in ["Capital of France?", "Explain tides."] {
        println!("{question}");
        let response = agent.run(question, Context::new()).await?;
        println!("-> {}", response.text());
    }
    Ok(())
}
