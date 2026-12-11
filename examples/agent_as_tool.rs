//! Agent as a tool: a lead agent delegates a lookup to a specialist.
//!
//! Run with `cargo run --example agent_as_tool`. With `TATI_MODEL=<model>` it talks to a local
//! Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it
//! scripted `MockModel`s play both agents.

use std::sync::Arc;

use serde_json::json;
use tati::{
    agent::{Agent, Context, HistoryInheritance},
    message::{ToolCall, Usage},
    model::{ChatModel, OpenAiCompatClient},
    testing::{MockModel, Turn},
};

fn local_model() -> Result<Option<Arc<dyn ChatModel>>, Box<dyn std::error::Error>> {
    let Ok(name) = std::env::var("TATI_MODEL") else {
        return Ok(None);
    };
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(&name),
        _ => OpenAiCompatClient::ollama(&name),
    }
    .api_key_env("TATI_API_KEY");
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    Ok(Some(Arc::new(builder.build()?)))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (lead_model, researcher_model): (Arc<dyn ChatModel>, Arc<dyn ChatModel>) =
        match local_model()? {
            Some(model) => (model.clone(), model),
            None => {
                eprintln!("(no TATI_MODEL set: using scripted MockModels)");
                let usage = |input, output| Usage {
                    input_tokens: input,
                    output_tokens: output,
                    cached_tokens: 0,
                };
                (
                    Arc::new(MockModel::new([
                        Turn::tool_calls(vec![ToolCall::new(
                            "c1",
                            "ask_researcher",
                            json!({"task": "What is the capital of France?"}),
                        )])
                        .with_usage(usage(120, 15)),
                        Turn::text("The researcher says the capital of France is Paris.")
                            .with_usage(usage(160, 14)),
                    ])),
                    Arc::new(MockModel::new([
                        Turn::text("Paris.").with_usage(usage(40, 3))
                    ])),
                )
            }
        };

    let researcher = Agent::builder("researcher", researcher_model)
        .instructions("Answer the factual question in one short sentence.")
        .build()?;

    // The child's final text is capped; its model usage is added to the lead's.
    let tool = researcher
        .as_tool(
            "ask_researcher",
            "Ask the researcher one focused factual question.",
        )
        .max_result_chars(500)
        // The researcher also sees what the user asked, not only the lead's wording of it.
        .history(HistoryInheritance::LastUserTask);

    let lead = Agent::builder("lead", lead_model)
        .instructions("For factual questions, call ask_researcher with a complete question.")
        .tool(tool)
        .build()?;

    let response = lead
        .run("What is the capital of France?", Context::new())
        .await?;
    println!("answer: {}", response.text());
    println!(
        "usage (lead + researcher, counted once): {} input, {} output",
        response.usage.input_tokens, response.usage.output_tokens
    );
    Ok(())
}
