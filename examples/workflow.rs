//! A sequential workflow: a function step, an agent step with structured output, and a
//! function step that uses the validated result.
//!
//! Run with `cargo run --example workflow`. With `TATI_MODEL=<model>` it talks to a local
//! Ollama (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it a
//! scripted `MockModel` plays the agent.

use std::{sync::Arc, time::Duration};

use serde_json::{Value, json};
use tati::{
    agent::Agent,
    message::Usage,
    model::{ChatModel, OpenAiCompatClient},
    output::OutputConstraint,
    runtime::RunLimits,
    testing::{MockModel, Turn},
    workflow::{
        AgentStep, StepOutcome, StepSchemas, Workflow, WorkflowEvent, WorkflowEventKind,
        function_step,
    },
};
use tokio_util::sync::CancellationToken;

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
    let model: Arc<dyn ChatModel> = match local_model()? {
        Some(model) => model,
        None => {
            eprintln!("(no TATI_MODEL set: using a scripted MockModel)");
            Arc::new(MockModel::new([Turn::text(
                r#"{"title": "Weekend in Lisbon", "days": 2}"#,
            )
            .with_usage(Usage {
                input_tokens: 32,
                output_tokens: 14,
                cached_tokens: 0,
            })]))
        }
    };

    let plan_schema = json!({
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "days": {"type": "integer", "minimum": 1, "maximum": 14}
        },
        "required": ["title", "days"]
    });
    let constraint = OutputConstraint::json_schema("plan", plan_schema.clone())?;

    let planner = Agent::builder("planner", model)
        .instructions("Reply with a trip plan as JSON: a title and a number of days.")
        .output(constraint.clone())
        .build()?;

    let workflow = Workflow::builder("trip")
        .step_timeout(Duration::from_secs(60))
        .token_limits(RunLimits::default().output_tokens(512))
        // 1. Plain function: turn the destination into a request.
        .step(function_step("brief", |input: Value, _ctx| async move {
            Ok(json!(format!(
                "Plan a short trip to {}.",
                input.as_str().unwrap_or("somewhere")
            )))
        }))
        // 2. Agent: its JSON answer is decoded and checked before the next step starts.
        .step_checked(
            AgentStep::new("plan", Arc::new(planner)).output(constraint),
            StepSchemas::new().output(plan_schema),
        )
        // 3. Function: reads the validated object.
        .step(function_step("summary", |plan: Value, _ctx| async move {
            Ok(json!(format!("{} ({} days)", plan["title"], plan["days"])))
        }))
        .observer(|event: &WorkflowEvent| {
            if let WorkflowEventKind::StepStarted | WorkflowEventKind::StepFinished(_) = event.kind
            {
                println!("[{}/{}] {:?}", event.workflow, event.step, event.kind);
            }
        })
        .build()?;

    let measured = workflow
        .run_measured(json!("Lisbon"), CancellationToken::new())
        .await;
    let outcome = &measured.outcome;
    for record in &outcome.steps {
        match &record.outcome {
            StepOutcome::Completed(value) => println!("{}: {value}", record.name),
            other => println!("{}: {other:?}", record.name),
        }
    }
    println!("final: {:?}", outcome.value());
    println!(
        "reported tokens: {} (incomplete: {}), elapsed: {:?}",
        measured.usage.total_tokens(),
        measured.usage_incomplete,
        measured.elapsed,
    );
    Ok(())
}
