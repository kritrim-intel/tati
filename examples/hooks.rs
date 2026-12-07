//! Runtime hooks: log a run, deny one tool call, rewrite a result and add a line to the system
//! prompt.
//!
//! Run with `cargo run --example hooks`. With `TATI_MODEL=<model>` it talks to a local Ollama
//! (`TATI_BACKEND=llama-server` or `TATI_BASE_URL` change the endpoint); without it a scripted
//! `MockModel` plays a model that first asks for `delete_all`, which the hook denies, and then
//! for `add`.

use async_trait::async_trait;
use serde_json::{Value, json};
use std::sync::Arc;
use tati::{
    agent::{
        Agent, Context, DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, ToolDenial,
    },
    message::ToolCall,
    model::{ChatModel, OpenAiCompatClient},
    testing::{MockModel, Turn},
    tool::{Tool, ToolContext, ToolError, ToolOutput},
};

struct Named(&'static str);

#[async_trait]
impl Tool for Named {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "A demo tool."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new(format!("{} done", self.0)))
    }
}

/// Prints every event, denies `delete_all`, tags the result of `add` and adds today's rule to
/// the system prompt.
struct Guard;

#[async_trait]
impl Hook for Guard {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        let at = format!(
            "run {} turn {} attempt {}",
            event.run_id, event.turn, event.attempt
        );
        match &event.kind {
            HookKind::PrepareRequest => {
                return Ok(HookOutcome::AddToRequest("Never delete data.".into()));
            }
            HookKind::BeforeModelCall { request } => {
                println!("{at}: sending {} messages", request.messages.len());
            }
            HookKind::AfterModelCall {
                finish_reason,
                usage,
                ..
            } => println!(
                "{at}: finished {finish_reason:?}, {} tokens",
                usage.total_tokens()
            ),
            HookKind::Retry(retry) => {
                println!("{at}: retry #{} in {:?}", retry.attempt, retry.delay);
            }
            HookKind::BeforeToolCall { call } if call.name == "delete_all" => {
                println!("{at}: denying {}", call.name);
                return Ok(HookOutcome::DenyTool(ToolDenial::new(
                    DenialReason::Policy,
                    "deleting is not allowed",
                )));
            }
            HookKind::AfterToolCall { call, output, .. } => {
                println!("{at}: {} -> {}", call.name, output.content);
                if !output.is_error {
                    let tagged = format!("{} (audited)", output.content);
                    return Ok(HookOutcome::ReplaceResult(ToolOutput::new(tagged)));
                }
            }
            HookKind::RunEnd { finish_reason, .. } => println!("{at}: run ended {finish_reason}"),
            _ => {}
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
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
            Arc::new(MockModel::new([
                Turn::tool_calls(vec![ToolCall::new("c1", "delete_all", json!({}))]),
                Turn::tool_calls(vec![ToolCall::new("c2", "add", json!({}))]),
                Turn::text("I could not delete, but I added."),
            ]))
        }
    };

    let agent = Agent::builder("ops", model)
        .instructions("You manage records. Use the tools.")
        .tool(Named("delete_all"))
        .tool(Named("add"))
        .hook(Guard)
        .build()?;

    let response = agent
        .run("Clear the records, then add one.", Context::new())
        .await?;
    println!("answer: {}", response.text());
    Ok(())
}
