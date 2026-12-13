//! Extension points: tool middleware, a hook that enforces a policy, and a plugin that ships
//! both with a tool.
//!
//! Run with `cargo run --example extension_points`. It uses a scripted `MockModel`, so no
//! server is needed.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, Context, Plugin};
use tati::message::ToolCall;
use tati::runtime::{DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, ToolDenial};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, Next, Tool, ToolContext, ToolMiddleware, ToolOutput};

#[derive(Deserialize, schemars::JsonSchema)]
struct City {
    city: String,
}

fn forecast() -> FunctionTool {
    FunctionTool::new(
        "forecast",
        "Weather for a city.",
        |args: City, _| async move { Ok(ToolOutput::new(format!("{}: sunny", args.city))) },
    )
}

/// Answers a repeated call from memory and times the others.
#[derive(Default)]
struct Cache(Mutex<HashMap<String, String>>);

#[async_trait]
impl ToolMiddleware for Cache {
    async fn call(&self, call: &ToolCall, _ctx: &ToolContext, next: Next<'_>) -> ToolOutput {
        let key = format!("{}{}", call.name, call.arguments);
        if let Some(hit) = self.0.lock().unwrap().get(&key) {
            println!("cache hit for {}", call.name);
            return ToolOutput::new(hit.clone());
        }
        let started = Instant::now();
        let output = next.run().await;
        println!("{} ran in {:?}", call.name, started.elapsed());
        self.0.lock().unwrap().insert(key, output.content.clone());
        output
    }
}

/// A policy: no forecasts for Atlantis.
struct NoAtlantis;

#[async_trait]
impl Hook for NoAtlantis {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if let HookKind::BeforeToolCall { call } = &event.kind
            && call.arguments["city"] == "Atlantis"
        {
            return Ok(HookOutcome::DenyTool(ToolDenial::new(
                DenialReason::Policy,
                "there is no weather in Atlantis",
            )));
        }
        Ok(HookOutcome::Continue)
    }
}

struct Weather;

impl Plugin for Weather {
    fn name(&self) -> &str {
        "weather"
    }
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(forecast())]
    }
    fn hooks(&self) -> Vec<Arc<dyn Hook>> {
        vec![Arc::new(NoAtlantis)]
    }
    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> {
        vec![Arc::new(Cache::default())]
    }
    fn instructions(&self) -> Option<String> {
        Some("Use `forecast` for weather questions.".into())
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let call = |id: &str, city: &str| ToolCall::new(id, "forecast", json!({"city": city}));
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("1", "Oslo"), call("2", "Atlantis")]),
        Turn::tool_calls(vec![call("3", "Oslo")]),
        Turn::text("Oslo is sunny; Atlantis is not available."),
    ]));
    let agent = Agent::builder("helper", model)
        .instructions("Answer weather questions.")
        .plugin(Weather)
        .build()?;
    let response = agent
        .run("Weather in Oslo and Atlantis?", Context::new())
        .await?;
    println!("{}", response.text());
    Ok(())
}
