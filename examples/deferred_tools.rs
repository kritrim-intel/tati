//! Deferred tool loading: the model sees tool names first and loads a schema when it needs it.
//!
//! Run with `cargo run --example deferred_tools`. Offline, it shows the size of the tool list
//! of a request with 22 tools, offered in full and deferred. With `TATI_MODEL=qwen3.5:9b`
//! (a local Ollama; `TATI_BACKEND`, `TATI_BASE_URL`, `TATI_EVAL_RUNS` as in `small_model_eval`)
//! it also runs two tasks both ways and prints the success rate and the real prompt tokens the
//! server counted. Pass `--help` for this text.

use std::sync::Arc;
use std::time::Duration;

use schemars::JsonSchema;
use serde::Deserialize;
use tati::agent::{Agent, Context};
use tati::model::{ChatModel, GenerationOptions, OpenAiCompatClient};
use tati::runtime::{CharTokenEstimator, TokenEstimator};
use tati::testing::MockModel;
use tati::tool::{FunctionTool, ToolContext, ToolError, ToolOutput};

#[derive(JsonSchema, Deserialize)]
struct Add {
    /// The first number.
    a: i64,
    /// The second number.
    b: i64,
}

#[derive(JsonSchema, Deserialize)]
#[allow(dead_code, reason = "fields exist for the schema the model sees")]
struct City {
    /// The city, for example Oslo.
    city: String,
    /// `celsius` or `fahrenheit`.
    unit: Option<String>,
}

#[derive(JsonSchema, Deserialize)]
#[allow(dead_code, reason = "fields exist for the schema the model sees")]
struct Filler {
    /// What to act on.
    target: String,
    /// How many results at most.
    limit: Option<u32>,
    /// Extra options as text.
    options: Option<String>,
}

fn tools() -> Vec<FunctionTool> {
    let mut all = vec![
        FunctionTool::new(
            "add",
            "Add two whole numbers and return the sum.",
            |a: Add, _: ToolContext| async move {
                Ok::<_, ToolError>(ToolOutput::new((a.a + a.b).to_string()))
            },
        ),
        FunctionTool::new(
            "get_weather",
            "Current weather of a city.",
            |c: City, _: ToolContext| async move {
                Ok::<_, ToolError>(ToolOutput::new(format!("{}: 7 degrees, rain", c.city)))
            },
        ),
    ];
    for name in [
        "search_files",
        "read_calendar",
        "create_event",
        "send_email",
        "list_contacts",
        "translate_text",
        "summarize_text",
        "convert_currency",
        "get_stock_price",
        "list_tasks",
        "create_task",
        "search_web",
        "get_news",
        "set_reminder",
        "play_music",
        "get_directions",
        "book_table",
        "check_flight",
        "get_time_zone",
        "lookup_word",
    ] {
        all.push(FunctionTool::new(
            name,
            format!(
                "Does `{}` for the user and returns a short answer.",
                name.replace('_', " ")
            ),
            |_: Filler, _: ToolContext| async move { Ok::<_, ToolError>(ToolOutput::new("done")) },
        ));
    }
    all
}

fn build(model: Arc<dyn ChatModel>, deferred: bool) -> Agent {
    let mut builder = Agent::builder("helper", model)
        .instructions("Answer briefly. Use a tool when it helps.")
        .max_iterations(8);
    for tool in tools() {
        builder = if deferred {
            builder.deferred_tool(tool)
        } else {
            builder.tool(tool)
        };
    }
    builder.build().expect("the agent builds")
}

fn live(name: &str, seed: u64) -> Result<Arc<dyn ChatModel>, tati::Error> {
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(name),
        _ => OpenAiCompatClient::ollama(name),
    }
    .api_key_env("TATI_API_KEY")
    .default_options(GenerationOptions {
        temperature: Some(1.0),
        top_p: Some(0.95),
        top_k: matches!(std::env::var("TATI_BACKEND").as_deref(), Ok("llama-server")).then_some(20),
        presence_penalty: Some(1.5),
        max_tokens: Some(4096),
        seed: Some(seed),
        ..Default::default()
    })
    .timeout(Duration::from_secs(600));
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    Ok(Arc::new(builder.build()?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().any(|a| a == "--help" || a == "-h") {
        println!(
            "{}",
            include_str!("deferred_tools.rs")
                .lines()
                .take(6)
                .collect::<Vec<_>>()
                .join("\n")
        );
        return Ok(());
    }

    // Offline: what the first request carries, measured with a scripted model.
    let estimator = CharTokenEstimator::default();
    let mut sizes = Vec::new();
    for deferred in [false, true] {
        let model = Arc::new(MockModel::from_texts(["ok"]));
        build(model.clone(), deferred)
            .run("hi", Context::new())
            .await?;
        let request = &model.requests()[0];
        let text = serde_json::to_string(&request.tools)? + request.messages[0].content();
        sizes.push(estimator.count(&text));
    }
    println!(
        "22 tools offered in full: about {} tokens in the first request",
        sizes[0]
    );
    println!("22 tools deferred:        about {} tokens", sizes[1]);

    let Ok(name) = std::env::var("TATI_MODEL") else {
        println!("\nSet TATI_MODEL (for example qwen3.5:9b) to run the tasks against a model.");
        return Ok(());
    };
    let runs: u64 = std::env::var("TATI_EVAL_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(5);
    let tasks = [
        ("What is 17 plus 25?", "42"),
        ("What is the weather in Oslo?", "rain"),
    ];
    println!("\n{name}, {runs} runs per task");
    for deferred in [false, true] {
        let (mut ok, mut total, mut prompt) = (0, 0, 0u64);
        for (task, expect) in tasks {
            for seed in 0..runs {
                let agent = build(live(&name, seed)?, deferred);
                total += 1;
                if let Ok(response) = agent.run(task, Context::new()).await {
                    prompt += response.usage.input_tokens;
                    if response.text().contains(expect) {
                        ok += 1;
                    }
                }
            }
        }
        println!(
            "{:>9}: {ok}/{total} answered right, {} prompt tokens per run",
            if deferred { "deferred" } else { "full" },
            prompt / total.max(1)
        );
    }
    Ok(())
}
