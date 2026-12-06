//! Small-model evaluation harness: a fixed set of tasks run N times per configuration, with a
//! success-rate table. It is the baseline to beat after fine-tuning a Qwen3.5 4B or 9B.
//!
//! Run with `TATI_MODEL=qwen3.5:9b cargo run --release --example small_model_eval` against a
//! local Ollama. Environment:
//!
//! - `TATI_MODEL`: model name; unset runs offline against scripted `MockModel`s
//! - `TATI_EVAL_RUNS`: runs per task and configuration (default 5)
//! - `TATI_BACKEND` (`ollama` or `llama-server`) and `TATI_BASE_URL`: the endpoint
//!
//! Configurations: native tool calls and `ToolCallMode::PromptJson`, each with and without
//! `ToolRepairPolicy`. Tasks: one native tool call (`add`), a two-tool sequence (`add` then
//! `multiply`) and a structured verdict with a bounded integer. The agent context is a
//! 32k window; the server must really run with at least that window (Ollama:
//! `OLLAMA_CONTEXT_LENGTH=32768`).

use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tati::{
    agent::{Agent, Context, ContextBudget, ContextPolicy, ToolRepairPolicy},
    message::ToolCall,
    model::{ChatModel, OpenAiCompatClient, ToolCallMode},
    output::OutputConstraint,
    testing::{MockModel, Turn},
    tool::{Tool, ToolContext, ToolError, ToolOutput},
};

#[derive(Debug, Deserialize, JsonSchema, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Sentiment {
    Positive,
    Neutral,
    Negative,
}

#[derive(Debug, Deserialize, JsonSchema)]
struct Verdict {
    sentiment: Sentiment,
    /// Confidence, 1 (a guess) to 10 (certain).
    #[schemars(range(min = 1, max = 10))]
    confidence: u8,
}

/// Records every executed tool call as `name(a,b)`, in order.
type CallLog = Arc<Mutex<Vec<String>>>;

struct Arith {
    name: &'static str,
    log: CallLog,
}

#[async_trait]
impl Tool for Arith {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        if self.name == "add" {
            "Add two integers a and b."
        } else {
            "Multiply two integers a and b."
        }
    }
    fn parameters(&self) -> Value {
        json!({"type": "object",
               "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let a = args["a"]
            .as_i64()
            .ok_or_else(|| ToolError::msg("a must be an integer"))?;
        let b = args["b"]
            .as_i64()
            .ok_or_else(|| ToolError::msg("b must be an integer"))?;
        self.log
            .lock()
            .map_err(|_| ToolError::msg("log poisoned"))?
            .push(format!("{}({a},{b})", self.name));
        let out = if self.name == "add" {
            a.checked_add(b)
        } else {
            a.checked_mul(b)
        }
        .ok_or_else(|| ToolError::msg("the result does not fit in 64 bits"))?;
        Ok(ToolOutput::new(out.to_string()))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Task {
    AddCall,
    TwoToolSequence,
    Verdict,
}

impl Task {
    const ALL: [Task; 3] = [Task::AddCall, Task::TwoToolSequence, Task::Verdict];

    fn label(self) -> &'static str {
        match self {
            Task::AddCall => "tool call",
            Task::TwoToolSequence => "two tools",
            Task::Verdict => "verdict",
        }
    }

    fn prompt(self) -> &'static str {
        match self {
            Task::AddCall => "What is 17 + 25? Use the add tool.",
            Task::TwoToolSequence => {
                "Compute (3 + 4) * 5. Use the add tool first, then the multiply tool."
            }
            Task::Verdict => {
                "Classify the sentiment of this review: \"The battery died within an hour \
                 and support never replied.\""
            }
        }
    }

    /// What a perfect model does, for the offline run.
    fn script(self) -> Vec<Turn> {
        match self {
            Task::AddCall => vec![
                Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 17, "b": 25}))]),
                Turn::text("17 + 25 = 42"),
            ],
            Task::TwoToolSequence => vec![
                Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 3, "b": 4}))]),
                Turn::tool_calls(vec![ToolCall::new(
                    "c2",
                    "multiply",
                    json!({"a": 7, "b": 5}),
                )]),
                Turn::text("(3 + 4) * 5 = 35"),
            ],
            Task::Verdict => vec![Turn::text(r#"{"sentiment":"negative","confidence":9}"#)],
        }
    }
}

#[derive(Clone, Copy)]
struct Config {
    label: &'static str,
    mode: ToolCallMode,
    repair: bool,
}

const CONFIGS: [Config; 4] = [
    Config {
        label: "native, no repair",
        mode: ToolCallMode::Native,
        repair: false,
    },
    Config {
        label: "native, repair",
        mode: ToolCallMode::Native,
        repair: true,
    },
    Config {
        label: "PromptJson, no repair",
        mode: ToolCallMode::PromptJson,
        repair: false,
    },
    Config {
        label: "PromptJson, repair",
        mode: ToolCallMode::PromptJson,
        repair: true,
    },
];

/// One run of `task` under `config`; `true` when the task's check passes.
async fn run_once(
    model: Arc<dyn ChatModel>,
    task: Task,
    config: Config,
) -> Result<bool, Box<dyn std::error::Error>> {
    let log: CallLog = Arc::default();
    let mut builder = Agent::builder("eval", model)
        .instructions("You are a precise assistant. Use tools for arithmetic.")
        .max_iterations(6)
        .context_policy(ContextPolicy::new(ContextBudget::default()))
        .tool_repair(if config.repair {
            ToolRepairPolicy::new(2)
        } else {
            ToolRepairPolicy::disabled()
        });
    if task != Task::Verdict {
        builder = builder
            .tool(Arith {
                name: "add",
                log: log.clone(),
            })
            .tool(Arith {
                name: "multiply",
                log: log.clone(),
            });
    }
    let constraint = OutputConstraint::for_type::<Verdict>("verdict")?;
    if task == Task::Verdict {
        builder = builder.output(constraint.clone());
    }
    let response = builder.build()?.run(task.prompt(), Context::new()).await?;
    let calls = log.lock().map(|l| l.clone()).unwrap_or_default();
    Ok(match task {
        Task::AddCall => calls == ["add(17,25)"] && mentions_number(response.text(), "42"),
        Task::TwoToolSequence => {
            calls == ["add(3,4)", "multiply(7,5)"] && mentions_number(response.text(), "35")
        }
        Task::Verdict => response
            .decode_output::<Verdict>(&constraint)
            .is_ok_and(|v| v.sentiment == Sentiment::Negative && (1..=10).contains(&v.confidence)),
    })
}

/// Whether `text` contains `number` as a whole number, so `420` does not match `42`.
fn mentions_number(text: &str, number: &str) -> bool {
    text.match_indices(number).any(|(i, _)| {
        let before = text[..i].chars().next_back();
        let after = text[i + number.len()..].chars().next();
        !before.is_some_and(|c| c.is_ascii_digit()) && !after.is_some_and(|c| c.is_ascii_digit())
    })
}

fn live_model(name: &str, mode: ToolCallMode) -> Result<Arc<dyn ChatModel>, tati::Error> {
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(name),
        _ => OpenAiCompatClient::ollama(name),
    }
    .api_key_env("TATI_API_KEY")
    .tool_call_mode(mode)
    .timeout(Duration::from_secs(300));
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    Ok(Arc::new(builder.build()?))
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let runs: usize = std::env::var("TATI_EVAL_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(5);
    let model_name = std::env::var("TATI_MODEL").ok();
    match &model_name {
        Some(name) => eprintln!("model {name}, {runs} runs per cell"),
        None => eprintln!("(no TATI_MODEL set: scripted MockModels, {runs} runs per cell)"),
    }

    let mut header = format!("{:<24}", "configuration");
    for task in Task::ALL {
        header.push_str(&format!("{:>12}", task.label()));
    }
    println!("{header}");

    for config in CONFIGS {
        let mut row = format!("{:<24}", config.label);
        for task in Task::ALL {
            let mut passed = 0;
            for _ in 0..runs {
                let model: Arc<dyn ChatModel> = match &model_name {
                    Some(name) => live_model(name, config.mode)?,
                    None => Arc::new(MockModel::new(task.script())),
                };
                // A transport failure counts as a failed run, not an aborted evaluation.
                if run_once(model, task, config).await.unwrap_or(false) {
                    passed += 1;
                }
            }
            row.push_str(&format!("{:>12}", format!("{passed}/{runs}")));
        }
        println!("{row}");
    }
    Ok(())
}
