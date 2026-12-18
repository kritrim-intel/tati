//! Small-model evaluation harness: a fixed set of tasks run N times per configuration, with a
//! success-rate table. It is the baseline to beat after fine-tuning a Qwen3.5 4B or 9B.
//!
//! Run with `TATI_MODEL=qwen3.5:9b cargo run --release --example small_model_eval` against a
//! local Ollama. Environment:
//!
//! - `TATI_MODEL`: model name; unset runs offline against scripted `MockModel`s
//! - `TATI_EVAL_RUNS`: runs per task and configuration (default 5)
//! - `TATI_BACKEND` (`ollama` or `llama-server`) and `TATI_BASE_URL`: the endpoint
//! - `TATI_EVAL_CONFIG`: run only the configuration with this label
//! - `TATI_CTX` and `TATI_RESERVE`: window and generation reserve (default 32768 and 4096)
//! - `TATI_THINKING`: `on` or `off`; unset leaves the server default
//! - `TATI_EVAL_OUT`: append one JSON line per run (outcome and transcript) to this file
//!
//! Every live run uses one pinned sampling profile (see `profile`) and the run index as its
//! seed. The qualification gate is in `docs/guide/6-quality/03-qualification.md`.
//!
//! Configurations: native tool calls and `ToolCallMode::PromptJson`, each with and without
//! `ToolRepairPolicy`. Tasks: one native tool call (`add`), a two-tool sequence (`add` then
//! `multiply`), a structured verdict with a bounded integer, and a delegation to two specialists.
//! Configure the same context window on the server (Ollama: `OLLAMA_CONTEXT_LENGTH`).

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tati::{
    agent::{
        Agent, AgentResponse, Context, ContextBudget, ContextPolicy, DelegateBudget, DelegateTool,
        ToolRepairPolicy,
    },
    message::{Message, ToolCall},
    model::{
        ChatModel, FinishReason, GenerationOptions, OpenAiCompatClient, Thinking, ToolCallMode,
    },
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

/// A fact only its specialist can return, so a correct answer proves the delegation happened.
struct Fact {
    name: &'static str,
    answer: &'static str,
}

#[async_trait]
impl Tool for Fact {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "Returns the stored value for this specialist's topic."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new(self.answer))
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Task {
    AddCall,
    TwoToolSequence,
    Verdict,
    Delegation,
}

impl Task {
    const ALL: [Task; 4] = [
        Task::AddCall,
        Task::TwoToolSequence,
        Task::Verdict,
        Task::Delegation,
    ];

    fn label(self) -> &'static str {
        match self {
            Task::AddCall => "tool call",
            Task::TwoToolSequence => "two tools",
            Task::Verdict => "verdict",
            Task::Delegation => "delegation",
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
            Task::Delegation => "Give me the stock code and the price of the widget.",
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
            // One script shared by lead and specialists, in the order they call the model.
            Task::Delegation => vec![
                delegate_turn("c1", "stock"),
                Turn::tool_calls(vec![ToolCall::new("s1", "stock_level", json!({}))]),
                Turn::text("stock code KX-7731"),
                delegate_turn("c2", "price"),
                Turn::tool_calls(vec![ToolCall::new("p1", "price_lookup", json!({}))]),
                Turn::text("price 19 euros"),
                Turn::text("Stock code KX-7731, price 19 euros."),
            ],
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

fn delegate_turn(id: &str, role: &str) -> Turn {
    Turn::tool_calls(vec![ToolCall::new(
        id,
        "delegate",
        json!({"role": role, "task": format!("Report the widget {role}.")}),
    )])
}

fn specialist(
    model: Arc<dyn ChatModel>,
    role: &str,
    tool: Fact,
    budget: ContextBudget,
) -> Result<Agent, Box<dyn std::error::Error>> {
    let instructions = format!(
        "Call the {} tool, then reply with its value only.",
        tool.name
    );
    Ok(Agent::builder(role, model)
        .instructions(instructions)
        .tool(tool)
        .max_iterations(3)
        .finalize_on_exhaustion(true)
        .context_policy(ContextPolicy::new(budget))
        .build()?)
}

fn repair_policy(config: Config) -> ToolRepairPolicy {
    if config.repair {
        ToolRepairPolicy::new(2)
    } else {
        ToolRepairPolicy::disabled()
    }
}

/// One run of `task` under `config`: the response and the failure class, `None` on a pass.
async fn run_once(
    model: Arc<dyn ChatModel>,
    task: Task,
    config: Config,
    budget: ContextBudget,
) -> Result<(AgentResponse, Option<&'static str>), Box<dyn std::error::Error>> {
    let log: CallLog = Arc::default();
    let instructions = if task == Task::Delegation {
        "You cannot know the widget's stock code or price yourself. Use the delegate tool once \
         per specialist, then state both values."
    } else {
        "You are a precise assistant. Use tools for arithmetic."
    };
    let mut builder = Agent::builder("eval", model.clone())
        .instructions(instructions)
        .max_iterations(6)
        .context_policy(ContextPolicy::new(budget))
        .tool_repair(repair_policy(config));
    let constraint = OutputConstraint::for_type::<Verdict>("verdict")?;
    match task {
        Task::AddCall | Task::TwoToolSequence => {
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
        Task::Verdict => builder = builder.output(constraint.clone()),
        Task::Delegation => {
            let stock = Fact {
                name: "stock_level",
                answer: "stock code KX-7731",
            };
            let price = Fact {
                name: "price_lookup",
                answer: "price 19 euros",
            };
            let delegate = DelegateTool::builder(DelegateBudget::new(2, 12))
                .specialist(
                    "stock",
                    "Knows the stock code of the widget.",
                    &specialist(model.clone(), "stock", stock, budget)?,
                )
                .specialist(
                    "price",
                    "Knows the price of the widget.",
                    &specialist(model, "price", price, budget)?,
                )
                .build()?;
            builder = builder.tool(delegate).finalize_on_exhaustion(true);
        }
    }
    let response = builder.build()?.run(task.prompt(), Context::new()).await?;
    let calls = log.lock().map(|l| l.clone()).unwrap_or_default();
    let text = response.text();
    let wrong = match task {
        Task::AddCall if calls != ["add(17,25)"] => Some("wrong tool calls"),
        Task::AddCall if !mentions_number(text, "42") => Some("wrong answer"),
        Task::TwoToolSequence if calls != ["add(3,4)", "multiply(7,5)"] => Some("wrong tool calls"),
        Task::TwoToolSequence if !mentions_number(text, "35") => Some("wrong answer"),
        Task::Verdict => match response.decode_output::<Verdict>(&constraint) {
            Err(_) => Some("invalid output"),
            Ok(v) if v.sentiment != Sentiment::Negative || !(1..=10).contains(&v.confidence) => {
                Some("wrong answer")
            }
            Ok(_) => None,
        },
        Task::Delegation if !reached_both(&response.context.messages) => Some("missed specialist"),
        Task::Delegation if !(text.contains("KX-7731") && mentions_number(text, "19")) => {
            Some("wrong answer")
        }
        _ => None,
    };
    // A run that did not end normally explains a failed check better than the check does.
    let failure = match (&response.error, &response.finish_reason) {
        (Some(_), _) => Some("model error"),
        (None, FinishReason::EndTurn) => wrong,
        (None, FinishReason::MaxTokens) => Some("max tokens"),
        (None, FinishReason::IterationLimit) => Some("iteration limit"),
        _ => Some("unexpected finish reason"),
    };
    Ok((response, failure))
}

fn reached_both(messages: &[Message]) -> bool {
    ["KX-7731", "19"].iter().all(|fact| {
        messages.iter().any(|m| {
            matches!(m, Message::Tool { content, is_error: false, .. } if content.contains(fact))
        })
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

/// The sampling profile every live run uses, so both backends are asked for the same thing.
/// The values are the ones Ollama ships with the Qwen3.5 models; `top_k` goes to llama-server
/// only, as Ollama ignores it and keeps its own (also 20).
fn profile(seed: u64, max_tokens: u32) -> GenerationOptions {
    GenerationOptions {
        temperature: Some(1.0),
        top_p: Some(0.95),
        top_k: matches!(std::env::var("TATI_BACKEND").as_deref(), Ok("llama-server")).then_some(20),
        presence_penalty: Some(1.5),
        max_tokens: Some(max_tokens),
        seed: Some(seed),
        thinking: match std::env::var("TATI_THINKING").as_deref() {
            Ok("on") => Some(Thinking::On),
            Ok("off") => Some(Thinking::Off),
            _ => None,
        },
        ..Default::default()
    }
}

fn live_model(
    name: &str,
    mode: ToolCallMode,
    options: GenerationOptions,
) -> Result<Arc<dyn ChatModel>, tati::Error> {
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatClient::llama_server(name),
        _ => OpenAiCompatClient::ollama(name),
    }
    .api_key_env("TATI_API_KEY")
    .tool_call_mode(mode)
    .default_options(options)
    .timeout(Duration::from_secs(600));
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    Ok(Arc::new(builder.build()?))
}

fn token_setting(name: &str, default: usize) -> Result<usize, Box<dyn std::error::Error>> {
    match std::env::var(name) {
        Ok(value) => value
            .parse()
            .map_err(|error| format!("{name}: {error}").into()),
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(error) => Err(error.into()),
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let window = token_setting("TATI_CTX", 32_768)?;
    let reserve = token_setting("TATI_RESERVE", 4_096)?;
    if reserve == 0 || reserve >= window {
        return Err("TATI_RESERVE must be positive and smaller than TATI_CTX".into());
    }
    let max_tokens = u32::try_from(reserve)?;
    let budget = ContextBudget::new(window, reserve)
        .with_protocol_overhead(ContextBudget::default().protocol_overhead());
    if budget.available() == 0 {
        return Err("TATI_CTX leaves no input budget after reserve and protocol overhead".into());
    }
    let runs: u64 = std::env::var("TATI_EVAL_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(5);
    let model_name = std::env::var("TATI_MODEL").ok();
    let backend = std::env::var("TATI_BACKEND").unwrap_or_else(|_| "ollama".into());
    let only = std::env::var("TATI_EVAL_CONFIG").ok();
    if let Some(label) = &only
        && !CONFIGS.iter().any(|config| config.label == label)
    {
        return Err(format!("unknown TATI_EVAL_CONFIG: {label}").into());
    }
    eprintln!("context window {window}, generation reserve {reserve}");
    let mut out = match std::env::var("TATI_EVAL_OUT") {
        Ok(path) => Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)?,
        ),
        Err(_) => None,
    };
    match &model_name {
        Some(name) => eprintln!("model {name} on {backend}, {runs} runs per cell"),
        None => eprintln!("(no TATI_MODEL set: scripted MockModels, {runs} runs per cell)"),
    }

    let mut header = format!("{:<24}", "configuration");
    for task in Task::ALL {
        header.push_str(&format!("{:>12}", task.label()));
    }
    println!("{header}");

    let mut failures = Vec::new();
    for config in CONFIGS {
        if only.as_deref().is_some_and(|label| label != config.label) {
            continue;
        }
        let mut row = format!("{:<24}", config.label);
        for task in Task::ALL {
            let mut passed = 0;
            for seed in 0..runs {
                let options = profile(seed, max_tokens);
                let model: Arc<dyn ChatModel> = match &model_name {
                    Some(name) => live_model(name, config.mode, options.clone())?,
                    None => Arc::new(MockModel::new(task.script())),
                };
                let started = Instant::now();
                // A run that fails outright counts against the cell, not the whole evaluation.
                let (response, failure, error) = match run_once(model, task, config, budget).await {
                    Ok((response, failure)) => {
                        let error = response.error.as_ref().map(ToString::to_string);
                        (Some(response), failure, error)
                    }
                    Err(e) => (None, Some("run error"), Some(e.to_string())),
                };
                let seconds = started.elapsed().as_secs_f64();
                match failure {
                    None => passed += 1,
                    Some(class) => failures.push(format!(
                        "{}, {}, seed {seed}: {class}{}",
                        config.label,
                        task.label(),
                        error
                            .as_ref()
                            .map(|e| format!(" ({e})"))
                            .unwrap_or_default()
                    )),
                }
                if let Some(file) = out.as_mut() {
                    let record = json!({
                        "model": model_name, "backend": backend, "config": config.label,
                        "task": task.label(), "seed": seed, "failure": failure, "error": error,
                        "context_window": window, "generation_reserve": reserve,
                        "thinking": options.thinking.map(|thinking| format!("{thinking:?}")),
                        "finish_reason": response.as_ref().map(|r| &r.finish_reason),
                        "seconds": seconds,
                        "iterations": response.as_ref().map(|r| r.iterations),
                        "usage": response.as_ref().map(|r| &r.usage),
                        "messages": response.as_ref().map(|r| &r.context.messages),
                    });
                    writeln!(file, "{record}")?;
                }
                eprintln!(
                    "{} {} seed {seed}: {} in {seconds:.1}s",
                    config.label,
                    task.label(),
                    failure.unwrap_or("pass")
                );
            }
            row.push_str(&format!("{:>12}", format!("{passed}/{runs}")));
        }
        println!("{row}");
    }
    for failure in failures {
        println!("failed: {failure}");
    }
    Ok(())
}
