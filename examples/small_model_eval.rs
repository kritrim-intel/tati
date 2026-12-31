//! Small-model evaluation harness: a fixed set of tasks run N times per configuration, with a
//! success-rate table. It is the baseline to beat after fine-tuning a Qwen3.5 4B or 9B.
//!
//! Run with `TATI_MODEL=qwen3.5:9b cargo run --release --example small_model_eval` against a
//! local Ollama. Environment:
//!
//! - `TATI_MODEL`: model name; unset runs offline against scripted `MockModel`s
//! - `TATI_EVAL_RUNS`: runs per task and configuration (default 5)
//! - `TATI_EVAL_SEEDS`: explicit comma-separated seeds (overrides `TATI_EVAL_RUNS`)
//! - `TATI_BACKEND` (`ollama`, `ollama-native` or `llama-server`) and `TATI_BASE_URL`: the
//!   endpoint; `ollama-native` loads the model with `TATI_CTX` and takes a URL without `/v1`
//! - `TATI_EVAL_CONFIG`: run only the configuration with this label
//! - `TATI_EVAL_TASKS`: comma-separated task labels from the selected suite (e.g. `two tools`)
//! - `TATI_EVAL_SUITE`: `baseline` (default) or `challenge`
//! - `TATI_CTX` and `TATI_RESERVE`: window and generation reserve (default 32768 and 4096)
//! - `TATI_THINKING`: `on` or `off`; unset leaves the server default
//! - `TATI_EVAL_OUT`: append one JSON line per run (outcome and transcript) to this file
//!
//! Every live run uses one pinned sampling profile (see `profile`) and the run index as its
//! seed unless `TATI_EVAL_SEEDS` overrides it. The qualification gate is in `docs/guide/6-quality/03-qualification.md`.
//!
//! Configurations: native tool calls and `ToolCallMode::PromptJson`, each with and without
//! `ToolRepairPolicy`. Baseline tasks cover a tool call, two-tool sequence, bounded verdict,
//! and delegation. Challenge tasks cover a three-step chain, delegation with arithmetic,
//! and fact use with a longer synthetic note.
//! Configure the same context window on the server (Ollama: `OLLAMA_CONTEXT_LENGTH`).

mod common;

use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tati::{
    agent::{
        Agent, AgentResponse, CharTokenEstimator, Context, ContextBudget, ContextPolicy,
        DelegateBudget, DelegateTool, TokenEstimator, ToolRepairPolicy,
    },
    message::{Message, ToolCall},
    model::{ChatModel, FinishReason, GenerationOptions, Thinking, ToolCallMode},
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

#[derive(Clone, Copy, Debug, PartialEq)]
enum Task {
    AddCall,
    TwoToolSequence,
    Verdict,
    Delegation,
    ChallengeMath,
    ChallengeDelegation,
    Pressure,
}

impl Task {
    const ALL: [Task; 4] = [
        Task::AddCall,
        Task::TwoToolSequence,
        Task::Verdict,
        Task::Delegation,
    ];

    const CHALLENGE: [Task; 3] = [
        Task::ChallengeMath,
        Task::ChallengeDelegation,
        Task::Pressure,
    ];

    fn label(self) -> &'static str {
        match self {
            Task::AddCall => "tool call",
            Task::TwoToolSequence => "two tools",
            Task::Verdict => "verdict",
            Task::Delegation => "delegation",
            Task::ChallengeMath => "three steps",
            Task::ChallengeDelegation => "delegation and math",
            Task::Pressure => "context pressure",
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
            Task::ChallengeMath => {
                "Compute ((8 + 5) * 3) + 7. Use add, then multiply, then add, in order."
            }
            Task::ChallengeDelegation => {
                "Get the widget stock code and price from the appropriate specialists. Then use add to calculate the price plus 4 euros. Report the stock code and total."
            }
            Task::Pressure => {
                "Find the shipping code and the quantity for the cedar shipment in the notes above. Use add to calculate the quantity plus 7. Report the code and result."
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
            Task::ChallengeMath => vec![
                Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 8, "b": 5}))]),
                Turn::tool_calls(vec![ToolCall::new(
                    "c2",
                    "multiply",
                    json!({"a": 13, "b": 3}),
                )]),
                Turn::tool_calls(vec![ToolCall::new("c3", "add", json!({"a": 39, "b": 7}))]),
                Turn::text("46"),
            ],
            Task::ChallengeDelegation => vec![
                delegate_turn("c1", "stock"),
                Turn::tool_calls(vec![ToolCall::new("s1", "stock_level", json!({}))]),
                Turn::text("stock code KX-7731"),
                delegate_turn("c2", "price"),
                Turn::tool_calls(vec![ToolCall::new("p1", "price_lookup", json!({}))]),
                Turn::text("price 19 euros"),
                Turn::tool_calls(vec![ToolCall::new("c3", "add", json!({"a": 19, "b": 4}))]),
                Turn::text("KX-7731 total 23 euros"),
            ],
            Task::Pressure => vec![
                Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 31, "b": 7}))]),
                Turn::text("CEDAR-QVJ total 38"),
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
    let instructions = match task {
        Task::Delegation => {
            "You cannot know the widget's stock code or price yourself. Use the delegate tool once per specialist, then state both values."
        }
        Task::ChallengeDelegation => {
            "Use the delegate tool once per specialist. Use add to calculate the price plus 4 euros, then report the stock code and total."
        }
        _ => "You are a precise assistant. Use tools for arithmetic.",
    };
    let mut builder = Agent::builder("eval", model.clone())
        .instructions(instructions)
        .max_iterations(
            if matches!(
                task,
                Task::ChallengeMath | Task::ChallengeDelegation | Task::Pressure
            ) {
                8
            } else {
                6
            },
        )
        .context_policy(ContextPolicy::new(budget))
        .tool_repair(repair_policy(config));
    let constraint = OutputConstraint::for_type::<Verdict>("verdict")?;
    match task {
        Task::AddCall | Task::TwoToolSequence | Task::ChallengeMath | Task::Pressure => {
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
        Task::Delegation | Task::ChallengeDelegation => {
            if task == Task::ChallengeDelegation {
                builder = builder.tool(Arith {
                    name: "add",
                    log: log.clone(),
                });
            }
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
    let prompt = task_prompt(task, budget);
    let response = builder.build()?.run(prompt, Context::new()).await?;
    let calls = log.lock().map(|l| l.clone()).unwrap_or_default();
    let text = response.text();
    let wrong = match task {
        Task::AddCall if !single_add_call(&calls, 17, 25) => Some("wrong tool calls"),
        Task::AddCall if !mentions_integer(text, "42") => Some("wrong answer"),
        Task::TwoToolSequence if !baseline_two_tool_calls(&calls) => Some("wrong tool calls"),
        Task::TwoToolSequence
            if requested_names(&response.context.messages)
                != ["add".to_owned(), "multiply".to_owned()] =>
        {
            Some("wrong tool calls")
        }
        Task::TwoToolSequence if !mentions_integer(text, "35") => Some("wrong answer"),
        Task::ChallengeMath if !challenge_math_calls(&calls) => Some("wrong tool calls"),
        Task::ChallengeMath if !mentions_integer(text, "46") => Some("wrong answer"),
        Task::ChallengeDelegation if !called_both_specialists(&response.context.messages) => {
            Some("missed specialist")
        }
        Task::ChallengeDelegation if !challenge_specialist_facts(&response.context.messages) => {
            Some("wrong specialist fact")
        }
        Task::ChallengeDelegation if extra_delegates(&response.context.messages) => {
            Some("extra specialist calls")
        }
        Task::ChallengeDelegation if !single_add_call(&calls, 19, 4) => Some("wrong tool calls"),
        Task::ChallengeDelegation if !delegates_before_add(&response.context.messages) => {
            Some("wrong tool order")
        }
        Task::ChallengeDelegation
            if !mentions_stock_code(text) || !mentions_integer(text, "23") =>
        {
            Some("wrong answer")
        }
        Task::Pressure if !single_add_call(&calls, 31, 7) => Some("wrong tool calls"),
        Task::Pressure if !mentions_code(text, "CEDAR-QVJ") || !mentions_integer(text, "38") => {
            Some("wrong answer")
        }
        Task::Verdict => match response.decode_output::<Verdict>(&constraint) {
            Err(_) => Some("invalid output"),
            Ok(v) if v.sentiment != Sentiment::Negative || !(1..=10).contains(&v.confidence) => {
                Some("wrong answer")
            }
            Ok(_) => None,
        },
        Task::Delegation if !reached_both(&response.context.messages) => Some("missed specialist"),
        Task::Delegation if !(mentions_stock_code(text) && mentions_integer(text, "19")) => {
            Some("wrong answer")
        }
        _ => None,
    };
    // A run that did not end normally explains a failed check better than the check does.
    let failure = finish_failure(response.error.is_some(), &response.finish_reason, wrong);
    Ok((response, failure))
}

fn finish_failure(
    has_error: bool,
    reason: &FinishReason,
    wrong: Option<&'static str>,
) -> Option<&'static str> {
    match reason {
        FinishReason::ContextWindowExceeded => Some("context window exceeded"),
        FinishReason::MaxTokens => Some("max tokens"),
        FinishReason::IterationLimit => Some("iteration limit"),
        FinishReason::TokenLimit => Some("token limit"),
        FinishReason::Cancelled => Some("cancelled"),
        FinishReason::Interrupt => Some("interrupted"),
        FinishReason::ToolUse => Some("unfinished tool use"),
        FinishReason::Error => Some("model error"),
        _ if has_error => Some("model error"),
        FinishReason::EndTurn => wrong,
        _ => Some("unexpected finish reason"),
    }
}

fn single_add_call(calls: &[String], a: i64, b: i64) -> bool {
    calls == [format!("add({a},{b})")] || calls == [format!("add({b},{a})")]
}

/// Executed calls, order-insensitive: calls batched in one reply run
/// concurrently, so the execution log order is a race. The requested order is
/// checked separately from history (`requested_names`).
fn baseline_two_tool_calls(calls: &[String]) -> bool {
    calls.len() == 2
        && calls
            .iter()
            .any(|call| ["add(3,4)", "add(4,3)"].contains(&call.as_str()))
        && calls
            .iter()
            .any(|call| ["multiply(7,5)", "multiply(5,7)"].contains(&call.as_str()))
}

/// Tool names the model requested, in request order, across all its turns.
fn requested_names(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .flat_map(Message::tool_calls)
        .map(|call| call.name.clone())
        .collect()
}

fn delegates_before_add(messages: &[Message]) -> bool {
    let last_delegate = messages.iter().rposition(|message| {
        message
            .tool_calls()
            .iter()
            .any(|call| call.name == "delegate")
    });
    let first_add = messages
        .iter()
        .position(|message| message.tool_calls().iter().any(|call| call.name == "add"));
    matches!((last_delegate, first_add), (Some(delegate), Some(add)) if delegate < add)
}

fn challenge_math_calls(calls: &[String]) -> bool {
    calls.len() == 3
        && ["add(8,5)", "add(5,8)"].contains(&calls[0].as_str())
        && ["multiply(13,3)", "multiply(3,13)"].contains(&calls[1].as_str())
        && ["add(39,7)", "add(7,39)"].contains(&calls[2].as_str())
}

fn task_prompt(task: Task, budget: ContextBudget) -> String {
    if task != Task::Pressure {
        return task.prompt().to_owned();
    }
    let note =
        "Routine shipment notes discuss ordinary packaging and standard delivery procedures. ";
    let prefix = "Cedar shipment code CEDAR-QVJ; quantity 31. ";
    let suffix = task.prompt();
    let estimator = CharTokenEstimator::default();
    // Leave room for the tool schema, system prompt, and the next model turn.
    let target = budget.available().saturating_mul(7) / 10;
    let fixed = estimator
        .count(prefix)
        .saturating_add(estimator.count(suffix));
    let count = target.saturating_sub(fixed) / estimator.count(note);
    format!("{prefix}{}\n{suffix}", note.repeat(count))
}

fn called_both_specialists(messages: &[Message]) -> bool {
    let roles: Vec<Option<&str>> = messages
        .iter()
        .flat_map(Message::tool_calls)
        .filter(|call| call.name == "delegate")
        .map(|call| call.arguments.get("role").and_then(Value::as_str))
        .collect();
    roles.contains(&Some("stock")) && roles.contains(&Some("price"))
}

fn extra_delegates(messages: &[Message]) -> bool {
    messages
        .iter()
        .flat_map(Message::tool_calls)
        .filter(|call| call.name == "delegate")
        .count()
        != 2
}

fn challenge_specialist_facts(messages: &[Message]) -> bool {
    ["stock", "price"].iter().all(|role| {
        messages.iter().flat_map(Message::tool_calls)
            .filter(|call| call.name == "delegate" && call.arguments.get("role").and_then(Value::as_str) == Some(*role))
            .any(|call| messages.iter().any(|message| matches!(message,
                Message::Tool { call_id, content, is_error: false, .. }
                    if call_id == &call.id && if *role == "stock" { mentions_stock_code(content) } else { mentions_integer(content, "19") }
            )))
    })
}

fn reached_both(messages: &[Message]) -> bool {
    let has_code = messages.iter().any(|m| matches!(m, Message::Tool { content, is_error: false, .. } if mentions_stock_code(content)));
    let has_price = messages.iter().any(|m| matches!(m, Message::Tool { content, is_error: false, .. } if mentions_integer(content, "19")));
    has_code && has_price
}

fn mentions_stock_code(text: &str) -> bool {
    mentions_code(text, "KX-7731")
}

fn mentions_code(text: &str, code: &str) -> bool {
    text.match_indices(code).any(|(i, _)| {
        !text[..i]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
            && {
                let mut after = text[i + code.len()..].chars();
                let next = after.next();
                !next.is_some_and(|c| c.is_alphanumeric() || matches!(c, '_' | '-'))
                    && !(next == Some('.') && after.next().is_some_and(char::is_alphanumeric))
            }
    })
}

fn mentions_integer(text: &str, number: &str) -> bool {
    text.match_indices(number).any(|(i, _)| {
        let before = text[..i].chars().next_back();
        let tail = &text[i + number.len()..];
        let mut after = tail.chars();
        let first = after.next();
        if before.is_some_and(|c| c.is_numeric() || matches!(c, '-' | '−' | '–' | '—' | '.' | ','))
            || first.is_some_and(char::is_numeric)
        {
            return false;
        }
        if matches!(first, Some('.' | ',')) {
            let fraction: String = after.clone().take_while(|c| c.is_numeric()).collect();
            if !fraction.is_empty() {
                return fraction.len() <= 2 && fraction.bytes().all(|c| c == b'0');
            }
        }
        let grouping_tail = if first.is_some_and(char::is_whitespace) {
            tail
        } else if matches!(first, Some('.' | ',')) {
            after.as_str()
        } else {
            return true;
        };
        let spaces = grouping_tail
            .chars()
            .take_while(|c| c.is_whitespace())
            .count();
        let grouped_digits = grouping_tail
            .chars()
            .skip(spaces)
            .take_while(|c| c.is_numeric())
            .count();
        !(spaces > 0 && grouped_digits >= 3)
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
        Ok("llama-server") => common::llama_server(name),
        // `main` has already refused a `TATI_CTX` that is not a number.
        Ok("ollama-native") => common::Builder::Ollama(
            tati::model::OllamaClient::builder(name).context_size(
                std::env::var("TATI_CTX")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(32_768),
            ),
        ),
        _ => common::ollama_openai(name),
    }
    .api_key_env("TATI_API_KEY")
    .tool_call_mode(mode)
    .default_options(options)
    .timeout(Duration::from_secs(600));
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    Ok(builder.build()?)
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

/// Keep only the suite tasks named in `value` (comma-separated labels), preserving suite order.
fn filter_tasks(suite: &[Task], value: &str) -> Result<Vec<Task>, String> {
    let mut wanted: Vec<&str> = Vec::new();
    for label in value
        .split(',')
        .map(str::trim)
        .filter(|label| !label.is_empty())
    {
        if !suite.iter().any(|task| task.label() == label) {
            return Err(format!("unknown TATI_EVAL_TASKS label: {label}"));
        }
        if wanted.contains(&label) {
            return Err(format!("duplicate TATI_EVAL_TASKS label: {label}"));
        }
        wanted.push(label);
    }
    if wanted.is_empty() {
        return Err("TATI_EVAL_TASKS names no tasks".into());
    }
    Ok(suite
        .iter()
        .copied()
        .filter(|task| wanted.contains(&task.label()))
        .collect())
}

fn parse_seeds(value: &str) -> Result<Vec<u64>, Box<dyn std::error::Error>> {
    let mut seeds = Vec::new();
    for value in value.split(',') {
        let seed: u64 = value
            .trim()
            .parse()
            .map_err(|_| "invalid TATI_EVAL_SEEDS")?;
        if seeds.contains(&seed) {
            return Err("duplicate TATI_EVAL_SEEDS".into());
        }
        seeds.push(seed);
    }
    Ok(seeds)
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
    let suite_tasks: &[Task] = match std::env::var("TATI_EVAL_SUITE").as_deref() {
        Ok("challenge") => &Task::CHALLENGE,
        Ok("baseline") | Err(_) => &Task::ALL,
        Ok(_) => return Err("TATI_EVAL_SUITE must be baseline or challenge".into()),
    };
    let tasks = match std::env::var("TATI_EVAL_TASKS") {
        Ok(value) => filter_tasks(suite_tasks, &value)
            .map_err(|error| -> Box<dyn std::error::Error> { error.into() })?,
        Err(_) => suite_tasks.to_vec(),
    };
    let runs: u64 = std::env::var("TATI_EVAL_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(5);
    let seeds = match std::env::var("TATI_EVAL_SEEDS") {
        Ok(value) => parse_seeds(&value)?,
        Err(std::env::VarError::NotPresent) => (0..runs).collect(),
        Err(error) => return Err(error.into()),
    };
    let runs = seeds.len();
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

    let mut header = format!("{:<26}", "configuration");
    for task in tasks.iter().copied() {
        header.push_str(&format!("{:>22}", task.label()));
    }
    println!("{header}");

    let mut failures = Vec::new();
    for config in CONFIGS {
        if only.as_deref().is_some_and(|label| label != config.label) {
            continue;
        }
        let mut row = format!("{:<26}", config.label);
        for task in tasks.iter().copied() {
            let mut passed = 0;
            for &seed in &seeds {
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
            row.push_str(&format!("{:>22}", format!("{passed}/{runs}")));
        }
        println!("{row}");
    }
    for failure in failures {
        println!("failed: {failure}");
    }
    Ok(())
}

#[cfg(test)]
mod challenge_tests {
    use super::*;

    #[test]
    fn task_filter_keeps_suite_order_and_refuses_unknown_or_duplicate_labels() {
        let filtered = filter_tasks(&Task::ALL, "two tools, tool call").unwrap();
        assert_eq!(filtered, [Task::AddCall, Task::TwoToolSequence]);
        assert!(filter_tasks(&Task::ALL, "nope").is_err());
        assert!(filter_tasks(&Task::ALL, "two tools,two tools").is_err());
        assert!(filter_tasks(&Task::ALL, " ").is_err());
        assert!(filter_tasks(&Task::CHALLENGE, "two tools").is_err());
    }

    #[test]
    fn single_add_checks_accept_both_operand_orders() {
        for (a, b) in [(17, 25), (19, 4), (31, 7)] {
            assert!(single_add_call(&[format!("add({a},{b})")], a, b));
            assert!(single_add_call(&[format!("add({b},{a})")], a, b));
            assert!(!single_add_call(&[], a, b));
        }
    }

    #[test]
    fn finish_reason_takes_precedence_over_generic_error() {
        assert_eq!(
            finish_failure(true, &FinishReason::ContextWindowExceeded, None),
            Some("context window exceeded")
        );
        assert_eq!(
            finish_failure(true, &FinishReason::MaxTokens, None),
            Some("max tokens")
        );
        assert_eq!(
            finish_failure(true, &FinishReason::Error, None),
            Some("model error")
        );
        assert_eq!(finish_failure(false, &FinishReason::EndTurn, None), None);
        assert_eq!(
            finish_failure(true, &FinishReason::EndTurn, Some("wrong answer")),
            Some("model error")
        );
        assert_eq!(
            finish_failure(false, &FinishReason::EndTurn, Some("wrong answer")),
            Some("wrong answer")
        );
        for (reason, expected) in [
            (FinishReason::ToolUse, "unfinished tool use"),
            (FinishReason::MaxTokens, "max tokens"),
            (FinishReason::IterationLimit, "iteration limit"),
            (FinishReason::TokenLimit, "token limit"),
            (
                FinishReason::ContextWindowExceeded,
                "context window exceeded",
            ),
            (FinishReason::Cancelled, "cancelled"),
            (FinishReason::Interrupt, "interrupted"),
            (FinishReason::Error, "model error"),
        ] {
            for has_error in [false, true] {
                assert_eq!(
                    finish_failure(has_error, &reason, Some("wrong answer")),
                    Some(expected)
                );
            }
        }
        assert_eq!(
            finish_failure(false, &FinishReason::Other("unknown".into()), None),
            Some("unexpected finish reason")
        );
        assert_eq!(
            finish_failure(true, &FinishReason::Other("unknown".into()), None),
            Some("model error")
        );
    }

    #[test]
    fn integer_and_code_boundaries_are_checked() {
        assert!(!mentions_integer("4.42", "42"));
        assert!(!mentions_integer("1.23 euros", "23"));
        assert!(!mentions_integer("1,19", "19"));
        assert!(!mentions_integer("142", "42"));
        assert!(mentions_integer("42.", "42"));
        assert!(mentions_integer("19.00 euros", "19"));
        assert!(mentions_integer("23,00", "23"));
        assert!(!mentions_integer("19,000", "19"));
        assert!(!mentions_integer("19.000", "19"));
        assert!(!mentions_integer("19 000", "19"));
        assert!(!mentions_integer("−19", "19"));
        assert!(!mentions_integer("–19", "19"));
        for value in [
            "19\u{00a0}000",
            "19\u{202f}000",
            "19  000",
            "19\t000",
            "19, 000",
            "١19",
            "19٢",
        ] {
            assert!(!mentions_integer(value, "19"), "{value}");
        }
        assert!(!mentions_stock_code("KX-7731.2"));
        assert!(!mentions_code("CEDAR-QVJ.1", "CEDAR-QVJ"));
        assert!(!mentions_code("CEDAR-QVJX", "CEDAR-QVJ"));
        assert!(!mentions_stock_code("éKX-7731"));
        assert!(!mentions_stock_code("kx-7731"));
        assert!(!mentions_stock_code("KX–7731"));
        assert!(!mentions_integer("19.50", "19"));
        assert!(!mentions_integer("19.٢", "19"));
        assert!(!mentions_stock_code("SKX-7731"));
        assert!(mentions_stock_code("KX-7731."));
    }

    #[tokio::test]
    async fn challenge_failure_labels_distinguish_fact_and_order() {
        let mut turns = Task::ChallengeDelegation.script();
        turns[4] = Turn::text("100 credits");
        turns.remove(5);
        let (_, failure) = run_once(
            Arc::new(MockModel::new(turns)),
            Task::ChallengeDelegation,
            CONFIGS[1],
            ContextBudget::new(4096, 1024),
        )
        .await
        .unwrap();
        assert_eq!(failure, Some("wrong specialist fact"));
        let mut turns = Task::ChallengeDelegation.script();
        let add = turns.remove(6);
        turns.insert(0, add);
        let (_, failure) = run_once(
            Arc::new(MockModel::new(turns)),
            Task::ChallengeDelegation,
            CONFIGS[1],
            ContextBudget::new(4096, 1024),
        )
        .await
        .unwrap();
        assert_eq!(failure, Some("wrong tool order"));
    }

    #[test]
    fn baseline_checks_accept_swapped_operands_and_execution_order() {
        assert!(baseline_two_tool_calls(&[
            "add(4,3)".into(),
            "multiply(5,7)".into()
        ]));
        // Batched calls execute concurrently; log order is not the request order.
        assert!(baseline_two_tool_calls(&[
            "multiply(5,7)".into(),
            "add(4,3)".into()
        ]));
        assert!(!baseline_two_tool_calls(&[
            "multiply(5,7)".into(),
            "multiply(7,5)".into()
        ]));
    }

    #[test]
    fn requested_order_comes_from_history_not_execution_log() {
        let batched = vec![
            Message::user("compute"),
            Message::assistant_with_tools(
                "",
                vec![
                    ToolCall::new("c1", "add", json!({"a": 3, "b": 4})),
                    ToolCall::new("c2", "multiply", json!({"a": 7, "b": 5})),
                ],
            ),
        ];
        assert_eq!(requested_names(&batched), ["add", "multiply"]);
        let repeated = vec![Message::assistant_with_tools(
            "",
            vec![
                ToolCall::new("c1", "add", json!({"a": 1, "b": 1})),
                ToolCall::new("c2", "add", json!({"a": 3, "b": 4})),
                ToolCall::new("c3", "multiply", json!({"a": 7, "b": 5})),
            ],
        )];
        assert_ne!(requested_names(&repeated), ["add", "multiply"]);
    }

    #[test]
    fn delegation_must_finish_before_arithmetic() {
        let delegates = Message::assistant_with_tools(
            "",
            vec![
                ToolCall::new("one", "delegate", json!({"role":"stock"})),
                ToolCall::new("two", "delegate", json!({"role":"price"})),
            ],
        );
        let add = Message::assistant_with_tools(
            "",
            vec![ToolCall::new("three", "add", json!({"a":19,"b":4}))],
        );
        assert!(delegates_before_add(&[delegates.clone(), add.clone()]));
        assert!(!delegates_before_add(&[add, delegates]));
        let same_batch = Message::assistant_with_tools(
            "",
            vec![
                ToolCall::new("one", "delegate", json!({"role":"stock"})),
                ToolCall::new("two", "add", json!({"a":19,"b":4})),
            ],
        );
        assert!(!delegates_before_add(&[same_batch]));
    }

    #[test]
    fn specialist_facts_are_bound_to_the_corresponding_role() {
        let calls = Message::assistant_with_tools(
            "",
            vec![
                ToolCall::new("stock-call", "delegate", json!({"role":"stock"})),
                ToolCall::new("price-call", "delegate", json!({"role":"price"})),
            ],
        );
        let stock = Message::tool("stock-call", "delegate", "KX-7731");
        let price = Message::tool("price-call", "delegate", "19 euros");
        assert!(challenge_specialist_facts(&[
            calls.clone(),
            stock.clone(),
            price
        ]));
        let swapped = Message::tool("stock-call", "delegate", "KX-7731 and 19 euros");
        let wrong_price = Message::tool("price-call", "delegate", "190 euros");
        assert!(!challenge_specialist_facts(&[
            calls.clone(),
            Message::tool("stock-call", "delegate", "19 euros"),
            Message::tool("price-call", "delegate", "KX-7731")
        ]));
        assert!(!challenge_specialist_facts(&[
            calls,
            stock,
            swapped,
            wrong_price
        ]));
        let calls = Message::assistant_with_tools(
            "",
            vec![
                ToolCall::new("stock-call", "delegate", json!({"role":"stock"})),
                ToolCall::new("price-call", "delegate", json!({"role":"price"})),
            ],
        );
        assert!(!challenge_specialist_facts(&[
            calls.clone(),
            Message::tool("stock-call", "delegate", "KX-7731"),
            Message::tool("price-call", "delegate", "19.50")
        ]));
        assert!(!challenge_specialist_facts(&[
            calls,
            Message::tool("stock-call", "delegate", "KX-77310"),
            Message::tool("price-call", "delegate", "19")
        ]));
    }

    #[test]
    fn specialist_price_must_be_a_whole_number() {
        let code = Message::tool("id", "delegate", "KX-7731");
        let wrong = Message::tool("id2", "delegate", "190");
        let right = Message::tool("id2", "delegate", "19 euros");
        assert!(!reached_both(&[code.clone(), wrong]));
        assert!(reached_both(&[code.clone(), right]));
        assert!(!reached_both(&[
            code.clone(),
            Message::tool("id2", "delegate", "€19.50")
        ]));
        assert!(!reached_both(&[
            code.clone(),
            Message::tool("id2", "delegate", "19,5")
        ]));
        assert!(!reached_both(&[
            code.clone(),
            Message::tool("id2", "delegate", "-19")
        ]));
        assert!(!reached_both(&[
            code.clone(),
            Message::tool("id2", "delegate", "0.19")
        ]));
        assert!(!reached_both(&[
            Message::tool("id", "delegate", "KX-77310"),
            Message::tool("id2", "delegate", "19 euros")
        ]));
        assert!(!mentions_stock_code("KX-7731-2"));
        assert!(!mentions_stock_code("KX-7731_extra"));
        assert!(mentions_stock_code("KX-7731."));
    }

    #[test]
    fn challenge_requires_both_specialists_and_rejects_extra_calls() {
        let one = Message::assistant_with_tools(
            "",
            vec![ToolCall::new(
                "one",
                "delegate",
                json!({"role":"stock","task":"both facts"}),
            )],
        );
        assert!(!called_both_specialists(&[one]));
        let both = Message::assistant_with_tools(
            "",
            vec![
                ToolCall::new("one", "delegate", json!({"role":"stock","task":"stock"})),
                ToolCall::new("two", "delegate", json!({"role":"price","task":"price"})),
            ],
        );
        assert!(called_both_specialists(std::slice::from_ref(&both)));
        let malformed =
            Message::assistant_with_tools("", vec![ToolCall::new("bad", "delegate", json!({}))]);
        assert!(extra_delegates(&[both.clone(), malformed]));
        let duplicate = Message::assistant_with_tools(
            "",
            vec![ToolCall::new("again", "delegate", json!({"role":"stock"}))],
        );
        assert!(called_both_specialists(std::slice::from_ref(&both)));
        assert!(extra_delegates(&[both, duplicate]));
    }

    #[test]
    fn three_step_checks_accept_swapped_operands_only_in_the_correct_order() {
        let calls = ["add(5,8)", "multiply(3,13)", "add(7,39)"].map(str::to_owned);
        assert!(challenge_math_calls(&calls));
        assert!(!challenge_math_calls(&[
            "add(5,8)".into(),
            "add(7,39)".into(),
            "multiply(3,13)".into()
        ]));
        assert!(!challenge_math_calls(&[]));
    }

    #[test]
    fn explicit_seeds_are_validated() {
        assert_eq!(parse_seeds("0, 1, 2, 3, 6").unwrap(), [0, 1, 2, 3, 6]);
        assert!(parse_seeds("0,0").is_err());
        assert!(parse_seeds("").is_err());
        assert!(parse_seeds("one").is_err());
    }

    #[test]
    fn pressure_prompt_contains_task_and_uses_budget() {
        for window in [4096, 8192] {
            let budget = ContextBudget::new(window, 1024)
                .with_protocol_overhead(ContextBudget::default().protocol_overhead());
            let prompt = task_prompt(Task::Pressure, budget);
            let estimate = CharTokenEstimator::default().count(&prompt);
            assert!(prompt.contains("CEDAR-QVJ; quantity 31"));
            assert!(prompt.ends_with(Task::Pressure.prompt()));
            assert!(estimate >= budget.available() * 65 / 100);
            assert!(estimate <= budget.available() * 75 / 100);
        }
    }

    #[tokio::test]
    async fn challenge_scripts_pass_at_both_context_sizes() {
        let config = CONFIGS[1];
        for window in [4096, 8192] {
            let budget = ContextBudget::new(window, 1024)
                .with_protocol_overhead(ContextBudget::default().protocol_overhead());
            for task in Task::CHALLENGE {
                let model = Arc::new(MockModel::new(task.script()));
                let (_, failure) = run_once(model.clone(), task, config, budget).await.unwrap();
                assert_eq!(failure, None, "{} at {window}", task.label());
                if task == Task::Pressure {
                    let requests = model.requests();
                    let expected = task_prompt(task, budget);
                    assert!(
                        requests[0]
                            .messages
                            .iter()
                            .any(|message| message.content() == expected)
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn delegation_without_add_reports_missing_tool_call() {
        let mut turns = Task::ChallengeDelegation.script();
        turns.remove(6);
        let model = Arc::new(MockModel::new(turns));
        let (_, failure) = run_once(
            model,
            Task::ChallengeDelegation,
            CONFIGS[1],
            ContextBudget::new(4096, 1024),
        )
        .await
        .unwrap();
        assert_eq!(failure, Some("wrong tool calls"));
    }

    #[tokio::test]
    async fn correct_answer_without_required_tools_fails() {
        let config = CONFIGS[1];
        for task in Task::CHALLENGE {
            let model = Arc::new(MockModel::new([Turn::text("46 KX-7731 23 CEDAR-QVJ 38")]));
            let (_, failure) = run_once(model, task, config, ContextBudget::new(4096, 1024))
                .await
                .unwrap();
            assert!(
                failure.is_some(),
                "{} accepted missing tool calls",
                task.label()
            );
        }
    }
}
