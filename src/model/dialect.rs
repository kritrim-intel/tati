//! [`Dialect`]: how one OpenAI-compatible provider spells generation options.

use std::fmt;

use serde_json::{Map, Value, json};

use super::types::{GenerationOptions, Thinking};
use crate::error::ModelError;

/// How an OpenAI-compatible server spells [`GenerationOptions`]. The rest of the wire format
/// (messages, tools, response format, streaming) is shared by every dialect.
///
/// Implement this to support another compatible provider and inject it with
/// [`OpenAiCompatBuilder::dialect`](super::OpenAiCompatBuilder::dialect). A dialect belongs to
/// one client, and a client to one model, so it may also hold what that model accepts. Refuse a
/// setting it cannot send with [`ModelError::InvalidRequest`]; never drop it silently.
///
/// A provider whose wire format is not OpenAI-compatible is not a dialect: it implements
/// [`ChatModel`](super::ChatModel) in its own client.
pub trait Dialect: fmt::Debug + Send + Sync {
    /// Write every set option except `thinking` into `body`. The default is
    /// [`standard_sampling`]; call it first to rename or refuse single fields.
    fn sampling(
        &self,
        options: &GenerationOptions,
        body: &mut Map<String, Value>,
    ) -> Result<(), ModelError> {
        standard_sampling(options, body);
        Ok(())
    }

    /// Write the fields for `thinking` into `body`. The default refuses every mode.
    fn thinking(&self, mode: Thinking, _body: &mut Map<String, Value>) -> Result<(), ModelError> {
        Err(ModelError::InvalidRequest(format!(
            "{mode:?} is not supported by {self:?}; see Dialect on the client builder"
        )))
    }
}

/// An unknown server: standard field names and no thinking control. The default.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericDialect;

impl Dialect for GenericDialect {}

/// Ollama: `reasoning_effort` as a switch, `none` for `Off` and `medium` for `On`. Qwen3.5
/// treats `low`, `medium` and `high` the same, so there are no levels.
#[derive(Debug, Clone, Copy, Default)]
pub struct OllamaDialect;

impl Dialect for OllamaDialect {
    fn thinking(&self, mode: Thinking, body: &mut Map<String, Value>) -> Result<(), ModelError> {
        let effort = match mode {
            Thinking::Off => "none",
            Thinking::On => "medium",
        };
        body.insert("reasoning_effort".into(), json!(effort));
        Ok(())
    }
}

/// `llama-server`: `chat_template_kwargs.enable_thinking`.
#[derive(Debug, Clone, Copy, Default)]
pub struct LlamaServerDialect;

impl Dialect for LlamaServerDialect {
    fn thinking(&self, mode: Thinking, body: &mut Map<String, Value>) -> Result<(), ModelError> {
        let on = match mode {
            Thinking::Off => false,
            Thinking::On => true,
        };
        body.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": on}),
        );
        Ok(())
    }
}

/// Write every set option except `thinking` under its usual OpenAI-compatible name.
pub fn standard_sampling(options: &GenerationOptions, body: &mut Map<String, Value>) {
    let mut set = |key: &str, value: Option<Value>| {
        if let Some(value) = value {
            body.insert(key.into(), value);
        }
    };
    set("temperature", options.temperature.map(number));
    set("top_p", options.top_p.map(number));
    set("max_tokens", options.max_tokens.map(|v| json!(v)));
    set(
        "stop",
        (!options.stop.is_empty()).then(|| json!(options.stop)),
    );
    set("seed", options.seed.map(|v| json!(v)));
    set("top_k", options.top_k.map(|v| json!(v)));
    set("min_p", options.min_p.map(number));
    set("presence_penalty", options.presence_penalty.map(number));
    set("frequency_penalty", options.frequency_penalty.map(number));
}

/// An `f32` as a JSON number without widening noise (`0.7` stays `0.7`).
fn number(v: f32) -> Value {
    v.to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}
