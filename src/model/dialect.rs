//! [`Dialect`]: how one OpenAI-compatible provider spells generation options.

use std::fmt;

use serde_json::{Map, Value, json};

use super::types::{GenerationOptions, ModelInfo, Thinking, ToolChoice};
use crate::error::ModelError;

/// How an OpenAI-compatible server spells [`GenerationOptions`] and which constraints it
/// enforces. The rest of the wire format (messages, tools, response format, streaming) is
/// shared by every dialect.
///
/// Implement this to support another compatible provider and inject it with
/// [`OpenAiCompatBuilder::dialect`](super::OpenAiCompatBuilder::dialect). A dialect belongs to
/// one client, and a client to one model, so it may also hold what that model accepts. Refuse a
/// setting it cannot send with [`ModelError::InvalidRequest`]; never drop it silently.
///
/// A provider whose wire format is not OpenAI-compatible is not a dialect: it implements
/// [`ChatModel`](super::ChatModel) in its own client.
pub trait Dialect: fmt::Debug + Send + Sync {
    /// Stable provider identifier for origin-scoped opaque reasoning, if supported.
    fn provider_id(&self) -> Option<&str> {
        None
    }

    /// Read a complete opaque payload from a response message or stream delta, if present.
    /// A stream delta must contain the complete payload, not a fragment.
    fn read_opaque_reasoning(&self, _message: &Value) -> Option<Value> {
        None
    }

    /// Write an origin-matched opaque payload to an assistant wire message.
    fn opaque_reasoning(&self, _data: &Value, _message: &mut Map<String, Value>) {}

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

    /// Write the `reasoning` a model gave with an assistant turn into that turn's wire
    /// `message`. Called only for the turns after the latest user message, the ones a model
    /// still working through its tools needs to see again. The default writes nothing, since a
    /// server may reject a field it does not know.
    fn reasoning(&self, _reasoning: &str, _message: &mut Map<String, Value>) {}

    /// Write the fields for `thinking` into `body`. The default refuses every mode.
    fn thinking(&self, mode: Thinking, _body: &mut Map<String, Value>) -> Result<(), ModelError> {
        Err(ModelError::InvalidRequest(format!(
            "{mode:?} {NOT_SUPPORTED} {self:?}; see Dialect on the client builder"
        )))
    }

    /// Path, after the base URL, that counts the tokens of a chat request sent to it as the
    /// body. The default says the server has none, so the client estimates.
    fn count_path(&self) -> Option<&'static str> {
        None
    }

    /// The count in the reply from [`count_path`](Self::count_path).
    fn read_count(&self, _reply: &Value) -> Option<usize> {
        None
    }

    /// Path, from the server's root (the base URL without a trailing `/v1`), that describes
    /// the model being served. The default says the server has none.
    fn facts_path(&self) -> Option<&'static str> {
        None
    }

    /// The facts in the reply from [`facts_path`](Self::facts_path). Leave what the server
    /// does not say as `None`.
    fn read_facts(&self, _reply: &Value) -> ModelInfo {
        ModelInfo::default()
    }

    /// Write the fields for a forced `choice` (never [`ToolChoice::Auto`], which needs none)
    /// into `body`. The default refuses, because a server that ignores the field would look
    /// like it had obeyed. For a server that does enforce it, call [`standard_tool_choice`].
    fn tool_choice(
        &self,
        choice: &ToolChoice,
        _body: &mut Map<String, Value>,
    ) -> Result<(), ModelError> {
        Err(ModelError::InvalidRequest(format!(
            "tool choice {choice:?} is not supported by {self:?}; \
             see Dialect on the client builder"
        )))
    }
}

/// Write a forced `choice` as OpenAI spells it: `required`, or the named function.
/// [`ToolChoice::Auto`] writes nothing. For a [`Dialect`] of a server that enforces it.
pub fn standard_tool_choice(choice: &ToolChoice, body: &mut Map<String, Value>) {
    let value = match choice {
        ToolChoice::Auto => return,
        ToolChoice::Any => json!("required"),
        ToolChoice::Tool(name) => json!({"type": "function", "function": {"name": name}}),
    };
    body.insert("tool_choice".into(), value);
}

/// An unknown server: standard field names and no thinking control. The default.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericDialect;

impl Dialect for GenericDialect {}

const NOT_SUPPORTED: &str = "is not supported by";

/// Whether `error` is a client refusing to switch thinking off, before anything is sent, in
/// the words of the default [`Dialect::thinking`]. A server's own errors are not.
pub(crate) fn refuses_thinking_off(error: &ModelError) -> bool {
    matches!(error, ModelError::InvalidRequest(message)
        if message.starts_with(&format!("{:?} {NOT_SUPPORTED}", Thinking::Off)))
}

/// Ollama: `reasoning_effort` as a switch, `none` for `Off` and `medium` for `On`. Qwen3.5
/// treats `low`, `medium` and `high` the same, so there are no levels.
///
/// A forced tool choice, `top_k` and `min_p` are refused: Ollama's OpenAI-compatible endpoint
/// ignores those fields.
#[derive(Debug, Clone, Copy, Default)]
pub struct OllamaDialect;

impl Dialect for OllamaDialect {
    fn sampling(
        &self,
        options: &GenerationOptions,
        body: &mut Map<String, Value>,
    ) -> Result<(), ModelError> {
        let ignored = [
            ("top_k", options.top_k.is_some()),
            ("min_p", options.min_p.is_some()),
        ];
        if let Some((name, _)) = ignored.iter().find(|(_, set)| *set) {
            return Err(ModelError::InvalidRequest(format!(
                "Ollama's OpenAI-compatible endpoint ignores `{name}`: leave it unset, set it \
                 in the Modelfile, or use llama-server"
            )));
        }
        standard_sampling(options, body);
        Ok(())
    }

    fn reasoning(&self, reasoning: &str, message: &mut Map<String, Value>) {
        message.insert("reasoning".into(), json!(reasoning));
    }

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
///
/// A forced tool choice is refused: with Qwen3.5 the server accepts the field but does not
/// reliably enforce it.
#[derive(Debug, Clone, Copy, Default)]
pub struct LlamaServerDialect;

impl Dialect for LlamaServerDialect {
    fn count_path(&self) -> Option<&'static str> {
        Some("/chat/completions/input_tokens")
    }

    fn read_count(&self, reply: &Value) -> Option<usize> {
        usize::try_from(reply.get("input_tokens")?.as_u64()?).ok()
    }

    fn facts_path(&self) -> Option<&'static str> {
        Some("/props")
    }

    fn read_facts(&self, reply: &Value) -> ModelInfo {
        let flag = |group: &str, name: &str| reply.get(group)?.get(name)?.as_bool();
        ModelInfo {
            context_window: reply
                .get("default_generation_settings")
                .and_then(|v| v.get("n_ctx"))
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|n| *n > 0),
            vision: flag("modalities", "vision"),
            // The server does not say whether the model can think.
            thinking: None,
            tools: flag("chat_template_caps", "supports_tools"),
        }
    }

    fn reasoning(&self, reasoning: &str, message: &mut Map<String, Value>) {
        message.insert("reasoning_content".into(), json!(reasoning));
    }

    fn thinking(&self, mode: Thinking, body: &mut Map<String, Value>) -> Result<(), ModelError> {
        let on = match mode {
            Thinking::Off => false,
            Thinking::On => true,
        };
        body.insert(
            "chat_template_kwargs".into(),
            json!({"enable_thinking": on}),
        );
        // Some chat templates read the effort instead of the switch.
        if !on {
            body.insert("reasoning_effort".into(), json!("none"));
        }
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
