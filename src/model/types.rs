//! Request and response types for [`ChatModel`](super::ChatModel).

use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::message::{Message, Usage};

/// A tool the model may call, as advertised in a request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    /// Exact tool name.
    pub name: String,
    /// What the tool does, shown to the model.
    pub description: String,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
}

/// The shape the model's answer must take.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    /// Free text (the default behavior).
    Text,
    /// Any valid JSON object.
    JsonObject,
    /// JSON matching a schema.
    JsonSchema {
        /// Schema name.
        name: String,
        /// The JSON Schema.
        schema: Value,
        /// Ask the server to enforce the schema strictly.
        #[serde(default)]
        strict: bool,
    },
}

/// Whether the model may, must, or must in one particular way call a tool.
///
/// `Any` and `Tool` are constraints the server has to enforce. A client refuses them with
/// `ModelError::InvalidRequest` unless its [`Dialect`](super::Dialect) says the server does,
/// and neither `OllamaDialect` nor `LlamaServerDialect` does.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides. The same as leaving the choice unset.
    #[default]
    Auto,
    /// The model must call at least one of the offered tools.
    Any,
    /// The model must call the offered tool with this name.
    Tool(String),
}

/// How much a model should think before answering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Thinking {
    /// No thinking.
    Off,
    /// Thinking at the provider's default depth.
    On,
}

/// Sampling and length controls. Unset fields use the server default.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct GenerationOptions {
    /// Sampling temperature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    /// Nucleus sampling mass.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    /// Cap on generated tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    /// Sequences that stop generation.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    /// Sampling seed for reproducible output.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Sample only from the `k` most likely tokens. Honored by `llama-server`; refused for
    /// Ollama, whose OpenAI-compatible endpoint ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    /// Drop tokens whose probability is below this share of the best token's. Honored by
    /// `llama-server`; refused for Ollama, whose OpenAI-compatible endpoint ignores it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    /// Penalty for tokens that already appeared, regardless of count.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    /// Penalty that grows with how often a token already appeared.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    /// Thinking for models that support it, such as Qwen3.5. `None` leaves the server and
    /// chat template default. How it is sent depends on the client's
    /// [`Dialect`](super::Dialect); a mode the dialect cannot express is refused with
    /// `ModelError::InvalidRequest`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,
}

impl GenerationOptions {
    /// These options with every unset field filled from `defaults`. A field set here wins;
    /// `stop` counts as set when non-empty.
    pub fn over(&self, defaults: &GenerationOptions) -> GenerationOptions {
        GenerationOptions {
            temperature: self.temperature.or(defaults.temperature),
            top_p: self.top_p.or(defaults.top_p),
            max_tokens: self.max_tokens.or(defaults.max_tokens),
            stop: if self.stop.is_empty() {
                defaults.stop.clone()
            } else {
                self.stop.clone()
            },
            seed: self.seed.or(defaults.seed),
            top_k: self.top_k.or(defaults.top_k),
            min_p: self.min_p.or(defaults.min_p),
            presence_penalty: self.presence_penalty.or(defaults.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(defaults.frequency_penalty),
            thinking: self.thinking.or(defaults.thinking),
        }
    }
}

/// A smaller context window a model can run a request in, as answered by
/// [`ChatModel::smaller_window`](super::ChatModel::smaller_window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowShrink {
    /// The window the request would use now, in tokens.
    pub from: u32,
    /// The smaller window to set in [`ChatRequest::context_window`].
    pub to: u32,
}

/// One request to a chat model.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ChatRequest {
    /// The conversation so far.
    pub messages: Vec<Message>,
    /// Tools the model may call.
    #[serde(default)]
    pub tools: Vec<ToolSpec>,
    /// Whether a tool must be called. `None` leaves it to the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    /// Required answer shape.
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Sampling and length controls.
    #[serde(default)]
    pub options: GenerationOptions,
    /// Provider-specific fields passed through untouched (for example a grammar).
    ///
    /// Typed fields own their wire keys (`model`, `stream`, `stream_options`, `messages`,
    /// `tools`, `temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `response_format`). A
    /// key colliding with one is rejected with `ModelError::InvalidRequest` when the request
    /// is sent; it never overwrites a typed field. The optional sampling fields (`top_k`,
    /// `min_p`, the penalties, `thinking`) own their keys only while set, as does
    /// `tool_choice` while it is `Any` or `Tool`.
    #[serde(default)]
    pub extra: Map<String, Value>,
    /// A smaller context window for this request only, in tokens. Only a client that sets
    /// the window itself ([`OllamaClient`](super::OllamaClient)) uses it, and never to make
    /// the window larger than its own. The agent loop sets it after an out-of-memory failure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u32>,
    /// Who watches `Retry` backoffs for this request. Not serialized and ignored by
    /// equality; see [`RetryObserver`](super::RetryObserver).
    #[serde(skip)]
    pub observer: super::RequestObserver,
}

impl ChatRequest {
    /// A request for these messages with every other field at its default.
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }

    /// Set the advertised tools.
    pub fn with_tools(mut self, tools: Vec<ToolSpec>) -> Self {
        self.tools = tools;
        self
    }

    /// Set whether a tool must be called.
    pub fn with_tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = Some(choice);
        self
    }

    /// Set the required answer shape.
    pub fn with_response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }

    /// Set the generation options.
    pub fn with_options(mut self, options: GenerationOptions) -> Self {
        self.options = options;
        self
    }

    /// Let `observer` watch the `Retry` backoffs of this request, wherever it is polled.
    pub fn with_observer(mut self, observer: std::sync::Arc<dyn super::RetryObserver>) -> Self {
        self.observer = super::RequestObserver::new(observer);
        self
    }

    /// Add one provider-specific field.
    pub fn with_extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }
}

/// Why a model call or an agent run ended.
///
/// The named variants are framework values. Provider strings map onto them through
/// [`FinishReason::from_provider`]; anything unrecognized is kept verbatim in
/// [`FinishReason::Other`], so unknown values round-trip.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FinishReason {
    /// The model finished its answer.
    EndTurn,
    /// The model stopped to call tools.
    ToolUse,
    /// The output hit the token limit.
    MaxTokens,
    /// The run was cancelled.
    Cancelled,
    /// An agent run used all its iterations.
    IterationLimit,
    /// An agent run reached one of its token limits (see `RunLimits`).
    TokenLimit,
    /// The prompt overflowed the context window.
    ContextWindowExceeded,
    /// An agent run ended because a model call failed.
    Error,
    /// An agent run is paused, waiting for answers (see `Context::pause`).
    Interrupt,
    /// A value tati does not model.
    Other(String),
}

impl FinishReason {
    /// The stable wire name.
    pub fn as_str(&self) -> &str {
        match self {
            FinishReason::EndTurn => "end_turn",
            FinishReason::ToolUse => "tool_use",
            FinishReason::MaxTokens => "max_tokens",
            FinishReason::Cancelled => "cancelled",
            FinishReason::IterationLimit => "iteration_limit",
            FinishReason::TokenLimit => "token_limit",
            FinishReason::ContextWindowExceeded => "context_window_exceeded",
            FinishReason::Error => "error",
            FinishReason::Interrupt => "interrupt",
            FinishReason::Other(s) => s,
        }
    }

    /// Parse a framework name; unknown text becomes [`FinishReason::Other`].
    pub fn parse(s: &str) -> Self {
        match s {
            "end_turn" => FinishReason::EndTurn,
            "tool_use" => FinishReason::ToolUse,
            "max_tokens" => FinishReason::MaxTokens,
            "cancelled" => FinishReason::Cancelled,
            "iteration_limit" => FinishReason::IterationLimit,
            "token_limit" => FinishReason::TokenLimit,
            "context_window_exceeded" => FinishReason::ContextWindowExceeded,
            "error" => FinishReason::Error,
            "interrupt" => FinishReason::Interrupt,
            other => FinishReason::Other(other.to_owned()),
        }
    }

    /// Map an OpenAI-compatible `finish_reason` string to a framework value.
    pub fn from_provider(s: &str) -> Self {
        match s {
            "stop" => FinishReason::EndTurn,
            "tool_calls" | "function_call" => FinishReason::ToolUse,
            "length" => FinishReason::MaxTokens,
            other => FinishReason::Other(other.to_owned()),
        }
    }
}

impl fmt::Display for FinishReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Serialize for FinishReason {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(self.as_str())
    }
}

impl<'de> Deserialize<'de> for FinishReason {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(FinishReason::parse(&String::deserialize(d)?))
    }
}

/// How long one model call took.
///
/// ```
/// use std::time::Duration;
/// use tati::model::Timing;
///
/// let mut timing = Timing::new(Duration::from_secs(2));
/// timing.time_to_first_token = Some(Duration::from_millis(300));
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Timing {
    /// From sending the request to the end of the reply.
    pub duration: Duration,
    /// From sending the request to the first answer, reasoning or tool-call output. `None`
    /// for a call that was not streamed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub time_to_first_token: Option<Duration>,
    /// What the server measured itself, when it sends `timings`, as `llama-server` does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub server: Option<ServerTiming>,
}

impl Timing {
    /// A call that took `duration`, with nothing else known.
    pub fn new(duration: Duration) -> Self {
        Self {
            duration,
            ..Self::default()
        }
    }
}

/// The figures a server reports about its own work.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
#[non_exhaustive]
pub struct ServerTiming {
    /// Time spent evaluating the prompt.
    pub prompt: Option<Duration>,
    /// Time spent generating the reply.
    pub generation: Option<Duration>,
    /// Prompt evaluation speed.
    pub prompt_tokens_per_second: Option<f64>,
    /// Generation speed.
    pub output_tokens_per_second: Option<f64>,
}

/// A complete model reply.
///
/// Equality ignores [`timing`](ChatResponse::timing): two equal responses are the same reply.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatResponse {
    /// The reply; always [`Message::Assistant`].
    pub message: Message,
    /// Token usage of this call.
    pub usage: Usage,
    /// Model name the server reported.
    pub model: String,
    /// Why generation stopped.
    pub finish_reason: FinishReason,
    /// How long the call took; `None` when the model does not measure it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timing: Option<Timing>,
}

impl PartialEq for ChatResponse {
    fn eq(&self, other: &Self) -> bool {
        self.message == other.message
            && self.usage == other.usage
            && self.model == other.model
            && self.finish_reason == other.finish_reason
    }
}

/// What a request costs in tokens, and how the figure was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenCount {
    /// Counted by the server with the model's own tokenizer and template.
    Exact(usize),
    /// Estimated by the client. Not a guarantee that the request fits.
    Estimated(usize),
}

impl TokenCount {
    /// The number of tokens, however it was found.
    pub fn tokens(self) -> usize {
        match self {
            TokenCount::Exact(n) | TokenCount::Estimated(n) => n,
        }
    }
}

/// What the server says about the model. An unknown fact is `None`, never a guess.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelInfo {
    /// The window the server will really use, not the model's maximum.
    pub context_window: Option<usize>,
    /// Whether the model reads images.
    pub vision: Option<bool>,
    /// Whether the model can think before answering.
    pub thinking: Option<bool>,
    /// Whether the model calls tools natively.
    pub tools: Option<bool>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn finish_reason_round_trips_known_and_unknown_values() {
        for reason in [
            FinishReason::EndTurn,
            FinishReason::ToolUse,
            FinishReason::MaxTokens,
            FinishReason::Cancelled,
            FinishReason::IterationLimit,
            FinishReason::TokenLimit,
            FinishReason::ContextWindowExceeded,
            FinishReason::Error,
            FinishReason::Other("content_filter".into()),
        ] {
            let v = serde_json::to_value(&reason).unwrap();
            assert_eq!(serde_json::from_value::<FinishReason>(v).unwrap(), reason);
        }
        assert_eq!(
            serde_json::to_value(FinishReason::ToolUse).unwrap(),
            json!("tool_use")
        );
        assert_eq!(
            serde_json::to_value(FinishReason::Error).unwrap(),
            json!("error")
        );
        assert_eq!(
            serde_json::from_value::<FinishReason>(json!("weird")).unwrap(),
            FinishReason::Other("weird".into())
        );
    }

    #[test]
    fn provider_values_map_to_framework_values() {
        assert_eq!(FinishReason::from_provider("stop"), FinishReason::EndTurn);
        assert_eq!(
            FinishReason::from_provider("tool_calls"),
            FinishReason::ToolUse
        );
        assert_eq!(
            FinishReason::from_provider("length"),
            FinishReason::MaxTokens
        );
        assert_eq!(
            FinishReason::from_provider("content_filter"),
            FinishReason::Other("content_filter".into())
        );
    }

    #[test]
    fn request_defaults_are_empty_and_extra_is_kept() {
        let req = ChatRequest::new(vec![Message::user("hi")])
            .with_extra("top_k", json!(40))
            .with_response_format(ResponseFormat::JsonObject);
        assert!(req.tools.is_empty());
        assert_eq!(req.extra["top_k"], json!(40));
        let back: ChatRequest =
            serde_json::from_value(serde_json::to_value(&req).unwrap()).unwrap();
        assert_eq!(back, req);
    }

    #[test]
    fn json_schema_format_serializes_with_type_tag() {
        let f = ResponseFormat::JsonSchema {
            name: "answer".into(),
            schema: json!({"type": "object"}),
            strict: true,
        };
        let v = serde_json::to_value(&f).unwrap();
        assert_eq!(v["type"], "json_schema");
        assert_eq!(serde_json::from_value::<ResponseFormat>(v).unwrap(), f);
    }
}
