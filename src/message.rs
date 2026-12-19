//! Conversation messages shared by every layer.

mod content;
mod price;

use std::ops::{Add, AddAssign};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(crate) use content::result_text;
pub use content::{ContentBlock, DocumentFormat, DocumentSource, ImageFormat, ImageSource};
pub use price::{PriceError, TokenPrice};

/// A tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Call id; the matching [`Message::Tool`] result echoes it.
    pub id: String,
    /// Exact tool name.
    pub name: String,
    /// Arguments as JSON (an object for well-formed calls).
    pub arguments: Value,
}

impl ToolCall {
    /// Build a tool call.
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Value) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }
}

/// Token accounting for one or more model calls.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    /// Prompt tokens.
    pub input_tokens: u64,
    /// Completion tokens.
    pub output_tokens: u64,
    /// Prompt tokens served from a cache, when the server reports it.
    #[serde(default)]
    pub cached_tokens: u64,
}

impl Usage {
    /// Prompt plus completion tokens (saturating).
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }
}

/// Sums saturate at `u64::MAX`: counts come from servers, so they must never panic.
impl Add for Usage {
    type Output = Usage;

    fn add(self, rhs: Usage) -> Usage {
        Usage {
            input_tokens: self.input_tokens.saturating_add(rhs.input_tokens),
            output_tokens: self.output_tokens.saturating_add(rhs.output_tokens),
            cached_tokens: self.cached_tokens.saturating_add(rhs.cached_tokens),
        }
    }
}

impl AddAssign for Usage {
    fn add_assign(&mut self, rhs: Usage) {
        *self = *self + rhs;
    }
}

/// Provider-specific reasoning that must only be replayed to its originating model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpaqueReasoning {
    /// Stable provider identifier.
    pub provider: String,
    /// Originating model identifier.
    pub model: String,
    /// Provider-owned JSON payload.
    pub data: Value,
}

impl OpaqueReasoning {
    /// Return the payload only when both provider and model match exactly.
    pub fn for_origin(&self, provider: &str, model: &str) -> Option<&Value> {
        (self.provider == provider && self.model == model).then_some(&self.data)
    }
}

/// A single message in a conversation.
///
/// Serialized with a lowercase `role` tag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "role", rename_all = "lowercase")]
pub enum Message {
    /// Instructions for the model.
    System {
        /// Message text.
        content: String,
    },
    /// Input from the user.
    User {
        /// Message text.
        content: String,
    },
    /// A model reply, possibly requesting tool calls.
    Assistant {
        /// Answer text (empty when the reply is only tool calls).
        content: String,
        /// Thinking text from reasoning models, kept apart from the answer.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        reasoning: Option<String>,
        /// Opaque provider-specific reasoning, scoped to its origin.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        opaque_reasoning: Option<Box<OpaqueReasoning>>,
        /// Tools the model asked to run.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        tool_calls: Vec<ToolCall>,
        /// Token usage of the call that produced this message.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        usage: Option<Usage>,
    },
    /// The result of a tool call, fed back to the model.
    Tool {
        /// Id of the [`ToolCall`] this answers.
        call_id: String,
        /// Name of the tool that ran.
        tool_name: String,
        /// Output text, or the error text when `is_error` is set.
        content: String,
        /// Whether the call failed.
        #[serde(default)]
        is_error: bool,
        /// Further parts of the result, after `content`.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        blocks: Vec<ContentBlock>,
    },
}

impl Message {
    /// A system message.
    pub fn system(content: impl Into<String>) -> Self {
        Message::System {
            content: content.into(),
        }
    }

    /// A user message.
    pub fn user(content: impl Into<String>) -> Self {
        Message::User {
            content: content.into(),
        }
    }

    /// A plain assistant reply with no tool calls, reasoning or usage.
    pub fn assistant(content: impl Into<String>) -> Self {
        Message::Assistant {
            opaque_reasoning: None,
            content: content.into(),
            reasoning: None,
            tool_calls: Vec::new(),
            usage: None,
        }
    }

    /// An assistant reply that requests tool calls.
    pub fn assistant_with_tools(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Message::Assistant {
            opaque_reasoning: None,
            content: content.into(),
            reasoning: None,
            tool_calls,
            usage: None,
        }
    }

    /// A successful tool result.
    pub fn tool(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Message::Tool {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            content: content.into(),
            is_error: false,
            blocks: Vec::new(),
        }
    }

    /// A failed tool result the model should see.
    pub fn tool_error(
        call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Message::Tool {
            call_id: call_id.into(),
            tool_name: tool_name.into(),
            content: content.into(),
            is_error: true,
            blocks: Vec::new(),
        }
    }

    /// The message text, whatever the variant. A tool result may hold more in
    /// [`blocks`](Message::blocks).
    pub fn content(&self) -> &str {
        match self {
            Message::System { content }
            | Message::User { content }
            | Message::Assistant { content, .. }
            | Message::Tool { content, .. } => content,
        }
    }

    /// Extra blocks of a tool result; empty for other variants.
    pub fn blocks(&self) -> &[ContentBlock] {
        match self {
            Message::Tool { blocks, .. } => blocks,
            _ => &[],
        }
    }

    /// Tool calls requested by an assistant message; empty for other variants.
    pub fn tool_calls(&self) -> &[ToolCall] {
        match self {
            Message::Assistant { tool_calls, .. } => tool_calls,
            _ => &[],
        }
    }
}

/// One line describing a tool call as text, for a reply that is kept in the history
/// without its (rejected) calls.
pub(crate) fn call_note(id: &str, name: &str, arguments: &str) -> String {
    format!("[tool call {id} `{name}` with arguments {arguments}]")
}

/// A rejected reply as text: its own text, then one note per call.
pub(crate) fn reply_text(content: &str, notes: impl IntoIterator<Item = String>) -> String {
    let mut text = content.to_owned();
    for note in notes {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&note);
    }
    text
}

/// Where the turn in progress starts: just after the latest user message. Reasoning from
/// before it is neither sent to the server nor counted against the context budget.
pub(crate) fn current_turn_start(messages: &[Message]) -> usize {
    messages
        .iter()
        .rposition(|m| matches!(m, Message::User { .. }))
        .map_or(0, |i| i + 1)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn user_message_serializes_with_role_tag() {
        let v = serde_json::to_value(Message::user("hi")).unwrap();
        assert_eq!(v, json!({"role": "user", "content": "hi"}));
    }

    #[test]
    fn plain_assistant_omits_optional_fields() {
        let v = serde_json::to_value(Message::assistant("ok")).unwrap();
        assert_eq!(v, json!({"role": "assistant", "content": "ok"}));
    }

    #[test]
    fn assistant_with_everything_round_trips() {
        let msg = Message::Assistant {
            opaque_reasoning: None,
            content: "calling".into(),
            reasoning: Some("think".into()),
            tool_calls: vec![ToolCall::new("c1", "add", json!({"a": 1, "b": 2}))],
            usage: Some(Usage {
                input_tokens: 10,
                output_tokens: 5,
                cached_tokens: 2,
            }),
        };
        let text = serde_json::to_string(&msg).unwrap();
        let back: Message = serde_json::from_str(&text).unwrap();
        assert_eq!(back, msg);
        assert_eq!(back.tool_calls()[0].id, "c1");
    }

    #[test]
    fn tool_message_round_trips_with_error_flag() {
        let msg = Message::tool_error("c1", "add", "boom");
        let v = serde_json::to_value(&msg).unwrap();
        assert_eq!(
            v,
            json!({"role": "tool", "call_id": "c1", "tool_name": "add",
                   "content": "boom", "is_error": true})
        );
        assert_eq!(serde_json::from_value::<Message>(v).unwrap(), msg);
    }

    #[test]
    fn tool_message_defaults_is_error_to_false_when_missing() {
        let v = json!({"role": "tool", "call_id": "c", "tool_name": "t", "content": "x"});
        let msg: Message = serde_json::from_value(v).unwrap();
        assert_eq!(msg, Message::tool("c", "t", "x"));
    }

    #[test]
    fn unknown_role_is_rejected() {
        let v = json!({"role": "robot", "content": "x"});
        assert!(serde_json::from_value::<Message>(v).is_err());
    }

    #[test]
    fn content_and_tool_calls_accessors_cover_every_variant() {
        assert_eq!(Message::system("s").content(), "s");
        assert_eq!(Message::tool("c", "t", "out").content(), "out");
        assert!(Message::user("u").tool_calls().is_empty());
        let call = ToolCall::new("c", "t", json!({}));
        let msg = Message::assistant_with_tools("", vec![call.clone()]);
        assert_eq!(msg.tool_calls(), &[call]);
    }

    #[test]
    fn usage_adds_and_totals() {
        let mut a = Usage {
            input_tokens: 3,
            output_tokens: 4,
            cached_tokens: 1,
        };
        a += Usage {
            input_tokens: 7,
            output_tokens: 6,
            cached_tokens: 0,
        };
        assert_eq!(a.input_tokens, 10);
        assert_eq!(a.output_tokens, 10);
        assert_eq!(a.cached_tokens, 1);
        assert_eq!(a.total_tokens(), 20);
    }
}
