//! The state a run reads and updates.

use serde_json::{Map, Value};

use crate::message::{Message, Usage};

/// Conversation history and running totals, passed into a run and handed back in the
/// [`AgentResponse`](super::AgentResponse).
///
/// An [`Agent`](crate::agent::Agent) is stateless: all continuity lives here. `messages`
/// holds the conversation without the system prompt, which the loop prepends on every model
/// call. Reuse the returned context to continue the conversation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Context {
    /// Conversation so far, without the system prompt.
    pub messages: Vec<Message>,
    /// Token usage summed over every model call made with this context.
    pub usage: Usage,
    /// Free-form data for callers (for example a session id); the loop never reads it.
    pub metadata: Map<String, Value>,
}

impl Context {
    /// An empty context.
    pub fn new() -> Self {
        Self::default()
    }

    /// A context that starts from existing history.
    pub fn with_messages(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }
}
