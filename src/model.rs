//! Model layer: a backend that turns messages into a reply.

use crate::{Result, message::Message};

/// A language-model backend (local or remote).
pub trait Model {
    /// Generate the next assistant message for a conversation.
    fn complete(&self, messages: &[Message]) -> Result<Message>;
}

/// A model that echoes the last message. Useful for tests and examples.
#[derive(Debug, Default, Clone, Copy)]
pub struct EchoModel;

impl Model for EchoModel {
    fn complete(&self, messages: &[Message]) -> Result<Message> {
        let last = messages.last().map(|m| m.content.as_str()).unwrap_or("");
        Ok(Message::assistant(last))
    }
}
