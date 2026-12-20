//! The state a run reads and updates.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{Pause, Summary};
use crate::message::{Message, Usage};

/// Conversation history and running totals, passed into a run and handed back in the
/// [`AgentResponse`](super::AgentResponse).
///
/// An [`Agent`](crate::agent::Agent) is stateless: all continuity lives here. `messages`
/// holds the conversation without the system prompt, which the loop prepends on every model
/// call. Reuse the returned context to continue the conversation.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Context {
    /// Conversation so far, without the system prompt.
    pub messages: Vec<Message>,
    /// Token usage summed over every model call made with this context.
    pub usage: Usage,
    /// Free-form data for callers (for example a session id); the loop never reads it.
    pub metadata: Map<String, Value>,
    /// What tools keep for the conversation (see `ToolContext::state`). Written back after
    /// each tool batch and saved with a session. The model never sees it.
    pub state: Map<String, Value>,
    /// A summary of the first messages of the conversation, made by an agent whose
    /// `ContextPolicy` has a summarizer. Requests send it in place of those messages; the
    /// messages themselves stay here.
    pub summary: Option<Summary>,
    /// Set while a run waits for answers (`FinishReason::Interrupt`). Resume it with
    /// `Agent::resume`, or give up with [`abandon_pause`](Context::abandon_pause).
    pub pause: Option<Pause>,
}

impl Context {
    /// An empty context.
    pub fn new() -> Self {
        Self::default()
    }

    /// Give up on a pause: the waiting calls get an error result, finished ones keep theirs,
    /// and the conversation can take a new task. Does nothing without a pause.
    pub fn abandon_pause(&mut self) {
        if let Some(pause) = self.pause.take() {
            pause.abandon(self);
        }
    }

    pub(crate) fn push_internal_history(&mut self, message: Message) {
        self.messages.push(message);
        #[cfg(feature = "orchestration")]
        self.mark_transfer_private(self.messages.len() - 1);
    }

    pub(crate) fn tool_metadata(&self) -> Map<String, Value> {
        #[cfg(feature = "orchestration")]
        {
            let mut metadata = self.metadata.clone();
            metadata.remove(Self::TRANSFER_PRIVATE);
            metadata
        }
        #[cfg(not(feature = "orchestration"))]
        self.metadata.clone()
    }

    /// A context that starts from existing history.
    pub fn with_messages(messages: Vec<Message>) -> Self {
        Self {
            messages,
            ..Self::default()
        }
    }
}

#[cfg(feature = "orchestration")]
impl Context {
    // Keep this internal bookkeeping with saved or paused conversations.
    const TRANSFER_PRIVATE: &str = "_tati_transfer_private";

    pub(crate) fn mark_transfer_private(&mut self, index: usize) {
        let Some(message) = self.messages.get(index) else {
            return;
        };
        let Ok(value) = serde_json::to_value(message) else {
            return;
        };
        let entry = self
            .metadata
            .entry(Self::TRANSFER_PRIVATE)
            .or_insert_with(|| Value::Object(Map::new()));
        if let Some(entries) = entry.as_object_mut() {
            entries.insert(index.to_string(), value);
        }
    }

    pub(crate) fn transfer_messages(&self, before: usize) -> Vec<Message> {
        let entries = self
            .metadata
            .get(Self::TRANSFER_PRIVATE)
            .and_then(Value::as_object);
        self.messages
            .iter()
            .take(before)
            .enumerate()
            .filter_map(|(index, message)| {
                let private = entries
                    .and_then(|entries| entries.get(&index.to_string()))
                    .is_some_and(|saved| {
                        serde_json::to_value(message).is_ok_and(|value| &value == saved)
                    });
                (!private).then(|| message.clone())
            })
            .collect()
    }
}
