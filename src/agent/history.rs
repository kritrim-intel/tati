//! [`HistoryInheritance`]: how much of the parent's conversation a child agent starts with.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use serde_json::{Map, Value};

use crate::message::Message;
use crate::tool::ParentHistory;

/// Picks what a child agent inherits, for [`HistoryInheritance::Custom`].
///
/// `metadata` is the parent run's `Context::metadata`, so an application can choose per user
/// or per request without building new agents. The model has no say. Whatever is returned is
/// cleaned: system messages and reasoning are dropped, and so is a tool call without its
/// result or a result without its call.
pub trait HistorySelector: Send + Sync {
    /// The messages the child starts with, taken from `history`: the parent's conversation
    /// before the reply that made the call.
    fn select(&self, history: &[Message], metadata: &Map<String, Value>) -> Vec<Message>;
}

/// How much of the parent's conversation a child agent starts with. Set it with
/// `AgentTool::history`, `DelegateToolBuilder::specialist_with_history` or
/// `SubagentToolBuilder::history`.
///
/// History can hold secrets and untrusted tool output, and it goes to whatever model the
/// child uses. The default shares none.
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum HistoryInheritance {
    /// Only the task the parent model wrote.
    #[default]
    None,
    /// The task the parent run was given.
    LastUserTask,
    /// At least the last `n` messages, more where needed to keep a tool call with its
    /// results. Zero shares nothing.
    Recent(usize),
    /// The whole conversation.
    Full,
    /// Whatever the selector picks.
    Custom(Arc<dyn HistorySelector>),
}

impl HistoryInheritance {
    pub(super) fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    /// The messages a child starts with.
    pub(super) fn inherit(
        &self,
        parent: &ParentHistory,
        metadata: &Map<String, Value>,
    ) -> Vec<Message> {
        let history = &parent.messages;
        let chosen = match self {
            Self::None => Vec::new(),
            Self::LastUserTask => parent
                .task_index
                .and_then(|i| history.get(i))
                .filter(|m| matches!(m, Message::User { .. }))
                .cloned()
                .into_iter()
                .collect(),
            // Counted over what a child can receive, so dropped messages take no place.
            Self::Recent(n) => {
                let mut recent = clean(history.clone());
                let mut start = recent.len().saturating_sub(*n);
                while start > 0 && matches!(recent.get(start), Some(Message::Tool { .. })) {
                    start -= 1;
                }
                recent.split_off(start)
            }
            Self::Full => history.clone(),
            Self::Custom(selector) => selector.select(history, metadata),
        };
        clean(chosen)
    }
}

impl fmt::Debug for HistoryInheritance {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::None => f.write_str("None"),
            Self::LastUserTask => f.write_str("LastUserTask"),
            Self::Recent(n) => write!(f, "Recent({n})"),
            Self::Full => f.write_str("Full"),
            Self::Custom(_) => f.write_str("Custom(..)"),
        }
    }
}

/// Make `messages` safe to start a child with: no system message, no reasoning, and every
/// tool call answered by exactly one result right after it.
fn clean(messages: Vec<Message>) -> Vec<Message> {
    let mut out = Vec::with_capacity(messages.len());
    let mut messages = messages.into_iter().peekable();
    while let Some(message) = messages.next() {
        match message {
            // A result met here follows no call of its own.
            Message::System { .. } | Message::Tool { .. } => {}
            Message::User { .. } => out.push(message),
            Message::Assistant {
                content,
                mut tool_calls,
                ..
            } => {
                let mut results = Vec::new();
                while let Some(result) = messages.next_if(|m| matches!(m, Message::Tool { .. })) {
                    results.push(result);
                }
                let mut paired = Vec::new();
                let mut ids = HashSet::new();
                tool_calls.retain(|call| {
                    // One call per id, or its results could not be told apart.
                    if !ids.insert(call.id.clone()) {
                        return false;
                    }
                    let found = results.iter().position(
                        |m| matches!(m, Message::Tool { call_id, .. } if *call_id == call.id),
                    );
                    found.map(|i| paired.push(results.remove(i))).is_some()
                });
                if content.is_empty() && tool_calls.is_empty() {
                    continue;
                }
                out.push(Message::Assistant {
                    opaque_reasoning: None,
                    content,
                    reasoning: None,
                    tool_calls,
                    usage: None,
                });
                out.append(&mut paired);
            }
        }
    }
    out
}
