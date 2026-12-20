//! History transfer shared by handoffs and opt-in delegation.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::message::{Message, result_text};
use crate::tool::{ToolSet, cap_chars};

use super::DEFAULT_MAX_RESULT_CHARS;

pub(crate) const HANDOFF_TOOL: &str = "transfer_to_agent";

/// How a recipient sees completed tool exchanges from another agent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum HistoryTransfer {
    /// Preserve calls and results when the recipient has every tool in the exchange.
    Keep,
    /// Send completed results as structured text notes.
    AsNotes,
    /// Send user and assistant text only.
    #[default]
    Drop,
}

/// Content-free metadata about history transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum HistoryTransferEvent {
    /// One complete exchange was converted to notes because a tool was missing.
    Downgraded,
}

/// A completed result represented as text, without executable call arguments or IDs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolExchangeNote {
    /// Name of the tool that produced this result.
    pub tool_name: String,
    /// Text rendered from the result.
    pub content: String,
    /// Whether the tool reported an error.
    pub is_error: bool,
}

impl HistoryTransfer {
    /// Sanitize history for a new recipient. Excluded tools are routing mechanics.
    pub fn transfer(
        self,
        history: &[Message],
        recipient: &ToolSet,
        excluded_tools: &[&str],
        mut observe: impl FnMut(HistoryTransferEvent),
    ) -> Vec<Message> {
        let mut output = Vec::new();
        let mut used_ids = HashSet::new();
        let offered: HashSet<_> = if self == Self::Keep {
            recipient
                .specs_loaded(&HashSet::new())
                .into_iter()
                .map(|spec| spec.name)
                .collect()
        } else {
            HashSet::new()
        };
        let mut messages = history.iter().peekable();
        while let Some(message) = messages.next() {
            let Message::Assistant {
                content,
                tool_calls,
                ..
            } = message
            else {
                if matches!(message, Message::User { .. }) {
                    output.push(message.clone());
                }
                continue;
            };
            if self == Self::Drop {
                if !content.is_empty() {
                    output.push(Message::assistant(content));
                }
                continue;
            }
            let mut results = Vec::new();
            while let Some(result) = messages.next_if(|item| matches!(item, Message::Tool { .. })) {
                results.push(result);
            }
            let pairs: Vec<_> = tool_calls
                .iter()
                .filter_map(|call| {
                    if call.id.is_empty()
                        || excluded_tools.contains(&call.name.as_str())
                        || tool_calls
                            .iter()
                            .filter(|other| other.id == call.id)
                            .count()
                            != 1
                    {
                        return None;
                    }
                    let mut matching = results.iter().copied().filter(|result| {
                    matches!(result, Message::Tool { call_id, .. } if call_id == &call.id)
                });
                    let result = matching.next()?;
                    if matching.next().is_some() {
                        return None;
                    }
                    match result {
                        Message::Tool { tool_name, .. } if tool_name == &call.name => {
                            Some((call, result))
                        }
                        _ => None,
                    }
                })
                .collect();

            let mode = if self == Self::Keep
                && pairs.iter().any(|(call, _)| !offered.contains(&call.name))
            {
                observe(HistoryTransferEvent::Downgraded);
                Self::AsNotes
            } else {
                self
            };
            match mode {
                Self::Keep => {
                    if !content.is_empty() || !pairs.is_empty() {
                        let mut calls = Vec::with_capacity(pairs.len());
                        let mut results = Vec::with_capacity(pairs.len());
                        for (call, result) in pairs {
                            let mut call = call.clone();
                            let mut result = result.clone();
                            // Local models may reuse IDs in separate replies.
                            if !used_ids.insert(call.id.clone()) {
                                for suffix in 1_usize.. {
                                    let id = format!("{}-{suffix}", call.id);
                                    if used_ids.insert(id.clone()) {
                                        call.id = id;
                                        break;
                                    }
                                }
                                if let Message::Tool { call_id, .. } = &mut result {
                                    call_id.clone_from(&call.id);
                                }
                            }
                            calls.push(call);
                            results.push(result);
                        }
                        output.push(Message::assistant_with_tools(content, calls));
                        output.extend(results);
                    }
                }
                Self::AsNotes | Self::Drop => {
                    if !content.is_empty() {
                        output.push(Message::assistant(content));
                    }
                    if mode == Self::AsNotes {
                        for (_, result) in pairs {
                            if let Message::Tool {
                                tool_name,
                                content,
                                blocks,
                                is_error,
                                ..
                            } = result
                            {
                                let note = ToolExchangeNote {
                                    tool_name: tool_name.clone(),
                                    content: cap_chars(
                                        &result_text(content, blocks, |_| false),
                                        DEFAULT_MAX_RESULT_CHARS,
                                    ),
                                    is_error: *is_error,
                                };
                                if let Ok(note) = serde_json::to_string(&note) {
                                    output.push(Message::assistant(note));
                                }
                            }
                        }
                    }
                }
            }
        }
        output
    }
}
