//! Token estimates for text, messages and whole requests. The client uses them where a
//! server cannot count, and the runtime uses them to fit history into the budget.

use std::ops::Range;

use super::types::{ChatRequest, ResponseFormat, ToolSpec};
use crate::message::{ContentBlock, DocumentSource, Message, current_turn_start};

/// Counts the tokens a piece of text costs. Injectable so a caller with a real tokenizer
/// can replace the default character-based guess.
pub trait TokenEstimator: Send + Sync {
    /// Estimated tokens of `text`.
    fn count(&self, text: &str) -> usize;
}

/// The default estimator: a guess from the kind of each character, rounded up.
///
/// Letters and whitespace cost `1 / chars_per_token` of a token. Tokenizers split other text much
/// finer, so with the default of 4 a digit, or a space before a digit, costs one token and ASCII
/// punctuation or a non-ASCII character three quarters of one. It counts Unicode scalar values,
/// not bytes.
///
/// The weights were checked against the Qwen3.5 tokenizer. It leans high on prose and code, and
/// can still be low on text mixing digits and letters (hashes, ids), so keep a generation reserve
/// and overflow recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharTokenEstimator {
    chars_per_token: usize,
}

impl CharTokenEstimator {
    /// `chars_per_token` letters make one token (at least 1). With 1, every character is a token.
    pub const fn new(chars_per_token: usize) -> Self {
        Self {
            chars_per_token: if chars_per_token == 0 {
                1
            } else {
                chars_per_token
            },
        }
    }
}

impl Default for CharTokenEstimator {
    fn default() -> Self {
        Self::new(4)
    }
}

impl TokenEstimator for CharTokenEstimator {
    fn count(&self, text: &str) -> usize {
        // In units of one token divided by four times `chars_per_token`.
        let token = self.chars_per_token.saturating_mul(4);
        let letter = 4;
        let dense = self.chars_per_token.saturating_mul(3).max(letter);
        let mut chars = text.chars().peekable();
        let mut units = 0_usize;
        while let Some(c) = chars.next() {
            let cost = if c.is_ascii_digit()
                || (c == ' ' && chars.peek().is_some_and(char::is_ascii_digit))
            {
                token
            } else if c.is_ascii_alphabetic() || c.is_whitespace() {
                letter
            } else {
                dense
            };
            units = units.saturating_add(cost);
        }
        units.div_ceil(token)
    }
}

/// Estimated tokens of everything in a request that is not conversation history: the
/// system prompt, the tool schemas and the response format.
pub(crate) fn fixed_tokens(
    estimator: &dyn TokenEstimator,
    system: &str,
    tools: &[ToolSpec],
    format: Option<&ResponseFormat>,
) -> usize {
    let system = if system.is_empty() {
        0
    } else {
        message_tokens(estimator, &Message::system(system))
    };
    let tools: usize = tools
        .iter()
        .map(|t| {
            estimator.count(&t.name)
                + estimator.count(&t.description)
                + estimator.count(&t.parameters.to_string())
        })
        .sum();
    let format = format
        .and_then(|f| serde_json::to_string(f).ok())
        .map_or(0, |f| estimator.count(&f));
    system + tools + format
}

/// Tokens the messages at `range` cost in a request made of `messages`: each message, plus
/// the reasoning that goes back to the server with it, if the model sends any (`reasoning`).
pub(crate) fn history_tokens(
    estimator: &dyn TokenEstimator,
    messages: &[Message],
    range: Range<usize>,
    reasoning: bool,
) -> usize {
    let current = if reasoning {
        current_turn_start(messages)
    } else {
        messages.len()
    };
    range
        .map(|i| {
            let reasoning = match &messages[i] {
                Message::Assistant {
                    reasoning,
                    opaque_reasoning,
                    ..
                } if i >= current => {
                    reasoning.as_ref().map_or(0, |r| estimator.count(r))
                        + opaque_reasoning
                            .as_ref()
                            .map_or(0, |r| estimator.count(&r.data.to_string()))
                }
                _ => 0,
            };
            message_tokens(estimator, &messages[i]) + reasoning
        })
        .sum()
}

/// Tokens one message costs in a request: its text, any tool calls, plus a fixed per-message
/// framing cost.
pub(crate) fn message_tokens(estimator: &dyn TokenEstimator, message: &Message) -> usize {
    const FRAMING: usize = 4;
    let extra = match message {
        Message::Assistant { tool_calls, .. } => tool_calls
            .iter()
            .map(|c| {
                estimator.count(&c.id)
                    + estimator.count(&c.name)
                    + estimator.count(&c.arguments.to_string())
            })
            .sum(),
        Message::Tool {
            call_id,
            tool_name,
            blocks,
            ..
        } => {
            estimator.count(call_id)
                + estimator.count(tool_name)
                + blocks
                    .iter()
                    .map(|b| block_tokens(estimator, b))
                    .sum::<usize>()
        }
        _ => 0,
    };
    estimator.count(message.content()) + extra + FRAMING
}

/// Tokens charged for one image. The estimator reads text, and the real cost depends on the
/// image size and the model, so this is a flat figure for an image of about a megapixel.
pub(crate) const IMAGE_TOKENS: usize = 1_024;

pub(crate) fn block_tokens(estimator: &dyn TokenEstimator, block: &ContentBlock) -> usize {
    match (block.as_text(), block) {
        (Some(text), _) => estimator.count(&text),
        (None, ContentBlock::Document { source, .. }) => match source {
            DocumentSource::Base64(data) | DocumentSource::Text(data) => estimator.count(data),
        },
        (None, _) => IMAGE_TOKENS,
    }
}

/// Estimated tokens of a whole request: messages, tool schemas and response format.
pub(crate) fn request_tokens(
    estimator: &dyn TokenEstimator,
    request: &ChatRequest,
    reasoning: bool,
) -> usize {
    let all = 0..request.messages.len();
    history_tokens(estimator, &request.messages, all, reasoning)
        + fixed_tokens(
            estimator,
            "",
            &request.tools,
            request.response_format.as_ref(),
        )
}
