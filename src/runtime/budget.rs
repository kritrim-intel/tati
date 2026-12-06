//! Context budgeting: the configured window, the token estimator and the trimming policy.

use std::fmt;
use std::sync::Arc;

/// Counts the tokens a piece of text costs. Injectable so a caller with a real tokenizer
/// can replace the default character-based guess.
pub trait TokenEstimator: Send + Sync {
    /// Estimated tokens of `text`.
    fn count(&self, text: &str) -> usize;
}

/// The default estimator: a fixed number of characters per token, rounded up.
///
/// It counts Unicode scalar values, not bytes, so non-Latin text is not over-counted by its
/// UTF-8 width. It is a guess: pair it with a generation reserve and overflow recovery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CharTokenEstimator {
    chars_per_token: usize,
}

impl CharTokenEstimator {
    /// One token per `chars_per_token` characters (at least 1).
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
        text.chars().count().div_ceil(self.chars_per_token)
    }
}

/// The context window of the serving model and what to hold back from it.
///
/// `context_window` is the *effective* window the server runs with (for example Ollama's
/// `num_ctx` or `llama-server --ctx-size`), not the model's advertised maximum. The
/// generation reserve is kept free for the reply; the protocol overhead covers text the
/// model layer adds that the agent cannot see (a chat template, the prompt-JSON tool
/// protocol of `ToolCallMode::PromptJson`).
///
/// Tati targets small local models (Qwen3.5 4B and 9B) and needs room for tool schemas,
/// history and a reply, so the window must be at least [`MIN_CONTEXT_WINDOW`]
/// (32,768 tokens). `AgentBuilder::build` refuses a smaller window with
/// `AgentBuildError::ContextWindowTooSmall`; [`below_floor`](Self::below_floor) is the
/// explicit opt-out, meant for tests.
///
/// [`MIN_CONTEXT_WINDOW`]: Self::MIN_CONTEXT_WINDOW
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextBudget {
    context_window: usize,
    generation_reserve: usize,
    protocol_overhead: usize,
    allow_small_window: bool,
}

impl ContextBudget {
    /// The smallest supported context window, in tokens.
    pub const MIN_CONTEXT_WINDOW: usize = 32_768;

    /// A window of `context_window` tokens with `generation_reserve` tokens held back.
    ///
    /// A window under [`MIN_CONTEXT_WINDOW`](Self::MIN_CONTEXT_WINDOW) is accepted here but
    /// rejected when the agent is built; use [`below_floor`](Self::below_floor) to opt out.
    pub const fn new(context_window: usize, generation_reserve: usize) -> Self {
        Self {
            context_window,
            generation_reserve,
            protocol_overhead: 0,
            allow_small_window: false,
        }
    }

    /// Like [`new`](Self::new) but allowed to be smaller than the 32k floor. This is the
    /// explicit opt-out for tests and tiny experiments; do not use it for a real model.
    pub const fn below_floor(context_window: usize, generation_reserve: usize) -> Self {
        Self {
            allow_small_window: true,
            ..Self::new(context_window, generation_reserve)
        }
    }

    /// Whether this budget is allowed to be under the 32k floor.
    pub const fn allows_small_window(&self) -> bool {
        self.allow_small_window
    }

    /// Tokens added outside the visible messages that the model cannot report: the chat
    /// template. The OpenAI-compatible client's `PromptJson` protocol text is counted
    /// automatically (`ChatModel::wire_request`); do not add it here.
    pub const fn with_protocol_overhead(mut self, tokens: usize) -> Self {
        self.protocol_overhead = tokens;
        self
    }

    /// The configured window.
    pub const fn context_window(&self) -> usize {
        self.context_window
    }

    /// Tokens reserved for the reply.
    pub const fn generation_reserve(&self) -> usize {
        self.generation_reserve
    }

    /// Tokens of fixed overhead outside the messages.
    pub const fn protocol_overhead(&self) -> usize {
        self.protocol_overhead
    }

    /// Tokens the request may use: the window minus the reserve and the overhead.
    pub const fn available(&self) -> usize {
        self.context_window
            .saturating_sub(self.generation_reserve)
            .saturating_sub(self.protocol_overhead)
    }
}

impl Default for ContextBudget {
    /// The 32,768-token floor with 4,096 tokens held back for the reply.
    fn default() -> Self {
        Self::new(Self::MIN_CONTEXT_WINDOW, 4_096)
    }
}

/// How the request view is trimmed: keep the newest whole exchanges that fit, and shorten
/// tool results that are oversized on their own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SlidingWindow {
    max_tool_result_tokens: Option<usize>,
}

impl SlidingWindow {
    /// Shorten any tool result longer than `tokens` in the request view. By default the
    /// limit is a quarter of the available budget.
    pub const fn with_max_tool_result_tokens(mut self, tokens: usize) -> Self {
        self.max_tool_result_tokens = Some(tokens);
        self
    }

    /// The configured per-result limit, if one was set.
    pub const fn max_tool_result_tokens(&self) -> Option<usize> {
        self.max_tool_result_tokens
    }
}

/// Opt-in context management for an agent: a [`ContextBudget`], a [`TokenEstimator`] and a
/// [`SlidingWindow`] that trims the *request* (never the canonical history), plus how many
/// times a server-reported overflow may be retried.
///
/// Without a policy the agent sends its whole history, as before.
#[derive(Clone)]
pub struct ContextPolicy {
    budget: ContextBudget,
    estimator: Arc<dyn TokenEstimator>,
    window: SlidingWindow,
    max_overflow_retries: usize,
}

impl ContextPolicy {
    /// A sliding-window policy for `budget` with the default character estimator and two
    /// overflow retries.
    pub fn new(budget: ContextBudget) -> Self {
        Self {
            budget,
            estimator: Arc::new(CharTokenEstimator::default()),
            window: SlidingWindow::default(),
            max_overflow_retries: 2,
        }
    }

    /// Count tokens with `estimator` instead of the character-based default.
    pub fn with_estimator(mut self, estimator: Arc<dyn TokenEstimator>) -> Self {
        self.estimator = estimator;
        self
    }

    /// Replace the sliding-window settings.
    pub fn with_window(mut self, window: SlidingWindow) -> Self {
        self.window = window;
        self
    }

    /// Most times one model call may be retried after the server reports a context
    /// overflow (default 2; zero turns recovery off). A retry only happens when the trimmed
    /// request actually got smaller.
    pub fn with_max_overflow_retries(mut self, retries: usize) -> Self {
        self.max_overflow_retries = retries;
        self
    }

    /// The budget.
    pub fn budget(&self) -> &ContextBudget {
        &self.budget
    }

    /// The window settings.
    pub fn window(&self) -> &SlidingWindow {
        &self.window
    }

    /// The overflow retry limit.
    pub fn max_overflow_retries(&self) -> usize {
        self.max_overflow_retries
    }

    pub(crate) fn estimator(&self) -> &dyn TokenEstimator {
        self.estimator.as_ref()
    }
}

impl Default for ContextPolicy {
    /// The small-model setup: [`ContextBudget::default`] (32,768-token window, 4,096 reserve)
    /// with the default estimator, window settings and overflow retries.
    fn default() -> Self {
        Self::new(ContextBudget::default())
    }
}

impl fmt::Debug for ContextPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ContextPolicy")
            .field("budget", &self.budget)
            .field("window", &self.window)
            .field("max_overflow_retries", &self.max_overflow_retries)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_available_is_window_minus_reserve_and_overhead() {
        let budget = ContextBudget::new(4096, 512);
        assert_eq!(budget.available(), 3584);
        assert_eq!(budget.with_protocol_overhead(84).available(), 3500);
        assert_eq!(ContextBudget::new(100, 500).available(), 0);
    }

    #[test]
    fn char_estimator_counts_characters_not_bytes_and_rounds_up() {
        let est = CharTokenEstimator::default();
        assert_eq!(est.count(""), 0);
        assert_eq!(est.count("abcd"), 1);
        assert_eq!(est.count("abcde"), 2);
        // 8 characters, 24 bytes
        assert_eq!(est.count("日本語日本語日本"), 2);
        assert_eq!(CharTokenEstimator::new(0).count("abc"), 3);
    }
}
