//! [`RunLimits`]: how many tokens one run may spend.

/// Token limits for one run, set with `AgentBuilder::limits`. Nothing is limited by default.
///
/// A limit counts what this run spends, delegated child runs included, not what the
/// [`Context`](super::Context) had used before. It is checked before each model call, and a run
/// that has reached it ends with `FinishReason::TokenLimit`. Usage is only known once a reply is
/// in, so a run can overshoot by the calls that were in flight. A server that reports no usage
/// cannot be limited.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct RunLimits {
    /// Most completion tokens.
    pub output_tokens: Option<u64>,
    /// Most prompt plus completion tokens.
    pub total_tokens: Option<u64>,
}

impl RunLimits {
    /// Stop once the run has used `max` completion tokens.
    #[must_use]
    pub fn output_tokens(mut self, max: u64) -> Self {
        self.output_tokens = Some(max);
        self
    }

    /// Stop once the run has used `max` prompt plus completion tokens.
    #[must_use]
    pub fn total_tokens(mut self, max: u64) -> Self {
        self.total_tokens = Some(max);
        self
    }

    pub(crate) fn is_zero(&self) -> bool {
        self.output_tokens == Some(0) || self.total_tokens == Some(0)
    }

    pub(crate) fn reached(&self, spent: crate::message::Usage) -> bool {
        self.output_tokens
            .is_some_and(|max| spent.output_tokens >= max)
            || self
                .total_tokens
                .is_some_and(|max| spent.total_tokens() >= max)
    }
}
