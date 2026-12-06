//! Bounded tool-call repair: how many corrective turns a run may spend on malformed calls.

/// How many times one run may answer a malformed tool call with a corrective model turn.
///
/// A call is malformed when its JSON is broken ([`ModelError::InvalidToolCall`]) or, once
/// decoded, it names no registered tool or its arguments fail the tool's schema. The agent
/// then appends the rejected reply and a short message saying what was wrong, and calls the
/// model again. Nothing from a rejected reply is ever dispatched: the whole batch is
/// checked first.
///
/// The budget is per run and every repair is an ordinary model call, so it also spends one
/// of the run's iterations. The default is off: a malformed call ends the run with the
/// error, as before.
///
/// [`ModelError::InvalidToolCall`]: crate::error::ModelError::InvalidToolCall
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ToolRepairPolicy {
    max_attempts: usize,
}

impl ToolRepairPolicy {
    /// Allow up to `max_attempts` repair turns per run. Zero means off.
    pub const fn new(max_attempts: usize) -> Self {
        Self { max_attempts }
    }

    /// No repair (the default).
    pub const fn disabled() -> Self {
        Self::new(0)
    }

    /// Most repair turns one run may spend.
    pub const fn max_attempts(&self) -> usize {
        self.max_attempts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_is_off() {
        assert_eq!(ToolRepairPolicy::default(), ToolRepairPolicy::disabled());
        assert_eq!(ToolRepairPolicy::default().max_attempts(), 0);
        assert_eq!(ToolRepairPolicy::new(2).max_attempts(), 2);
    }
}
