//! Where tools report the model usage they cause, so a run can count it once.

use std::sync::{Arc, Mutex, PoisonError};

use crate::message::Usage;
use crate::runtime::RunLimits;

/// A usage accumulator that forwards every increment to an optional ancestor sink.
///
/// A run has one sink, holding its limits, whose ancestor is the sink of the tool call that
/// started it (if any), and gives each tool batch a sink under that one. So a delegated
/// child's spend reaches every ancestor the moment it is recorded, once, and a child sees the
/// limits of the runs above it. Closing a sink freezes its total: later increments are dropped (and not
/// forwarded), which keeps a cancelled batch's total final.
#[derive(Debug, Clone, Default)]
pub(crate) struct UsageSink(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    state: Mutex<State>,
    ancestor: Option<UsageSink>,
    limits: RunLimits,
}

#[derive(Debug, Default)]
struct State {
    total: Usage,
    closed: bool,
    incomplete: bool,
}

impl UsageSink {
    /// A sink that also forwards to `ancestor`.
    pub(crate) fn new(ancestor: Option<UsageSink>) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::default(),
            ancestor,
            limits: RunLimits::default(),
        }))
    }

    /// The sink of a run with `limits`. `spent` is what it used before a pause: it counts
    /// against the limits and was already forwarded then.
    pub(crate) fn run(ancestor: Option<UsageSink>, limits: RunLimits, spent: Usage) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                total: spent,
                closed: false,
                incomplete: false,
            }),
            ancestor,
            limits,
        }))
    }

    /// Whether this sink or any ancestor has reached its limit.
    pub(crate) fn exhausted(&self) -> bool {
        self.0.limits.reached(self.total())
            || self.0.ancestor.as_ref().is_some_and(UsageSink::exhausted)
    }

    /// What was counted here so far.
    pub(crate) fn total(&self) -> Usage {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .total
    }

    /// Mark usage as incomplete in this run and all its ancestors.
    pub(crate) fn mark_incomplete(&self) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closed || state.incomplete {
            return;
        }
        state.incomplete = true;
        if let Some(ancestor) = &self.0.ancestor {
            ancestor.mark_incomplete();
        }
    }

    pub(crate) fn incomplete(&self) -> bool {
        self.0
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .incomplete
    }

    /// Count `usage` here and in every ancestor, unless this sink is closed. Totals
    /// saturate instead of overflowing.
    pub(crate) fn add(&self, usage: Usage) {
        // The lock is held while forwarding so a concurrent `close` cannot split an
        // increment between this sink and its ancestors. Locks are always taken child
        // before ancestor.
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closed {
            return;
        }
        let overflow = state
            .total
            .input_tokens
            .checked_add(usage.input_tokens)
            .is_none()
            || state
                .total
                .output_tokens
                .checked_add(usage.output_tokens)
                .is_none()
            || state
                .total
                .cached_tokens
                .checked_add(usage.cached_tokens)
                .is_none();
        if overflow {
            state.incomplete = true;
            if let Some(ancestor) = &self.0.ancestor {
                ancestor.mark_incomplete();
            }
        }
        state.total += usage;
        if let Some(ancestor) = &self.0.ancestor {
            ancestor.add(usage);
        }
    }

    /// Freeze the sink and return its total.
    pub(crate) fn close(&self) -> Usage {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.closed = true;
        state.total
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_usage_and_overflow_propagate_to_ancestors() {
        let parent = UsageSink::new(None);
        let child = UsageSink::new(Some(parent.clone()));
        child.mark_incomplete();
        assert!(parent.incomplete());

        let parent = UsageSink::new(None);
        let child = UsageSink::new(Some(parent.clone()));
        child.add(Usage {
            input_tokens: u64::MAX,
            ..Usage::default()
        });
        child.add(Usage {
            input_tokens: 1,
            ..Usage::default()
        });
        assert!(child.incomplete());
        assert!(parent.incomplete());
    }
}
