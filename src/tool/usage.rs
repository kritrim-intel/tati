//! Where tools report the model usage they cause, so a run can count it once.

use std::sync::{Arc, Mutex, PoisonError};

use crate::message::Usage;

/// A usage accumulator that forwards every increment to an optional ancestor sink.
///
/// A run gives each tool batch one sink whose ancestor is the sink of the tool call that
/// started the run (if any), so a delegated child's spend reaches every ancestor the moment it
/// is recorded, once. Closing a sink freezes its total: later increments are dropped (and not
/// forwarded), which keeps a cancelled batch's total final.
#[derive(Debug, Clone, Default)]
pub(crate) struct UsageSink(Arc<Inner>);

#[derive(Debug, Default)]
struct Inner {
    state: Mutex<State>,
    ancestor: Option<UsageSink>,
}

#[derive(Debug, Default)]
struct State {
    total: Usage,
    closed: bool,
}

impl UsageSink {
    /// A sink that also forwards to `ancestor`.
    pub(crate) fn new(ancestor: Option<UsageSink>) -> Self {
        Self(Arc::new(Inner {
            state: Mutex::default(),
            ancestor,
        }))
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
