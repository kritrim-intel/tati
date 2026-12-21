//! Where tools report the model usage they cause, so a run can count it once.

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex, PoisonError},
};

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
    recover_cached: bool,
    reconcile_replay: bool,
    in_attempt: bool,
    journal_source: Option<String>,
}

#[derive(Debug, Default)]
struct State {
    total: Usage,
    recovery_credit: BTreeMap<String, Usage>,
    journal_spend: BTreeMap<String, Usage>,
    closed: bool,
    incomplete: bool,
}

impl UsageSink {
    /// A sink that also forwards to `ancestor`.
    pub(crate) fn new(ancestor: Option<UsageSink>) -> Self {
        Self::run(ancestor, RunLimits::default(), Usage::default())
    }

    /// The sink of a run with `limits`. `spent` is what it used before a pause: it counts
    /// against the limits and was already forwarded then.
    pub(crate) fn run(ancestor: Option<UsageSink>, limits: RunLimits, spent: Usage) -> Self {
        Self::budget(ancestor, limits, spent, false, false, BTreeMap::new(), None)
    }

    /// A checkpointed budget also counts usage restored from a durable agent session.
    #[cfg(feature = "orchestration")]
    pub(crate) fn checkpointed(ancestor: UsageSink, limits: RunLimits, spent: Usage) -> Self {
        Self::budget(
            Some(ancestor),
            limits,
            spent,
            true,
            false,
            BTreeMap::new(),
            None,
        )
    }

    /// Reconcile same-item journal replay with usage already saved for the active attempt.
    #[cfg(feature = "orchestration")]
    pub(crate) fn checkpointed_attempt(
        ancestor: UsageSink,
        spent: Usage,
        journal_spend: BTreeMap<String, Usage>,
    ) -> Self {
        Self::budget(
            Some(ancestor),
            RunLimits::default(),
            spent,
            true,
            true,
            journal_spend,
            None,
        )
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn in_checkpointed_attempt(&self) -> bool {
        self.0.in_attempt
    }

    /// Attribute live usage and replay to a particular durable session journal.
    #[cfg(feature = "orchestration")]
    pub(crate) fn journal_source(&self, key: String) -> Self {
        if self.0.in_attempt {
            Self::budget(
                Some(self.clone()),
                RunLimits::default(),
                Usage::default(),
                false,
                false,
                BTreeMap::new(),
                Some(key),
            )
        } else {
            self.clone()
        }
    }

    /// Freeze an item accumulator and return both the total and previously counted journal usage.
    #[cfg(feature = "orchestration")]
    pub(crate) fn close_attempt(&self) -> (Usage, BTreeMap<String, Usage>) {
        let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.closed = true;
        (state.total, std::mem::take(&mut state.journal_spend))
    }

    fn budget(
        ancestor: Option<UsageSink>,
        limits: RunLimits,
        spent: Usage,
        recover_cached: bool,
        reconcile_replay: bool,
        recovery_credit: BTreeMap<String, Usage>,
        journal_source: Option<String>,
    ) -> Self {
        let in_attempt =
            reconcile_replay || ancestor.as_ref().is_some_and(|sink| sink.0.in_attempt);
        Self(Arc::new(Inner {
            state: Mutex::new(State {
                total: spent,
                journal_spend: recovery_credit.clone(),
                recovery_credit,
                closed: false,
                incomplete: false,
            }),
            ancestor,
            limits,
            recover_cached,
            reconcile_replay,
            in_attempt,
            journal_source,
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

    /// Credit historical usage to checkpointed budgets while leaving invocation totals alone.
    pub(crate) fn recover_cached(&self, usage: Usage) {
        self.recover_sourced(usage, None);
    }

    fn recover_sourced(&self, mut usage: Usage, source: Option<&str>) {
        let source = source.or(self.0.journal_source.as_deref());
        if self.0.recover_cached {
            if let Some(source) = source {
                let mut state = self.0.state.lock().unwrap_or_else(PoisonError::into_inner);
                if state.closed {
                    return;
                }
                if let Some(credit) = state.recovery_credit.get_mut(source) {
                    fn reconcile(cached: &mut u64, credit: &mut u64) {
                        let overlap = (*cached).min(*credit);
                        *cached -= overlap;
                        *credit -= overlap;
                    }
                    reconcile(&mut usage.input_tokens, &mut credit.input_tokens);
                    reconcile(&mut usage.output_tokens, &mut credit.output_tokens);
                    reconcile(&mut usage.cached_tokens, &mut credit.cached_tokens);
                }
            }
            self.add_inner(usage, false, source);
        }
        if let Some(ancestor) = &self.0.ancestor {
            ancestor.recover_sourced(usage, source);
        }
    }

    /// Reconcile replay with a saved item attempt. Other invocations retain their
    /// existing accounting of replayed model replies.
    pub(crate) fn add_replayed(&self, usage: Usage) {
        self.replay_sourced(usage, None);
    }

    fn replay_sourced(&self, usage: Usage, source: Option<&str>) {
        let source = source.or(self.0.journal_source.as_deref());
        if !self.0.in_attempt {
            self.add_inner(usage, true, source);
        } else if self.0.reconcile_replay {
            self.recover_sourced(usage, source);
        } else if let Some(ancestor) = &self.0.ancestor {
            self.add_inner(usage, false, source);
            ancestor.replay_sourced(usage, source);
        }
    }

    /// Count `usage` here and in every ancestor, unless this sink is closed. Totals
    /// saturate instead of overflowing.
    pub(crate) fn add(&self, usage: Usage) {
        self.add_inner(usage, true, None);
    }

    fn add_inner(&self, usage: Usage, forward: bool, source: Option<&str>) {
        let source = source.or(self.0.journal_source.as_deref());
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
        if self.0.reconcile_replay
            && let Some(source) = source
        {
            *state.journal_spend.entry(source.to_owned()).or_default() += usage;
        }
        if forward && let Some(ancestor) = &self.0.ancestor {
            ancestor.add_inner(usage, true, source);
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

    #[cfg(feature = "orchestration")]
    #[test]
    fn replay_does_not_charge_a_checkpointed_item_twice() {
        let spent = Usage {
            input_tokens: 2,
            ..Usage::default()
        };
        let invocation = UsageSink::default();
        let planning = UsageSink::checkpointed(
            invocation.clone(),
            RunLimits::default().total_tokens(4),
            spent,
        );
        let item = UsageSink::checkpointed_attempt(
            planning.clone(),
            spent,
            [("journal".into(), spent)].into(),
        );
        let agent = UsageSink::new(Some(item.journal_source("journal".into())));
        agent.add_replayed(spent);
        assert!(!agent.exhausted());
        assert_eq!(planning.total(), spent);
        assert_eq!(item.total(), spent);
        assert_eq!(agent.total(), spent);
        assert_eq!(invocation.total(), Usage::default());

        agent.add(spent);
        assert!(agent.exhausted());
        assert_eq!(invocation.total(), spent);
    }

    #[cfg(feature = "orchestration")]
    #[test]
    fn unrelated_checkpointed_spend_does_not_hide_newly_replayed_journal_usage() {
        let spent = Usage {
            input_tokens: 2,
            ..Usage::default()
        };
        let invocation = UsageSink::default();
        let planning = UsageSink::checkpointed(
            invocation.clone(),
            RunLimits::default().total_tokens(4),
            spent,
        );
        let item = UsageSink::checkpointed_attempt(
            planning.clone(),
            spent,
            [("old journal".into(), spent)].into(),
        );
        let agent = UsageSink::new(Some(item.journal_source("new journal".into())));
        agent.add_replayed(spent);
        assert!(agent.exhausted());
        assert_eq!(planning.total(), spent + spent);
        assert_eq!(invocation.total(), Usage::default());
        let (total, sources) = item.close_attempt();
        assert_eq!(total, spent + spent);
        assert_eq!(sources["new journal"], spent);
    }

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
