//! The run tree: private bookkeeping that follows every child run so delegation limits
//! belong to one root run and cannot be reset or set by a caller or a model.
//!
//! A root run owns a [`Tree`]. Every run in it has a numbered account: how many model turns
//! it was granted, has taken, and has handed to children. A child's grant is carved out of
//! its parent's unspent turns (the parent always keeps one for its own answer), so one pool
//! of turns bounds the whole tree and concurrent children can never overshoot it. Turns a
//! child did not use go back to the parent exactly once, whichever way the child ends.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// The limits of one tree, bound when the first delegation in it happens.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub max_depth: usize,
    pub max_turns: usize,
}

/// Why a child run was not started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// The run is already this many levels deep.
    Depth(usize),
    /// No turns can be spared for another run.
    Turns,
    /// The run asking has already ended, so it cannot start a child.
    Closed,
}

/// What a run's claim on its next model turn came to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Claim {
    /// The run has no turn left; it must stop.
    Denied,
    /// The turn is the run's last: it must be a tool-free answer.
    Last,
    /// The turn may offer tools.
    Open,
}

#[derive(Debug, Default)]
struct Account {
    /// Turns this run may take in total, including what it lends out.
    grant: usize,
    /// Model turns it has taken.
    turns: usize,
    /// Grants of children that are still running.
    lent: usize,
    /// Turns used by children that finished (their own turns and their descendants').
    spent: usize,
    parent: usize,
    /// The run ended and settled with its parent.
    done: bool,
}

impl Account {
    /// Turns not yet taken, lent or spent.
    fn free(&self) -> usize {
        self.grant
            .saturating_sub(self.turns)
            .saturating_sub(self.lent)
            .saturating_sub(self.spent)
    }
}

#[derive(Debug, Default)]
struct Inner {
    limits: Option<Limits>,
    accounts: Vec<Account>,
}

impl Inner {
    fn bind(&mut self, limits: Limits) {
        if self.limits.is_none() {
            self.limits = Some(limits);
            if let Some(root) = self.accounts.first_mut()
                && root.grant == usize::MAX
            {
                root.grant = limits.max_turns;
            }
        }
    }
}

/// All accounts of one root run.
#[derive(Debug)]
pub(crate) struct Tree(Mutex<Inner>);

impl Tree {
    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// A run's place in its tree.
#[derive(Debug, Clone)]
pub(crate) struct TreeLink {
    tree: Arc<Tree>,
    slot: usize,
    depth: usize,
}

impl TreeLink {
    /// A new tree whose root run is this link. Until a delegation binds the limits the root
    /// has no cap.
    pub(crate) fn root() -> Self {
        let root = Account {
            grant: usize::MAX,
            ..Account::default()
        };
        Self {
            tree: Arc::new(Tree(Mutex::new(Inner {
                limits: None,
                accounts: vec![root],
            }))),
            slot: 0,
            depth: 0,
        }
    }

    /// Bind the tree's limits (once): the root run may take `max_turns` turns in all.
    pub(crate) fn bind(&self, limits: Limits) {
        let mut inner = self.tree.lock();
        inner.bind(limits);
    }

    /// The bound limits as `(max_depth, max_turns)`.
    pub(crate) fn limits(&self) -> Option<(usize, usize)> {
        let limits = self.tree.lock().limits;
        limits.map(|l| (l.max_depth, l.max_turns))
    }

    /// Claim this run's next model turn, atomically against the live balance (its grant
    /// minus what it took, what its running children hold and what finished ones used).
    pub(crate) fn claim_turn(&self) -> Claim {
        let mut inner = self.tree.lock();
        let Some(account) = inner.accounts.get_mut(self.slot) else {
            return Claim::Denied;
        };
        if account.done {
            return Claim::Denied;
        }
        let free = account.free();
        if free == 0 {
            return Claim::Denied;
        }
        account.turns = account.turns.saturating_add(1);
        if free == 1 { Claim::Last } else { Claim::Open }
    }

    /// Give back a claimed turn that made no model call.
    pub(crate) fn refund_turn(&self) {
        let mut inner = self.tree.lock();
        if let Some(account) = inner.accounts.get_mut(self.slot) {
            account.turns = account.turns.saturating_sub(1);
        }
    }

    /// Turns this run could still claim.
    /// Turns this run has used or lent out.
    pub(crate) fn used(&self) -> usize {
        let inner = self.tree.lock();
        inner.accounts.get(self.slot).map_or(0, |a| {
            a.turns.saturating_add(a.spent).saturating_add(a.lent)
        })
    }

    /// Count turns used before a pause against a resumed run.
    pub(crate) fn charge(&self, turns: usize) {
        let mut inner = self.tree.lock();
        if let Some(account) = inner.accounts.get_mut(self.slot) {
            account.spent = account.spent.saturating_add(turns);
        }
    }

    pub(crate) fn remaining(&self) -> usize {
        let inner = self.tree.lock();
        inner.accounts.get(self.slot).map_or(0, Account::free)
    }

    /// Start a delegated child: needs room for it, and depth left. `want` is the most turns
    /// the child could use.
    pub(crate) fn reserve_child(
        &self,
        want: usize,
        limits: Limits,
    ) -> Result<Reservation, Refusal> {
        self.reserve(want, Some(limits))
    }

    /// Start a plain agent-as-tool child. It is charged only once a delegation has bound
    /// limits in this tree; before that it runs under its own iteration limit.
    pub(crate) fn open_hop(&self, want: usize) -> Result<Reservation, Refusal> {
        self.reserve(want, None)
    }

    fn reserve(&self, want: usize, bind: Option<Limits>) -> Result<Reservation, Refusal> {
        let mut inner = self.tree.lock();
        if inner.accounts.get(self.slot).is_none_or(|a| a.done) {
            return Err(Refusal::Closed);
        }
        if inner.limits.is_none()
            && let Some(limits) = bind
        {
            // Limits are normally bound when the root run starts. A late binding is only
            // sound when no other run is alive, so every grant is backed by the root.
            if inner.accounts.iter().filter(|a| !a.done).count() > 1 {
                return Err(Refusal::Turns);
            }
            inner.bind(limits);
        }
        let limits = inner.limits;
        if bind.is_some()
            && let Some(limits) = limits
            && self.depth >= limits.max_depth
        {
            return Err(Refusal::Depth(limits.max_depth));
        }
        let granted = match limits {
            None => want,
            Some(_) => {
                let parent = inner.accounts.get(self.slot).ok_or(Refusal::Closed)?;
                // The parent keeps one turn for its own answer.
                want.min(parent.free().saturating_sub(1))
            }
        };
        if granted == 0 {
            return Err(Refusal::Turns);
        }
        let charged = limits.is_some();
        if charged && let Some(parent) = inner.accounts.get_mut(self.slot) {
            parent.lent = parent.lent.saturating_add(granted);
        }
        let slot = inner.accounts.len();
        inner.accounts.push(Account {
            grant: granted,
            parent: self.slot,
            ..Account::default()
        });
        Ok(Reservation {
            child: Self {
                tree: self.tree.clone(),
                slot,
                depth: self.depth.saturating_add(1),
            },
            granted,
            charged,
        })
    }
}

/// A child's grant of turns. Dropping it (the child ended, failed, panicked, was cancelled
/// or was abandoned) settles the child's account once: turns it did not use go back to the
/// nearest live ancestor, turns it used stay spent.
#[derive(Debug)]
pub(crate) struct Reservation {
    child: TreeLink,
    granted: usize,
    charged: bool,
}

impl Reservation {
    /// Turns the child may take.
    pub(crate) fn granted(&self) -> usize {
        self.granted
    }

    /// The child's place in the tree, to hand to its run.
    pub(crate) fn link(&self) -> TreeLink {
        self.child.clone()
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        let mut inner = self.child.tree.lock();
        let slot = self.child.slot;
        let Some(account) = inner.accounts.get_mut(slot) else {
            return;
        };
        if account.done {
            return;
        }
        account.done = true;
        if !self.charged {
            return;
        }
        let used = account.turns.saturating_add(account.spent);
        let outstanding = account.lent;
        let mut owner = account.parent;
        while inner.accounts.get(owner).is_some_and(|a| a.done) {
            owner = inner.accounts.get(owner).map_or(0, |a| a.parent);
        }
        if let Some(owner) = inner.accounts.get_mut(owner) {
            // What the child held minus what its live children still hold stays with the
            // owner as spent (used part) or free (the rest).
            owner.lent = owner
                .lent
                .saturating_sub(self.granted.saturating_sub(outstanding));
            owner.spent = owner.spent.saturating_add(used);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: Limits = Limits {
        max_depth: 3,
        max_turns: 10,
    };

    fn free(link: &TreeLink) -> usize {
        link.remaining()
    }

    #[test]
    fn the_root_keeps_a_turn_and_a_child_takes_at_most_what_is_free() {
        let root = TreeLink::root();
        root.claim_turn();
        let child = root.reserve_child(100, LIMITS).unwrap();
        // 10 - 1 taken - 1 kept for the root's answer.
        assert_eq!(child.granted(), 8);
        assert_eq!(root.reserve_child(1, LIMITS).unwrap_err(), Refusal::Turns);
    }

    #[test]
    fn dropping_a_reservation_returns_unused_turns_exactly_once() {
        let root = TreeLink::root();
        root.claim_turn();
        let child = root.reserve_child(5, LIMITS).unwrap();
        let link = child.link();
        link.claim_turn();
        link.claim_turn();
        drop(child);
        // 2 turns stay spent; the other 3 are free again.
        assert_eq!(free(&root), 10 - 1 - 2);
        // A finished run can claim nothing more.
        assert_eq!(link.claim_turn(), Claim::Denied);
        assert_eq!(free(&root), 7);
    }

    #[test]
    fn an_aborted_task_settles_its_reservation() {
        let root = TreeLink::root();
        root.claim_turn();
        let child = root.reserve_child(5, LIMITS).unwrap();
        let tree_root = root.clone();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(async {
            let handle = tokio::spawn(async move {
                let _held = child;
                std::future::pending::<()>().await;
            });
            tokio::task::yield_now().await;
            handle.abort();
            let _ = handle.await;
        });
        assert_eq!(free(&tree_root), 9);
    }

    #[test]
    fn a_grandchild_that_outlives_its_parent_settles_with_the_grandparent() {
        let root = TreeLink::root();
        root.claim_turn();
        let child = root.reserve_child(6, LIMITS).unwrap();
        let mid = child.link();
        mid.claim_turn();
        let grandchild = mid.reserve_child(3, LIMITS).unwrap();
        let low = grandchild.link();
        low.claim_turn();
        drop(child);
        // The grandchild is still live and holds its 3 turns; the mid run used 1.
        assert_eq!(free(&root), 10 - 1 - 1 - 3);
        drop(grandchild);
        assert_eq!(free(&root), 10 - 1 - 1 - 1);
    }

    #[test]
    fn the_last_free_turn_is_claimed_as_last_and_then_nothing_is_left() {
        let root = TreeLink::root();
        root.bind(Limits {
            max_depth: 1,
            max_turns: 2,
        });
        assert_eq!(root.claim_turn(), Claim::Open);
        assert_eq!(root.claim_turn(), Claim::Last);
        assert_eq!(root.claim_turn(), Claim::Denied);
    }

    #[test]
    fn a_hop_in_an_unbound_tree_is_free_but_blocks_a_late_bind() {
        let root = TreeLink::root();
        let hop = root.open_hop(4).unwrap();
        assert_eq!(hop.granted(), 4);
        // A delegation inside the hop would bind limits the root never backed: refused.
        let late = hop.link().reserve_child(2, LIMITS);
        assert_eq!(late.unwrap_err(), Refusal::Turns);
    }

    #[test]
    fn hops_are_charged_and_depth_limited_once_limits_are_bound() {
        let root = TreeLink::root();
        root.bind(Limits {
            max_depth: 1,
            max_turns: 3,
        });
        root.claim_turn();
        let hop = root.open_hop(10).unwrap();
        // 3 - 1 taken - 1 kept.
        assert_eq!(hop.granted(), 1);
        let inner = hop.link().reserve_child(
            2,
            Limits {
                max_depth: 1,
                max_turns: 3,
            },
        );
        assert_eq!(inner.unwrap_err(), Refusal::Depth(1));
    }

    #[test]
    fn a_closed_account_cannot_start_children() {
        let root = TreeLink::root();
        root.claim_turn();
        let child = root.reserve_child(4, LIMITS).unwrap();
        let link = child.link();
        drop(child);
        assert_eq!(link.reserve_child(1, LIMITS).unwrap_err(), Refusal::Closed);
        // And nothing was lent to it: the root's balance is whole.
        assert_eq!(free(&root), 10 - 1);
    }
}
