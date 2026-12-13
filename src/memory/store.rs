//! The in-memory [`Memory`] implementation.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use tokio::sync::Mutex;

use super::{Memory, MemoryEntry, MemoryError, MemoryScope};

/// A scoped, in-process [`Memory`]. Share it with an `Arc`.
///
/// Retrieval is deterministic term overlap: the query and each entry are split into
/// lowercase alphanumeric words; an entry scores the number of distinct query words it
/// contains, entries scoring zero are not recalled, and ties go to the newer entry (higher
/// id). No model or embedding is involved.
///
/// The store is bounded: an entry longer than `max_entry_chars` (default
/// [`DEFAULT_MAX_ENTRY_CHARS`](Self::DEFAULT_MAX_ENTRY_CHARS)) is rejected, and a scope
/// keeps at most `max_entries_per_scope` entries (default
/// [`DEFAULT_MAX_ENTRIES_PER_SCOPE`](Self::DEFAULT_MAX_ENTRIES_PER_SCOPE)); writing past it
/// evicts the oldest entry of that scope. Recall ranks a snapshot of one scope outside the
/// lock, keeping only the best `limit` entries while it scans.
#[derive(Debug)]
pub struct InMemoryStore {
    max_entry_chars: usize,
    max_entries_per_scope: usize,
    /// Held for the whole of a write, so that writes do not interleave while `persist` runs;
    /// `state` is locked only for short steps, so recall never waits for a disk.
    writer: Mutex<()>,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    next_id: u64,
    scopes: HashMap<MemoryScope, VecDeque<Arc<Stored>>>,
}

#[derive(Debug)]
struct Stored {
    entry: MemoryEntry,
    terms: BTreeSet<String>,
}

fn terms(text: &str) -> BTreeSet<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}

impl Default for InMemoryStore {
    fn default() -> Self {
        Self::with_limits(
            Self::DEFAULT_MAX_ENTRY_CHARS,
            Self::DEFAULT_MAX_ENTRIES_PER_SCOPE,
        )
    }
}

impl InMemoryStore {
    /// Default longest accepted entry, in characters.
    pub const DEFAULT_MAX_ENTRY_CHARS: usize = 4_000;
    /// Default entries kept per scope.
    pub const DEFAULT_MAX_ENTRIES_PER_SCOPE: usize = 1_000;

    /// An empty store with the default limits.
    pub fn new() -> Self {
        Self::default()
    }

    /// An empty store with explicit limits (each raised to at least 1).
    pub fn with_limits(max_entry_chars: usize, max_entries_per_scope: usize) -> Self {
        Self {
            max_entry_chars: max_entry_chars.max(1),
            max_entries_per_scope: max_entries_per_scope.max(1),
            writer: Mutex::new(()),
            state: Mutex::new(State::default()),
        }
    }

    /// Number of entries in `scope`.
    pub async fn len(&self, scope: &MemoryScope) -> usize {
        self.state
            .lock()
            .await
            .scopes
            .get(scope)
            .map_or(0, VecDeque::len)
    }

    /// Whether `scope` holds no entries.
    pub async fn is_empty(&self, scope: &MemoryScope) -> bool {
        self.len(scope).await == 0
    }
}

impl InMemoryStore {
    fn check(&self, text: &str) -> Result<String, MemoryError> {
        let text = text.trim();
        if text.is_empty() {
            return Err(MemoryError::EmptyText);
        }
        if text.chars().count() > self.max_entry_chars {
            return Err(MemoryError::EntryTooLong {
                max_chars: self.max_entry_chars,
            });
        }
        Ok(text.to_owned())
    }

    /// Write `text`, calling `persist` with the new entry first. The entry is kept only if
    /// `persist` succeeds, and writes do not interleave, so what `persist` stores is in the
    /// order of the ids.
    pub(crate) async fn write_with<F>(
        &self,
        scope: &MemoryScope,
        text: &str,
        persist: F,
    ) -> Result<MemoryEntry, MemoryError>
    where
        F: for<'a> FnOnce(
            &'a MemoryEntry,
        )
            -> Pin<Box<dyn Future<Output = Result<(), MemoryError>> + Send + 'a>>,
    {
        let text = self.check(text)?;
        let terms = terms(&text);
        let _writing = self.writer.lock().await;
        let id = self
            .state
            .lock()
            .await
            .next_id
            .checked_add(1)
            .ok_or_else(|| MemoryError::Backend("memory ids are used up".into()))?;
        let entry = MemoryEntry { id, text };
        persist(&entry).await?;
        let mut state = self.state.lock().await;
        state.next_id = entry.id;
        self.push(&mut state, scope, entry.clone(), terms);
        Ok(entry)
    }

    /// Never hand out `id` or a smaller one again (for an entry the store does not keep).
    pub(crate) async fn reserve_id(&self, id: u64) {
        let mut state = self.state.lock().await;
        state.next_id = state.next_id.max(id);
    }

    /// Put back an entry that was stored earlier, with its id.
    pub(crate) async fn restore(&self, scope: &MemoryScope, entry: MemoryEntry) {
        let terms = terms(&entry.text);
        let mut state = self.state.lock().await;
        state.next_id = state.next_id.max(entry.id);
        self.push(&mut state, scope, entry, terms);
    }

    fn push(
        &self,
        state: &mut State,
        scope: &MemoryScope,
        entry: MemoryEntry,
        terms: BTreeSet<String>,
    ) {
        let entries = state.scopes.entry(scope.clone()).or_default();
        entries.push_back(Arc::new(Stored { entry, terms }));
        while entries.len() > self.max_entries_per_scope {
            entries.pop_front();
        }
    }

    /// Whether `text` would be accepted, and the text as it is stored.
    pub(crate) fn accepts(&self, text: &str) -> Option<String> {
        self.check(text).ok()
    }
}

#[async_trait]
impl Memory for InMemoryStore {
    async fn write(&self, scope: &MemoryScope, text: &str) -> Result<MemoryEntry, MemoryError> {
        self.write_with(scope, text, |_| Box::pin(async { Ok(()) }))
            .await
    }

    async fn recall(
        &self,
        scope: &MemoryScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>, MemoryError> {
        let query = terms(query);
        let snapshot: Vec<Arc<Stored>> = {
            let state = self.state.lock().await;
            state
                .scopes
                .get(scope)
                .map(|entries| entries.iter().cloned().collect())
                .unwrap_or_default()
        };
        // Keep the best `limit` as (score, id, position); the heap's smallest is evicted.
        let mut best: BinaryHeap<Reverse<(usize, u64, usize)>> = BinaryHeap::new();
        for (i, stored) in snapshot.iter().enumerate() {
            let score = query.intersection(&stored.terms).count();
            if score == 0 || limit == 0 {
                continue;
            }
            best.push(Reverse((score, stored.entry.id, i)));
            if best.len() > limit {
                best.pop();
            }
        }
        Ok(best
            .into_sorted_vec()
            .into_iter()
            .map(|Reverse((_, _, i))| snapshot[i].entry.clone())
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scope(n: &str) -> MemoryScope {
        MemoryScope::new(n)
    }

    #[tokio::test]
    async fn ranks_by_overlap_then_newest() {
        let m = InMemoryStore::new();
        let s = scope("a");
        let one = m.write(&s, "Rust ownership rules").await.unwrap();
        let two = m
            .write(&s, "rust borrow checker and ownership")
            .await
            .unwrap();
        let three = m.write(&s, "rust ownership").await.unwrap();
        m.write(&s, "cooking pasta").await.unwrap();
        let got = m.recall(&s, "Rust, ownership & borrow", 10).await.unwrap();
        // two matches 3 words; one and three match 2, newer (three) first.
        assert_eq!(got, vec![two, three, one]);
    }

    #[tokio::test]
    async fn limit_caps_and_scopes_are_isolated() {
        let m = InMemoryStore::new();
        m.write(&scope("a"), "alpha beta").await.unwrap();
        m.write(&scope("a"), "alpha gamma").await.unwrap();
        m.write(&scope("b"), "alpha secret").await.unwrap();
        let got = m.recall(&scope("a"), "alpha", 1).await.unwrap();
        assert_eq!(got.len(), 1);
        let all = m.recall(&scope("a"), "alpha", 10).await.unwrap();
        assert!(all.iter().all(|e| !e.text.contains("secret")));
        assert!(m.recall(&scope("c"), "alpha", 10).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn oversized_entries_are_rejected_and_oldest_are_evicted() {
        let m = InMemoryStore::with_limits(10, 2);
        let s = scope("a");
        assert_eq!(
            m.write(&s, "01234567890").await,
            Err(MemoryError::EntryTooLong { max_chars: 10 })
        );
        m.write(&s, "one fact").await.unwrap();
        m.write(&s, "two fact").await.unwrap();
        let three = m.write(&s, "six fact").await.unwrap();
        assert_eq!(m.len(&s).await, 2);
        let got = m.recall(&s, "fact", 10).await.unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!(got[0], three);
        assert!(got.iter().all(|e| e.text != "one fact"));
    }

    #[tokio::test]
    async fn top_k_matches_a_full_sort() {
        let m = InMemoryStore::new();
        let s = scope("a");
        for i in 0..50 {
            m.write(&s, &format!("alpha {} beta", "x".repeat(i % 3)))
                .await
                .unwrap();
            m.write(&s, "alpha beta gamma").await.unwrap();
        }
        let all = m.recall(&s, "alpha beta gamma", 1000).await.unwrap();
        let top = m.recall(&s, "alpha beta gamma", 7).await.unwrap();
        assert_eq!(top, all[..7]);
    }

    #[tokio::test]
    async fn blank_write_is_rejected_and_ids_increase() {
        let m = InMemoryStore::new();
        assert_eq!(
            m.write(&scope("a"), "  ").await,
            Err(MemoryError::EmptyText)
        );
        let a = m.write(&scope("a"), "x").await.unwrap();
        let b = m.write(&scope("b"), "y").await.unwrap();
        assert!(b.id > a.id);
        assert_eq!(m.len(&scope("a")).await, 1);
    }
}
