//! Memory: stored facts an agent can recall into a request.
//!
//! [`Memory`] is an injected async trait: explicit [`write`](Memory::write)s and a
//! [`recall`](Memory::recall) of the entries that match a query inside one
//! [`MemoryScope`]. [`InMemoryStore`] is the scoped in-memory implementation and [`FileStore`] the same
//! kept in a file. Recall is
//! opt-in per agent through
//! [`AgentBuilder::recall`](crate::agent::AgentBuilder::recall) with a [`RecallPolicy`]; the
//! recalled text is added to the request only (never to the conversation history) as a
//! delimited block of task data, within a token cap that sits inside the context budget.

mod file;
mod render;
mod store;

use std::sync::Arc;

use async_trait::async_trait;
use thiserror::Error;

pub use file::FileStore;
pub(crate) use render::render;
pub use render::{RECALL_CLOSE, RECALL_OPEN};
pub use store::InMemoryStore;

/// A named partition of a memory. Writes and recalls never cross scopes.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MemoryScope(String);

impl MemoryScope {
    /// A scope named `name` (for example a user or project id).
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// The scope name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl From<&str> for MemoryScope {
    fn from(name: &str) -> Self {
        Self::new(name)
    }
}

/// One stored fact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryEntry {
    /// Store-assigned id; larger means written later within one store.
    pub id: u64,
    /// The stored text.
    pub text: String,
}

/// Why a memory operation failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MemoryError {
    /// The text to write is empty or blank.
    #[error("memory text must not be empty")]
    EmptyText,
    /// The text to write is longer than the store allows.
    #[error("memory text is longer than {max_chars} characters")]
    EntryTooLong {
        /// The store's limit, in characters.
        max_chars: usize,
    },
    /// The backing store failed (for implementations that talk to a database or service).
    #[error("memory backend error: {0}")]
    Backend(String),
}

/// A store of facts, injected into an agent. Object-safe.
///
/// `recall` must be deterministic for a given store state, must not call a model, and
/// returns entries best match first. The token cap is applied by the agent, not here.
#[async_trait]
pub trait Memory: Send + Sync {
    /// Store `text` in `scope` and return the entry with its assigned id.
    async fn write(&self, scope: &MemoryScope, text: &str) -> Result<MemoryEntry, MemoryError>;

    /// Up to `limit` entries of `scope` relevant to `query`, best first. Entries of other
    /// scopes are never returned.
    async fn recall(
        &self,
        scope: &MemoryScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>, MemoryError>;
}

/// How an agent recalls: which scope, how many entries and how many tokens at most.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecallPolicy {
    scope: MemoryScope,
    max_entries: usize,
    max_tokens: usize,
}

impl RecallPolicy {
    /// Default entry limit.
    pub const DEFAULT_MAX_ENTRIES: usize = 5;
    /// Default recall token cap.
    pub const DEFAULT_MAX_TOKENS: usize = 1_024;

    /// Recall from `scope` with the default limits.
    pub fn new(scope: impl Into<MemoryScope>) -> Self {
        Self {
            scope: scope.into(),
            max_entries: Self::DEFAULT_MAX_ENTRIES,
            max_tokens: Self::DEFAULT_MAX_TOKENS,
        }
    }

    /// Most entries recalled per run (must be at least 1).
    pub fn with_max_entries(mut self, max: usize) -> Self {
        self.max_entries = max;
        self
    }

    /// Most estimated tokens the recall block may take, delimiters included (must be at
    /// least 1). With a context policy the room left by the protected request can lower it.
    pub fn with_max_tokens(mut self, max: usize) -> Self {
        self.max_tokens = max;
        self
    }

    /// The scope recalled from.
    pub fn scope(&self) -> &MemoryScope {
        &self.scope
    }

    /// The entry limit.
    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// The token cap.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }
}

/// A memory plus how to recall from it: what the loop holds.
#[derive(Clone)]
pub(crate) struct Recall {
    pub memory: Arc<dyn Memory>,
    pub policy: RecallPolicy,
}
