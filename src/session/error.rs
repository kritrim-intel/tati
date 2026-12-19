//! Session errors.

use thiserror::Error;

/// Why a session operation failed. Non-exhaustive: match with a wildcard arm.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SessionError {
    /// Another durable run owns the session.
    #[error("session `{id}` is already claimed by a durable run")]
    Busy {
        /// The claimed session id.
        id: String,
    },
    /// The tool may have run before its result was saved.
    #[error("tool operation `{operation}` requires an explicit recovery decision")]
    RecoveryRequired {
        /// Stable operation ID available to the tool on retry.
        operation: String,
    },
    /// The id is empty, too long, starts with a dot or has a character outside
    /// `A-Z a-z 0-9 - _ .`. Nothing touched the disk.
    #[error("invalid session id {id:?}: {reason}")]
    InvalidId {
        /// The rejected id.
        id: String,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// No snapshot exists for the id.
    #[error("session `{0}` not found")]
    NotFound(String),
    /// A snapshot exists but is not a readable snapshot (truncated, not JSON, wrong shape).
    #[error("session `{id}` is corrupt: {reason}")]
    Corrupt {
        /// Session id.
        id: String,
        /// What could not be read.
        reason: String,
    },
    /// The snapshot was written by a different snapshot version than this library reads.
    #[error("session `{id}` has snapshot version {found}; this library reads version {supported}")]
    UnsupportedVersion {
        /// Session id.
        id: String,
        /// Version found in the file.
        found: u64,
        /// Version this library reads.
        supported: u32,
    },
    /// The save was based on an out-of-date revision: another writer saved in between, or
    /// the session already exists. Nothing was written.
    #[error("session `{id}` is at revision {actual}, but the save expected revision {expected}")]
    StaleRevision {
        /// Session id.
        id: String,
        /// Revision the caller loaded (0 for a session that should not exist yet).
        expected: u64,
        /// Revision the store holds.
        actual: u64,
    },
    /// The operation was refused because of what it would do, not because of a conflict.
    #[error("session `{id}`: {reason}")]
    Refused {
        /// Session id.
        id: String,
        /// Why.
        reason: &'static str,
    },
    /// The store does not do this (a store written before the operation existed).
    #[error("this session store does not support `{0}`")]
    Unsupported(&'static str),
    /// A file operation failed. A failed save leaves the previous snapshot in place.
    #[error("session `{id}`: {op} failed: {source}")]
    Io {
        /// Session id.
        id: String,
        /// The step that failed.
        op: &'static str,
        /// The operating system error.
        #[source]
        source: std::io::Error,
    },
}
