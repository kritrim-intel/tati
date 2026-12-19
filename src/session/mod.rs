//! Sessions: save a conversation at the end of a run and resume it by id later.
//!
//! A [`SessionStore`] persists versioned snapshots of a [`Context`](crate::runtime::Context) (canonical messages,
//! cumulative usage and metadata). [`FileSessionStore`] keeps one JSON file per session in a
//! directory. A [`Session`] pairs a store and an id with the live context and commits and saves
//! each [`Agent::run`](crate::agent::Agent::run) that ends in `EndTurn`.
//!
//! A snapshot holds no agent configuration (model, instructions, tools, hooks, context
//! policy): the caller builds the agent again and passes it to [`Session::run`]. History is
//! reprojected through the agent's `ContextPolicy` on every request, so a resumed
//! conversation larger than the window is trimmed with tool-call/result groups intact.

pub(crate) mod durable;
mod error;
mod file;
mod groups;
mod id;
pub(crate) mod journal;
mod store;

pub use error::SessionError;
pub use file::FileSessionStore;
pub use id::SessionId;
pub use store::{
    SNAPSHOT_VERSION, SaveStrategy, Session, SessionRunClaim, SessionRunSnapshot, SessionSnapshot,
    SessionStore, SessionStream,
};

pub use durable::ToolRecovery;
