//! Crate-wide error type.

use std::fmt;

/// Errors produced by Tati.
#[derive(Debug)]
pub enum Error {
    /// A model backend failed or returned something unusable.
    Model(String),
    /// A tool was missing, got bad arguments, or failed.
    Tool(String),
    /// An agent run failed.
    Agent(String),
    /// A workflow was malformed or a step failed.
    Workflow(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Model(m) => write!(f, "model error: {m}"),
            Error::Tool(m) => write!(f, "tool error: {m}"),
            Error::Agent(m) => write!(f, "agent error: {m}"),
            Error::Workflow(m) => write!(f, "workflow error: {m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, Error>;
