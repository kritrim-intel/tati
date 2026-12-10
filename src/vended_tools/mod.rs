//! Ready-made tools for files and code (feature `tools`).
//!
//! Each one works through a [`Sandbox`](crate::sandbox::Sandbox) you pass in. They are
//! ordinary [`FunctionTool`](crate::tool::FunctionTool)s: put
//! [`Approval::Always`](crate::tool::Approval) on the ones that change things.
//!
//! The default [`Limits`] suit a small local model with a 32k window.

#[cfg(unix)]
mod bash;
mod control;
mod files;
#[cfg(feature = "mcp")]
mod mcp_router;
mod notebook;
mod run;
#[cfg(feature = "web")]
mod web;

use std::time::Duration;

pub use crate::agent::{SubagentBuildError, SubagentTool, SubagentToolBuilder};
#[cfg(unix)]
pub use bash::bash;
pub use control::{
    DEFAULT_MAX_SLEEP, DEFAULT_MAX_STOP_CHARS, DEFAULT_STOP_MESSAGE, HANDOFF_QUESTION, Sleep, Stop,
    handoff_to_user, sleep, stop,
};
pub use files::{edit, read, write};
#[cfg(feature = "mcp")]
pub use mcp_router::{DEFAULT_MAX_CONNECTIONS, McpRouter, mcp_router};
pub use notebook::{DEFAULT_NOTEBOOK_BYTES, NOTEBOOK_STATE_KEY, notebook, notebook_with};
pub use run::{python_repl, shell};
#[cfg(feature = "web")]
pub use web::{
    WebClient, WebLimits, http_request, web_client, web_client_allowing_private, web_fetch,
};

/// How much a tool may take in, give back and wait.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Limits {
    /// The most bytes of text in one result: a window of a file, or each output stream.
    pub output_bytes: usize,
    /// The most lines `read` returns at once.
    pub lines: usize,
    /// The largest text file `read` and `edit` open.
    pub file_bytes: usize,
    /// The largest image or document `read` returns.
    pub media_bytes: usize,
    /// Whether `read` returns images and documents, or only says that a file is one.
    pub media: bool,
    /// How long a command runs when the model does not say.
    pub timeout: Duration,
    /// The longest the model may ask for.
    pub max_timeout: Duration,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            output_bytes: 16 * 1024,
            lines: 400,
            file_bytes: 2 * 1024 * 1024,
            media_bytes: 5 * 1024 * 1024,
            media: true,
            timeout: Duration::from_secs(120),
            max_timeout: Duration::from_secs(600),
        }
    }
}

impl Limits {
    /// The defaults.
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the most bytes of text in one result.
    #[must_use]
    pub fn output_bytes(mut self, bytes: usize) -> Self {
        self.output_bytes = bytes;
        self
    }

    /// Set the most lines `read` returns at once.
    #[must_use]
    pub fn lines(mut self, lines: usize) -> Self {
        self.lines = lines;
        self
    }

    /// Say whether `read` returns images and documents. Turn it off for a model without
    /// vision.
    #[must_use]
    pub fn media(mut self, media: bool) -> Self {
        self.media = media;
        self
    }

    /// Set the default and the longest time a command may run.
    #[must_use]
    pub fn timeouts(mut self, default: Duration, max: Duration) -> Self {
        self.timeout = default;
        self.max_timeout = max;
        self
    }

    /// The time for a command, given what the model asked for.
    fn time(&self, seconds: Option<u64>) -> Duration {
        seconds.map_or(self.timeout, |s| {
            Duration::from_secs(s.max(1)).min(self.max_timeout)
        })
    }
}
