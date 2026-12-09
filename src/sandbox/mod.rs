//! Where shell and file tools do their work (feature `tools`).
//!
//! A [`Sandbox`] runs programs and reads and writes files. tati has no default one: a tool that
//! needs one takes it when it is built, so nothing touches your machine unless you hand it
//! over. [`LocalSandbox`] is the host itself and **isolates nothing**.

#[cfg(unix)]
mod local;

use std::time::Duration;

use async_trait::async_trait;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[cfg(unix)]
pub use local::LocalSandbox;
#[cfg(unix)]
pub(crate) use local::{Capture, ProcessGroup};

/// A program to run.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct ExecRequest {
    /// The program to start.
    pub program: String,
    /// Its arguments, passed as they are: no shell reads them.
    pub args: Vec<String>,
    /// Text given to the program on standard input, which is closed after it.
    pub stdin: Option<String>,
    /// How long it may run.
    pub timeout: Duration,
    /// The most bytes kept of each output stream. A longer stream keeps its start and its end.
    pub max_output: usize,
    /// Stops the program when cancelled.
    pub cancellation: CancellationToken,
}

impl ExecRequest {
    /// Run `program` with `args`: no input, two minutes, 64 KiB of each stream.
    pub fn new<A: Into<String>>(
        program: impl Into<String>,
        args: impl IntoIterator<Item = A>,
    ) -> Self {
        Self {
            program: program.into(),
            args: args.into_iter().map(Into::into).collect(),
            stdin: None,
            timeout: Duration::from_secs(120),
            max_output: 64 * 1024,
            cancellation: CancellationToken::new(),
        }
    }

    /// A command line for `sh -c`.
    pub fn shell(command: impl Into<String>) -> Self {
        Self::new("sh", ["-c".to_owned(), command.into()])
    }

    /// Give the program this on standard input.
    #[must_use]
    pub fn stdin(mut self, input: impl Into<String>) -> Self {
        self.stdin = Some(input.into());
        self
    }

    /// Limit how long it may run.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Limit how much of each output stream is kept.
    #[must_use]
    pub fn max_output(mut self, bytes: usize) -> Self {
        self.max_output = bytes;
        self
    }

    /// Stop the program when `token` is cancelled.
    #[must_use]
    pub fn cancellation(mut self, token: CancellationToken) -> Self {
        self.cancellation = token;
        self
    }
}

/// How a program ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Exit {
    /// It exited with this code.
    Code(i32),
    /// A signal ended it.
    Signal,
    /// It ran out of time and was killed.
    TimedOut,
    /// The request was cancelled and it was killed.
    Cancelled,
}

/// What a finished program left behind. A failing program is a result, not an error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExecResult {
    /// How it ended.
    pub exit: Exit,
    /// Standard output, up to the request's limit. Bytes that are not UTF-8 are replaced.
    pub stdout: String,
    /// Standard error, likewise.
    pub stderr: String,
}

/// Which stream a piece of output came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputStream {
    /// Standard output.
    Stdout,
    /// Standard error.
    Stderr,
}

/// A piece of output, sent while the program runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OutputChunk {
    /// Where it came from.
    pub stream: OutputStream,
    /// The text.
    pub text: String,
}

/// One entry of a directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileEntry {
    /// Name within the directory.
    pub name: String,
    /// Whether it is a directory itself.
    pub is_dir: bool,
}

/// Why a sandbox could not do something.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum SandboxError {
    /// Nothing is at the path.
    #[error("{0}: no such file or directory")]
    NotFound(String),
    /// A file was needed and the path is a directory.
    #[error("{0} is a directory")]
    IsDirectory(String),
    /// The path is something else, such as a device or a pipe.
    #[error("{0} is not a regular file")]
    NotAFile(String),
    /// The file is larger than the caller allows.
    #[error("{path} is larger than {limit} bytes")]
    TooLarge {
        /// The file.
        path: String,
        /// The limit it passed.
        limit: usize,
    },
    /// The program could not be started.
    #[error("cannot run {program}: {source}")]
    Spawn {
        /// The program.
        program: String,
        /// The cause.
        source: std::io::Error,
    },
    /// Any other input or output failure.
    #[error("{path}: {source}")]
    Io {
        /// The file or program concerned.
        path: String,
        /// The cause.
        source: std::io::Error,
    },
}

/// A place to run programs and keep files. Implement it for a container or a remote machine.
/// Object-safe: hold it as `Arc<dyn Sandbox>`.
///
/// Paths are the sandbox's own; it decides what a relative one is relative to.
#[async_trait]
pub trait Sandbox: Send + Sync {
    /// Run a program to its end. Output also goes to `live` while it runs, when given; a
    /// reader that falls behind misses pieces there, never in the result.
    ///
    /// Stop the program, and everything it started, when the request's time is up, when its
    /// token is cancelled, or when this future is dropped.
    async fn execute(
        &self,
        request: ExecRequest,
        live: Option<mpsc::Sender<OutputChunk>>,
    ) -> Result<ExecResult, SandboxError>;

    /// The bytes of a file of at most `max_bytes`.
    async fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, SandboxError>;

    /// Create or replace a file, making missing parent directories.
    async fn write_file(&self, path: &str, content: &[u8]) -> Result<(), SandboxError>;

    /// At most `max_entries` entries of a directory, sorted by name. Which ones a larger
    /// directory gives is not specified.
    async fn list_files(
        &self,
        path: &str,
        max_entries: usize,
    ) -> Result<Vec<FileEntry>, SandboxError>;
}
