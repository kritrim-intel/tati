//! Checkpoints: the completed nodes of a workflow run, saved so the run can resume after a
//! failure, a cancel or a crash. See [`Workflow::run_resumable`](super::Workflow::run_resumable).

use std::io::Write;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// The checkpoint format version this crate writes and reads.
pub const CHECKPOINT_VERSION: u32 = 1;

const MAX_RUN_ID_LEN: usize = 128;

/// A checkpoint could not be read, written or matched to the run.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CheckpointError {
    /// The run id cannot be used as a name.
    #[error("invalid run id `{id}`: {reason}")]
    InvalidRunId {
        /// The rejected id.
        id: String,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// The stored checkpoint belongs to another workflow, input or node list.
    #[error("checkpoint does not match this run: {0}")]
    Mismatch(String),
    /// The stored checkpoint cannot be decoded, or has an unknown version.
    #[error("checkpoint is not valid: {0}")]
    Corrupt(String),
    /// A store failed for a reason of its own.
    #[error("checkpoint store failed: {0}")]
    Store(String),
    /// Reading or writing the checkpoint file failed.
    #[error("checkpoint I/O failed: {0}")]
    Io(#[from] std::io::Error),
}

/// A run id: 1 to 128 characters from `A-Z a-z 0-9 - _ .`, not starting with a dot. It is
/// used as a file name, so it never contains a path separator.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct RunId(String);

impl RunId {
    /// Validate and wrap an id.
    pub fn new(id: impl Into<String>) -> Result<Self, CheckpointError> {
        let id = id.into();
        let reason = if id.is_empty() {
            Some("must not be empty")
        } else if id.len() > MAX_RUN_ID_LEN {
            Some("must be at most 128 characters")
        } else if id.starts_with('.') {
            Some("must not start with a dot")
        } else if !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        {
            Some("may contain only letters, digits, '-', '_' and '.'")
        } else {
            None
        };
        match reason {
            Some(reason) => Err(CheckpointError::InvalidRunId { id, reason }),
            None => Ok(Self(id)),
        }
    }

    /// The id as text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for RunId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// One completed node: its name and the value it produced.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CheckpointEntry {
    /// The node's name.
    pub name: String,
    /// The value the node produced; the next node received it as input.
    pub output: Value,
}

/// The state of one run: the workflow it belongs to, its input and the nodes completed so far,
/// in order. Written by a [`CheckpointStore`] after each node.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Format version; [`CHECKPOINT_VERSION`] for checkpoints this crate writes.
    pub version: u32,
    /// Name of the workflow the run belongs to.
    pub workflow: String,
    /// The input the run started with.
    pub input: Value,
    /// Every node of the workflow, in order, as it was when the run started.
    pub nodes: Vec<String>,
    /// Completed nodes, first to last.
    pub completed: Vec<CheckpointEntry>,
}

impl Checkpoint {
    /// An empty checkpoint for a run of `workflow` that starts with `input`, whose nodes are
    /// named `nodes`, in order.
    pub fn new(workflow: impl Into<String>, input: Value, nodes: Vec<String>) -> Self {
        Self {
            version: CHECKPOINT_VERSION,
            workflow: workflow.into(),
            input,
            nodes,
            completed: Vec::new(),
        }
    }

    /// Check that this checkpoint can resume a run of `workflow` with `input` whose nodes are
    /// named `nodes`, in order. The whole node list must match, not only the completed part,
    /// so a changed node that has not run yet is refused too.
    pub(crate) fn verify(
        &self,
        workflow: &str,
        input: &Value,
        nodes: &[&str],
    ) -> Result<(), CheckpointError> {
        if self.version != CHECKPOINT_VERSION {
            return Err(CheckpointError::Corrupt(format!(
                "version {} is not supported (expected {CHECKPOINT_VERSION})",
                self.version
            )));
        }
        if self.workflow != workflow {
            return Err(CheckpointError::Mismatch(format!(
                "it belongs to workflow `{}`, not `{workflow}`",
                self.workflow
            )));
        }
        if &self.input != input {
            return Err(CheckpointError::Mismatch(
                "the run was started with a different input".into(),
            ));
        }
        if let Some(index) = (0..self.nodes.len().max(nodes.len()))
            .find(|&i| self.nodes.get(i).map(String::as_str) != nodes.get(i).copied())
        {
            let saved = self.nodes.get(index).map_or("(none)", String::as_str);
            let current = nodes.get(index).copied().unwrap_or("(none)");
            return Err(CheckpointError::Mismatch(format!(
                "node {index} is `{saved}` in the checkpoint and `{current}` in the workflow"
            )));
        }
        if self.completed.len() > self.nodes.len() {
            return Err(CheckpointError::Corrupt(format!(
                "it records {} completed nodes but only {} nodes",
                self.completed.len(),
                self.nodes.len()
            )));
        }
        for (index, entry) in self.completed.iter().enumerate() {
            if entry.name != self.nodes[index] {
                return Err(CheckpointError::Corrupt(format!(
                    "completed node {index} is `{}`, expected `{}`",
                    entry.name, self.nodes[index]
                )));
            }
        }
        Ok(())
    }
}

/// Where checkpoints live. Implement it to keep them in a database or object store.
///
/// `save` must be atomic: a failure leaves the previous checkpoint readable. A run id has one
/// writer at a time; use a separate id for each concurrent run.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// The checkpoint of `run`, or `None` when the run has none.
    async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError>;

    /// Replace the checkpoint of `run`.
    async fn save(&self, run: &RunId, checkpoint: &Checkpoint) -> Result<(), CheckpointError>;
}

/// Keeps one JSON file per run in a directory. Each save writes a temporary file, flushes it
/// to disk and renames it over the old checkpoint, so a crash mid-save leaves the previous
/// checkpoint in place.
#[derive(Debug, Clone)]
pub struct FileCheckpointStore {
    dir: PathBuf,
}

impl FileCheckpointStore {
    /// A store that keeps its files in `dir`, created on the first save.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The directory the store writes to.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

#[async_trait]
impl CheckpointStore for FileCheckpointStore {
    async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError> {
        let path = self.dir.join(format!("{run}.json"));
        match tokio::fs::read(&path).await {
            Ok(bytes) => serde_json::from_slice(&bytes)
                .map(Some)
                .map_err(|error| CheckpointError::Corrupt(error.to_string())),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    async fn save(&self, run: &RunId, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
        let bytes = serde_json::to_vec_pretty(checkpoint)
            .map_err(|error| CheckpointError::Store(error.to_string()))?;
        let dir = self.dir.clone();
        let path = dir.join(format!("{run}.json"));
        let tmp = dir.join(format!("{run}.json.tmp"));
        // File writes block, so they run off the async threads.
        tokio::task::spawn_blocking(move || -> std::io::Result<()> {
            std::fs::create_dir_all(&dir)?;
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp, &path)?;
            sync_dir(&dir)
        })
        .await
        .map_err(|error| CheckpointError::Store(error.to_string()))?
        .map_err(CheckpointError::from)
    }
}

/// Make a rename durable: on Unix the directory entry itself must be flushed. Elsewhere a
/// directory cannot be opened for syncing, so the rename is as durable as the platform makes it.
#[cfg(unix)]
fn sync_dir(dir: &Path) -> std::io::Result<()> {
    std::fs::File::open(dir)?.sync_all()
}

#[cfg(not(unix))]
fn sync_dir(_dir: &Path) -> std::io::Result<()> {
    Ok(())
}
