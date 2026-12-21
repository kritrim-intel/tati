//! Checkpoints: the completed nodes of a workflow run, saved so the run can resume after a
//! failure or a crash. Recorded cancellation prevents implicit resumption. See [`Workflow::run_resumable`](super::Workflow::run_resumable).

use std::io::Write;
use std::path::{Path, PathBuf};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;

/// The checkpoint format version this crate writes and reads.
pub const CHECKPOINT_VERSION: u32 = 1;

const MAX_RUN_ID_LEN: usize = 128;

fn legacy_revision() -> u64 {
    1
}

fn legacy_structure() -> bool {
    true
}

/// A checkpoint could not be read, written or matched to the run.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CheckpointError {
    /// A workflow answer batch was stale, incomplete or invalid.
    #[error("invalid workflow answers: {0}")]
    InvalidAnswers(String),
    /// The rename committed, but syncing its directory failed; reload to discover the revision.
    #[error("checkpoint committed but directory sync failed: {0}")]
    Durability(std::io::Error),
    /// The stored revision changed since this checkpoint was read.
    #[error("stale checkpoint revision: expected {expected}, found {actual}")]
    StaleRevision {
        /// Expected revision.
        expected: u64,
        /// Current stored revision.
        actual: u64,
    },
    /// A checkpoint uses an unsupported format.
    #[error("unsupported checkpoint version {0}")]
    UnsupportedVersion(u32),
    /// This run has recorded cancellation.
    #[error("checkpoint run was cancelled")]
    Cancelled,
    /// Another runner has claimed this run.
    #[error("checkpoint run is busy")]
    Busy,
    /// This store cannot claim a run.
    #[error("checkpoint store does not support run claims")]
    ClaimsUnsupported,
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

/// The persisted phase of a workflow run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CheckpointStatus {
    /// No node is currently executing.
    #[default]
    Ready,
    /// A node was started and its completion is not yet recorded.
    Running,
    /// A workflow or agent step is waiting for input.
    Paused,
    /// The current node returned an error.
    Failed,
    /// All nodes completed.
    Completed,
    /// Cancellation was recorded.
    Cancelled,
}

/// Summary of a persisted run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointInspection {
    /// Last persisted status.
    pub status: CheckpointStatus,
    /// Next or currently running node.
    pub next_node: Option<String>,
    /// Attempts, in workflow node order.
    pub attempts: Vec<u64>,
}

/// Schema identity of one step, including an arm or a parallel child.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct NodeSchemas {
    /// The step's unique name within the workflow.
    pub name: String,
    /// The input schema, when the workflow declares one.
    pub input: Option<Value>,
    /// The output schema, when the workflow declares one.
    pub output: Option<Value>,
}

/// The state of one run: the workflow it belongs to, its input and the nodes completed so far,
/// in order. Written by a [`CheckpointStore`] after each node.
/// Use [`Checkpoint::new`] to construct an empty record with the current metadata defaults.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Checkpoint {
    /// Format version; [`CHECKPOINT_VERSION`] for checkpoints this crate writes.
    pub version: u32,
    /// Monotonic revision, zero before the first save.
    #[serde(default = "legacy_revision")]
    pub revision: u64,
    /// Name of the workflow the run belongs to.
    pub workflow: String,
    /// Application-defined workflow version.
    #[serde(default)]
    pub workflow_version: String,
    /// The input the run started with.
    pub input: Value,
    /// Every node of the workflow, in order, as it was when the run started.
    pub nodes: Vec<String>,
    /// Last persisted status.
    #[serde(default)]
    pub status: CheckpointStatus,
    /// Persisted execution reservations for each node. A reservation can precede dispatch.
    #[serde(default)]
    pub attempts: Vec<u64>,
    /// Encoded node kinds and child names; absent on legacy checkpoints.
    #[serde(default)]
    pub structure: Option<Vec<Vec<String>>>,
    /// The input and output schema of each named step and group child, in workflow order.
    /// Older checkpoints may lack this identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schemas: Option<Vec<NodeSchemas>>,
    /// Whether this record predates structure metadata.
    #[serde(default = "legacy_structure")]
    pub legacy_structure: bool,
    /// Pending questions and accepted answers for the current workflow node.
    #[serde(default, skip_serializing_if = "super::answer::AnswerState::is_empty")]
    #[doc(hidden)]
    pub answers: super::answer::AnswerState,
    /// Completed nodes, first to last.
    pub completed: Vec<CheckpointEntry>,
}

impl Checkpoint {
    /// An empty checkpoint for a run of `workflow` that starts with `input`, whose nodes are
    /// named `nodes`, in order. For a resumable record with its workflow structure, use
    /// [`Workflow::new_checkpoint`](super::Workflow::new_checkpoint).
    pub fn new(workflow: impl Into<String>, input: Value, nodes: Vec<String>) -> Self {
        Self {
            version: CHECKPOINT_VERSION,
            revision: 0,
            workflow: workflow.into(),
            workflow_version: String::new(),
            input,
            nodes: nodes.clone(),
            status: CheckpointStatus::Ready,
            attempts: vec![0; nodes.len()],
            structure: None,
            schemas: None,
            legacy_structure: false,
            completed: Vec::new(),
            answers: super::answer::AnswerState::default(),
        }
    }

    fn validate(&self) -> Result<(), CheckpointError> {
        if self.version != CHECKPOINT_VERSION {
            return Err(CheckpointError::UnsupportedVersion(self.version));
        }
        self.answers.validate(self.status)?;
        if self.nodes.is_empty()
            || self.nodes.iter().any(String::is_empty)
            || self
                .nodes
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != self.nodes.len()
        {
            return Err(CheckpointError::Corrupt(
                "invalid or duplicate nodes".into(),
            ));
        }
        if self.completed.len() > self.nodes.len()
            || self
                .completed
                .iter()
                .zip(&self.nodes)
                .any(|(entry, name)| entry.name != *name)
        {
            return Err(CheckpointError::Corrupt(
                "completed nodes are not a prefix".into(),
            ));
        }
        if !self.attempts.is_empty() && self.attempts.len() != self.nodes.len() {
            return Err(CheckpointError::Corrupt(
                "attempt count does not match nodes".into(),
            ));
        }
        if let Some(structure) = &self.structure {
            if self.legacy_structure {
                return Err(CheckpointError::Corrupt(
                    "contradictory checkpoint structure metadata".into(),
                ));
            }
            if structure.len() != self.nodes.len()
                || structure.iter().zip(&self.nodes).any(|(entry, node)| {
                    match entry.split_first() {
                        Some((kind, children)) if kind == "step" => {
                            children.len() != 1 || children.first() != Some(node)
                        }
                        Some((kind, children)) if kind == "parallel" || kind == "branch" => {
                            children.is_empty()
                                || children.iter().any(String::is_empty)
                                || children
                                    .iter()
                                    .collect::<std::collections::HashSet<_>>()
                                    .len()
                                    != children.len()
                        }
                        _ => true,
                    }
                })
            {
                return Err(CheckpointError::Corrupt(
                    "node structure does not match nodes".into(),
                ));
            }
        }
        if matches!(
            self.status,
            CheckpointStatus::Running | CheckpointStatus::Paused
        ) && (self.completed.len() == self.nodes.len()
            || self
                .attempts
                .get(self.completed.len())
                .copied()
                .unwrap_or(0)
                == 0)
        {
            return Err(CheckpointError::Corrupt(
                "running node has no attempt".into(),
            ));
        }
        if self.status == CheckpointStatus::Completed && self.completed.len() != self.nodes.len() {
            return Err(CheckpointError::Corrupt(
                "completed run has unfinished nodes".into(),
            ));
        }
        Ok(())
    }

    /// Check that this checkpoint can resume a run of `workflow` with `input` whose nodes are
    /// named `nodes`, in order. The whole node list must match, not only the completed part,
    /// so a changed node that has not run yet is refused too.
    pub(crate) fn verify(
        &self,
        workflow: &str,
        workflow_version: &str,
        input: &Value,
        nodes: &[&str],
        structure: &[Vec<String>],
        schemas: &[NodeSchemas],
    ) -> Result<(), CheckpointError> {
        self.validate()?;
        if self.structure.is_none() && !self.legacy_structure {
            return Err(CheckpointError::Mismatch(
                "checkpoint has no node structure".into(),
            ));
        }
        if self.workflow != workflow {
            return Err(CheckpointError::Mismatch(format!(
                "it belongs to workflow `{}`, not `{workflow}`",
                self.workflow
            )));
        }
        if self.workflow_version != workflow_version {
            return Err(CheckpointError::Mismatch("workflow version changed".into()));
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
        if self
            .structure
            .as_deref()
            .is_some_and(|saved| saved != structure)
        {
            return Err(CheckpointError::Mismatch("node structure changed".into()));
        }
        if let Some(saved) = &self.schemas {
            for index in 0..saved.len().max(schemas.len()) {
                let current = schemas.get(index);
                let stored = saved.get(index);
                if current != stored {
                    let name = current.or(stored).map_or("(unknown)", |entry| &entry.name);
                    return Err(CheckpointError::Mismatch(format!(
                        "step schema changed: {name}"
                    )));
                }
            }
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

fn decode_checkpoint(bytes: &[u8]) -> Result<Checkpoint, CheckpointError> {
    let value: Value = serde_json::from_slice(bytes)
        .map_err(|error| CheckpointError::Corrupt(error.to_string()))?;
    if let Some(version) = value
        .get("version")
        .and_then(Value::as_u64)
        .and_then(|version| u32::try_from(version).ok())
        && version != CHECKPOINT_VERSION
    {
        return Err(CheckpointError::UnsupportedVersion(version));
    }
    if let Some(fields) = value.as_object()
        && !fields.contains_key("legacy_structure")
        && [
            "revision",
            "workflow_version",
            "status",
            "attempts",
            "structure",
        ]
        .iter()
        .any(|key| fields.contains_key(*key))
    {
        return Err(CheckpointError::Corrupt(
            "incomplete checkpoint metadata".into(),
        ));
    }
    let checkpoint: Checkpoint = serde_json::from_value(value)
        .map_err(|error| CheckpointError::Corrupt(error.to_string()))?;
    checkpoint.validate()?;
    Ok(checkpoint)
}

/// An exclusive run claim. Dropping it releases the claim.
pub trait CheckpointClaim: Send + Sync {}

/// Where checkpoints live. Implement it to keep them in a database or object store.
///
/// `save` must atomically compare the checkpoint revision with the stored revision, increment
/// it and replace the old record. `claim` must exclude other runners until its guard is dropped.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// Claim a run for the duration of execution.
    async fn claim(&self, _run: &RunId) -> Result<Box<dyn CheckpointClaim>, CheckpointError> {
        Err(CheckpointError::ClaimsUnsupported)
    }
    /// Inspect a saved run without claiming it.
    async fn inspect(&self, run: &RunId) -> Result<Option<CheckpointInspection>, CheckpointError> {
        Ok(self.load(run).await?.map(|checkpoint| {
            let next_node = checkpoint.nodes.get(checkpoint.completed.len()).cloned();
            let status = if next_node.is_none() && checkpoint.status == CheckpointStatus::Ready {
                CheckpointStatus::Completed
            } else {
                checkpoint.status
            };
            CheckpointInspection {
                status,
                next_node,
                attempts: if checkpoint.attempts.is_empty() {
                    vec![0; checkpoint.nodes.len()]
                } else {
                    checkpoint.attempts
                },
            }
        }))
    }

    /// The checkpoint of `run`, or `None` when the run has none.
    async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError>;

    /// Save a new revision of `run` if the checkpoint revision matches the stored revision.
    /// A new run starts at revision zero; reload before saving the next revision.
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
    /// A store that keeps its files in `dir`, created on the first claim or save.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// The directory the store writes to.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

impl CheckpointClaim for std::fs::File {}

#[async_trait]
impl CheckpointStore for FileCheckpointStore {
    async fn claim(&self, run: &RunId) -> Result<Box<dyn CheckpointClaim>, CheckpointError> {
        tokio::fs::create_dir_all(&self.dir).await?;
        let file = tokio::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.dir.join(format!(".{run}.claim.lock")))
            .await?
            .into_std()
            .await;
        match file.try_lock() {
            Ok(()) => Ok(Box::new(file)),
            Err(std::fs::TryLockError::WouldBlock) => Err(CheckpointError::Busy),
            Err(std::fs::TryLockError::Error(error)) => Err(error.into()),
        }
    }
    async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError> {
        let path = self.dir.join(format!("{run}.json"));
        match tokio::fs::read(&path).await {
            Ok(bytes) => {
                let checkpoint = decode_checkpoint(&bytes)?;
                Ok(Some(checkpoint))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    async fn save(&self, run: &RunId, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
        checkpoint.validate()?;
        let mut next = checkpoint.clone();
        let expected = next.revision;
        next.revision = expected
            .checked_add(1)
            .ok_or_else(|| CheckpointError::Corrupt("revision overflow".into()))?;
        let bytes = serde_json::to_vec_pretty(&next)
            .map_err(|error| CheckpointError::Store(error.to_string()))?;
        let dir = self.dir.clone();
        let path = dir.join(format!("{run}.json"));
        let tmp = dir.join(format!(".{run}.json.tmp"));
        let lock = dir.join(format!(".{run}.write.lock"));
        tokio::task::spawn_blocking(move || -> Result<(), CheckpointError> {
            std::fs::create_dir_all(&dir)?;
            let guard = std::fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .write(true)
                .open(lock)?;
            guard.lock()?;
            let actual = match std::fs::read(&path) {
                Ok(data) => {
                    let saved = decode_checkpoint(&data)?;
                    saved.revision
                }
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => 0,
                Err(error) => return Err(error.into()),
            };
            if expected != actual {
                return Err(CheckpointError::StaleRevision { expected, actual });
            }
            let mut file = std::fs::File::create(&tmp)?;
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            std::fs::rename(&tmp, &path)?;
            sync_dir(&dir).map_err(CheckpointError::Durability)?;
            Ok(())
        })
        .await
        .map_err(|error| CheckpointError::Store(error.to_string()))?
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
