//! Local storage for named evaluation snapshots.

use std::{
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

use super::EvaluationSnapshot;

static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// Errors from evaluation snapshot storage.
#[derive(Debug, thiserror::Error)]
pub enum SnapshotStoreError {
    /// A name must contain only ASCII letters, digits, hyphens, or underscores.
    #[error("invalid snapshot name: {0}")]
    InvalidName(String),
    /// No snapshot exists under this name.
    #[error("snapshot not found: {0}")]
    NotFound(String),
    /// The named entry is not a regular file.
    #[error("snapshot is not a regular file: {0}")]
    NotRegular(String),
    /// The stored file is not a valid snapshot.
    #[error("invalid snapshot data: {0}")]
    Corrupt(#[source] serde_json::Error),
    /// An I/O or backend operation failed.
    #[error("snapshot storage I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// A storage worker failed.
    #[error("snapshot storage worker failed: {0}")]
    Worker(#[from] tokio::task::JoinError),
}

/// Stores named snapshots as JSON files in a caller-owned directory.
///
/// Names consist of 1–128 ASCII letters, digits, underscores or hyphens.
/// Saving replaces an existing name atomically on filesystems supporting atomic rename.
#[derive(Debug, Clone)]
pub struct SnapshotStore {
    directory: PathBuf,
}

pub(super) fn encode_snapshot(
    snapshot: &EvaluationSnapshot,
) -> Result<Vec<u8>, SnapshotStoreError> {
    let data = serde_json::to_vec(snapshot).map_err(SnapshotStoreError::Corrupt)?;
    let _: EvaluationSnapshot =
        serde_json::from_slice(&data).map_err(SnapshotStoreError::Corrupt)?;
    Ok(data)
}

pub(super) fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
}

impl SnapshotStore {
    /// Construct a store rooted at `directory`; the directory is created on save.
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_owned(),
        }
    }

    fn path(&self, name: &str) -> Result<PathBuf, SnapshotStoreError> {
        if !valid_name(name) {
            return Err(SnapshotStoreError::InvalidName(name.to_owned()));
        }
        Ok(self.directory.join(format!("{name}.json")))
    }

    /// Save a snapshot, replacing any snapshot with the same name.
    pub async fn save(
        &self,
        name: &str,
        snapshot: &EvaluationSnapshot,
    ) -> Result<(), SnapshotStoreError> {
        let path = self.path(name)?;
        let snapshot = snapshot.clone();
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let data = encode_snapshot(&snapshot)?;
            let dir = path
                .parent()
                .ok_or_else(|| std::io::Error::other("missing parent directory"))?;
            std::fs::create_dir_all(dir)?;
            match std::fs::symlink_metadata(&path) {
                Ok(metadata) if !metadata.file_type().is_file() => {
                    return Err(SnapshotStoreError::NotRegular(name));
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e.into()),
            }
            let (temp, mut file) = loop {
                let temp = dir.join(format!(
                    ".tati-eval-{}-{}.tmp",
                    std::process::id(),
                    NEXT_TEMP.fetch_add(1, Ordering::Relaxed)
                ));
                match std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temp)
                {
                    Ok(file) => break (temp, file),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e.into()),
                }
            };
            let result = (|| {
                file.write_all(&data)?;
                drop(file);
                std::fs::rename(&temp, &path)?;
                Ok(())
            })();
            if result.is_err() {
                let _ = std::fs::remove_file(temp);
            }
            result
        })
        .await?
    }

    /// Load a named snapshot. This does not validate its report for comparison.
    pub async fn load(&self, name: &str) -> Result<EvaluationSnapshot, SnapshotStoreError> {
        let path = self.path(name)?;
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let metadata = std::fs::symlink_metadata(&path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    SnapshotStoreError::NotFound(name.clone())
                } else {
                    SnapshotStoreError::Io(e)
                }
            })?;
            if !metadata.file_type().is_file() {
                return Err(SnapshotStoreError::NotRegular(name));
            }
            let bytes = std::fs::read(path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    SnapshotStoreError::NotFound(name)
                } else {
                    SnapshotStoreError::Io(e)
                }
            })?;
            serde_json::from_slice(&bytes).map_err(SnapshotStoreError::Corrupt)
        })
        .await?
    }

    /// List valid snapshot names in sorted order. A missing directory is empty.
    pub async fn list(&self) -> Result<Vec<String>, SnapshotStoreError> {
        let dir = self.directory.clone();
        tokio::task::spawn_blocking(move || {
            let entries = match std::fs::read_dir(dir) {
                Ok(entries) => entries,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
                Err(e) => return Err(e.into()),
            };
            let mut names = Vec::new();
            for entry in entries {
                let entry = entry?;
                if !entry.file_type()?.is_file() {
                    continue;
                }
                let filename = entry.file_name();
                if let Some(name) = filename.to_str().and_then(|n| n.strip_suffix(".json"))
                    && valid_name(name)
                {
                    names.push(name.to_owned());
                }
            }
            names.sort();
            Ok(names)
        })
        .await?
    }
}

/// Pluggable storage for named snapshots. Implementations replace an existing name
/// atomically, return `NotFound` for missing names, and list names sorted ascending.
/// Names contain 1–128 ASCII letters, digits, underscores or hyphens.
/// Implementations must reject snapshots they cannot later decode before replacing data.
#[async_trait::async_trait]
pub trait EvalSnapshotStore: Send + Sync {
    /// Save a snapshot, replacing the same name atomically.
    async fn save(
        &self,
        name: &str,
        snapshot: &EvaluationSnapshot,
    ) -> Result<(), SnapshotStoreError>;
    /// Load a snapshot by name without validating report consistency.
    async fn load(&self, name: &str) -> Result<EvaluationSnapshot, SnapshotStoreError>;
    /// List saved names in ascending order.
    async fn list(&self) -> Result<Vec<String>, SnapshotStoreError>;
}

#[async_trait::async_trait]
impl EvalSnapshotStore for SnapshotStore {
    async fn save(
        &self,
        name: &str,
        snapshot: &EvaluationSnapshot,
    ) -> Result<(), SnapshotStoreError> {
        SnapshotStore::save(self, name, snapshot).await
    }
    async fn load(&self, name: &str) -> Result<EvaluationSnapshot, SnapshotStoreError> {
        SnapshotStore::load(self, name).await
    }
    async fn list(&self) -> Result<Vec<String>, SnapshotStoreError> {
        SnapshotStore::list(self).await
    }
}
