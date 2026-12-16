//! SQLite snapshot history, available with `eval-sqlite`.
use std::path::{Path, PathBuf};

use super::{
    EvalSnapshotStore, EvaluationSnapshot, SnapshotStoreError,
    history::{encode_snapshot, valid_name},
};

/// A file-backed SQLite store. Each operation opens its own connection on a blocking worker.
/// Supply a filesystem path; SQLite in-memory databases are not supported.
#[derive(Debug, Clone)]
pub struct SqliteSnapshotStore {
    path: PathBuf,
}

fn backend(error: rusqlite::Error) -> SnapshotStoreError {
    SnapshotStoreError::Io(std::io::Error::other(error))
}

impl SqliteSnapshotStore {
    /// Open or create a SQLite database and initialize the snapshot table.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, SnapshotStoreError> {
        let path = path.as_ref().to_owned();
        if path.as_os_str().is_empty()
            || path == Path::new(":memory:")
            || path.to_string_lossy().starts_with("file:")
        {
            return Err(SnapshotStoreError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "SQLite store requires a file path",
            )));
        }
        let worker_path = path.clone();
        tokio::task::spawn_blocking(move || {
            let conn = rusqlite::Connection::open(worker_path).map_err(backend)?;
            conn.execute_batch("CREATE TABLE IF NOT EXISTS tati_eval_snapshots (name TEXT PRIMARY KEY NOT NULL, snapshot BLOB NOT NULL)").map_err(backend)
        }).await??;
        Ok(Self { path })
    }
}

#[async_trait::async_trait]
impl EvalSnapshotStore for SqliteSnapshotStore {
    async fn save(
        &self,
        name: &str,
        snapshot: &EvaluationSnapshot,
    ) -> Result<(), SnapshotStoreError> {
        if !valid_name(name) {
            return Err(SnapshotStoreError::InvalidName(name.to_owned()));
        }
        let path = self.path.clone();
        let name = name.to_owned();
        let snapshot = snapshot.clone();
        tokio::task::spawn_blocking(move || {
            let data = encode_snapshot(&snapshot)?;
            let mut conn = rusqlite::Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE).map_err(backend)?;
            let transaction = conn.transaction().map_err(backend)?;
            transaction.execute("INSERT INTO tati_eval_snapshots (name, snapshot) VALUES (?1, ?2) ON CONFLICT(name) DO UPDATE SET snapshot=excluded.snapshot", rusqlite::params![name, data]).map_err(backend)?;
            transaction.commit().map_err(backend)
        }).await?
    }
    async fn load(&self, name: &str) -> Result<EvaluationSnapshot, SnapshotStoreError> {
        if !valid_name(name) {
            return Err(SnapshotStoreError::InvalidName(name.to_owned()));
        }
        let path = self.path.clone();
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            use rusqlite::OptionalExtension;
            let conn = rusqlite::Connection::open_with_flags(
                path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE,
            )
            .map_err(backend)?;
            let data: Option<Vec<u8>> = conn
                .query_row(
                    "SELECT snapshot FROM tati_eval_snapshots WHERE name=?1",
                    [&name],
                    |r| r.get(0),
                )
                .optional()
                .map_err(backend)?;
            let data = data.ok_or(SnapshotStoreError::NotFound(name))?;
            serde_json::from_slice(&data).map_err(SnapshotStoreError::Corrupt)
        })
        .await?
    }
    async fn list(&self) -> Result<Vec<String>, SnapshotStoreError> {
        let path = self.path.clone();
        tokio::task::spawn_blocking(move || {
            let conn = rusqlite::Connection::open_with_flags(
                path,
                rusqlite::OpenFlags::SQLITE_OPEN_READ_WRITE,
            )
            .map_err(backend)?;
            let mut query = conn
                .prepare("SELECT name FROM tati_eval_snapshots ORDER BY name")
                .map_err(backend)?;
            let rows = query.query_map([], |row| row.get(0)).map_err(backend)?;
            rows.collect::<Result<Vec<String>, _>>().map_err(backend)
        })
        .await?
    }
}
