//! SQLite persistence for dataset bundles.

use std::path::{Path, PathBuf};

use rusqlite::{Connection, OpenFlags, OptionalExtension, params};

use super::{DatasetBundle, DatasetStoreError, EvalDatasetStore, check_name, decode, encode};

/// A file-backed dataset store using SQLite JSONB.
///
/// The bundled SQLite engine supports JSONB. Bundles remain queryable through
/// SQLite JSON functions, including nested case metadata.
#[derive(Debug, Clone)]
pub struct SqliteDatasetStore {
    path: PathBuf,
}

fn backend(error: rusqlite::Error) -> DatasetStoreError {
    std::io::Error::other(error).into()
}

impl SqliteDatasetStore {
    /// Open or create the database and initialize the dataset table.
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, DatasetStoreError> {
        let path = path.as_ref().to_owned();
        if path.as_os_str().is_empty()
            || path == Path::new(":memory:")
            || path.to_string_lossy().starts_with("file:")
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "SQLite store requires a file path",
            )
            .into());
        }
        let worker_path = path.clone();
        tokio::task::spawn_blocking(move || {
            let conn = Connection::open(worker_path).map_err(backend)?;
            conn.execute_batch(
                "CREATE TABLE IF NOT EXISTS tati_eval_datasets (
                    name TEXT PRIMARY KEY NOT NULL,
                    bundle BLOB NOT NULL CHECK (json_valid(bundle, 8))
                )",
            )
            .map_err(backend)
        })
        .await??;
        Ok(Self { path })
    }
}

#[async_trait::async_trait]
impl EvalDatasetStore for SqliteDatasetStore {
    async fn save(&self, name: &str, bundle: &DatasetBundle) -> Result<(), DatasetStoreError> {
        check_name(name)?;
        let path = self.path.clone();
        let name = name.to_owned();
        let bundle = bundle.clone();
        tokio::task::spawn_blocking(move || {
            let encoded = encode(&bundle)?;
            let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
                .map_err(backend)?;
            conn.execute(
                "INSERT INTO tati_eval_datasets (name, bundle) VALUES (?1, jsonb(?2))
                 ON CONFLICT(name) DO UPDATE SET bundle=excluded.bundle",
                params![name, encoded],
            )
            .map_err(backend)?;
            Ok(())
        })
        .await?
    }

    async fn load(&self, name: &str) -> Result<DatasetBundle, DatasetStoreError> {
        check_name(name)?;
        let path = self.path.clone();
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_WRITE)
                .map_err(backend)?;
            let encoded: String = conn
                .query_row(
                    "SELECT json(bundle) FROM tati_eval_datasets WHERE name=?1",
                    [&name],
                    |row| row.get(0),
                )
                .optional()
                .map_err(backend)?
                .ok_or(DatasetStoreError::NotFound(name))?;
            decode(encoded.as_bytes())
        })
        .await?
    }
}
