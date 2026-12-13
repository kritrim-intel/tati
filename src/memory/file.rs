//! A [`Memory`] that keeps its entries in a file.

use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use super::{InMemoryStore, Memory, MemoryEntry, MemoryError, MemoryScope};

/// One line of the file.
#[derive(Serialize, Deserialize)]
struct Line {
    scope: String,
    id: u64,
    text: String,
}

fn backend(action: &str, error: &std::io::Error) -> MemoryError {
    MemoryError::Backend(format!("{action}: {error}"))
}

fn task_failed(error: &tokio::task::JoinError) -> MemoryError {
    MemoryError::Backend(format!("memory file task failed: {error}"))
}

/// What reading the file found.
struct Loaded {
    claim: Claim,
    file: File,
    lines: Vec<Line>,
    skipped: usize,
}

/// Paths a store of this process has open.
static OPEN: Mutex<BTreeSet<PathBuf>> = Mutex::new(BTreeSet::new());

/// Holds a path in [`OPEN`] for as long as its store lives.
#[derive(Debug)]
struct Claim(PathBuf);

impl Drop for Claim {
    fn drop(&mut self) {
        OPEN.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.0);
    }
}

/// Claim `path` for one store, and make sure the file exists and survives a power cut: a new
/// file is only in its directory once the directory is synced too.
fn claim(path: &Path) -> Result<Claim, MemoryError> {
    let existed = path.exists();
    let file = OpenOptions::new()
        .append(true)
        .create(true)
        .open(path)
        .map_err(|e| backend("cannot open the memory file", &e))?;
    if !existed {
        file.sync_all()
            .map_err(|e| backend("cannot write the memory file", &e))?;
        if let Some(dir) = path.parent().map(|d| {
            if d.as_os_str().is_empty() {
                Path::new(".")
            } else {
                d
            }
        }) {
            // Some platforms cannot open a directory; the file is created either way.
            if let Ok(dir) = File::open(dir) {
                let _ = dir.sync_all();
            }
        }
    }
    let canonical = path
        .canonicalize()
        .map_err(|e| backend("cannot resolve the memory file path", &e))?;
    if !OPEN
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .insert(canonical.clone())
    {
        return Err(MemoryError::Backend(format!(
            "the memory file {} is already open in this process",
            canonical.display()
        )));
    }
    Ok(Claim(canonical))
}

fn load(path: &Path) -> Result<Loaded, MemoryError> {
    let claim = claim(path)?;
    let mut file = OpenOptions::new()
        .read(true)
        .append(true)
        .create(true)
        .open(path)
        .map_err(|e| backend("cannot open the memory file", &e))?;
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes)
        .map_err(|e| backend("cannot read the memory file", &e))?;
    // A write cut short leaves no newline; the next line must not join it.
    if bytes.last().is_some_and(|b| *b != b'\n') {
        file.write_all(b"\n")
            .map_err(|e| backend("cannot write the memory file", &e))?;
    }
    let mut lines = Vec::new();
    let mut skipped = 0;
    for raw in bytes.split(|b| *b == b'\n') {
        if raw.iter().all(u8::is_ascii_whitespace) {
            continue;
        }
        let line = std::str::from_utf8(raw)
            .ok()
            .and_then(|text| serde_json::from_str::<Line>(text).ok());
        match line {
            Some(line) => lines.push(line),
            None => skipped += 1,
        }
    }
    Ok(Loaded {
        claim,
        file,
        lines,
        skipped,
    })
}

#[derive(Debug)]
struct Shared {
    inner: InMemoryStore,
    file: Mutex<File>,
    /// Keeps the path claimed until the last handle of the store is gone.
    _claim: Claim,
    /// A write that failed could not be taken back out of the file.
    broken: AtomicBool,
}

impl Shared {
    /// Append one line, and take it back out if the write or the sync fails, so a failed
    /// write leaves neither a torn line nor a record that a reopen would restore.
    fn append(&self, json: &[u8]) -> Result<(), MemoryError> {
        if self.broken.load(Ordering::Acquire) {
            return Err(MemoryError::Backend(
                "the memory file is damaged by an earlier failed write; reopen the store".into(),
            ));
        }
        let mut file = self.file.lock().unwrap_or_else(|e| e.into_inner());
        let before = file
            .metadata()
            .map_err(|e| backend("cannot write the memory file", &e))?
            .len();
        let written = file
            .write_all(json)
            .and_then(|()| file.flush())
            .and_then(|()| file.sync_data());
        if let Err(error) = written {
            if file.set_len(before).is_err() {
                self.broken.store(true, Ordering::Release);
            }
            return Err(backend("cannot write the memory file", &error));
        }
        Ok(())
    }
}

/// A [`Memory`] that survives a restart. Share it with an `Arc`.
///
/// The file holds one JSON object per line, `{"scope":"..","id":1,"text":".."}`, appended
/// as facts are written; it is plain text you can read, edit or delete. Opening the store
/// reads the file once into the same structure and ranking [`InMemoryStore`] uses, so recall
/// behaves the same: scoped, term-overlap ranked, deterministic. Ids continue from the
/// highest in the file.
///
/// Every write is on disk when [`write`](Memory::write) returns, and a write that fails is
/// taken back out of the file. A write runs to the end even if the caller stops waiting for
/// it. Writes of one store are serialized, and recall does not wait for them.
///
/// One store owns the file. Opening a path that another store of this process holds is a
/// [`MemoryError::Backend`] until that store (and its clones) is dropped; nothing guards against
/// a second process. Entries a scope's limit evicted stay in the file; they are
/// gone again after the next open applies the limit.
#[derive(Debug, Clone)]
pub struct FileStore {
    shared: Arc<Shared>,
    skipped: usize,
    path: PathBuf,
}

impl FileStore {
    /// Open the store at `path`, creating the file when it is missing, with the default
    /// limits of [`InMemoryStore`].
    pub async fn open(path: impl AsRef<Path>) -> Result<Self, MemoryError> {
        Self::open_with_limits(
            path,
            InMemoryStore::DEFAULT_MAX_ENTRY_CHARS,
            InMemoryStore::DEFAULT_MAX_ENTRIES_PER_SCOPE,
        )
        .await
    }

    /// Like [`open`](Self::open) with explicit limits (see [`InMemoryStore::with_limits`]).
    pub async fn open_with_limits(
        path: impl AsRef<Path>,
        max_entry_chars: usize,
        max_entries_per_scope: usize,
    ) -> Result<Self, MemoryError> {
        let path = path.as_ref().to_owned();
        let at = path.clone();
        let loaded = tokio::task::spawn_blocking(move || load(&at))
            .await
            .map_err(|e| task_failed(&e))??;

        let inner = InMemoryStore::with_limits(max_entry_chars, max_entries_per_scope);
        let mut skipped = loaded.skipped;
        for line in loaded.lines {
            // An id is never handed out again, even one whose text the limits now refuse.
            inner.reserve_id(line.id).await;
            match inner.accepts(&line.text) {
                Some(text) => {
                    let entry = MemoryEntry { id: line.id, text };
                    inner.restore(&MemoryScope::new(line.scope), entry).await;
                }
                None => skipped += 1,
            }
        }
        Ok(Self {
            shared: Arc::new(Shared {
                inner,
                file: Mutex::new(loaded.file),
                _claim: loaded.claim,
                broken: AtomicBool::new(false),
            }),
            skipped,
            path,
        })
    }

    /// How many lines of the file could not be used when it was opened (damaged, or text the
    /// limits refuse). They are left in the file.
    pub fn skipped_lines(&self) -> usize {
        self.skipped
    }

    /// The file this store writes to.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of entries in `scope`.
    pub async fn len(&self, scope: &MemoryScope) -> usize {
        self.shared.inner.len(scope).await
    }

    /// Whether `scope` holds no entries.
    pub async fn is_empty(&self, scope: &MemoryScope) -> bool {
        self.shared.inner.is_empty(scope).await
    }
}

async fn write(
    shared: Arc<Shared>,
    scope: MemoryScope,
    text: String,
) -> Result<MemoryEntry, MemoryError> {
    let persist = shared.clone();
    let name = scope.as_str().to_owned();
    shared
        .inner
        .write_with(&scope, &text, move |entry| {
            let line = Line {
                scope: name,
                id: entry.id,
                text: entry.text.clone(),
            };
            Box::pin(async move {
                let mut json = serde_json::to_string(&line)
                    .map_err(|e| MemoryError::Backend(format!("cannot encode entry: {e}")))?;
                json.push('\n');
                tokio::task::spawn_blocking(move || persist.append(json.as_bytes()))
                    .await
                    .map_err(|e| task_failed(&e))?
            })
        })
        .await
}

#[async_trait]
impl Memory for FileStore {
    async fn write(&self, scope: &MemoryScope, text: &str) -> Result<MemoryEntry, MemoryError> {
        // Its own task, so a caller that stops waiting cannot leave a line in the file that
        // the store never published.
        let task = tokio::spawn(write(self.shared.clone(), scope.clone(), text.to_owned()));
        task.await.map_err(|e| task_failed(&e))?
    }

    async fn recall(
        &self,
        scope: &MemoryScope,
        query: &str,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>, MemoryError> {
        self.shared.inner.recall(scope, query, limit).await
    }
}
