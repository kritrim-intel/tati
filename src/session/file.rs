//! [`FileSessionStore`]: one JSON file per session in a directory.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::io::AsyncWriteExt;

use super::groups;
use super::{SNAPSHOT_VERSION, SessionError, SessionId, SessionSnapshot, SessionStore};
use crate::message::{Message, Usage};
use crate::runtime::{Context, Pause, Summary};

const TEMP_ATTEMPTS: usize = 32;
/// How often a save waiting for another process's commit tries the lock again.
const LOCK_POLL: std::time::Duration = std::time::Duration::from_millis(10);

/// The on-disk shape of version 1, borrowed for writing.
#[derive(Serialize)]
struct WireOut<'a> {
    version: u32,
    id: &'a str,
    revision: u64,
    messages: &'a [Message],
    usage: Usage,
    metadata: &'a Map<String, Value>,
    #[serde(skip_serializing_if = "Map::is_empty")]
    state: &'a Map<String, Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: &'a Option<Summary>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pause: &'a Option<Pause>,
}

/// The on-disk shape of version 1, owned for reading. Unknown extra fields are ignored.
#[derive(Deserialize)]
struct WireIn {
    id: String,
    revision: u64,
    messages: Vec<Message>,
    usage: Usage,
    #[serde(default)]
    metadata: Map<String, Value>,
    #[serde(default)]
    state: Map<String, Value>,
    #[serde(default)]
    summary: Option<Summary>,
    #[serde(default)]
    pause: Option<Pause>,
}

/// Test-only controls: fail or pause a save just before the rename.
#[cfg(test)]
#[derive(Default, Clone)]
struct Hooks {
    fail_before_rename: bool,
    gate: Option<std::sync::Arc<Gate>>,
}

#[cfg(test)]
#[derive(Default)]
struct Gate {
    reached: tokio::sync::Notify,
    release: tokio::sync::Notify,
}

struct Inner {
    dir: PathBuf,
    write_lock: Arc<tokio::sync::Mutex<()>>,
    temp_counter: AtomicU64,
    #[cfg(test)]
    hooks: std::sync::Mutex<Hooks>,
}

/// Stores each session as `<dir>/s-<name>.json`, a versioned snapshot. `<name>` is the id with
/// each uppercase letter written as `~` and its lowercase form, so ids that differ only by
/// case get different files on case-insensitive volumes, and the `s-` prefix keeps Windows
/// device names (`NUL`, `CON`) out. The id is also stored inside the file and checked on load.
///
/// **Atomic replace (live readers).** A save writes the snapshot to a unique hidden sibling
/// file (`.s-<name>.<pid>.<n>.tmp`, created exclusively; a name collision retries with a fresh
/// name), flushes and `sync_all`s it, then renames it over the snapshot. A rename within one
/// directory is atomic on POSIX file systems, so a concurrent reader sees the old snapshot or
/// the new one, never a mix. A failed save removes the temp file it created and leaves the old
/// snapshot.
///
/// **Crash durability (separate guarantee).** The file contents are synced before the rename.
/// On Unix the directory is synced after it so the new name survives power loss; that sync is
/// best effort, because by then the snapshot is already visible to readers. The directory
/// itself is not created durably: after a power failure the first save of a session may
/// vanish (the session then reads as missing), and an overwrite may revert to the previous
/// whole snapshot. On other platforms no directory sync is attempted.
///
/// **Concurrency and cancellation.** Saves through one store are serialized and the revision
/// check runs under the lock. The commit (check, write, rename, cleanup) runs in its own
/// spawned task that owns the lock, so dropping the `save` future cannot abandon a half-done
/// commit or let a second save slip in. The commit also holds an operating-system lock on
/// `.s-<name>.lock` (never deleted), so another process or store value on the same directory
/// waits for it, then sees the new revision. The lock needs a file system that supports
/// advisory locks; a save fails with an I/O error where it does not. Needs a Tokio runtime.
pub struct FileSessionStore {
    inner: Arc<Inner>,
}

impl FileSessionStore {
    /// A store rooted at `dir`. The directory is created on the first save.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            inner: Arc::new(Inner {
                dir: dir.into(),
                write_lock: Arc::new(tokio::sync::Mutex::new(())),
                temp_counter: AtomicU64::new(0),
                #[cfg(test)]
                hooks: std::sync::Mutex::new(Hooks::default()),
            }),
        }
    }

    /// The directory sessions are stored in.
    pub fn dir(&self) -> &Path {
        &self.inner.dir
    }
}

/// File name stem for an id: `s-` plus the id with uppercase letters escaped as `~` and the
/// lowercase letter. `~` cannot occur in an id, so the mapping is injective after case
/// folding.
fn file_stem(id: &SessionId) -> String {
    let mut stem = String::from("s-");
    for c in id.as_str().chars() {
        if c.is_ascii_uppercase() {
            stem.push('~');
            stem.push(c.to_ascii_lowercase());
        } else {
            stem.push(c);
        }
    }
    stem
}

impl Inner {
    fn path(&self, id: &SessionId) -> PathBuf {
        self.dir.join(format!("{}.json", file_stem(id)))
    }

    fn temp_path(&self, id: &SessionId) -> PathBuf {
        let n = self.temp_counter.fetch_add(1, Ordering::Relaxed);
        self.dir
            .join(format!(".{}.{}.{n}.tmp", file_stem(id), std::process::id()))
    }

    /// Read and decode the snapshot; `None` when the file does not exist.
    async fn read(&self, id: &SessionId) -> Result<Option<SessionSnapshot>, SessionError> {
        let bytes = match tokio::fs::read(self.path(id)).await {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(io(id, "read", source)),
        };
        decode(id, &bytes).map(Some)
    }

    fn lock_path(&self, id: &SessionId) -> PathBuf {
        self.dir.join(format!(".{}.lock", file_stem(id)))
    }

    /// Take the operating-system lock on a session, which also excludes other processes and
    /// other store values on the directory. Released when the returned file is dropped. The
    /// lock file is never deleted: removing it would let two holders lock different files.
    async fn lock_file(&self, id: &SessionId) -> Result<std::fs::File, SessionError> {
        tokio::fs::create_dir_all(&self.dir)
            .await
            .map_err(|e| io(id, "create directory", e))?;
        let file = tokio::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(self.lock_path(id))
            .await
            .map_err(|e| io(id, "open lock file", e))?
            .into_std()
            .await;
        // Polled, so no runtime thread blocks while another process holds the lock.
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(std::fs::TryLockError::WouldBlock) => {
                    tokio::time::sleep(LOCK_POLL).await;
                }
                Err(std::fs::TryLockError::Error(e)) => return Err(io(id, "lock session", e)),
            }
        }
    }

    /// The whole commit, run under the write lock by an owned task.
    async fn commit(
        &self,
        id: &SessionId,
        context: &Context,
        expected_revision: u64,
    ) -> Result<u64, SessionError> {
        // Held to the end of the commit, so the revision check and the rename are one step
        // for every process.
        let _session = self.lock_file(id).await?;
        // A stored file this library cannot read is an error, never silently replaced.
        let actual = self.read(id).await?.map_or(0, |s| s.revision);
        if actual != expected_revision {
            return Err(SessionError::StaleRevision {
                id: id.to_string(),
                expected: expected_revision,
                actual,
            });
        }
        let revision = actual.checked_add(1).ok_or_else(|| SessionError::Corrupt {
            id: id.to_string(),
            reason: "revision counter overflow".into(),
        })?;
        let wire = WireOut {
            version: SNAPSHOT_VERSION,
            id: id.as_str(),
            revision,
            messages: &context.messages,
            usage: context.usage,
            metadata: &context.metadata,
            state: &context.state,
            summary: &context.summary,
            pause: &context.pause,
        };
        let bytes = serde_json::to_vec_pretty(&wire).map_err(|e| SessionError::Corrupt {
            id: id.to_string(),
            reason: format!("cannot encode snapshot: {e}"),
        })?;
        self.write_atomic(id, &bytes).await?;
        Ok(revision)
    }

    async fn write_atomic(&self, id: &SessionId, bytes: &[u8]) -> Result<(), SessionError> {
        tokio::fs::create_dir_all(&self.dir)
            .await
            .map_err(|e| io(id, "create directory", e))?;
        let (temp, mut file) = self.create_temp(id).await?;
        // From here the temp file is ours, so it is ours to remove on failure.
        let result = self.write_and_rename(id, &temp, &mut file, bytes).await;
        drop(file);
        if result.is_err() {
            let _ = tokio::fs::remove_file(&temp).await;
            return result;
        }
        sync_dir(&self.dir).await;
        Ok(())
    }

    /// Create a temp file exclusively, retrying with a fresh name when one exists.
    async fn create_temp(
        &self,
        id: &SessionId,
    ) -> Result<(PathBuf, tokio::fs::File), SessionError> {
        for _ in 0..TEMP_ATTEMPTS {
            let temp = self.temp_path(id);
            match tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .await
            {
                Ok(file) => return Ok((temp, file)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(io(id, "create temp file", e)),
            }
        }
        Err(io(
            id,
            "create temp file",
            std::io::Error::new(std::io::ErrorKind::AlreadyExists, "no free temp file name"),
        ))
    }

    async fn write_and_rename(
        &self,
        id: &SessionId,
        temp: &Path,
        file: &mut tokio::fs::File,
        bytes: &[u8],
    ) -> Result<(), SessionError> {
        file.write_all(bytes)
            .await
            .map_err(|e| io(id, "write temp file", e))?;
        file.flush()
            .await
            .map_err(|e| io(id, "flush temp file", e))?;
        file.sync_all()
            .await
            .map_err(|e| io(id, "sync temp file", e))?;
        #[cfg(test)]
        {
            let hooks = self.hooks.lock().map(|h| h.clone()).unwrap_or_default();
            if let Some(gate) = hooks.gate {
                gate.reached.notify_one();
                gate.release.notified().await;
            }
            if hooks.fail_before_rename {
                return Err(io(
                    id,
                    "injected failure",
                    std::io::Error::other("injected write failure"),
                ));
            }
        }
        tokio::fs::rename(temp, self.path(id))
            .await
            .map_err(|e| io(id, "rename temp file", e))
    }
}

#[async_trait]
impl SessionStore for FileSessionStore {
    async fn load(&self, id: &SessionId) -> Result<SessionSnapshot, SessionError> {
        self.inner
            .read(id)
            .await?
            .ok_or_else(|| SessionError::NotFound(id.to_string()))
    }

    async fn save(
        &self,
        id: &SessionId,
        context: &Context,
        expected_revision: u64,
    ) -> Result<u64, SessionError> {
        groups::check(&context.messages).map_err(|reason| SessionError::Corrupt {
            id: id.to_string(),
            reason: format!("refusing to save: {reason}"),
        })?;
        let inner = self.inner.clone();
        let (id_owned, context) = (id.clone(), context.clone());
        // The commit owns the lock and runs to completion even if this future is dropped.
        let worker = tokio::spawn(async move {
            let _guard = inner.write_lock.clone().lock_owned().await;
            inner.commit(&id_owned, &context, expected_revision).await
        });
        match worker.await {
            Ok(result) => result,
            Err(e) => Err(io(id, "save task", std::io::Error::other(e.to_string()))),
        }
    }
}

fn io(id: &SessionId, op: &'static str, source: std::io::Error) -> SessionError {
    SessionError::Io {
        id: id.to_string(),
        op,
        source,
    }
}

/// Decode bytes into a snapshot, telling corrupt from unsupported-version apart. The version
/// is checked before the rest, so a future layout reports as unsupported, not corrupt.
fn decode(id: &SessionId, bytes: &[u8]) -> Result<SessionSnapshot, SessionError> {
    let corrupt = |reason: String| SessionError::Corrupt {
        id: id.to_string(),
        reason,
    };
    let value: Value = serde_json::from_slice(bytes).map_err(|e| corrupt(e.to_string()))?;
    let version = value
        .get("version")
        .and_then(Value::as_u64)
        .ok_or_else(|| corrupt("missing numeric `version`".into()))?;
    if version != u64::from(SNAPSHOT_VERSION) {
        return Err(SessionError::UnsupportedVersion {
            id: id.to_string(),
            found: version,
            supported: SNAPSHOT_VERSION,
        });
    }
    let wire: WireIn = serde_json::from_value(value).map_err(|e| corrupt(e.to_string()))?;
    if wire.id != id.as_str() {
        return Err(corrupt(format!(
            "the file holds session `{}`, not `{id}`",
            wire.id
        )));
    }
    if wire.revision == 0 {
        return Err(corrupt("revision must be at least 1".into()));
    }
    groups::check(&wire.messages).map_err(corrupt)?;
    Ok(SessionSnapshot {
        revision: wire.revision,
        context: Context {
            messages: wire.messages,
            usage: wire.usage,
            metadata: wire.metadata,
            state: wire.state,
            summary: wire.summary,
            pause: wire.pause,
        },
    })
}

#[cfg(unix)]
async fn sync_dir(dir: &Path) {
    if let Ok(handle) = tokio::fs::File::open(dir).await {
        let _ = handle.sync_all().await;
    }
}

#[cfg(not(unix))]
async fn sync_dir(_dir: &Path) {}

#[cfg(test)]
mod tests {
    use super::*;

    static DIR_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = DIR_COUNTER.fetch_add(1, Ordering::Relaxed);
            Self(std::env::temp_dir().join(format!(
                "tati-session-unit-{tag}-{}-{n}",
                std::process::id()
            )))
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn id(s: &str) -> SessionId {
        SessionId::new(s).unwrap()
    }

    fn ctx(text: &str) -> Context {
        Context::with_messages(vec![Message::user(text)])
    }

    fn files(dir: &Path) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            // The per-session lock files stay by design.
            .filter(|name| !name.ends_with(".lock"))
            .collect();
        names.sort();
        names
    }

    #[test]
    fn file_names_survive_case_folding_and_avoid_device_names() {
        let stems: Vec<String> = ["ada", "Ada", "ADA", "aDa", "NUL", "nul", "com1"]
            .iter()
            .map(|s| file_stem(&id(s)).to_lowercase())
            .collect();
        let unique: std::collections::HashSet<_> = stems.iter().collect();
        assert_eq!(unique.len(), stems.len(), "{stems:?}");
        assert!(stems.iter().all(|s| s.starts_with("s-")));
    }

    #[tokio::test]
    async fn a_failed_write_keeps_the_prior_snapshot_and_leaves_no_temp_file() {
        let tmp = TempDir::new("fail");
        let store = FileSessionStore::new(&tmp.0);
        let rev = store.save(&id("s"), &ctx("first"), 0).await.unwrap();

        store.inner.hooks.lock().unwrap().fail_before_rename = true;
        let err = store.save(&id("s"), &ctx("second"), rev).await.unwrap_err();
        assert!(matches!(err, SessionError::Io { .. }), "{err:?}");

        let loaded = store.load(&id("s")).await.unwrap();
        assert_eq!(loaded.revision, rev);
        assert_eq!(loaded.context, ctx("first"));
        assert_eq!(files(&tmp.0), vec!["s-s.json"]);

        // The store recovers once the fault is gone, from the same revision.
        store.inner.hooks.lock().unwrap().fail_before_rename = false;
        assert_eq!(
            store.save(&id("s"), &ctx("second"), rev).await.unwrap(),
            rev + 1
        );
    }

    #[tokio::test]
    async fn concurrent_saves_with_the_same_revision_let_exactly_one_win() {
        let tmp = TempDir::new("race");
        let store = Arc::new(FileSessionStore::new(&tmp.0));
        let rev = store.save(&id("s"), &ctx("base"), 0).await.unwrap();

        let mut tasks = Vec::new();
        for i in 0..8 {
            let store = store.clone();
            tasks.push(tokio::spawn(async move {
                store.save(&id("s"), &ctx(&format!("w{i}")), rev).await
            }));
        }
        let mut wins = 0;
        for task in tasks {
            match task.await.unwrap() {
                Ok(r) => {
                    assert_eq!(r, rev + 1);
                    wins += 1;
                }
                Err(SessionError::StaleRevision {
                    expected, actual, ..
                }) => assert_eq!((expected, actual), (rev, rev + 1)),
                Err(other) => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(wins, 1);
        assert_eq!(files(&tmp.0), vec!["s-s.json"]);
    }

    #[tokio::test]
    async fn dropping_a_save_at_the_rename_neither_loses_nor_duplicates_a_revision() {
        let tmp = TempDir::new("cancel");
        let store = Arc::new(FileSessionStore::new(&tmp.0));
        let rev = store.save(&id("s"), &ctx("base"), 0).await.unwrap();
        let gate = Arc::new(Gate::default());
        store.inner.hooks.lock().unwrap().gate = Some(gate.clone());

        let first = {
            let store = store.clone();
            tokio::spawn(async move { store.save(&id("s"), &ctx("first"), rev).await })
        };
        gate.reached.notified().await; // temp file written and synced, rename pending
        first.abort();
        let _ = first.await;

        // A competing save with the same revision queues behind the orphaned commit.
        let second = {
            let store = store.clone();
            tokio::spawn(async move { store.save(&id("s"), &ctx("second"), rev).await })
        };
        tokio::task::yield_now().await;
        gate.release.notify_one();

        let err = second.await.unwrap().unwrap_err();
        assert!(
            matches!(err, SessionError::StaleRevision { actual, .. } if actual == rev + 1),
            "{err:?}"
        );
        let loaded = store.load(&id("s")).await.unwrap();
        assert_eq!((loaded.revision, loaded.context), (rev + 1, ctx("first")));
        assert_eq!(files(&tmp.0), vec!["s-s.json"]);
    }

    #[tokio::test]
    async fn a_second_store_on_the_same_directory_waits_for_the_commit_in_progress() {
        let tmp = TempDir::new("two-stores");
        let (a, b) = (
            Arc::new(FileSessionStore::new(&tmp.0)),
            Arc::new(FileSessionStore::new(&tmp.0)),
        );
        let rev = a.save(&id("s"), &ctx("base"), 0).await.unwrap();
        let gate = Arc::new(Gate::default());
        a.inner.hooks.lock().unwrap().gate = Some(gate.clone());

        let first = {
            let a = a.clone();
            tokio::spawn(async move { a.save(&id("s"), &ctx("first"), rev).await })
        };
        gate.reached.notified().await; // the first commit holds the session, rename pending
        let second = {
            let b = b.clone();
            tokio::spawn(async move { b.save(&id("s"), &ctx("second"), rev).await })
        };
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        assert!(!second.is_finished(), "the second save did not wait");
        gate.release.notify_one();

        assert_eq!(first.await.unwrap().unwrap(), rev + 1);
        let err = second.await.unwrap().unwrap_err();
        assert!(
            matches!(err, SessionError::StaleRevision { actual, .. } if actual == rev + 1),
            "{err:?}"
        );
        assert_eq!(a.load(&id("s")).await.unwrap().context, ctx("first"));
    }

    #[tokio::test]
    async fn leftover_temp_files_are_skipped_and_never_deleted() {
        let tmp = TempDir::new("temp");
        std::fs::create_dir_all(&tmp.0).unwrap();
        let store = FileSessionStore::new(&tmp.0);
        // Pre-create the names the first three attempts would pick.
        let mut sentinels = Vec::new();
        for n in 0..3 {
            let name = format!(".s-s.{}.{n}.tmp", std::process::id());
            std::fs::write(tmp.0.join(&name), "someone else's file").unwrap();
            sentinels.push(name);
        }

        assert_eq!(store.save(&id("s"), &ctx("a"), 0).await.unwrap(), 1);

        for name in &sentinels {
            let kept = std::fs::read_to_string(tmp.0.join(name)).unwrap();
            assert_eq!(kept, "someone else's file");
        }
        assert_eq!(store.load(&id("s")).await.unwrap().context, ctx("a"));
    }
}
