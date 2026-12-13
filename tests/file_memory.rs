//! Seam: the `Memory` trait, directly and through `Agent::run` with `MockModel`. A file store
//! keeps facts across a reopen and recalls them exactly like the in-memory store.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use tati::agent::{Agent, Context};
use tati::memory::{FileStore, InMemoryStore, Memory, MemoryError, MemoryScope, RecallPolicy};
use tati::message::Message;
use tati::testing::MockModel;

fn scope(name: &str) -> MemoryScope {
    MemoryScope::new(name)
}

/// A path in a directory of its own, removed when dropped.
struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static N: AtomicUsize = AtomicUsize::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("tati-file-memory-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn file(&self) -> PathBuf {
        self.0.join("memory.jsonl")
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::test]
async fn facts_survive_a_reopen_and_a_missing_file_is_created() {
    let dir = Dir::new();
    assert!(!dir.file().exists());
    let store = FileStore::open(dir.file()).await.unwrap();
    assert!(dir.file().exists());
    store
        .write(&scope("a"), "The deploy key rotates Monday.")
        .await
        .unwrap();
    drop(store);

    let store = FileStore::open(dir.file()).await.unwrap();
    let got = store.recall(&scope("a"), "deploy key", 5).await.unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].text, "The deploy key rotates Monday.");
    assert_eq!(store.skipped_lines(), 0);
}

#[tokio::test]
async fn the_write_is_on_disk_when_the_call_returns() {
    let dir = Dir::new();
    let store = FileStore::open(dir.file()).await.unwrap();
    store.write(&scope("a"), "on disk now").await.unwrap();
    let text = std::fs::read_to_string(dir.file()).unwrap();
    assert_eq!(text.lines().count(), 1);
    assert!(text.contains("on disk now") && text.contains("\"scope\":\"a\""));
}

#[tokio::test]
async fn scopes_stay_separate_after_a_restart() {
    let dir = Dir::new();
    let store = FileStore::open(dir.file()).await.unwrap();
    store.write(&scope("alice"), "alpha secret").await.unwrap();
    store.write(&scope("bob"), "alpha public").await.unwrap();
    drop(store);

    let store = FileStore::open(dir.file()).await.unwrap();
    let got = store.recall(&scope("bob"), "alpha", 5).await.unwrap();
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].text, "alpha public");
    assert!(
        store
            .recall(&scope("carol"), "alpha", 5)
            .await
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn recall_ranks_like_the_in_memory_store_before_and_after_a_reopen() {
    let dir = Dir::new();
    let file = FileStore::open(dir.file()).await.unwrap();
    let memory = InMemoryStore::new();
    let facts = [
        "Rust ownership rules",
        "rust borrow checker and ownership",
        "rust ownership",
        "cooking pasta",
    ];
    for fact in facts {
        file.write(&scope("a"), fact).await.unwrap();
        memory.write(&scope("a"), fact).await.unwrap();
    }
    let query = "Rust, ownership & borrow";
    let want = memory.recall(&scope("a"), query, 10).await.unwrap();
    assert_eq!(file.recall(&scope("a"), query, 10).await.unwrap(), want);
    drop(file);
    let file = FileStore::open(dir.file()).await.unwrap();
    assert_eq!(file.recall(&scope("a"), query, 10).await.unwrap(), want);
}

#[tokio::test]
async fn ids_continue_after_a_reopen() {
    let dir = Dir::new();
    let store = FileStore::open(dir.file()).await.unwrap();
    store.write(&scope("a"), "one").await.unwrap();
    let two = store.write(&scope("b"), "two").await.unwrap();
    drop(store);

    let store = FileStore::open(dir.file()).await.unwrap();
    let three = store.write(&scope("a"), "three").await.unwrap();
    assert_eq!(three.id, two.id + 1);
}

#[tokio::test]
async fn the_limits_hold_and_apply_again_on_open() {
    let dir = Dir::new();
    let store = FileStore::open_with_limits(dir.file(), 10, 2)
        .await
        .unwrap();
    assert_eq!(
        store.write(&scope("a"), "01234567890").await,
        Err(MemoryError::EntryTooLong { max_chars: 10 })
    );
    assert_eq!(
        store.write(&scope("a"), "  ").await,
        Err(MemoryError::EmptyText)
    );
    for text in ["one fact", "two fact", "six fact"] {
        store.write(&scope("a"), text).await.unwrap();
    }
    assert_eq!(store.len(&scope("a")).await, 2);
    drop(store);

    let store = FileStore::open_with_limits(dir.file(), 10, 2)
        .await
        .unwrap();
    assert_eq!(store.len(&scope("a")).await, 2);
    let got = store.recall(&scope("a"), "fact", 10).await.unwrap();
    assert!(got.iter().all(|e| e.text != "one fact"));
    // Rejected writes never reached the file.
    assert_eq!(store.skipped_lines(), 0);
}

#[tokio::test]
async fn parallel_writers_do_not_corrupt_the_file() {
    let dir = Dir::new();
    let store = Arc::new(FileStore::open(dir.file()).await.unwrap());
    let mut tasks = Vec::new();
    for i in 0..40 {
        let store = store.clone();
        tasks.push(tokio::spawn(async move {
            store
                .write(&scope("a"), &format!("fact number{i} shared"))
                .await
                .unwrap()
                .id
        }));
    }
    let mut ids = Vec::new();
    for task in tasks {
        ids.push(task.await.unwrap());
    }
    ids.sort_unstable();
    ids.dedup();
    assert_eq!(ids.len(), 40);
    drop(store);

    let store = FileStore::open(dir.file()).await.unwrap();
    assert_eq!(store.skipped_lines(), 0);
    assert_eq!(store.len(&scope("a")).await, 40);
}

#[tokio::test]
async fn a_damaged_line_is_skipped_and_counted_and_the_rest_is_kept() {
    let dir = Dir::new();
    std::fs::write(
        dir.file(),
        "{\"scope\":\"a\",\"id\":1,\"text\":\"good fact\"}\nnot json at all\n{\"scope\":\"a\",\"id\":2,\"text\":\"also good\"}\n{\"scope\":\"a\",\"id\":3,\"te",
    )
    .unwrap();
    let store = FileStore::open(dir.file()).await.unwrap();
    assert_eq!(store.skipped_lines(), 2);
    assert_eq!(store.len(&scope("a")).await, 2);
    // A write after a torn last line starts on a line of its own.
    store.write(&scope("a"), "after damage").await.unwrap();
    drop(store);
    let store = FileStore::open(dir.file()).await.unwrap();
    assert_eq!(store.skipped_lines(), 2);
    assert_eq!(store.len(&scope("a")).await, 3);
}

#[tokio::test]
async fn a_file_that_cannot_be_opened_is_an_error() {
    let dir = Dir::new();
    let path = dir.0.join("missing-dir").join("memory.jsonl");
    let error = FileStore::open(path).await.unwrap_err();
    assert!(matches!(error, MemoryError::Backend(_)), "{error:?}");
}

#[tokio::test]
async fn an_agent_recalls_from_a_file_store_like_any_memory() {
    let dir = Dir::new();
    let store = FileStore::open(dir.file()).await.unwrap();
    store
        .write(&scope("u"), "The deploy key rotates every Monday.")
        .await
        .unwrap();
    drop(store);

    let store = Arc::new(FileStore::open(dir.file()).await.unwrap());
    let model = Arc::new(MockModel::from_texts(["ok"]));
    Agent::builder("a", model.clone())
        .instructions("Be brief.")
        .recall(store, RecallPolicy::new("u"))
        .build()
        .unwrap()
        .run("When does the deploy key rotate?", Context::new())
        .await
        .unwrap();

    let system = match &model.requests()[0].messages[0] {
        Message::System { content } => content.clone(),
        other => panic!("{other:?}"),
    };
    assert!(
        system.contains("deploy key rotates every Monday"),
        "{system}"
    );
}

#[tokio::test]
async fn an_id_the_limits_refuse_is_never_handed_out_again() {
    let dir = Dir::new();
    std::fs::write(
        dir.file(),
        "{\"scope\":\"a\",\"id\":1,\"text\":\"short\"}\n{\"scope\":\"a\",\"id\":2,\"text\":\"far too long for the limit\"}\n",
    )
    .unwrap();
    let store = FileStore::open_with_limits(dir.file(), 10, 5)
        .await
        .unwrap();
    assert_eq!(store.skipped_lines(), 1);
    let next = store.write(&scope("a"), "fresh").await.unwrap();
    assert_eq!(next.id, 3);
}

#[tokio::test]
async fn the_last_id_is_an_error_not_a_wraparound() {
    let dir = Dir::new();
    std::fs::write(
        dir.file(),
        format!(
            "{{\"scope\":\"a\",\"id\":{},\"text\":\"last\"}}\n",
            u64::MAX
        ),
    )
    .unwrap();
    let store = FileStore::open(dir.file()).await.unwrap();
    let error = store.write(&scope("a"), "more").await.unwrap_err();
    assert!(matches!(error, MemoryError::Backend(_)), "{error:?}");
}

#[tokio::test]
async fn a_line_with_invalid_utf8_is_skipped_not_repaired() {
    let dir = Dir::new();
    let mut bytes = b"{\"scope\":\"a\",\"id\":1,\"text\":\"bad ".to_vec();
    bytes.extend([0xff, 0xfe]);
    bytes.extend(b"\"}\n{\"scope\":\"a\",\"id\":2,\"text\":\"fine\"}\n");
    std::fs::write(dir.file(), bytes).unwrap();
    let store = FileStore::open(dir.file()).await.unwrap();
    assert_eq!(store.skipped_lines(), 1);
    assert_eq!(store.len(&scope("a")).await, 1);
}

#[tokio::test]
async fn a_write_whose_caller_gives_up_still_finishes_and_is_published() {
    let dir = Dir::new();
    let store = FileStore::open(dir.file()).await.unwrap();
    let again = store.clone();
    let caller = tokio::spawn(async move { again.write(&scope("a"), "kept anyway").await });
    tokio::task::yield_now().await;
    caller.abort();
    // The next write waits its turn, so it sees the first one published.
    let second = store.write(&scope("a"), "second fact").await.unwrap();
    let on_disk = std::fs::read_to_string(dir.file()).unwrap();
    let lines = on_disk.lines().count() as u64;
    assert_eq!(second.id, lines);
    assert_eq!(store.len(&scope("a")).await as u64, lines);
}

#[tokio::test]
async fn a_path_is_open_once_per_process_until_the_store_is_dropped() {
    let dir = Dir::new();
    let first = FileStore::open(dir.file()).await.unwrap();
    let error = FileStore::open(dir.file()).await.unwrap_err();
    assert!(
        matches!(error, MemoryError::Backend(ref m) if m.contains("already open")),
        "{error:?}"
    );
    // A clone keeps the path claimed.
    let clone = first.clone();
    drop(first);
    assert!(FileStore::open(dir.file()).await.is_err());
    drop(clone);
    FileStore::open(dir.file()).await.unwrap();
}
