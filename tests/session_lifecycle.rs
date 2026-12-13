//! Seam: `Session` and `FileSessionStore` for listing, deleting, history and restore,
//! streamed runs and saving after each tool batch.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall};
use tati::runtime::AgentEvent;
use tati::session::{
    FileSessionStore, SaveStrategy, Session, SessionError, SessionId, SessionSnapshot, SessionStore,
};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("tati-lifecycle-{}-{n}", std::process::id())))
    }
    fn path(&self) -> &Path {
        &self.0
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

fn chat(replies: &[&str]) -> Agent {
    let model = Arc::new(MockModel::from_texts(replies.iter().copied()));
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .build()
        .unwrap()
}

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// An agent that calls `look` in two separate batches, then answers.
fn tool_agent(checkpoints: bool) -> Agent {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("a", "look", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("b", "look", json!({}))]),
        Turn::text("done"),
    ]));
    let look = FunctionTool::new("look", "Looks.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("seen"))
    });
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(look)
        .checkpoints(checkpoints)
        .build()
        .unwrap()
}

fn kinds(context: &Context) -> Vec<&'static str> {
    context
        .messages
        .iter()
        .map(|m| match m {
            Message::User { .. } => "user",
            Message::Assistant { .. } => "assistant",
            Message::Tool { .. } => "tool",
            Message::System { .. } => "system",
        })
        .collect()
}

// ------------------------------------------------------------------ list and delete

#[tokio::test]
async fn list_names_sessions_only() {
    let dir = TempDir::new();
    let store = FileSessionStore::new(dir.path());
    assert!(store.list().await.unwrap().is_empty(), "no directory yet");

    let context = Context::new();
    for name in ["beta", "Alpha", "a.b-c_1"] {
        store.save(&id(name), &context, 0).await.unwrap();
    }
    std::fs::write(dir.path().join("notes.txt"), "x").unwrap();
    std::fs::write(dir.path().join("s-bad name.json"), "{}").unwrap();
    std::fs::write(dir.path().join(".s-hidden.json"), "{}").unwrap();

    let names: Vec<String> = store
        .list()
        .await
        .unwrap()
        .iter()
        .map(|i| i.to_string())
        .collect();
    assert_eq!(names, ["Alpha", "a.b-c_1", "beta"]);
}

#[tokio::test]
async fn delete_checks_the_revision_and_removes_everything() {
    let dir = TempDir::new();
    let store = FileSessionStore::new(dir.path()).with_history(3);
    let key = id("chat");
    let mut context = Context::new();
    let first = store.save(&key, &context, 0).await.unwrap();
    context.messages.push(Message::user("hi"));
    let second = store.save(&key, &context, first).await.unwrap();

    assert!(matches!(
        store.delete(&key, first).await,
        Err(SessionError::StaleRevision {
            expected: 1,
            actual: 2,
            ..
        })
    ));
    assert!(store.load(&key).await.is_ok(), "a stale delete removed it");

    store.delete(&key, second).await.unwrap();
    assert!(matches!(
        store.load(&key).await,
        Err(SessionError::NotFound(_))
    ));
    assert!(matches!(
        store.delete(&key, second).await,
        Err(SessionError::NotFound(_))
    ));
    let left: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".json") || n.ends_with(".hist"))
        .collect();
    assert!(left.is_empty(), "{left:?}");
}

#[tokio::test]
async fn a_session_deletes_itself_unless_someone_else_saved() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let agent = chat(&["one", "two"]);
    let mut a = Session::open(store.clone(), id("s")).await.unwrap();
    a.run(&agent, "first").await.unwrap();
    let mut b = Session::open(store.clone(), id("s")).await.unwrap();
    b.run(&agent, "second").await.unwrap();

    assert!(matches!(
        a.delete().await,
        Err(SessionError::StaleRevision { .. })
    ));
    b.delete().await.unwrap();
    assert!(store.list().await.unwrap().is_empty());
}

/// A store written before list, delete and history existed.
struct Minimal(FileSessionStore);

#[async_trait]
impl SessionStore for Minimal {
    async fn load(&self, id: &SessionId) -> Result<SessionSnapshot, SessionError> {
        self.0.load(id).await
    }
    async fn save(&self, id: &SessionId, c: &Context, rev: u64) -> Result<u64, SessionError> {
        self.0.save(id, c, rev).await
    }
}

#[tokio::test]
async fn an_older_store_still_works_and_says_what_it_cannot_do() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(Minimal(FileSessionStore::new(dir.path())));
    let mut session = Session::open(store.clone(), id("s")).await.unwrap();
    session.run(&chat(&["hi"]), "hello").await.unwrap();

    assert!(matches!(
        store.list().await,
        Err(SessionError::Unsupported("list"))
    ));
    assert!(matches!(
        session.revisions().await,
        Err(SessionError::Unsupported(_))
    ));
    assert!(matches!(
        session.restore(1).await,
        Err(SessionError::Unsupported(_))
    ));
    assert!(matches!(
        session.delete().await,
        Err(SessionError::Unsupported("delete"))
    ));
}

// ------------------------------------------------------------------ history and restore

#[tokio::test]
async fn restore_goes_back_to_an_earlier_snapshot_as_a_new_revision() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()).with_history(2));
    let agent = chat(&["one", "two", "three"]);
    let mut session = Session::open(store.clone(), id("s")).await.unwrap();
    for task in ["a", "b", "c"] {
        session.run(&agent, task).await.unwrap();
    }
    assert_eq!(session.revisions().await.unwrap(), [1, 2, 3]);
    assert_eq!(session.context().messages.len(), 6);

    session.restore(2).await.unwrap();
    assert_eq!(session.revision(), 4);
    assert_eq!(session.context().messages.len(), 4, "back to after `b`");
    assert!(session.is_saved());
    let stored = store.load(&id("s")).await.unwrap();
    assert_eq!((stored.revision, stored.context.messages.len()), (4, 4));
    // History keeps going: the state before the restore is still reachable, and the oldest
    // copy is gone because only two earlier revisions are kept.
    assert_eq!(session.revisions().await.unwrap(), [2, 3, 4]);

    assert!(matches!(
        session.restore(1).await,
        Err(SessionError::NotFound(_))
    ));
    assert_eq!(session.revision(), 4, "a failed restore changed nothing");
}

#[tokio::test]
async fn a_restore_loses_to_a_save_that_came_first() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()).with_history(5));
    let agent = chat(&["one", "two", "three"]);
    let mut a = Session::open(store.clone(), id("s")).await.unwrap();
    a.run(&agent, "a").await.unwrap();
    a.run(&agent, "b").await.unwrap();
    let mut b = Session::open(store.clone(), id("s")).await.unwrap();
    b.run(&agent, "c").await.unwrap();

    assert!(matches!(
        a.restore(1).await,
        Err(SessionError::StaleRevision { .. })
    ));
    assert_eq!(
        a.context().messages.len(),
        4,
        "the session was left as it was"
    );
    assert_eq!(store.load(&id("s")).await.unwrap().revision, 3);
}

#[tokio::test]
async fn without_history_only_the_current_revision_exists() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let agent = chat(&["one", "two"]);
    let mut session = Session::open(store, id("s")).await.unwrap();
    session.run(&agent, "a").await.unwrap();
    session.run(&agent, "b").await.unwrap();
    assert_eq!(session.revisions().await.unwrap(), [2]);
    assert!(session.restore(1).await.is_err());
}

// ------------------------------------------------------------------ streamed runs

#[tokio::test]
async fn a_streamed_run_is_saved_when_it_ends() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let agent = chat(&["hello"]);
    let mut session = Session::open(store.clone(), id("s")).await.unwrap();
    let mut seen_done = false;
    {
        let mut stream = session.run_stream(&agent, "hi").unwrap();
        while let Some(event) = stream.next().await {
            if matches!(event, AgentEvent::Done(_)) {
                seen_done = true;
                // The save happened before `Done` was handed over.
                assert!(store.load(&id("s")).await.is_ok());
            }
        }
        assert!(stream.take_save_error().is_none());
    }
    assert!(seen_done && session.is_saved());
    assert_eq!(session.revision(), 1);
    assert_eq!(kinds(session.context()), ["user", "assistant"]);
}

#[tokio::test]
async fn a_dropped_stream_leaves_the_session_as_it_was() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let agent = chat(&["one", "dropped", "two"]);
    let mut session = Session::open(store.clone(), id("s")).await.unwrap();
    session.run(&agent, "first").await.unwrap();
    {
        let mut stream = session.run_stream(&agent, "second").unwrap();
        let _ = stream.next().await; // read one event, then give up
    }
    assert_eq!(session.revision(), 1);
    assert_eq!(session.context().messages.len(), 2);
    assert_eq!(store.load(&id("s")).await.unwrap().revision, 1);
    // Retrying the same task does not duplicate the prompt.
    session.run(&agent, "second").await.unwrap();
    assert_eq!(session.context().messages.len(), 4);
}

struct FailingSaves {
    inner: FileSessionStore,
}

#[async_trait]
impl SessionStore for FailingSaves {
    async fn load(&self, id: &SessionId) -> Result<SessionSnapshot, SessionError> {
        self.inner.load(id).await
    }
    async fn save(&self, id: &SessionId, _: &Context, _: u64) -> Result<u64, SessionError> {
        Err(SessionError::Io {
            id: id.to_string(),
            op: "write",
            source: std::io::Error::other("disk full"),
        })
    }
}

#[tokio::test]
async fn a_failed_save_in_a_stream_is_reported_and_can_be_retried() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FailingSaves {
        inner: FileSessionStore::new(dir.path()),
    });
    let mut session = Session::open(store, id("s")).await.unwrap();
    let agent = chat(&["hello"]);
    let error = {
        let mut stream = session.run_stream(&agent, "hi").unwrap();
        while stream.next().await.is_some() {}
        stream.take_save_error()
    };
    assert!(matches!(error, Some(SessionError::Io { .. })));
    assert!(!session.is_saved());
    assert_eq!(session.context().messages.len(), 2, "kept in memory");
}

// ------------------------------------------------------------------ saving after each batch

#[tokio::test]
async fn each_batch_is_saved_and_a_crash_between_batches_resumes() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let mut session = Session::open(store.clone(), id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    let agent = tool_agent(true);

    // The process "dies" right after the first batch is saved.
    {
        let mut stream = session.run_stream(&agent, "look twice").unwrap();
        while let Some(event) = stream.next().await {
            if matches!(event, AgentEvent::Checkpoint(_)) {
                break;
            }
        }
    }
    let saved = store.load(&id("s")).await.unwrap();
    assert_eq!(saved.revision, 1);
    assert_eq!(kinds(&saved.context), ["user", "assistant", "tool"]);

    // A new process picks up the saved conversation and goes on.
    let mut again = Session::open(store.clone(), id("s")).await.unwrap();
    let model = Arc::new(MockModel::from_texts(["continued"]));
    let next = Agent::builder("helper", model)
        .instructions("Be brief.")
        .build()
        .unwrap();
    let response = again.run(&next, "carry on").await.unwrap();
    assert_eq!(response.text(), "continued");
    assert_eq!(
        kinds(again.context()),
        ["user", "assistant", "tool", "user", "assistant"]
    );
}

#[tokio::test]
async fn a_whole_run_saves_once_per_batch_and_once_at_the_end() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let mut session = Session::open(store, id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    let response = session.run(&tool_agent(true), "look twice").await.unwrap();

    assert_eq!(response.text(), "done");
    assert_eq!(session.revision(), 3, "two batches and the end");
    assert!(session.is_saved());
}

#[tokio::test]
async fn an_agent_without_checkpoints_saves_only_at_the_end() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let mut session = Session::open(store, id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    session.run(&tool_agent(false), "look twice").await.unwrap();
    assert_eq!(session.revision(), 1);
}

#[tokio::test]
async fn checkpoints_are_off_unless_asked_for() {
    let mut stream = tool_agent(false).run_stream("go", Context::new());
    while let Some(event) = stream.next().await {
        assert!(!matches!(event, AgentEvent::Checkpoint(_)));
    }
}

#[tokio::test]
async fn a_stale_checkpoint_save_is_reported_and_the_run_goes_on() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let mut a = Session::open(store.clone(), id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    // Someone else saves the same id first.
    let mut other = Session::open(store.clone(), id("s")).await.unwrap();
    other.run(&chat(&["x"]), "hi").await.unwrap();

    let error = {
        let mut stream = a.run_stream(&tool_agent(true), "look twice").unwrap();
        let mut done = false;
        while let Some(event) = stream.next().await {
            done |= matches!(event, AgentEvent::Done(_));
        }
        assert!(done, "the run finished");
        stream.take_save_error()
    };
    assert!(matches!(error, Some(SessionError::StaleRevision { .. })));
    assert_eq!(
        store.load(&id("s")).await.unwrap().context.messages.len(),
        2
    );
}

// ------------------------------------------------------------------ review fixes

#[tokio::test]
async fn a_session_made_again_after_a_delete_does_not_match_an_old_handle() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()).with_history(3));
    let agent = chat(&["one", "two", "three"]);
    let mut old = Session::open(store.clone(), id("s")).await.unwrap();
    old.run(&agent, "a").await.unwrap();
    assert_eq!(old.revision(), 1);

    let other = Session::open(store.clone(), id("s")).await.unwrap();
    other.delete().await.unwrap();
    let mut fresh = Session::open(store.clone(), id("s")).await.unwrap();
    fresh.run(&agent, "b").await.unwrap();
    assert_eq!(fresh.revision(), 2, "goes on from the deleted revision");

    // The old handle held revision 1, which the new session never reuses.
    assert!(matches!(
        old.run(&agent, "c").await,
        Err(tati::Error::Session(SessionError::StaleRevision { .. }))
    ));
    assert!(matches!(
        old.delete().await,
        Err(SessionError::StaleRevision { .. })
    ));
    // History of the deleted session is not part of the new one.
    assert_eq!(fresh.revisions().await.unwrap(), [2]);
}

#[tokio::test]
async fn a_directory_named_like_a_session_is_not_listed() {
    let dir = TempDir::new();
    let store = FileSessionStore::new(dir.path());
    store.save(&id("real"), &Context::new(), 0).await.unwrap();
    std::fs::create_dir(dir.path().join("s-demo.json")).unwrap();
    let names: Vec<String> = store
        .list()
        .await
        .unwrap()
        .iter()
        .map(|i| i.to_string())
        .collect();
    assert_eq!(names, ["real"]);
}

/// Asks for approval, so a run pauses.
fn approving_agent(checkpoints: bool) -> Agent {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("g", "guarded", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("l", "look", json!({}))]),
        Turn::text("finished"),
    ]));
    let guarded = FunctionTool::new("guarded", "Needs approval.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("did it"))
    })
    .with_approval(tati::tool::Approval::Always);
    let look = FunctionTool::new("look", "Looks.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("seen"))
    });
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(guarded)
        .tool(look)
        .checkpoints(checkpoints)
        .build()
        .unwrap()
}

#[tokio::test]
async fn a_paused_snapshot_cannot_be_restored_and_run_refuses_a_paused_session() {
    for strategy in [SaveStrategy::AfterRun, SaveStrategy::AfterEachBatch] {
        let dir = TempDir::new();
        let store: Arc<dyn SessionStore> =
            Arc::new(FileSessionStore::new(dir.path()).with_history(5));
        let agent = approving_agent(true);
        let mut session = Session::open(store.clone(), id("s"))
            .await
            .unwrap()
            .with_save_strategy(strategy);
        let paused = session.run(&agent, "go").await.unwrap();
        assert!(paused.interrupts().next().is_some());
        let revision = session.revision();

        // A plain run on a paused session is refused, with either strategy, and saves nothing.
        assert!(session.run(&agent, "again").await.is_err());
        assert_eq!(session.revision(), revision);

        let answers: Vec<_> = paused
            .interrupts()
            .map(|i| (i.id.clone(), json!(true)))
            .collect();
        let done = session.answer(&agent, answers).await.unwrap();
        assert_eq!(done.text(), "finished");

        let error = session.restore(revision).await.unwrap_err();
        assert!(matches!(error, SessionError::Refused { .. }), "{error:?}");
    }
}

#[tokio::test]
async fn answering_with_batch_saves_keeps_each_batch() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let agent = approving_agent(true);
    let mut session = Session::open(store.clone(), id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    let paused = session.run(&agent, "go").await.unwrap();
    let before = session.revision();
    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    session.answer(&agent, answers).await.unwrap();
    // The claim, the batch that ran the approved call, the batch for `look`, and the end.
    assert_eq!(session.revision(), before + 4);
}

#[tokio::test]
async fn a_batch_that_ends_the_run_is_not_saved_twice() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()));
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "s",
        "finish",
        json!({}),
    )])]));
    let finish = FunctionTool::new("finish", "Ends the run.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("bye"))
    });
    let agent = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(finish)
        .stop_at_tools(["finish"])
        .checkpoints(true)
        .build()
        .unwrap();
    let mut session = Session::open(store, id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    session.run(&agent, "go").await.unwrap();
    assert_eq!(session.revision(), 1);
}

/// Fails the first save only.
struct FailsOnce {
    inner: FileSessionStore,
    failed: AtomicBool,
}

#[async_trait]
impl SessionStore for FailsOnce {
    async fn load(&self, id: &SessionId) -> Result<SessionSnapshot, SessionError> {
        self.inner.load(id).await
    }
    async fn save(&self, id: &SessionId, c: &Context, rev: u64) -> Result<u64, SessionError> {
        if !self.failed.swap(true, Ordering::SeqCst) {
            return Err(SessionError::Io {
                id: id.to_string(),
                op: "write",
                source: std::io::Error::other("hiccup"),
            });
        }
        self.inner.save(id, c, rev).await
    }
}

#[tokio::test]
async fn a_checkpoint_save_that_failed_once_is_not_an_error_if_the_end_was_saved() {
    let dir = TempDir::new();
    let store = Arc::new(FailsOnce {
        inner: FileSessionStore::new(dir.path()),
        failed: AtomicBool::new(false),
    });
    let mut session = Session::open(store.clone(), id("s"))
        .await
        .unwrap()
        .with_save_strategy(SaveStrategy::AfterEachBatch);
    let response = session.run(&tool_agent(true), "look twice").await.unwrap();

    assert_eq!(response.text(), "done");
    assert!(session.is_saved());
    // The final save carried everything, so a retry of the task would be a duplicate.
    assert_eq!(
        kinds(&store.load(&id("s")).await.unwrap().context),
        [
            "user",
            "assistant",
            "tool",
            "assistant",
            "tool",
            "assistant"
        ]
    );
}

#[tokio::test]
async fn a_stream_on_a_paused_session_is_refused_and_a_blank_handle_cannot_restore() {
    let dir = TempDir::new();
    let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new(dir.path()).with_history(3));
    let agent = approving_agent(false);
    let mut session = Session::open(store.clone(), id("s")).await.unwrap();
    session.run(&agent, "go").await.unwrap();
    let revision = session.revision();
    assert!(session.run_stream(&agent, "again").is_err());
    assert_eq!(session.revision(), revision);

    let mut blank = Session::fresh(store, id("s"));
    assert!(matches!(
        blank.restore(1).await,
        Err(SessionError::Refused { .. })
    ));
}

#[tokio::test]
async fn the_last_allowed_batch_is_not_a_checkpoint() {
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "a",
        "look",
        json!({}),
    )])]));
    let look = FunctionTool::new("look", "Looks.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("seen"))
    });
    let agent = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(look)
        .max_iterations(1)
        .checkpoints(true)
        .build()
        .unwrap();
    let mut stream = agent.run_stream("go", Context::new());
    let mut checkpoints = 0;
    while let Some(event) = stream.next().await {
        checkpoints += usize::from(matches!(event, AgentEvent::Checkpoint(_)));
    }
    assert_eq!(checkpoints, 0);
}

#[tokio::test]
async fn a_corrupt_deleted_revision_record_stops_a_save_instead_of_reusing_revisions() {
    let dir = TempDir::new();
    let store = FileSessionStore::new(dir.path());
    let key = id("s");
    store.save(&key, &Context::new(), 0).await.unwrap();
    store.delete(&key, 1).await.unwrap();
    std::fs::write(dir.path().join(".s-s.floor"), "not a number").unwrap();
    assert!(store.save(&key, &Context::new(), 0).await.is_err());
}
