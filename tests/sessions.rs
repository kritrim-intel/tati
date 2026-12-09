//! Seam: `Session` and `FileSessionStore` against real temporary directories, a checked-in
//! v1 fixture and `Agent::run` with `MockModel`. Covers resume across store instances,
//! distinct load errors, stale revisions, a failing store, and reprojection of a resumed
//! history through `ContextPolicy`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall, Usage};
use tati::runtime::{ContextBudget, ContextPolicy};
use tati::session::{
    FileSessionStore, Session, SessionError, SessionId, SessionSnapshot, SessionStore,
};
use tati::testing::{MockModel, Turn};

static COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("tati-sessions-{}-{n}", std::process::id())))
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

fn store(dir: &TempDir) -> Arc<dyn SessionStore> {
    Arc::new(FileSessionStore::new(dir.path()))
}

fn agent(model: Arc<MockModel>) -> Agent {
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .build()
        .unwrap()
}

fn write(dir: &TempDir, name: &str, content: &str) {
    std::fs::create_dir_all(dir.path()).unwrap();
    std::fs::write(dir.path().join(name), content).unwrap();
}

#[tokio::test]
async fn v1_fixture_reopens_with_the_complete_tool_exchange() {
    let dir = TempDir::new();
    write(
        &dir,
        "s-fixture.json",
        include_str!("fixtures/session_v1.json"),
    );

    let snapshot = store(&dir).load(&id("fixture")).await.unwrap();

    assert_eq!(snapshot.revision, 3);
    let calls = snapshot.context.messages[1].tool_calls();
    assert_eq!(
        calls,
        &[ToolCall::new("c1", "add", json!({"a": 2, "b": 3}))]
    );
    assert_eq!(
        snapshot.context.messages[2],
        Message::tool("c1", "add", "5")
    );
    assert_eq!(snapshot.context.messages.len(), 4);
    assert_eq!(
        snapshot.context.usage,
        Usage {
            input_tokens: 25,
            output_tokens: 9,
            cached_tokens: 2
        }
    );
    assert_eq!(snapshot.context.metadata["user"], "ada");
}

#[tokio::test]
async fn a_session_resumes_by_id_after_a_restart_with_cumulative_usage() {
    let dir = TempDir::new();
    let usage = Usage {
        input_tokens: 10,
        output_tokens: 2,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new([Turn::text("Hello Ada.").with_usage(usage)]));
    let mut session = Session::open(store(&dir), id("chat-1")).await.unwrap();
    session
        .context_mut()
        .metadata
        .insert("user".into(), json!("ada"));
    session.run(&agent(model), "I am Ada").await.unwrap();
    assert_eq!(session.revision(), 1);
    assert!(session.is_saved());
    drop(session);

    // A new store value over the same directory: a fresh process.
    let model = Arc::new(MockModel::new([Turn::text("Yes, Ada.").with_usage(usage)]));
    let mut session = Session::resume(store(&dir), id("chat-1")).await.unwrap();
    assert_eq!(session.context().messages.len(), 2);
    session
        .run(&agent(model.clone()), "Who am I?")
        .await
        .unwrap();

    let seen = &model.requests()[0].messages;
    assert!(seen.iter().any(|m| m.content() == "Hello Ada."));
    assert_eq!(session.revision(), 2);
    assert_eq!(session.context().usage.total_tokens(), 24);
    assert_eq!(session.context().metadata["user"], "ada");
    assert_eq!(session.context().messages.len(), 4);
}

#[tokio::test]
async fn open_starts_empty_and_resume_reports_missing() {
    let dir = TempDir::new();
    let session = Session::open(store(&dir), id("new")).await.unwrap();
    assert_eq!(session.revision(), 0);
    assert!(session.context().messages.is_empty());

    let err = Session::resume(store(&dir), id("new")).await.err().unwrap();
    assert!(
        matches!(err, SessionError::NotFound(ref s) if s == "new"),
        "{err:?}"
    );
}

#[tokio::test]
async fn missing_corrupt_and_unsupported_are_distinct_errors() {
    let dir = TempDir::new();
    write(&dir, "s-garbage.json", "{not json");
    write(
        &dir,
        "s-shape.json",
        r#"{"version": 1, "id": "shape", "revision": 1}"#,
    );
    write(
        &dir,
        "s-zero.json",
        r#"{"version":1,"id":"zero","revision":0,"messages":[],"usage":{"input_tokens":0,"output_tokens":0}}"#,
    );
    write(&dir, "s-nover.json", r#"{"messages": []}"#);
    let bare = r#","revision":1,"messages":[],"usage":{"input_tokens":0,"output_tokens":0}}"#;
    write(&dir, "s-noid.json", &format!(r#"{{"version":1{bare}"#));
    write(
        &dir,
        "s-moved.json",
        &format!(r#"{{"version":1,"id":"other"{bare}"#),
    );
    write(
        &dir,
        "s-future.json",
        r#"{"version": 2, "layout": "something else entirely"}"#,
    );
    let store = store(&dir);

    assert!(matches!(
        store.load(&id("absent")).await,
        Err(SessionError::NotFound(_))
    ));
    for name in ["garbage", "shape", "zero", "nover", "noid", "moved"] {
        assert!(
            matches!(
                store.load(&id(name)).await,
                Err(SessionError::Corrupt { .. })
            ),
            "{name}"
        );
    }
    assert!(matches!(
        store.load(&id("future")).await,
        Err(SessionError::UnsupportedVersion {
            found: 2,
            supported: 1,
            ..
        })
    ));
}

#[tokio::test]
async fn an_unreadable_snapshot_is_never_overwritten_by_a_save() {
    let dir = TempDir::new();
    write(&dir, "s-future.json", r#"{"version": 9}"#);
    let err = store(&dir)
        .save(&id("future"), &Context::new(), 0)
        .await
        .unwrap_err();
    assert!(matches!(err, SessionError::UnsupportedVersion { .. }));
    let kept = std::fs::read_to_string(dir.path().join("s-future.json")).unwrap();
    assert_eq!(kept, r#"{"version": 9}"#);
}

#[tokio::test]
async fn stale_revisions_are_rejected_and_nothing_is_written() {
    let dir = TempDir::new();
    let store = store(&dir);
    let ctx = |t: &str| Context::with_messages(vec![Message::user(t)]);
    assert_eq!(store.save(&id("s"), &ctx("a"), 0).await.unwrap(), 1);
    assert_eq!(store.save(&id("s"), &ctx("b"), 1).await.unwrap(), 2);

    for expected in [0, 1, 3] {
        let err = store.save(&id("s"), &ctx("c"), expected).await.unwrap_err();
        assert!(
            matches!(err, SessionError::StaleRevision { expected: e, actual: 2, .. } if e == expected),
            "{err:?}"
        );
    }
    let loaded = store.load(&id("s")).await.unwrap();
    assert_eq!((loaded.revision, loaded.context), (2, ctx("b")));
}

#[tokio::test]
async fn two_handles_on_one_session_the_second_save_is_stale() {
    let dir = TempDir::new();
    let model = |t: &str| Arc::new(MockModel::new([Turn::text(t.to_owned())]));
    let mut first = Session::open(store(&dir), id("s")).await.unwrap();
    first.run(&agent(model("one")), "hi").await.unwrap();

    let mut a = Session::resume(store(&dir), id("s")).await.unwrap();
    let mut b = Session::resume(store(&dir), id("s")).await.unwrap();
    a.run(&agent(model("from a")), "x").await.unwrap();
    let err = b.run(&agent(model("from b")), "y").await.unwrap_err();

    assert!(matches!(
        err,
        tati::Error::Session(SessionError::StaleRevision {
            expected: 1,
            actual: 2,
            ..
        })
    ));
    assert!(!b.is_saved());
    let stored = store(&dir).load(&id("s")).await.unwrap();
    assert!(
        stored
            .context
            .messages
            .iter()
            .any(|m| m.content() == "from a")
    );
}

/// A store whose saves fail on demand.
struct Flaky {
    inner: FileSessionStore,
    fail: std::sync::atomic::AtomicBool,
}

#[async_trait]
impl SessionStore for Flaky {
    async fn load(&self, id: &SessionId) -> Result<SessionSnapshot, SessionError> {
        self.inner.load(id).await
    }

    async fn save(&self, id: &SessionId, c: &Context, rev: u64) -> Result<u64, SessionError> {
        if self.fail.load(Ordering::SeqCst) {
            return Err(SessionError::Io {
                id: id.to_string(),
                op: "write",
                source: std::io::Error::other("disk full"),
            });
        }
        self.inner.save(id, c, rev).await
    }
}

#[tokio::test]
async fn a_failed_save_keeps_the_prior_snapshot_and_can_be_retried() {
    let dir = TempDir::new();
    let flaky = Arc::new(Flaky {
        inner: FileSessionStore::new(dir.path()),
        fail: false.into(),
    });
    let model = Arc::new(MockModel::new([Turn::text("one"), Turn::text("two")]));
    let agent = agent(model);
    let mut session = Session::open(flaky.clone(), id("s")).await.unwrap();
    session.run(&agent, "first").await.unwrap();

    flaky.fail.store(true, Ordering::SeqCst);
    let err = session.run(&agent, "second").await.unwrap_err();
    assert!(matches!(err, tati::Error::Session(SessionError::Io { .. })));
    assert!(!session.is_saved());
    assert_eq!(session.revision(), 1);
    assert_eq!(
        flaky.load(&id("s")).await.unwrap().context.messages.len(),
        2
    );

    flaky.fail.store(false, Ordering::SeqCst);
    session.save().await.unwrap();
    assert_eq!(session.revision(), 2);
    assert_eq!(
        flaky.load(&id("s")).await.unwrap().context.messages.len(),
        4
    );
}

#[tokio::test]
async fn ids_that_escape_the_directory_are_rejected_before_any_io() {
    assert!(matches!(
        SessionId::new("../outside"),
        Err(SessionError::InvalidId { .. })
    ));
    let dir = TempDir::new();
    assert!(!dir.path().exists());
}

#[tokio::test]
async fn a_resumed_history_over_the_window_keeps_tool_exchanges_whole() {
    let dir = TempDir::new();
    let filler = "w".repeat(400);
    let mut messages = Vec::new();
    for i in 0..12 {
        let call = format!("c{i}");
        messages.push(Message::user(format!("q{i} {filler}")));
        messages.push(Message::assistant_with_tools(
            "",
            vec![ToolCall::new(call.clone(), "lookup", json!({}))],
        ));
        messages.push(Message::tool(call, "lookup", format!("r{i} {filler}")));
        messages.push(Message::assistant(format!("a{i}")));
    }
    let saved = Context::with_messages(messages);
    let st = store(&dir);
    st.save(&id("long"), &saved, 0).await.unwrap();

    let model = Arc::new(MockModel::new([Turn::text("done")]));
    let agent = Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        .context_policy(ContextPolicy::new(ContextBudget::below_floor(1_000, 100)))
        .build()
        .unwrap();
    let mut session = Session::resume(st, id("long")).await.unwrap();
    session.run(&agent, "latest").await.unwrap();

    let sent = &model.requests()[0].messages;
    assert!(sent.len() < 49, "history was trimmed: {}", sent.len());
    assert_eq!(sent.last().unwrap().content(), "latest");
    let mut tool_results = 0;
    for (i, m) in sent.iter().enumerate() {
        if let Message::Tool { call_id, .. } = m {
            tool_results += 1;
            let owner = sent[..i]
                .iter()
                .rev()
                .find(|p| !matches!(p, Message::Tool { .. }))
                .expect("a tool result needs a preceding call");
            assert!(
                owner.tool_calls().iter().any(|c| &c.id == call_id),
                "{call_id}"
            );
        }
        for call in m.tool_calls() {
            assert!(
                sent[i + 1..]
                    .iter()
                    .any(|r| matches!(r, Message::Tool { call_id, .. } if call_id == &call.id)),
                "call {} lost its result",
                call.id
            );
        }
    }
    assert!(tool_results > 0, "some exchanges should survive");
    // Canonical history stays whole and grows by the new exchange.
    assert_eq!(session.context().messages.len(), 48 + 2);
}

#[tokio::test]
async fn ids_differing_only_by_case_are_separate_sessions_on_disk() {
    let dir = TempDir::new();
    let st = store(&dir);
    let ctx = |t: &str| Context::with_messages(vec![Message::user(t)]);
    st.save(&id("Ada"), &ctx("upper"), 0).await.unwrap();
    st.save(&id("ada"), &ctx("lower"), 0).await.unwrap();

    assert_eq!(st.load(&id("Ada")).await.unwrap().context, ctx("upper"));
    assert_eq!(st.load(&id("ada")).await.unwrap().context, ctx("lower"));
    // Even with case folded, the two file names differ.
    let mut names: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_lowercase())
        .filter(|name| !name.ends_with(".lock"))
        .collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), 2, "{names:?}");
}

#[tokio::test]
async fn a_failed_model_call_commits_nothing_and_a_retry_has_one_user_message() {
    let dir = TempDir::new();
    let model = Arc::new(MockModel::new([
        Turn::error(tati::error::ModelError::Transport("down".into())),
        Turn::text("hello"),
    ]));
    let agent = agent(model);
    let mut session = Session::open(store(&dir), id("s")).await.unwrap();

    let failed = session.run(&agent, "hi").await.unwrap();
    assert!(failed.error.is_some());
    assert!(session.context().messages.is_empty());
    assert_eq!(session.revision(), 0);
    assert!(matches!(
        store(&dir).load(&id("s")).await,
        Err(SessionError::NotFound(_))
    ));

    session.run(&agent, "hi").await.unwrap();
    let users = session
        .context()
        .messages
        .iter()
        .filter(|m| matches!(m, Message::User { .. }))
        .count();
    assert_eq!(users, 1);
    assert_eq!(session.revision(), 1);
}

#[tokio::test]
async fn incomplete_tool_exchanges_are_corrupt_on_load_and_refused_on_save() {
    let dir = TempDir::new();
    let call = |id: &str| ToolCall::new(id, "add", json!({}));
    let user = |name: &str, messages: &str| {
        write(
            &dir,
            name,
            &format!(
                r#"{{"version":1,"id":"{}","revision":1,"messages":{messages},"usage":{{"input_tokens":0,"output_tokens":0}}}}"#,
                name.trim_start_matches("s-").trim_end_matches(".json")
            ),
        );
    };
    user(
        "s-missing.json",
        r#"[{"role":"assistant","content":"","tool_calls":[{"id":"c1","name":"add","arguments":{}}]}]"#,
    );
    user(
        "s-orphan.json",
        r#"[{"role":"user","content":"q"},{"role":"tool","call_id":"c1","tool_name":"add","content":"5"}]"#,
    );
    let st = store(&dir);
    for name in ["missing", "orphan"] {
        assert!(
            matches!(st.load(&id(name)).await, Err(SessionError::Corrupt { .. })),
            "{name}"
        );
    }

    let missing = Context::with_messages(vec![Message::assistant_with_tools("", vec![call("c1")])]);
    let orphan = Context::with_messages(vec![Message::tool("c1", "add", "5")]);
    for (name, ctx) in [("m", missing), ("o", orphan)] {
        let err = st.save(&id(name), &ctx, 0).await.unwrap_err();
        assert!(
            matches!(err, SessionError::Corrupt { .. }),
            "{name}: {err:?}"
        );
        assert!(matches!(
            st.load(&id(name)).await,
            Err(SessionError::NotFound(_))
        ));
    }
}
