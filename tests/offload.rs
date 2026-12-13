//! Seam: `Agent::run` with the `Offload` plugin, a mock model and the stores.

use std::fs;
use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, AgentBuilder, Context};
use tati::message::{Message, ToolCall};
use tati::offload::{
    FileOffloadStore, InMemoryOffloadStore, Offload, OffloadError, OffloadStore, READ_OFFLOADED,
    Slice,
};
use tati::session::{FileSessionStore, Session, SessionId};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolOutput};

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// "0123456789" repeated, so a range can be checked by eye.
fn digits(n: usize) -> String {
    // Four hex digits per position, so every offset reads differently.
    (0..n)
        .map(|i| format!("{i:04x}"))
        .collect::<String>()
        .chars()
        .take(n)
        .collect()
}

fn big(name: &str, text: String) -> FunctionTool {
    FunctionTool::new(name, "Returns text.", move |_: NoArgs, _| {
        let text = text.clone();
        async move { Ok(ToolOutput::new(text)) }
    })
}

fn failing(name: &str) -> FunctionTool {
    FunctionTool::new(name, "Fails.", |_: NoArgs, _| async {
        Ok(ToolOutput::error(format!("boom {}", "x".repeat(5_000))))
    })
}

fn call(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, name, json!({}))
}

fn read(id: &str, stored: &str, start: u64, length: u64) -> ToolCall {
    ToolCall::new(
        id,
        READ_OFFLOADED,
        json!({"id": stored, "start": start, "length": length}),
    )
}

fn offload(store: Arc<dyn OffloadStore>) -> Offload {
    Offload::new(store).with_sizes(100, 20, 30).unwrap()
}

fn agent(turns: impl IntoIterator<Item = Turn>, offload: Offload) -> AgentBuilder {
    Agent::builder("helper", Arc::new(MockModel::new(turns)))
        .instructions("Use the tools.")
        .plugin(offload)
}

fn results(context: &Context) -> Vec<String> {
    context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .map(|m| m.content().to_owned())
        .collect()
}

fn id_in(text: &str) -> String {
    let start = text.find("id \"").expect("an id") + 4;
    text[start..start + text[start..].find('"').unwrap()].to_owned()
}

#[tokio::test]
async fn a_short_result_is_left_alone() {
    let store = Arc::new(InMemoryOffloadStore::new());
    let response = agent(
        [
            Turn::tool_calls(vec![call("c1", "small")]),
            Turn::text("ok"),
        ],
        offload(store),
    )
    .tool(big("small", digits(100)))
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();

    assert_eq!(results(&response.context), [digits(100)]);
}

#[tokio::test]
async fn a_long_result_becomes_a_preview_and_can_be_read_in_ranges() {
    let store = Arc::new(InMemoryOffloadStore::new());
    let text = digits(250);
    // First run: only the large call, to learn the id.
    let first = agent(
        [Turn::tool_calls(vec![call("c1", "huge")]), Turn::text("ok")],
        offload(store.clone()),
    )
    .tool(big("huge", text.clone()))
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();
    let preview = results(&first.context).remove(0);
    assert!(preview.ends_with(&digits(20)), "{preview}");
    assert!(
        !preview.contains(&digits(25)),
        "more than the preview: {preview}"
    );
    assert!(preview.contains("250 characters"));
    let id = id_in(&preview);

    // The history holds the preview, never the full text.
    assert!(
        !first
            .context
            .messages
            .iter()
            .any(|m| m.content().contains(&digits(60)))
    );

    // A second run reads two ranges.
    let second = agent(
        [
            Turn::tool_calls(vec![read("r1", &id, 100, 30), read("r2", &id, 240, 30)]),
            Turn::text("ok"),
        ],
        offload(store),
    )
    .tool(big("huge", text.clone()))
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();
    let got = results(&second.context);
    assert!(got[0].starts_with(&text[100..130]), "{}", got[0]);
    assert_ne!(text[100..130], text[0..30]);
    assert!(got[0].contains("Characters 100-130 of 250. Continue with start 130"));
    assert!(got[1].starts_with(&text[240..250]));
    assert!(got[1].contains("That is the end"));
}

#[tokio::test]
async fn a_read_is_capped_and_a_bad_read_is_an_error_result() {
    let store = Arc::new(InMemoryOffloadStore::new());
    let id = store.put(&digits(500)).await.unwrap();
    let response = agent(
        [
            Turn::tool_calls(vec![
                read("a", &id, 0, 10_000),
                read("b", &id, 9_999, 5),
                read("c", "off-nope", 0, 5),
            ]),
            Turn::text("ok"),
        ],
        offload(store),
    )
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();

    let got = results(&response.context);
    // The tool's own limit of 30 characters held.
    assert!(got[0].contains("Characters 0-30 of 500"), "{}", got[0]);
    assert!(
        got[1].contains("past the end") && got[1].contains("500"),
        "{}",
        got[1]
    );
    assert!(got[2].contains("may have expired"), "{}", got[2]);
}

#[tokio::test]
async fn errors_and_reads_are_never_offloaded() {
    let store = Arc::new(InMemoryOffloadStore::new());
    let id = store.put(&digits(5_000)).await.unwrap();
    let response = agent(
        [Turn::tool_calls(vec![call("c1", "bad")]), Turn::text("ok")],
        Offload::new(store.clone())
            .with_sizes(100, 20, 4_000)
            .unwrap(),
    )
    .tool(failing("bad"))
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();
    assert!(
        results(&response.context)[0].len() > 5_000,
        "an error was cut"
    );

    // A read longer than the threshold comes back whole.
    let response = agent(
        [
            Turn::tool_calls(vec![read("r", &id, 0, 3_000)]),
            Turn::text("ok"),
        ],
        Offload::new(store).with_sizes(100, 20, 4_000).unwrap(),
    )
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();
    assert!(results(&response.context)[0].contains(&digits(3_000)));
}

struct Broken;

#[async_trait]
impl OffloadStore for Broken {
    async fn put(&self, _: &str) -> Result<String, OffloadError> {
        Err(OffloadError::Store("disk full".into()))
    }
    async fn read(&self, _: &str, _: usize, _: usize) -> Result<Option<Slice>, OffloadError> {
        Err(OffloadError::Store("disk full".into()))
    }
}

#[tokio::test]
async fn a_failed_write_keeps_the_full_result() {
    let response = agent(
        [Turn::tool_calls(vec![call("c1", "huge")]), Turn::text("ok")],
        offload(Arc::new(Broken)),
    )
    .tool(big("huge", digits(250)))
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();

    assert_eq!(results(&response.context), [digits(250)]);
}

#[tokio::test]
async fn the_memory_store_drops_the_oldest_when_full() {
    let store = InMemoryOffloadStore::with_limits(2, 1_000);
    let a = store.put("aaaa").await.unwrap();
    let b = store.put("bbbb").await.unwrap();
    let c = store.put("cccc").await.unwrap();
    assert!(
        store.read(&a, 0, 10).await.unwrap().is_none(),
        "oldest stays"
    );
    assert_eq!(store.read(&b, 0, 10).await.unwrap().unwrap().text, "bbbb");
    assert_eq!(store.read(&c, 1, 2).await.unwrap().unwrap().text, "cc");

    let small = InMemoryOffloadStore::with_limits(10, 10);
    small.put("123456").await.unwrap();
    let id = small.put("abcdef").await.unwrap();
    assert_eq!(small.read(&id, 0, 99).await.unwrap().unwrap().total, 6);
    assert!(matches!(
        small.put(&"x".repeat(11)).await,
        Err(OffloadError::TooLarge { .. })
    ));
}

#[tokio::test]
async fn ranges_count_characters_not_bytes() {
    let store = InMemoryOffloadStore::new();
    let id = store.put("é☕ab☕").await.unwrap();
    let slice = store.read(&id, 1, 3).await.unwrap().unwrap();
    assert_eq!((slice.text.as_str(), slice.total), ("☕ab", 5));
}

fn dir(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("tati-offload-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&path);
    path
}

#[tokio::test]
async fn the_file_store_round_trips_and_refuses_ids_that_leave_the_directory() {
    let root = dir("files");
    fs::create_dir_all(&root).unwrap();
    fs::write(root.join("secret.txt"), "outside").unwrap();
    let store = FileOffloadStore::new(root.join("store"));
    let id = store.put("hello ☕ world").await.unwrap();
    let slice = store.read(&id, 6, 3).await.unwrap().unwrap();
    assert_eq!((slice.text.as_str(), slice.total), ("☕ w", 13));

    fs::write(root.join("store/notes.txt"), "unrelated").unwrap();
    for bad in [
        "../secret",
        "..",
        "a/b",
        "",
        "UPPER",
        "off-1\0",
        "notes",
        "off-1",
        "off-g-1",
    ] {
        assert!(store.read(bad, 0, 5).await.unwrap().is_none(), "{bad:?}");
    }
    assert!(store.read("off-0-ffff", 0, 5).await.unwrap().is_none());
    assert!(matches!(
        FileOffloadStore::new(root.join("small"))
            .with_max_bytes(4)
            .put("too long")
            .await,
        Err(OffloadError::TooLarge { .. })
    ));
}

#[tokio::test]
async fn a_saved_session_can_still_read_what_it_offloaded() {
    let root = dir("session");
    let offloads = Arc::new(FileOffloadStore::new(root.join("offloaded")));
    let sessions = Arc::new(FileSessionStore::new(root.join("sessions")));
    let text = digits(250);
    let id_of = SessionId::new("chat").unwrap();

    let first = agent(
        [Turn::tool_calls(vec![call("c1", "huge")]), Turn::text("ok")],
        offload(offloads.clone()),
    )
    .tool(big("huge", text.clone()))
    .build()
    .unwrap();
    let mut session = Session::fresh(sessions.clone(), id_of.clone());
    session.run(&first, "go").await.unwrap();
    let id = id_in(&results(session.context())[0]);

    // A new process: new store object over the same directory, resumed session.
    let again = agent(
        [
            Turn::tool_calls(vec![read("r", &id, 100, 30)]),
            Turn::text("ok"),
        ],
        offload(Arc::new(FileOffloadStore::new(root.join("offloaded")))),
    )
    .build()
    .unwrap();
    let mut resumed = Session::resume(sessions, id_of).await.unwrap();
    resumed.run(&again, "read more").await.unwrap();
    let last = results(resumed.context()).pop().unwrap();
    assert!(last.starts_with(&text[100..130]), "{last}");
}

#[test]
fn bad_sizes_are_refused() {
    let store: Arc<dyn OffloadStore> = Arc::new(InMemoryOffloadStore::new());
    for (t, p, r) in [(100, 100, 10), (100, 0, 10), (100, 20, 0), (10, 20, 10)] {
        assert!(
            Offload::new(store.clone()).with_sizes(t, p, r).is_err(),
            "{t} {p} {r}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn the_file_store_does_not_follow_a_link_named_like_an_id() {
    let root = dir("link");
    fs::create_dir_all(root.join("store")).unwrap();
    fs::write(root.join("secret.txt"), "outside").unwrap();
    std::os::unix::fs::symlink(root.join("secret.txt"), root.join("store/off-1-2.txt")).unwrap();
    let store = FileOffloadStore::new(root.join("store"));
    assert!(store.read("off-1-2", 0, 10).await.unwrap().is_none());
}

#[tokio::test]
async fn the_largest_file_limit_does_not_overflow_and_sizes_are_in_bytes() {
    let root = dir("bounds");
    let store = FileOffloadStore::new(root.join("a")).with_max_bytes(usize::MAX);
    let id = store.put("ok").await.unwrap();
    assert_eq!(store.read(&id, 0, 5).await.unwrap().unwrap().text, "ok");
    let error = FileOffloadStore::new(root.join("b"))
        .with_max_bytes(4)
        .put("☕☕")
        .await
        .unwrap_err();
    assert_eq!(
        error,
        OffloadError::TooLarge {
            size: 6,
            unit: "bytes",
            max: 4
        }
    );
    assert!(!root.join("b").exists() || fs::read_dir(root.join("b")).unwrap().next().is_none());
}

#[tokio::test]
async fn the_id_survives_a_tight_request_cap() {
    use tati::runtime::{ContextBudget, ContextPolicy, SlidingWindow};
    let store = Arc::new(InMemoryOffloadStore::new());
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "huge")]),
        Turn::text("ok"),
    ]));
    Agent::builder("helper", model.clone())
        .instructions("Use the tools.")
        .context_policy(
            ContextPolicy::new(ContextBudget::below_floor(4_000, 0))
                .with_window(SlidingWindow::default().with_max_tool_result_tokens(25)),
        )
        .plugin(
            Offload::new(store.clone())
                .with_sizes(1_000, 800, 100)
                .unwrap(),
        )
        .tool(big("huge", digits(3_000)))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    let sent = &model.requests()[1];
    let shown = sent
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap()
        .content();
    // The id arrived whole: it reads back what was stored.
    let id = id_in(shown);
    let slice = store
        .read(&id, 0, 10)
        .await
        .unwrap()
        .expect("a stored result");
    assert_eq!(slice.total, 3_000);
}

#[tokio::test]
async fn a_count_written_as_a_float_or_a_bad_one_is_not_silently_replaced() {
    let store = Arc::new(InMemoryOffloadStore::new());
    let text = digits(500);
    let id = store.put(&text).await.unwrap();
    let ask = |start: serde_json::Value| {
        ToolCall::new(
            "r",
            READ_OFFLOADED,
            json!({"id": id, "start": start, "length": 5}),
        )
    };
    let response = agent(
        [
            Turn::tool_calls(vec![ask(json!(100.0))]),
            Turn::tool_calls(vec![ask(json!("ten"))]),
            Turn::tool_calls(vec![ask(json!(-1))]),
            Turn::text("ok"),
        ],
        offload(store),
    )
    .build()
    .unwrap()
    .run("go", Context::new())
    .await
    .unwrap();

    let got = results(&response.context);
    assert!(got[0].starts_with(&text[100..105]), "{}", got[0]);
    assert!(
        got[1].contains("whole number") || got[1].contains("Error"),
        "{}",
        got[1]
    );
    assert!(
        got[2].contains("whole number") || got[2].contains("Error"),
        "{}",
        got[2]
    );
}

#[tokio::test]
async fn two_file_stores_on_one_directory_do_not_overwrite_each_other() {
    let root = dir("shared");
    let a = FileOffloadStore::new(root.join("s"));
    let b = FileOffloadStore::new(root.join("s"));
    let (x, y) = tokio::join!(a.put("from a"), b.put("from b"));
    let (x, y) = (x.unwrap(), y.unwrap());
    assert_ne!(x, y);
    assert_eq!(a.read(&x, 0, 9).await.unwrap().unwrap().text, "from a");
    assert_eq!(a.read(&y, 0, 9).await.unwrap().unwrap().text, "from b");
    let leftovers = fs::read_dir(root.join("s"))
        .unwrap()
        .filter(|e| {
            e.as_ref()
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".part")
        })
        .count();
    assert_eq!(leftovers, 0);
}
