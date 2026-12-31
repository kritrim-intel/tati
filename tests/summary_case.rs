//! How the summary case handles each kind of reply, through the native Ollama client against a
//! stub server. A failed call is never a summary.

#[path = "../examples/summary/case.rs"]
mod case;
mod common;

use std::sync::Arc;
use std::time::Duration;

use case::{Count, Outcome, Summary, WORDS, count, guess, row, summarise};
use common::{StubReply, StubServer};
use serde_json::{Value, json};
use tati::{
    error::ModelError,
    model::{ChatModel, OllamaClient},
};
use tokio_util::sync::CancellationToken;

fn lines(values: &[Value]) -> StubReply {
    StubReply::Sse {
        packets: values
            .iter()
            .map(|v| format!("{v}\n").into_bytes())
            .collect(),
        gap: Duration::from_millis(2),
    }
}

fn said(content: &str, thinking: &str, done_reason: &str) -> StubReply {
    lines(&[
        json!({"message": {"role": "assistant", "content": content, "thinking": thinking}, "done": false}),
        json!({"message": {"role": "assistant", "content": ""}, "done": true,
               "done_reason": done_reason, "prompt_eval_count": 40, "eval_count": 10}),
    ])
}

fn refused(status: u16, error: &str) -> StubReply {
    StubReply::status(status, json!({"error": error}))
}

async fn run(replies: Vec<StubReply>) -> (Outcome, usize) {
    let stub = StubServer::start(replies).await;
    let client = OllamaClient::builder("qwen3.5:4b")
        .context_size(4_096)
        .base_url(stub.base_url().trim_end_matches("/v1"))
        .default_options(case::options())
        .build()
        .unwrap();
    let model: Arc<dyn ChatModel> = Arc::new(client);
    let outcome = summarise(
        model,
        "Capital of Norway?",
        "Oslo.",
        CancellationToken::new(),
    )
    .await;
    (outcome, stub.requests().len())
}

const GOOD: &str =
    r#"{"summary": "The capital of Norway was asked and given.", "topics": ["geography"]}"#;

#[tokio::test]
async fn a_good_reply_and_one_missing_its_last_brace_are_summaries() {
    for content in [
        GOOD,
        GOOD.trim_end_matches('}'),
        &format!("```json\n{GOOD}\n```"),
    ] {
        let (outcome, calls) = run(vec![said(content, "", "stop")]).await;
        assert!(
            matches!(&outcome, Outcome::Summary(s) if s.topics == ["geography"]),
            "{content}: {outcome:?}"
        );
        assert_eq!(calls, 1);
    }
}

#[tokio::test]
async fn a_reply_that_cannot_be_stored_is_unreadable_and_is_asked_once() {
    for (reply, why) in [
        (
            said("The capital is Oslo.", "", "stop"),
            "not the asked-for JSON",
        ),
        (
            said(r#"{"summary": " "}"#, "", "stop"),
            "not the asked-for JSON",
        ),
        (
            said(r#"{"summary": "Oslo."}"#, "", "stop"),
            "not the asked-for JSON",
        ),
        (
            said(r#"{"summary": "Oslo.", "topics": []}"#, "", "stop"),
            "not the asked-for JSON",
        ),
        (
            said(r#"{"summary": "Oslo.", "topics": [" "]}"#, "", "stop"),
            "not the asked-for JSON",
        ),
        (
            said(
                r#"{"summary": "Oslo.", "topics": ["a","b","c","d"]}"#,
                "",
                "stop",
            ),
            "not the asked-for JSON",
        ),
        (said("", "", "stop"), "empty"),
        (said("", "The user asked about Norway.", "stop"), "empty"),
        (
            said(r#"{"summary": "The capital"#, "", "length"),
            "cut at the reply limit",
        ),
        (said(GOOD, "", "length"), "cut at the reply limit"),
    ] {
        let (outcome, calls) = run(vec![reply]).await;
        assert!(
            matches!(&outcome, Outcome::Unreadable(w) if *w == why),
            "{why}: {outcome:?}"
        );
        assert_eq!(calls, 1, "{why}");
    }
}

#[tokio::test]
async fn a_failed_call_is_never_a_summary() {
    let overflow = "request (9000 tokens) exceeds the available context size (4096 tokens)";
    let (outcome, _) = run(vec![refused(400, overflow)]).await;
    assert!(
        matches!(
            &outcome,
            Outcome::Failed(Some(ModelError::ContextOverflow(_)))
        ),
        "{outcome:?}"
    );

    let (outcome, _) = run(vec![refused(500, "model requires more system memory")]).await;
    assert!(
        matches!(&outcome, Outcome::Failed(Some(ModelError::OutOfMemory(_)))),
        "{outcome:?}"
    );

    // The connection closes after half a reply, with no final line. The agent may try again;
    // every attempt ends the same way.
    let half =
        || lines(&[json!({"message": {"role": "assistant", "content": GOOD}, "done": false})]);
    let (outcome, _) = run(vec![half(), half(), half(), half()]).await;
    assert!(matches!(outcome, Outcome::Failed(_)), "{outcome:?}");
}

#[tokio::test]
async fn a_cancelled_call_is_never_a_summary() {
    let stub = StubServer::start(vec![
        said(GOOD, "", "stop").delayed(Duration::from_secs(30)),
    ])
    .await;
    let client = OllamaClient::builder("qwen3.5:4b")
        .context_size(4_096)
        .base_url(stub.base_url().trim_end_matches("/v1"))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        stop.cancel();
    });
    let outcome = summarise(Arc::new(client), "Capital of Norway?", "Oslo.", cancel).await;
    assert!(matches!(outcome, Outcome::Failed(_)), "{outcome:?}");
}

#[test]
fn the_language_of_a_summary_is_guessed_or_left_unclear() {
    for (language, text) in [
        ("en", "The user asked about the capital of Norway."),
        (
            "cs",
            "Uživatel se ptal, které město je hlavním městem Norska.",
        ),
        (
            "de",
            "Der Benutzer fragte nach der Hauptstadt und die Antwort ist Oslo.",
        ),
        (
            "es",
            "El usuario preguntó por la capital y el asistente respondió.",
        ),
        ("fr", "Paris est la capitale de la France."),
        (
            "pl",
            "Użytkownik zapytał o stolicę i dowiedział się, że to Oslo.",
        ),
        ("zh", "用户询问挪威的首都。"),
        ("bn", "ব্যবহারকারী রাজধানী জানতে চেয়েছেন।"),
    ] {
        assert_eq!(guess(text), Some(language), "{text}");
    }
    assert_eq!(guess("Oslo."), None);
    assert_eq!(
        guess(
            "The answer is \u{9e7}\u{9e8}\u{9e9}\u{9ea}\u{9eb}\u{9ec}\u{9ed}\u{9ee}\u{9ef}\u{9e6} and that was what the user asked."
        ),
        Some("en")
    );
    let mut seen = std::collections::HashSet::new();
    for word in WORDS.iter().flat_map(|(_, list, _)| list.split(' ')) {
        assert!(seen.insert(word), "{word} is in two lists");
    }
}

#[test]
fn a_failed_call_is_counted_and_keeps_no_summary() {
    let summary = |text: &str, topic: &str| {
        Outcome::Summary(Summary {
            summary: text.into(),
            topics: vec![topic.into()],
        })
    };
    let rows = [
        row("zh", 0, "short", summary("用户询问挪威的首都。", "地理")),
        row(
            "zh",
            1,
            "short",
            summary("The user asked about the capital of Norway.", "geography"),
        ),
        row("zh", 2, "short", summary("Oslo.", "地理")),
        row("zh", 3, "short", Outcome::Unreadable("empty")),
        row("zh", 4, "short", Outcome::Failed(None)),
        row("en", 0, "short", Outcome::Failed(None)),
    ];
    assert!(rows[4].get("summary").is_none() && rows[3].get("summary").is_none());
    let expected = Count {
        total: 5,
        unreadable: 1,
        wrong: 1,
        unclear: 1,
        failed: 1,
        topics_script: 1,
    };
    assert_eq!(count("zh", &rows), expected);
}
