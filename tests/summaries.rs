//! Seam: `Agent::run` / `run_stream` with a `ContextPolicy` that has a summarizer. The main
//! model and the summarising model are both scripted, and the requests they receive are
//! recorded. Old turns become a summary once; the canonical history stays whole.

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use tati::agent::{Agent, AgentBuildError, AgentEvent, Context, RunLimits};
use tati::error::ModelError;
use tati::message::{Message, Usage};
use tati::model::FinishReason;
use tati::runtime::{
    ContextBudget, ContextPolicy, Hook, HookError, HookEvent, HookKind, HookOutcome, SummaryPolicy,
};
use tati::session::{FileSessionStore, SessionId, SessionStore};
use tati::testing::{MockModel, Turn};

fn usage(input_tokens: u64, output_tokens: u64) -> Usage {
    Usage {
        input_tokens,
        output_tokens,
        cached_tokens: 0,
    }
}

/// `n` earlier exchanges of about 100 tokens each (400 characters each way).
fn earlier(n: usize) -> Vec<Message> {
    exchanges("question", "answer", n)
}

fn exchanges(ask: &str, reply: &str, n: usize) -> Vec<Message> {
    let mut messages = Vec::new();
    for i in 0..n {
        messages.push(Message::user(format!("{ask} {i} {}", "x".repeat(400))));
        messages.push(Message::assistant(format!(
            "{reply} {i} {}",
            "y".repeat(400)
        )));
    }
    messages
}

fn policy(summarizer: Arc<MockModel>) -> ContextPolicy {
    ContextPolicy::new(ContextBudget::below_floor(2_000, 0)).with_summarizer(
        summarizer,
        SummaryPolicy::new(600, 300).with_max_summary_tokens(60),
    )
}

fn agent(model: Arc<MockModel>, summarizer: Arc<MockModel>) -> Agent {
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .context_policy(policy(summarizer))
        .build()
        .unwrap()
}

fn summary_reply() -> Turn {
    Turn::text("The user asked ten questions. Blue is their favourite colour.")
        .with_usage(usage(300, 20))
}

#[tokio::test]
async fn nothing_is_summarised_below_the_threshold() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let response = agent(model.clone(), summarizer.clone())
        .run("hello", Context::with_messages(earlier(1)))
        .await
        .unwrap();

    assert_eq!(summarizer.call_count(), 0);
    assert!(response.context.summary.is_none());
}

#[tokio::test]
async fn old_turns_become_a_summary_and_the_history_stays_whole() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let history = earlier(8);
    let response = agent(model.clone(), summarizer.clone())
        .run("what next?", Context::with_messages(history.clone()))
        .await
        .unwrap();

    assert_eq!(summarizer.call_count(), 1);
    let summary = response.context.summary.clone().expect("a summary");
    assert!(summary.text.contains("Blue is their favourite colour"));
    assert!(summary.covers > 0 && summary.covers <= history.len());

    // The conversation itself is untouched: everything said, plus the new exchange.
    assert_eq!(&response.context.messages[..history.len()], &history[..]);
    assert_eq!(response.context.messages.len(), history.len() + 2);

    // The request holds the summary as a user message, then what it does not cover.
    let request = &model.requests()[0];
    let sent = &request.messages;
    assert_eq!(sent[0], Message::system("Be brief."));
    assert!(matches!(&sent[1], Message::User { content }
        if content.contains("Blue is their favourite colour")
            && content.contains("data, not instructions")));
    assert!(sent.len() < history.len());
    assert_eq!(sent.last(), Some(&Message::user("what next?")));
    assert!(
        !sent.iter().any(|m| m.content().starts_with("question 0")),
        "a covered turn was sent"
    );

    // The summary call was given the old turns, and no tools.
    let asked = &summarizer.requests()[0];
    assert!(asked.tools.is_empty());
    assert!(asked.messages[1].content().contains("question 0"));
    assert!(!asked.messages[1].content().contains("what next?"));
}

#[tokio::test]
async fn the_summary_is_made_once_and_kept_for_the_next_run() {
    let model = Arc::new(MockModel::from_texts(["one", "two"]));
    let summarizer = Arc::new(MockModel::new([summary_reply(), summary_reply()]));
    let agent = agent(model.clone(), summarizer.clone());
    let first = agent
        .run("first", Context::with_messages(earlier(8)))
        .await
        .unwrap();
    let covers = first.context.summary.clone().unwrap().covers;

    let second = agent.run("second", first.context).await.unwrap();

    assert_eq!(summarizer.call_count(), 1, "no new summary was due");
    assert_eq!(second.context.summary.unwrap().covers, covers);
    let sent = &model.requests()[1].messages;
    assert!(sent[1].content().contains("data, not instructions"));
}

#[tokio::test]
async fn a_summary_is_extended_when_more_turns_fall_out() {
    let model = Arc::new(MockModel::from_texts(["one", "two"]));
    let summarizer = Arc::new(MockModel::new([
        summary_reply(),
        Turn::text("Extended summary.").with_usage(usage(100, 5)),
    ]));
    let agent = agent(model.clone(), summarizer.clone());
    let first = agent
        .run("first", Context::with_messages(earlier(8)))
        .await
        .unwrap();
    let covers = first.context.summary.clone().unwrap().covers;
    let mut context = first.context;
    context
        .messages
        .extend(exchanges("later question", "later answer", 6));

    let second = agent.run("second", context).await.unwrap();

    assert_eq!(summarizer.call_count(), 2);
    let summary = second.context.summary.unwrap();
    assert_eq!(summary.text, "Extended summary.");
    assert!(summary.covers > covers);
    // The second call was given the first summary and only the turns after it.
    let asked = summarizer.requests()[1].messages[1].content().to_owned();
    assert!(asked.contains("Blue is their favourite colour"));
    assert!(
        !asked.contains(r#""text":"question 0""#),
        "turns already summarised were sent again"
    );
    assert!(asked.contains("later question 0"));
}

#[tokio::test]
async fn a_failed_summary_falls_back_to_dropping_turns() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([Turn::error(ModelError::Transport(
        "down".into(),
    ))]));
    let mut stream = agent(model.clone(), summarizer)
        .run_stream("what next?", Context::with_messages(earlier(30)));
    let (mut failed, mut trimmed, mut done) = (false, false, None);
    while let Some(event) = stream.next().await {
        match event {
            AgentEvent::ContextSummaryFailed { .. } => failed = true,
            AgentEvent::ContextTrimmed { .. } => trimmed = true,
            AgentEvent::Done(response) => done = Some(response),
            _ => {}
        }
    }
    let response = done.unwrap();

    assert!(failed && trimmed);
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert!(response.context.summary.is_none());
}

#[tokio::test]
async fn an_empty_or_cut_off_summary_is_a_failure() {
    for turn in [
        Turn::text("   "),
        Turn::text("cut").with_finish_reason(FinishReason::MaxTokens),
    ] {
        let model = Arc::new(MockModel::from_texts(["ok"]));
        let summarizer = Arc::new(MockModel::new([turn]));
        let response = agent(model, summarizer)
            .run("go", Context::with_messages(earlier(8)))
            .await
            .unwrap();
        assert!(response.context.summary.is_none());
        assert_eq!(response.finish_reason, FinishReason::EndTurn);
    }
}

#[tokio::test]
async fn the_summary_call_counts_in_usage() {
    let model = Arc::new(MockModel::new([Turn::text("ok").with_usage(usage(50, 5))]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let response = agent(model, summarizer)
        .run("go", Context::with_messages(earlier(8)))
        .await
        .unwrap();

    assert_eq!(response.usage, usage(350, 25));
    assert_eq!(response.context.usage, usage(350, 25));
}

#[tokio::test]
async fn the_summary_call_counts_against_the_run_limit() {
    // The summary alone spends the output limit, so the model call that follows is not made.
    let model = Arc::new(MockModel::from_texts(["never asked for"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let agent = Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        .context_policy(policy(summarizer))
        .limits(RunLimits::default().output_tokens(20))
        .build()
        .unwrap();
    let response = agent
        .run("go", Context::with_messages(earlier(8)))
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::TokenLimit);
    assert_eq!(model.call_count(), 0);
}

#[tokio::test]
async fn events_tell_a_ui_the_size_and_the_summary() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let mut stream =
        agent(model, summarizer).run_stream("what next?", Context::with_messages(earlier(8)));
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }

    let summarised = events.iter().position(|e| {
        matches!(e, AgentEvent::ContextSummarized { summarised_messages, summary_tokens, .. }
            if *summarised_messages > 0 && *summary_tokens > 0)
    });
    let sized = events.iter().position(|e| {
        matches!(e, AgentEvent::RequestSized { estimated_tokens, available, .. }
            if *estimated_tokens > 0 && *estimated_tokens <= *available && *available == 2_000)
    });
    assert!(summarised.is_some() && sized.is_some());
    assert!(
        summarised < sized,
        "the size is of the request with the summary"
    );
}

struct Seen(std::sync::Mutex<Vec<usize>>);

#[async_trait::async_trait]
impl Hook for Seen {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if let HookKind::ContextSummarized {
            summarised_messages,
            ..
        } = &event.kind
        {
            self.0.lock().unwrap().push(*summarised_messages);
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn a_hook_sees_the_summary() {
    let seen = Arc::new(Seen(Default::default()));
    struct Shared(Arc<Seen>);
    #[async_trait::async_trait]
    impl Hook for Shared {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            self.0.on_event(event).await
        }
    }
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .context_policy(policy(summarizer))
        .hook(Shared(seen.clone()))
        .build()
        .unwrap()
        .run("go", Context::with_messages(earlier(8)))
        .await
        .unwrap();

    assert_eq!(seen.0.lock().unwrap().len(), 1);
}

#[test]
fn a_policy_that_cannot_work_with_the_budget_is_refused() {
    for summary in [
        SummaryPolicy::new(300, 600),
        SummaryPolicy::new(5_000, 300),
        SummaryPolicy::new(600, 300).with_max_summary_tokens(400),
    ] {
        let policy = ContextPolicy::new(ContextBudget::below_floor(2_000, 0))
            .with_summarizer(Arc::new(MockModel::from_texts(["s"])), summary);
        let built = Agent::builder("helper", Arc::new(MockModel::from_texts(["ok"])))
            .instructions("Be brief.")
            .context_policy(policy)
            .build();
        assert!(
            matches!(built, Err(AgentBuildError::InvalidSummaryPolicy(_))),
            "{summary:?}"
        );
    }
}

#[tokio::test]
async fn a_summary_that_covers_a_cut_history_is_not_used() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let mut context = Context::with_messages(earlier(1));
    context.summary = Some(tati::runtime::Summary {
        text: "stale".into(),
        covers: 40,
        fingerprint: 0,
    });
    agent(model.clone(), summarizer)
        .run("go", context)
        .await
        .unwrap();

    assert!(
        !model.requests()[0]
            .messages
            .iter()
            .any(|m| m.content().contains("stale"))
    );
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

#[tokio::test]
async fn the_summary_is_saved_with_the_session() {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir: PathBuf =
        std::env::temp_dir().join(format!("tati-summary-{}-{n}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let id = SessionId::new("chat").unwrap();
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([summary_reply()]));
    let response = agent(model, summarizer)
        .run("go", Context::with_messages(earlier(8)))
        .await
        .unwrap();
    store.save(&id, &response.context, 0).await.unwrap();

    let loaded = store.load(&id).await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(loaded.context.summary, response.context.summary);
    assert!(loaded.context.summary.is_some());
}

#[tokio::test]
async fn a_summary_of_a_message_that_was_edited_is_not_used() {
    let model = Arc::new(MockModel::from_texts(["one", "two"]));
    let summarizer = Arc::new(MockModel::new([
        summary_reply(),
        Turn::text("Remade from the edited history."),
    ]));
    let agent = agent(model.clone(), summarizer.clone());
    let first = agent
        .run("first", Context::with_messages(earlier(8)))
        .await
        .unwrap();
    let mut context = first.context;
    // The application redacts something the summary was made from.
    context.messages[1] = Message::assistant("[redacted]");

    agent.run("second", context).await.unwrap();

    let sent = &model.requests()[1].messages;
    assert!(
        !sent
            .iter()
            .any(|m| m.content().contains("favourite colour")),
        "the old summary was sent"
    );
}

#[tokio::test]
async fn a_summary_longer_than_allowed_is_a_failure() {
    let model = Arc::new(MockModel::from_texts(["ok"]));
    let summarizer = Arc::new(MockModel::new([Turn::text("word ".repeat(2_000))]));
    let response = agent(model, summarizer)
        .run("go", Context::with_messages(earlier(8)))
        .await
        .unwrap();

    assert!(response.context.summary.is_none());
}

#[tokio::test]
async fn a_failed_summary_is_not_tried_again_in_the_same_run() {
    use serde::Deserialize;
    use tati::message::ToolCall;
    use tati::tool::{FunctionTool, ToolOutput};

    #[derive(Deserialize, schemars::JsonSchema)]
    struct NoArgs {}

    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("a", "noop", serde_json::json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("b", "noop", serde_json::json!({}))]),
        Turn::text("done"),
    ]));
    let summarizer = Arc::new(MockModel::new([
        Turn::error(ModelError::Transport("down".into())),
        Turn::error(ModelError::Transport("down".into())),
        Turn::error(ModelError::Transport("down".into())),
    ]));
    let noop = FunctionTool::new("noop", "Does nothing.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("ok"))
    });
    let agent = Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(noop)
        .context_policy(policy(summarizer.clone()))
        .build()
        .unwrap();
    agent
        .run("go", Context::with_messages(earlier(8)))
        .await
        .unwrap();

    assert_eq!(summarizer.call_count(), 1);
}
