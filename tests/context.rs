//! Seam: `Agent::run` / `run_stream` against the stub OpenAI-compatible server, with a
//! `ContextPolicy`: the request is trimmed to the budget while the canonical history stays
//! whole, and a server-reported overflow gets bounded recovery.

mod common;

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{ChatModel, FinishReason, OpenAiCompatClient};
use tati::runtime::{ContextBudget, ContextPolicy, SlidingWindow};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

use common::{RecordedRequest, StubReply, StubServer, chunk};

fn model(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(&stub.base_url(), "m")
            .build()
            .unwrap(),
    )
}

fn sse_text(text: &str) -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": text}), None),
        chunk("m", json!({}), Some("stop")),
        json!({"model": "m", "choices": [],
               "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
    ])
}

fn sse_call(id: &str, name: &str, args: &str) -> StubReply {
    StubReply::sse(vec![
        chunk(
            "m",
            json!({"tool_calls": [{"index": 0, "id": id, "type": "function",
                                   "function": {"name": name, "arguments": args}}]}),
            None,
        ),
        chunk("m", json!({}), Some("tool_calls")),
        json!({"model": "m", "choices": [],
               "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
    ])
}

fn overflow() -> StubReply {
    StubReply::status(
        400,
        json!({"error": {"code": "context_length_exceeded",
                         "message": "This model's maximum context length is 512 tokens."}}),
    )
}

/// Message contents of a recorded request, in order.
fn contents(request: &RecordedRequest) -> Vec<String> {
    request.body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["content"].as_str().unwrap_or_default().to_owned())
        .collect()
}

fn words(tokens: usize) -> String {
    "w".repeat(tokens * 4)
}

/// An old conversation: `turns` question/answer pairs of about `tokens` tokens each.
fn history(turns: usize, tokens: usize) -> Context {
    let mut messages = Vec::new();
    for i in 0..turns {
        messages.push(Message::user(format!("q{i} {}", words(tokens))));
        messages.push(Message::assistant(format!("a{i} {}", words(tokens))));
    }
    Context::with_messages(messages)
}

fn agent(model: Arc<dyn ChatModel>, policy: Option<ContextPolicy>) -> Agent {
    let mut builder = Agent::builder("helper", model).instructions("Be brief.");
    if let Some(policy) = policy {
        builder = builder.context_policy(policy);
    }
    builder.build().unwrap()
}

#[tokio::test]
async fn the_request_is_trimmed_to_the_budget_and_canonical_history_stays_whole() {
    let stub = StubServer::start(vec![sse_text("ok")]).await;
    let context = history(6, 100); // about 1200 tokens of history
    let policy = ContextPolicy::new(ContextBudget::below_floor(500, 100));

    let response = agent(model(&stub), Some(policy))
        .run("the task", context)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    let sent = contents(&stub.requests()[0]);
    assert_eq!(sent[0], "Be brief.", "system prompt is kept");
    assert_eq!(sent.last().unwrap(), "the task", "current task is kept");
    assert!(sent.len() < 14, "old turns were dropped: {}", sent.len());
    assert!(
        sent.iter().any(|c| c.starts_with("a5 ")),
        "newest turn kept"
    );
    assert!(
        !sent.iter().any(|c| c.starts_with("q0 ")),
        "oldest turn dropped"
    );
    // 6 pairs + task + final reply: nothing was removed from the canonical history.
    assert_eq!(response.context.messages.len(), 14);
    assert!(response.context.messages[0].content().starts_with("q0 "));
}

#[tokio::test]
async fn configured_small_windows_trim_and_protect_requests() {
    for window in [4_096, 8_192] {
        let stub = StubServer::start(vec![sse_text("ok")]).await;
        let budget = ContextBudget::new(window, 512).with_protocol_overhead(128);
        assert_eq!(budget.available(), window - 512 - 128);
        let policy = ContextPolicy::new(budget);
        let response = agent(model(&stub), Some(policy))
            .run("the task", history(12, window / 4))
            .await
            .unwrap();
        assert_eq!(response.finish_reason, FinishReason::EndTurn);
        let sent = contents(&stub.requests()[0]);
        assert_eq!(sent.first().unwrap(), "Be brief.");
        assert_eq!(sent.last().unwrap(), "the task");
        assert!(sent.len() < 26);
        assert_eq!(response.context.messages.len(), 26);

        let stub = StubServer::start(vec![sse_text("never")]).await;
        let policy = ContextPolicy::new(ContextBudget::new(window, 512));
        let agent = Agent::builder("helper", model(&stub))
            .instructions(words(window))
            .context_policy(policy)
            .build()
            .unwrap();
        let response = agent.run("task", Context::new()).await.unwrap();
        assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
        assert!(matches!(
            response.error,
            Some(ModelError::ContextBudgetExceeded { available, .. }) if available == window - 512
        ));
        assert!(stub.requests().is_empty());
    }
}

#[tokio::test]
async fn without_a_policy_the_whole_history_is_sent() {
    let stub = StubServer::start(vec![sse_text("ok")]).await;
    agent(model(&stub), None)
        .run("the task", history(6, 100))
        .await
        .unwrap();
    assert_eq!(contents(&stub.requests()[0]).len(), 14);
}

#[tokio::test]
async fn a_protected_payload_over_the_budget_fails_before_any_request() {
    let stub = StubServer::start(vec![sse_text("never")]).await;
    let policy = ContextPolicy::new(ContextBudget::below_floor(200, 50));
    let agent = Agent::builder("helper", model(&stub))
        .instructions(words(300)) // the system prompt alone is about 300 tokens
        .context_policy(policy)
        .build()
        .unwrap();

    let response = agent.run("hi", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    match response.error {
        Some(ModelError::ContextBudgetExceeded {
            required,
            available,
        }) => {
            assert_eq!(available, 150);
            assert!(required > 300, "{required}");
        }
        other => panic!("unexpected {other:?}"),
    }
    assert!(stub.requests().is_empty(), "nothing was sent");
    // The task is still recorded so the caller can retry with a bigger window.
    assert_eq!(response.context.messages, vec![Message::user("hi")]);
}

/// Returns one big result.
struct Dump;

#[async_trait]
impl Tool for Dump {
    fn name(&self) -> &str {
        "dump"
    }
    fn description(&self) -> &str {
        "Dump a lot of text."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new(words(5_000)))
    }
}

#[tokio::test]
async fn an_oversized_tool_result_is_shortened_in_the_request_but_kept_in_history() {
    let stub = StubServer::start(vec![sse_call("c1", "dump", "{}"), sse_text("done")]).await;
    let policy = ContextPolicy::new(ContextBudget::below_floor(1_000, 100))
        .with_window(SlidingWindow::default().with_max_tool_result_tokens(100));
    let agent = Agent::builder("helper", model(&stub))
        .instructions("Be brief.")
        .tool(Dump)
        .context_policy(policy)
        .build()
        .unwrap();

    let response = agent.run("dump it", Context::new()).await.unwrap();

    assert_eq!(response.text(), "done");
    let second = &stub.requests()[1].body["messages"];
    let tool = second
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "tool")
        .expect("the result is still sent");
    assert_eq!(tool["tool_call_id"], "c1");
    let sent = tool["content"].as_str().unwrap();
    assert!(sent.contains("[truncated"), "{sent}");
    assert!(sent.len() < 1_000, "{}", sent.len());
    // canonical history holds the full text
    let kept = response
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap();
    assert_eq!(kept.content().len(), 20_000);
}

#[tokio::test]
async fn a_server_overflow_is_retried_with_a_smaller_request() {
    let stub = StubServer::start(vec![overflow(), sse_text("ok")]).await;
    // The estimate thinks all of it fits; the server disagrees.
    let policy = ContextPolicy::new(ContextBudget::below_floor(4_000, 100));

    let response = agent(model(&stub), Some(policy))
        .run("the task", history(6, 100))
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.text(), "ok");
    let reqs = stub.requests();
    assert_eq!(reqs.len(), 2);
    let (first, second) = (contents(&reqs[0]), contents(&reqs[1]));
    assert!(
        second.len() < first.len(),
        "{} < {}",
        second.len(),
        first.len()
    );
    assert_eq!(second.last().unwrap(), "the task");
    assert_eq!(response.iterations, 1, "the retry is not a new iteration");
    assert_eq!(response.context.messages.len(), 14, "history stays whole");
}

#[tokio::test]
async fn an_overflow_that_cannot_shrink_the_request_ends_the_run_without_retrying() {
    let stub = StubServer::start(vec![overflow(), sse_text("never")]).await;
    let policy = ContextPolicy::new(ContextBudget::below_floor(4_000, 100));

    let response = agent(model(&stub), Some(policy))
        .run("the task", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    assert!(
        matches!(response.error, Some(ModelError::ContextOverflow(_))),
        "{:?}",
        response.error
    );
    assert_eq!(stub.requests().len(), 1, "no pointless retry");
}

#[tokio::test]
async fn overflow_recovery_is_bounded() {
    let stub = StubServer::start(vec![overflow(), overflow(), overflow(), sse_text("never")]).await;
    let policy =
        ContextPolicy::new(ContextBudget::below_floor(4_000, 100)).with_max_overflow_retries(2);

    let response = agent(model(&stub), Some(policy))
        .run("the task", history(20, 100))
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    assert_eq!(stub.requests().len(), 3, "the call plus two retries");
}

#[tokio::test]
async fn an_overflow_without_a_policy_is_a_plain_error() {
    let stub = StubServer::start(vec![overflow(), sse_text("never")]).await;
    let response = agent(model(&stub), None)
        .run("the task", history(2, 10))
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(stub.requests().len(), 1);
}

/// A tool whose schema alone is big.
struct Heavy;

#[async_trait]
impl Tool for Heavy {
    fn name(&self) -> &str {
        "heavy"
    }
    fn description(&self) -> &str {
        "A tool with a long description."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {"q": {"type": "string",
               "description": words(600)}}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("ok"))
    }
}

#[tokio::test]
async fn oversized_tool_schema_fails_preflight_for_small_windows() {
    for window in [4_096, 8_192] {
        let stub = StubServer::start(vec![sse_text("never")]).await;
        let policy = ContextPolicy::new(ContextBudget::new(window, window - 200));
        let agent = Agent::builder("helper", model(&stub))
            .instructions("Be brief.")
            .tool(Heavy)
            .context_policy(policy)
            .build()
            .unwrap();
        let response = agent.run("task", Context::new()).await.unwrap();
        assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
        assert!(matches!(
            response.error,
            Some(ModelError::ContextBudgetExceeded { available: 200, .. })
        ));
        assert!(stub.requests().is_empty());
    }
}

async fn sent_len(builder: tati::agent::AgentBuilder, stub: &StubServer) -> usize {
    builder
        .build()
        .unwrap()
        .run("the task", history(6, 100))
        .await
        .unwrap();
    contents(&stub.requests()[0]).len()
}

#[tokio::test]
async fn tool_schemas_and_protocol_overhead_count_against_the_budget() {
    let policy = || ContextPolicy::new(ContextBudget::new(4_096, 2_596));
    let base = |stub: &StubServer| Agent::builder("helper", model(stub)).instructions("Be brief.");

    let stub = StubServer::start(vec![sse_text("ok")]).await;
    let plain = sent_len(base(&stub).context_policy(policy()), &stub).await;

    let stub = StubServer::start(vec![sse_text("ok")]).await;
    let with_tool = sent_len(base(&stub).tool(Heavy).context_policy(policy()), &stub).await;

    let stub = StubServer::start(vec![sse_text("ok")]).await;
    let overhead = ContextBudget::new(4_096, 2_596).with_protocol_overhead(600);
    let with_overhead = sent_len(
        base(&stub).context_policy(ContextPolicy::new(overhead)),
        &stub,
    )
    .await;

    assert!(with_tool < plain, "{with_tool} < {plain}");
    assert!(with_overhead < plain, "{with_overhead} < {plain}");
}

#[tokio::test]
async fn trimming_is_announced_with_an_event() {
    use tati::agent::AgentEvent;
    let stub = StubServer::start(vec![sse_text("ok")]).await;
    let policy = ContextPolicy::new(ContextBudget::below_floor(500, 100));
    let agent = agent(model(&stub), Some(policy));

    let mut stream = agent.run_stream("the task", history(6, 100));
    let mut trimmed = None;
    while let Some(event) = stream.next().await {
        if let AgentEvent::ContextTrimmed {
            iteration,
            dropped_messages,
            shortened_results,
        } = event
        {
            trimmed = Some((iteration, dropped_messages, shortened_results));
        }
    }
    let (iteration, dropped, shortened) = trimmed.expect("a trim event");
    assert_eq!((iteration, shortened), (1, 0));
    assert!(dropped > 0);
}

#[test]
fn a_budget_with_nothing_available_is_refused_at_build_time() {
    use tati::agent::AgentBuildError;
    let stub_url = "http://127.0.0.1:1/v1";
    let model: Arc<dyn ChatModel> =
        Arc::new(OpenAiCompatClient::builder(stub_url, "m").build().unwrap());
    let err = Agent::builder("helper", model)
        .instructions("x")
        .context_policy(ContextPolicy::new(ContextBudget::below_floor(100, 100)))
        .build()
        .err()
        .unwrap();
    assert_eq!(err, AgentBuildError::EmptyContextBudget);
}

#[tokio::test]
async fn recovery_can_shrink_all_the_way_to_the_protected_payload() {
    let stub = StubServer::start(vec![overflow(), sse_text("ok")]).await;
    // The system prompt and the task are about 300 tokens; the optional history is about 100,
    // so three quarters of the refused request is below the protected payload.
    let policy = ContextPolicy::new(ContextBudget::below_floor(4_000, 100));
    let agent = Agent::builder("helper", model(&stub))
        .instructions(words(300))
        .context_policy(policy)
        .build()
        .unwrap();

    let response = agent.run("the task", history(1, 50)).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    let reqs = stub.requests();
    assert_eq!(reqs.len(), 2);
    assert_eq!(contents(&reqs[0]).len(), 4);
    let second = contents(&reqs[1]);
    assert_eq!(second.len(), 2, "system prompt and task only: {second:?}");
    assert_eq!(second[1], "the task");
}

#[tokio::test]
async fn an_overflow_after_streamed_output_is_not_retried() {
    use tati::error::ModelError;
    use tati::testing::{MockModel, Turn};
    let mock = Arc::new(MockModel::new([
        Turn::text("partial answer")
            .fail_mid_stream(ModelError::ContextOverflow("too long".into())),
        Turn::text("replacement"),
    ]));
    let model: Arc<dyn ChatModel> = mock.clone();
    let policy = ContextPolicy::new(ContextBudget::below_floor(4_000, 100));

    let response = agent(model, Some(policy))
        .run("the task", history(6, 100))
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    assert!(matches!(
        response.error,
        Some(ModelError::ContextOverflow(_))
    ));
    assert_eq!(mock.call_count(), 1, "partial and replacement never mix");
}

/// Opt-in live check: set `TATI_LIVE_LLAMA_SERVER_MODEL` (and optionally
/// `TATI_LIVE_LLAMA_SERVER_URL`) and `TATI_CTX` to the context size the server runs with.
/// A history several times larger than the window must still get an answer.
#[tokio::test]
async fn live_context_window() {
    let Some(name) = std::env::var("TATI_LIVE_LLAMA_SERVER_MODEL")
        .ok()
        .filter(|m| !m.is_empty())
    else {
        return;
    };
    let Some(window) = std::env::var("TATI_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
    else {
        return;
    };
    common::assert_only_live_backend("TATI_LIVE_LLAMA_SERVER_MODEL");
    let mut builder = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, &name)
        .dialect(tati::model::LlamaServerDialect);
    if let Ok(url) = std::env::var("TATI_LIVE_LLAMA_SERVER_URL")
        && !url.is_empty()
    {
        builder = builder.base_url(url);
    }
    let model: Arc<dyn ChatModel> = Arc::new(
        builder
            .timeout(std::time::Duration::from_secs(180))
            .build()
            .unwrap(),
    );
    let policy = ContextPolicy::new(ContextBudget::new(window, window / 4));
    let turns = (window * 4 / 100).max(4); // far more than fits
    let response = agent(model, Some(policy))
        .run("Reply with the single word: ready.", history(turns, 25))
        .await
        .unwrap();
    assert_eq!(
        response.finish_reason,
        FinishReason::EndTurn,
        "{:?}",
        response.error
    );
    assert_eq!(response.context.messages.len(), turns * 2 + 2);
}

#[test]
fn configurable_windows_require_a_nonempty_budget() {
    use tati::agent::AgentBuildError;
    let model: Arc<dyn ChatModel> = Arc::new(
        OpenAiCompatClient::builder("http://127.0.0.1:1/v1", "m")
            .build()
            .unwrap(),
    );
    let build = |budget: ContextBudget| {
        Agent::builder("helper", model.clone())
            .instructions("x")
            .context_policy(ContextPolicy::new(budget))
            .build()
            .err()
    };
    for window in [4_096, 8_192, 16_384, 32_768, 65_536] {
        assert_eq!(build(ContextBudget::new(window, 512)), None);
    }
    assert_eq!(build(ContextBudget::below_floor(4_096, 512)), None);
    assert_eq!(
        build(ContextBudget::new(0, 0)),
        Some(AgentBuildError::EmptyContextBudget)
    );
    assert_eq!(
        build(ContextBudget::new(4_096, 4_096)),
        Some(AgentBuildError::EmptyContextBudget)
    );
    assert_eq!(
        build(ContextBudget::new(4_096, 4_000).with_protocol_overhead(96)),
        Some(AgentBuildError::EmptyContextBudget)
    );
    assert_eq!(ContextBudget::default().context_window(), 32_768);
}

#[test]
fn the_default_policy_is_the_32k_small_model_setup() {
    let policy = ContextPolicy::default();
    assert_eq!(policy.budget(), &ContextBudget::default());
    assert_eq!(policy.budget().context_window(), 32_768);
    let stub_url = "http://127.0.0.1:1/v1";
    let model: Arc<dyn ChatModel> =
        Arc::new(OpenAiCompatClient::builder(stub_url, "m").build().unwrap());
    assert!(
        Agent::builder("helper", model)
            .instructions("x")
            .context_policy(ContextPolicy::default())
            .build()
            .is_ok()
    );
}
