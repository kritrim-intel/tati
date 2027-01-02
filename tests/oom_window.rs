//! Seam: `Agent::run` / `run_stream` against a stub of Ollama's own API: after an
//! out-of-memory failure the window is shrunk and the call is tried once more.

mod common;

use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;

use common::{RecordedRequest, StubReply, StubServer};
use futures_core::Stream;
use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::memory::{InMemoryStore, Memory, MemoryScope, RecallPolicy};
use tati::message::Message;
use tati::model::{Candidate, Fallback, WindowShrink};
use tati::model::{
    ChatModel, ChatRequest, FinishReason, GenerationOptions, OllamaBuilder, OllamaClient, Retry,
    Router,
};
use tati::runtime::{AgentEvent, ContextBudget, ContextPolicy};
use tati::testing::{MockModel, Turn};

fn builder(stub: &StubServer, window: u32) -> OllamaBuilder {
    OllamaClient::builder("m")
        .context_size(window)
        .base_url(stub.base_url().trim_end_matches("/v1"))
}

fn client(stub: &StubServer, window: u32) -> Arc<dyn ChatModel> {
    Arc::new(builder(stub, window).build().unwrap())
}

fn answer(text: &str) -> StubReply {
    let first = json!({"model": "m", "done": false,
                       "message": {"role": "assistant", "content": text}});
    let last = json!({"model": "m", "done": true, "done_reason": "stop",
                      "message": {"role": "assistant", "content": ""},
                      "prompt_eval_count": 10, "eval_count": 2});
    StubReply::sse_raw(vec![format!("{first}\n{last}\n").into_bytes()])
}

fn oom(text: &str) -> StubReply {
    StubReply::status(500, json!({ "error": format!("{text}: out of memory") }))
}

fn words(tokens: usize) -> String {
    "w".repeat(tokens * 4)
}

/// `turns` question/answer pairs of about `tokens` tokens each side.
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

fn policy(window: usize, reserve: usize) -> ContextPolicy {
    ContextPolicy::new(ContextBudget::new(window, reserve))
}

fn windows(requests: &[RecordedRequest]) -> Vec<u64> {
    requests
        .iter()
        .map(|r| r.body["options"]["num_ctx"].as_u64().unwrap())
        .collect()
}

fn messages(request: &RecordedRequest) -> usize {
    request.body["messages"].as_array().unwrap().len()
}

fn limit(request: &RecordedRequest) -> Option<u64> {
    request.body["options"]
        .get("num_predict")
        .and_then(Value::as_u64)
}

async fn events(agent: &Agent, context: Context) -> Vec<AgentEvent> {
    let mut stream = agent.run_stream("the task", context);
    let mut events = Vec::new();
    while let Some(event) = poll_fn(|cx| Pin::new(&mut stream).poll_next(cx)).await {
        events.push(event);
    }
    events
}

#[tokio::test]
async fn the_second_request_has_a_smaller_window_and_a_trimmed_history() {
    let stub = StubServer::start(vec![oom("first"), answer("ok")]).await;
    let agent = agent(client(&stub, 16_384), Some(policy(16_384, 1_024)));

    let response = agent.run("the task", history(20, 300)).await.unwrap();

    assert_eq!(response.text(), "ok");
    assert_eq!(response.error, None);
    let requests = stub.requests();
    assert_eq!(windows(&requests), [16_384, 8_192]);
    assert!(messages(&requests[1]) < messages(&requests[0]));
    // The history itself stays whole.
    assert_eq!(response.context.messages.len(), 42);
    // Not a second step, but two calls.
    assert_eq!(response.iterations, 1);
    assert_eq!(response.summary.model_calls, 2);
    assert_eq!(
        (response.usage.input_tokens, response.usage.output_tokens),
        (10, 2)
    );
}

#[tokio::test]
async fn the_shrink_is_one_event_with_both_windows() {
    let stub = StubServer::start(vec![oom("first"), answer("ok")]).await;
    let agent = agent(client(&stub, 16_384), None);

    let events = events(&agent, Context::new()).await;

    let shrunk: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            AgentEvent::WindowShrunk {
                iteration,
                from,
                to,
            } => Some((*iteration, *from, *to)),
            _ => None,
        })
        .collect();
    assert_eq!(shrunk, [(1, 16_384, 8_192)]);
}

#[tokio::test]
async fn a_second_failure_ends_the_run_with_the_first_error() {
    let stub = StubServer::start(vec![oom("first"), oom("second"), answer("never")]).await;
    let agent = agent(client(&stub, 16_384), Some(policy(16_384, 1_024)));

    let response = agent.run("the task", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    let error = response.error.unwrap();
    assert!(
        matches!(&error, ModelError::OutOfMemory(m) if m.contains("first")),
        "{error}"
    );
    assert_eq!(windows(&stub.requests()), [16_384, 8_192]);
}

#[tokio::test]
async fn a_window_is_never_shrunk_below_2048() {
    // 3000 is halved to the floor, not to 1500.
    let stub = StubServer::start(vec![oom("first"), answer("ok")]).await;
    let small = agent(client(&stub, 3_000), None);
    small.run("the task", Context::new()).await.unwrap();
    assert_eq!(windows(&stub.requests()), [3_000, 2_048]);

    let stub = StubServer::start(vec![oom("first"), answer("never")]).await;
    let floor = agent(client(&stub, 2_048), None);
    let response = floor.run("the task", Context::new()).await.unwrap();
    assert!(matches!(response.error, Some(ModelError::OutOfMemory(_))));
    assert_eq!(stub.requests().len(), 1);
}

#[tokio::test]
async fn a_client_that_cannot_shrink_is_not_retried() {
    let model = MockModel::new([
        Turn::error(ModelError::OutOfMemory("no room".into())),
        Turn::text("never"),
    ]);
    let agent = agent(Arc::new(model), Some(policy(16_384, 1_024)));

    let response = agent.run("the task", Context::new()).await.unwrap();

    assert!(matches!(response.error, Some(ModelError::OutOfMemory(_))));
    assert_eq!(response.summary.model_calls, 1);
}

#[tokio::test]
async fn without_a_policy_a_history_that_does_not_fit_is_not_retried() {
    let stub = StubServer::start(vec![oom("first"), answer("never")]).await;
    let agent = agent(client(&stub, 16_384), None);

    let response = agent.run("the task", history(20, 300)).await.unwrap();

    assert!(matches!(response.error, Some(ModelError::OutOfMemory(_))));
    assert_eq!(stub.requests().len(), 1);
}

#[tokio::test]
async fn without_a_policy_a_short_history_is_sent_whole() {
    let stub = StubServer::start(vec![oom("first"), answer("ok")]).await;
    let agent = agent(client(&stub, 16_384), None);

    let response = agent.run("the task", history(2, 20)).await.unwrap();

    assert_eq!(response.text(), "ok");
    let requests = stub.requests();
    assert_eq!(messages(&requests[0]), messages(&requests[1]));
}

#[tokio::test]
async fn a_reply_limit_takes_at_most_half_the_shrunk_window() {
    for policy in [None, Some(policy(16_384, 6_000))] {
        let stub = StubServer::start(vec![oom("first"), answer("ok")]).await;
        let model = builder(&stub, 16_384)
            .default_options(GenerationOptions {
                max_tokens: Some(6_000),
                ..GenerationOptions::default()
            })
            .build()
            .unwrap();

        let agent = agent(Arc::new(model), policy);
        agent.run("the task", Context::new()).await.unwrap();

        let requests = stub.requests();
        assert_eq!(limit(&requests[0]), Some(6_000));
        assert_eq!(limit(&requests[1]), Some(4_096));
    }
}

#[tokio::test]
async fn a_protected_payload_that_does_not_fit_is_not_retried() {
    let stub = StubServer::start(vec![oom("first"), answer("never")]).await;
    let agent = agent(client(&stub, 16_384), Some(policy(16_384, 1_024)));

    let response = agent.run(words(9_000), Context::new()).await.unwrap();

    assert!(matches!(response.error, Some(ModelError::OutOfMemory(_))));
    assert_eq!(stub.requests().len(), 1);
}

#[tokio::test]
async fn the_smaller_window_lasts_for_that_run_only() {
    let stub = StubServer::start(vec![oom("first"), answer("one"), answer("two")]).await;
    let agent = agent(client(&stub, 16_384), None);

    agent.run("the task", Context::new()).await.unwrap();
    agent.run("the task", Context::new()).await.unwrap();

    assert_eq!(windows(&stub.requests()), [16_384, 8_192, 16_384]);
}

#[tokio::test]
async fn wrappers_pass_the_shrink_through() {
    let stub = StubServer::start(vec![oom("first"), answer("ok")]).await;
    let wrapped: Arc<dyn ChatModel> = Arc::new(Retry::new(client(&stub, 16_384)));
    #[cfg(feature = "tracing")]
    let wrapped: Arc<dyn ChatModel> = Arc::new(tati::model::Logged::new(wrapped));
    let agent = agent(wrapped, None);

    let response = agent.run("the task", Context::new()).await.unwrap();

    assert_eq!(response.text(), "ok");
    assert_eq!(windows(&stub.requests()), [16_384, 8_192]);
}

#[tokio::test]
async fn a_router_shrinks_only_if_every_candidate_can() {
    let stub = StubServer::start(vec![]).await;
    let route = |other: Arc<dyn ChatModel>| {
        Router::builder(Fallback)
            .candidate(Candidate::new("a", client(&stub, 16_384)))
            .candidate(Candidate::new("b", other))
            .build()
            .unwrap()
    };
    let request = ChatRequest::new(vec![Message::user("hi")]);

    assert_eq!(
        route(client(&stub, 8_192)).smaller_window(&request),
        Some(WindowShrink {
            from: 8_192,
            to: 4_096
        })
    );
    assert_eq!(
        route(Arc::new(MockModel::new([]))).smaller_window(&request),
        None
    );
}

#[tokio::test]
async fn a_request_never_makes_the_window_larger() {
    let stub = StubServer::start(vec![answer("ok")]).await;
    let mut request = ChatRequest::new(vec![Message::user("hi")]);
    request.context_window = Some(1_000_000);

    let reply = client(&stub, 4_096).chat_stream(request).await;

    assert!(reply.is_ok());
    assert_eq!(windows(&stub.requests()), [4_096]);
}

#[tokio::test]
async fn later_calls_of_the_run_keep_the_window_and_do_not_shrink_again() {
    let call = json!({"model": "m", "done": false, "message": {"role": "assistant",
        "content": "", "tool_calls": [{"id": "c1",
        "function": {"name": "nothing", "arguments": {}}}]}});
    let done = json!({"model": "m", "done": true, "done_reason": "stop",
        "message": {"role": "assistant", "content": ""},
        "prompt_eval_count": 10, "eval_count": 2});
    let call = StubReply::sse_raw(vec![format!("{call}\n{done}\n").into_bytes()]);
    let stub = StubServer::start(vec![oom("first"), call, oom("later"), answer("never")]).await;
    let agent = agent(client(&stub, 16_384), None);

    let response = agent.run("the task", Context::new()).await.unwrap();

    assert!(
        matches!(&response.error, Some(ModelError::OutOfMemory(m)) if m.contains("later")),
        "{:?}",
        response.error
    );
    assert_eq!(windows(&stub.requests()), [16_384, 8_192, 8_192]);
}

#[tokio::test]
async fn an_overflow_on_the_second_try_is_not_retried_again() {
    let overflow = StubReply::status(
        400,
        json!({"error": "the input length exceeds the context length"}),
    );
    let stub = StubServer::start(vec![oom("first"), overflow, answer("never")]).await;
    let agent = agent(client(&stub, 16_384), Some(policy(16_384, 1_024)));

    let response = agent.run("the task", history(20, 300)).await.unwrap();

    assert!(
        matches!(&response.error, Some(ModelError::OutOfMemory(m)) if m.contains("first")),
        "{:?}",
        response.error
    );
    assert_eq!(stub.requests().len(), 2);
}

#[tokio::test]
async fn nothing_is_retried_once_text_has_reached_the_caller() {
    let delta = json!({"model": "m", "done": false,
                       "message": {"role": "assistant", "content": "half"}});
    let error = json!({"error": "out of memory"});
    let cut = StubReply::sse_raw(vec![format!("{delta}\n{error}\n").into_bytes()]);
    let stub = StubServer::start(vec![cut, answer("never")]).await;
    let agent = agent(client(&stub, 16_384), None);

    let response = agent.run("the task", Context::new()).await.unwrap();

    assert!(matches!(response.error, Some(ModelError::OutOfMemory(_))));
    assert_eq!(stub.requests().len(), 1);
}

#[tokio::test]
async fn without_a_policy_recalled_memory_counts_toward_the_fit() {
    let stub = StubServer::start(vec![oom("first"), answer("never")]).await;
    let store = Arc::new(InMemoryStore::new());
    for i in 0..3 {
        let fact = format!("the task {i} {}", words(950));
        store.write(&MemoryScope::new("s"), &fact).await.unwrap();
    }
    let agent = Agent::builder("helper", client(&stub, 4_096))
        .instructions("Be brief.")
        .recall(store, RecallPolicy::new("s").with_max_tokens(8_000))
        .build()
        .unwrap();

    let response = agent.run("the task", Context::new()).await.unwrap();

    assert!(matches!(response.error, Some(ModelError::OutOfMemory(_))));
    assert_eq!(stub.requests().len(), 1);
    // The memory was in the request that ran out, so the case is the one under test.
    assert!(stub.requests()[0].body.to_string().contains("wwww"));
}
