//! Exact counts and model facts from a stub server, the estimate's correction, and the count
//! step of the agent loop.

mod common;

use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use common::{StubReply, StubServer};
use serde_json::{Value, json};
use tati::agent::{Agent, AgentBuilder, Context};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{
    ChatModel, ChatRequest, ChatStream, FinishReason, ModelContext, ModelMiddleware, Next,
    OpenAiCompatClient, TokenCount,
};
use tati::runtime::{
    ContextBudget, ContextPolicy, Hook, HookError, HookEvent, HookKind, HookOutcome,
};
use tokio_util::sync::CancellationToken;

fn completion(prompt_tokens: u64) -> Value {
    json!({
        "choices": [{
            "message": {"role": "assistant", "content": "done"},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 1},
    })
}

fn llama(stub: &StubServer) -> OpenAiCompatClient {
    OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "m")
        .dialect(tati::model::LlamaServerDialect)
        .base_url(stub.base_url())
        .build()
        .unwrap()
}

fn request(chars: usize) -> ChatRequest {
    ChatRequest::new(vec![Message::user("x".repeat(chars))])
}

#[tokio::test]
async fn llama_server_counts_the_request_it_would_receive() {
    let stub = StubServer::start(vec![StubReply::json(json!({"input_tokens": 321}))]).await;
    let count = llama(&stub).count_tokens(&request(40)).await.unwrap();
    assert_eq!(count, TokenCount::Exact(321));
    let seen = stub.requests();
    assert_eq!(seen[0].path, "/v1/chat/completions/input_tokens");
    assert_eq!(seen[0].body["messages"][0]["content"], "x".repeat(40));
}

#[tokio::test]
async fn a_count_that_fails_is_an_error() {
    for reply in [
        StubReply::status(404, json!({"error": {"message": "no such path"}})),
        StubReply::json(json!({"object": "response.input_tokens"})),
    ] {
        let stub = StubServer::start(vec![reply]).await;
        assert!(llama(&stub).count_tokens(&request(40)).await.is_err());
    }
}

#[tokio::test]
async fn llama_server_facts_come_from_props() {
    let stub = StubServer::start(vec![StubReply::json(json!({
            "default_generation_settings": {"n_ctx": 8192},
            "modalities": {"vision": false},
            "chat_template_caps": {"supports_tools": true},
    }))])
    .await;
    let info = llama(&stub).model_info().await.unwrap();
    assert_eq!(stub.requests()[0].path, "/props?model=m");
    assert_eq!(info.context_window, Some(8192));
    assert_eq!(info.vision, Some(false));
    assert_eq!(info.tools, Some(true));
    assert_eq!(info.thinking, None);
}

#[tokio::test]
async fn other_servers_estimate_and_know_no_facts() {
    let stub = StubServer::start(Vec::new()).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .build()
        .unwrap();
    let count = client.count_tokens(&request(400)).await.unwrap();
    assert!(matches!(count, TokenCount::Estimated(_)));
    assert_eq!(client.model_info().await.unwrap().context_window, None);
    assert!(stub.requests().is_empty());
}

#[tokio::test]
async fn the_estimate_rises_to_what_the_server_reported() {
    let stub = StubServer::start(vec![StubReply::json(completion(2_000))]).await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .build()
        .unwrap();
    let before = client.count_tokens(&request(4_000)).await.unwrap().tokens();
    client.clone().chat(request(4_000)).await.unwrap();
    let after = client.count_tokens(&request(4_000)).await.unwrap().tokens();
    assert!(before < 2_000, "{before}");
    assert!(after.abs_diff(2_000) <= 1, "{after}");
}

/// An old turn that the estimate says fits, then a new task.
fn history() -> Context {
    let mut context = Context::new();
    context.messages = vec![
        Message::user("a".repeat(900)),
        Message::assistant("b".repeat(900)),
    ];
    context
}

fn agent(stub: &StubServer) -> Agent {
    Agent::builder("helper", Arc::new(llama(stub)) as Arc<dyn ChatModel>)
        .instructions("x")
        .context_policy(ContextPolicy::new(ContextBudget::new(700, 100)))
        .build()
        .unwrap()
}

fn sse() -> StubReply {
    StubReply::sse(vec![
        common::chunk("m", json!({"content": "done"}), None),
        common::chunk("m", json!({}), Some("stop")),
    ])
}

#[tokio::test]
async fn a_count_over_the_window_fits_the_history_again() {
    let stub = StubServer::start(vec![
        StubReply::json(json!({"input_tokens": 900})),
        StubReply::json(json!({"input_tokens": 300})),
        sse(),
    ])
    .await;
    let context = history();
    agent(&stub).run("c".repeat(200), context).await.unwrap();
    let seen = stub.requests();
    let sent = &seen.last().unwrap().body["messages"];
    assert_eq!(seen.len(), 3);
    // The oldest turn went: the instructions, the newer turn and the task are left.
    assert_eq!(sent.as_array().unwrap().len(), 3, "{sent}");
}

#[tokio::test]
async fn a_failed_count_does_not_fail_the_run() {
    let stub = StubServer::start(vec![
        StubReply::status(500, json!({"error": {"message": "busy"}})),
        sse(),
    ])
    .await;
    let context = history();
    agent(&stub).run("c".repeat(200), context).await.unwrap();
    assert_eq!(stub.requests().len(), 2);
}

#[tokio::test]
async fn a_small_request_is_not_counted() {
    let stub = StubServer::start(vec![sse()]).await;
    let context = Context::new();
    agent(&stub).run("hello", context).await.unwrap();
    assert_eq!(stub.requests().len(), 1);
}

#[tokio::test]
async fn an_unreachable_server_has_no_facts() {
    let client = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "m")
        .dialect(tati::model::LlamaServerDialect)
        .base_url("http://127.0.0.1:1/v1")
        .build()
        .unwrap();
    assert!(matches!(
        client.model_info().await,
        Err(ModelError::Transport(_))
    ));
}

struct Refuse;

#[async_trait]
impl Hook for Refuse {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        match event.kind {
            HookKind::BeforeModelCall { .. } => Err(HookError::new("not allowed")),
            _ => Ok(HookOutcome::Continue),
        }
    }
}

struct Pass;

#[async_trait]
impl ModelMiddleware for Pass {
    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        next.run(ctx.request).await
    }
}

fn builder(stub: &StubServer) -> AgentBuilder {
    Agent::builder("helper", Arc::new(llama(stub)) as Arc<dyn ChatModel>)
        .instructions("x")
        .context_policy(ContextPolicy::new(ContextBudget::new(700, 100)))
}

#[tokio::test]
async fn nothing_is_counted_before_the_hooks_allow_the_request() {
    let stub = StubServer::start(Vec::new()).await;
    let agent = builder(&stub).hook(Refuse).build().unwrap();
    let _ = agent.run("c".repeat(200), history()).await;
    assert!(stub.requests().is_empty());
}

#[tokio::test]
async fn middleware_keeps_the_count_from_the_server() {
    let stub = StubServer::start(vec![sse()]).await;
    let agent = builder(&stub).model_middleware(Pass).build().unwrap();
    agent.run("c".repeat(200), history()).await.unwrap();
    assert_eq!(stub.requests().len(), 1);
    assert_eq!(stub.requests()[0].path, "/v1/chat/completions");
}

#[tokio::test]
async fn cancelling_a_count_sends_no_model_call() {
    let slow = StubReply::json(json!({"input_tokens": 300})).delayed(Duration::from_secs(30));
    let stub = StubServer::start(vec![slow]).await;
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        stop.cancel();
    });
    let response = agent(&stub)
        .run_with_cancel("c".repeat(200), history(), cancel)
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.summary.model_calls, 0);
    assert_eq!(stub.requests().len(), 1);
}
