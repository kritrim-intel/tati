//! Seam: `Agent::run` on a parent agent whose tool is `child.as_tool(..)`, with `MockModel`
//! children, recording hooks and a shared `ConcurrencyLimit`. Asserts what the child model
//! was sent, what the parent's history and usage hold, and the hook events' parent links.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, AgentTool, Context};
use tati::error::ModelError;
use tati::message::{Message, ToolCall, Usage};
use tati::model::{
    ChatModel, ChatRequest, ChatResponse, ConcurrencyLimit, FinishReason, Retry, RetryPolicy,
};
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
use tati::testing::{MockModel, Turn};
use tati::tool::{Tool, ToolContext};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

fn used(input: u64, output: u64) -> Usage {
    Usage {
        input_tokens: input,
        output_tokens: output,
        ..Usage::default()
    }
}

fn delegate(id: &str, tool: &str, task: &str) -> ToolCall {
    ToolCall::new(id, tool, json!({ "task": task }))
}

fn child(model: Arc<dyn ChatModel>) -> Agent {
    Agent::builder("researcher", model)
        .instructions("You are a researcher.")
        .build()
        .unwrap()
}

fn parent_with(model: Arc<dyn ChatModel>, tool: AgentTool) -> Agent {
    Agent::builder("lead", model)
        .instructions("You lead.")
        .tool(tool)
        .build()
        .unwrap()
}

fn tool_results(messages: &[Message]) -> Vec<(String, String, bool)> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool {
                call_id,
                content,
                is_error,
                ..
            } => Some((call_id.clone(), content.clone(), *is_error)),
            _ => None,
        })
        .collect()
}

fn user_texts(request: &ChatRequest) -> Vec<String> {
    request
        .messages
        .iter()
        .filter(|m| matches!(m, Message::User { .. }))
        .map(|m| m.content().to_owned())
        .collect()
}

/// Answers `echo: <last user text>` after a short pause, recording every request.
struct Echo {
    requests: Mutex<Vec<ChatRequest>>,
}

#[async_trait]
impl ChatModel for Echo {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let task = user_texts(&request).pop().unwrap_or_default();
        self.requests.lock().unwrap().push(request);
        tokio::time::sleep(Duration::from_millis(20)).await;
        Ok(ChatResponse {
            message: Message::assistant(format!("echo: {task}")),
            usage: Usage::default(),
            model: "echo".into(),
            finish_reason: FinishReason::EndTurn,
            timing: None,
        })
    }
}

// ---------------------------------------------------------------- the tool itself

#[tokio::test]
async fn the_tool_has_one_required_task_argument() {
    let tool = child(Arc::new(MockModel::from_texts(["x"]))).as_tool("research", "Look things up.");

    assert_eq!(tool.name(), "research");
    assert_eq!(tool.description(), "Look things up.");
    let spec = tool.spec();
    let props = spec.parameters["properties"].as_object().unwrap();
    assert_eq!(props.len(), 1);
    assert_eq!(props["task"]["type"], "string");
    assert_eq!(spec.parameters["required"], json!(["task"]));
    assert_eq!(spec.parameters["additionalProperties"], json!(false));
}

#[tokio::test]
async fn a_delegated_task_returns_the_childs_final_text_to_the_parent() {
    let child_model = Arc::new(MockModel::from_texts(["Paris is the capital."]));
    let tool = child(child_model.clone()).as_tool("research", "Look things up.");
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "capital of France?")]),
        Turn::text("It is Paris."),
    ]));
    let parent = parent_with(parent_model.clone(), tool);

    let response = parent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "It is Paris.");
    assert_eq!(
        tool_results(&response.context.messages),
        [("c1".into(), "Paris is the capital.".into(), false)]
    );
    // The child saw its own instructions and only the delegated task, never the parent's.
    let request = &child_model.requests()[0];
    assert_eq!(
        request.messages[0],
        Message::system("You are a researcher.")
    );
    assert_eq!(user_texts(request), ["capital of France?"]);
    assert_eq!(request.messages.len(), 2);
}

#[tokio::test]
async fn concurrent_calls_keep_isolated_histories() {
    let echo = Arc::new(Echo {
        requests: Mutex::new(Vec::new()),
    });
    let tool = child(echo.clone()).as_tool("research", "Look things up.");
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            delegate("c1", "research", "alpha"),
            delegate("c2", "research", "beta"),
            delegate("c3", "research", "gamma"),
        ]),
        Turn::text("done"),
    ]));
    let parent = parent_with(parent_model, tool);

    let response = parent.run("go", Context::new()).await.unwrap();

    assert_eq!(
        tool_results(&response.context.messages),
        [
            ("c1".into(), "echo: alpha".into(), false),
            ("c2".into(), "echo: beta".into(), false),
            ("c3".into(), "echo: gamma".into(), false),
        ]
    );
    let mut seen: Vec<Vec<String>> = echo
        .requests
        .lock()
        .unwrap()
        .iter()
        .map(user_texts)
        .collect();
    seen.sort();
    assert_eq!(seen, [["alpha"], ["beta"], ["gamma"]]);
}

#[tokio::test]
async fn each_call_starts_fresh_even_for_the_same_tool_twice() {
    let model = Arc::new(MockModel::from_texts(["one", "two"]));
    let tool = child(model.clone()).as_tool("research", "Look things up.");
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "first")]),
        Turn::tool_calls(vec![delegate("c2", "research", "second")]),
        Turn::text("done"),
    ]));

    parent_with(parent_model, tool)
        .run("go", Context::new())
        .await
        .unwrap();

    let requests = model.requests();
    assert_eq!(user_texts(&requests[0]), ["first"]);
    assert_eq!(user_texts(&requests[1]), ["second"]);
}

#[tokio::test]
async fn a_long_result_is_capped_with_a_note_inside_the_ceiling() {
    let model = Arc::new(MockModel::from_texts(["abcdefghij".repeat(30)]));
    let tool = child(model)
        .as_tool("research", "Look things up.")
        .max_result_chars(100);
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "go")]),
        Turn::text("done"),
    ]));

    let response = parent_with(parent_model, tool)
        .run("go", Context::new())
        .await
        .unwrap();

    let (_, content, is_error) = tool_results(&response.context.messages).remove(0);
    assert!(!is_error);
    assert!(content.starts_with("abcdefghij"), "{content}");
    assert!(content.contains("more characters omitted"), "{content}");
    assert!(
        content.chars().count() <= 100,
        "{}",
        content.chars().count()
    );
}

#[tokio::test]
async fn a_long_error_is_bounded_too() {
    let child_model = Arc::new(MockModel::new([Turn::error(ModelError::Transport(
        "é".repeat(2_000),
    ))]));
    let out = child(child_model)
        .as_tool("research", "x")
        .max_result_chars(120)
        .call(json!({"task": "go"}), &ToolContext::default())
        .await
        .unwrap();

    assert!(out.is_error);
    assert!(
        out.content.chars().count() <= 120,
        "{}",
        out.content.chars().count()
    );
}

struct Noop;

#[async_trait]
impl Tool for Noop {
    fn name(&self) -> &str {
        "noop"
    }
    fn description(&self) -> &str {
        "x"
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Result<tati::tool::ToolOutput, tati::tool::ToolError> {
        Ok(tati::tool::ToolOutput::new("ok"))
    }
}

#[tokio::test]
async fn an_iteration_limited_child_keeps_its_text_in_a_labelled_error() {
    let child_agent = Agent::builder(
        "looper",
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new("k1", "noop", json!({}))]),
            Turn::text("Best answer so far: 42."),
        ])),
    )
    .instructions("x")
    .max_iterations(2)
    .finalize_on_exhaustion(true)
    .tool(Noop)
    .build()
    .unwrap();

    let out = child_agent
        .as_tool("loop", "x")
        .call(json!({"task": "go"}), &ToolContext::default())
        .await
        .unwrap();

    assert!(out.is_error);
    assert!(out.content.contains("iteration limit"), "{}", out.content);
    assert!(out.content.contains("incomplete"), "{}", out.content);
    assert!(
        out.content.contains("Best answer so far: 42."),
        "{}",
        out.content
    );
}

#[tokio::test]
async fn a_token_limited_child_keeps_its_partial_text_in_a_labelled_error() {
    let model = Arc::new(MockModel::new([
        Turn::text("The answer begins").with_finish_reason(FinishReason::MaxTokens)
    ]));
    let out = child(model)
        .as_tool("research", "x")
        .call(json!({"task": "go"}), &ToolContext::default())
        .await
        .unwrap();

    assert!(out.is_error);
    assert!(out.content.contains("incomplete"), "{}", out.content);
    assert!(out.content.contains("The answer begins"), "{}", out.content);
}

#[tokio::test]
async fn the_cap_cuts_at_a_character_boundary() {
    let model = Arc::new(MockModel::from_texts(["তাঁতি weaver"]));
    let tool = child(model).as_tool("research", "x").max_result_chars(3);
    let out = tool
        .call(json!({"task": "go"}), &ToolContext::default())
        .await
        .unwrap();

    assert!(out.content.starts_with("তাঁ"), "{}", out.content);
    assert!(!out.is_error);
}

#[tokio::test]
async fn an_empty_answer_is_a_visible_failure() {
    let tool = child(Arc::new(MockModel::from_texts(["", ""]))).as_tool("research", "x");
    let out = tool
        .call(json!({"task": "go"}), &ToolContext::default())
        .await
        .unwrap();

    assert!(out.is_error);
    assert!(out.content.contains("empty reply"), "{}", out.content);
}

// ---------------------------------------------------------------- failure is data

#[tokio::test]
async fn a_failing_child_gives_the_parent_a_paired_error_result_and_the_run_continues() {
    let child_model = Arc::new(MockModel::new([Turn::error(ModelError::Transport(
        "connection refused".into(),
    ))]));
    let tool = child(child_model).as_tool("research", "Look things up.");
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "go")]),
        Turn::text("The researcher failed."),
    ]));
    let parent = parent_with(parent_model.clone(), tool);

    let response = parent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "The researcher failed.");
    let results = tool_results(&response.context.messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "c1");
    assert!(results[0].2, "must be an error result");
    assert!(results[0].1.starts_with("Error:"), "{}", results[0].1);
    assert!(results[0].1.contains("researcher"), "{}", results[0].1);
    assert!(
        results[0].1.contains("connection refused"),
        "{}",
        results[0].1
    );
}

#[tokio::test]
async fn a_child_that_does_not_finish_is_an_error_not_an_answer() {
    // The child keeps asking for a tool it cannot run until its iteration limit.
    let looping =
        (0..2).map(|i| Turn::tool_calls(vec![ToolCall::new(format!("k{i}"), "nope", json!({}))]));
    let child_agent = Agent::builder("looper", Arc::new(MockModel::new(looping)))
        .instructions("x")
        .max_iterations(2)
        .build()
        .unwrap();
    let out = child_agent
        .as_tool("loop", "x")
        .call(json!({"task": "go"}), &ToolContext::default())
        .await
        .unwrap();

    assert!(out.is_error, "{}", out.content);
    assert!(out.content.contains("iteration"), "{}", out.content);
}

#[tokio::test]
async fn a_blank_task_is_an_error_result() {
    let child_model = Arc::new(MockModel::from_texts(["never"]));
    let tool = child(child_model.clone()).as_tool("research", "x");

    for args in [json!({"task": "   "}), json!({}), json!({"task": 3})] {
        let out = tool.call(args, &ToolContext::default()).await.unwrap();
        assert!(out.is_error, "{}", out.content);
    }
    assert_eq!(child_model.call_count(), 0);
}

// ---------------------------------------------------------------- cancellation

struct DropGuard(Arc<AtomicUsize>);
impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A model whose call never finishes; tells when it started and when it was dropped.
struct Stuck {
    started: Arc<Notify>,
    dropped: Arc<AtomicUsize>,
}

#[async_trait]
impl ChatModel for Stuck {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let _guard = DropGuard(self.dropped.clone());
        self.started.notify_one();
        std::future::pending::<()>().await;
        Err(ModelError::Transport("unreachable".into()))
    }
}

#[tokio::test]
async fn cancelling_the_parent_reaches_the_running_child() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicUsize::new(0));
    let tool = child(Arc::new(Stuck {
        started: started.clone(),
        dropped: dropped.clone(),
    }))
    .as_tool("research", "x");
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "go")]),
        Turn::text("never"),
    ]));
    let parent = parent_with(parent_model, tool);
    let cancel = CancellationToken::new();

    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { parent.run_with_cancel("go", Context::new(), cancel).await }
    });
    started.notified().await;
    cancel.cancel();
    let response = tokio::time::timeout(Duration::from_secs(5), run)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(dropped.load(Ordering::SeqCst), 1, "child call was dropped");
    let results = tool_results(&response.context.messages);
    assert_eq!(results.len(), 1);
    assert!(results[0].2);
}

#[tokio::test]
async fn a_cancelled_token_ends_the_child_run_and_reports_an_error() {
    let log = Arc::new(Mutex::new(Vec::new()));
    let child_agent = Agent::builder("researcher", Arc::new(MockModel::from_texts(["late"])))
        .instructions("x")
        .hook(Collect(log.clone()))
        .build()
        .unwrap();
    let token = CancellationToken::new();
    token.cancel();
    let ctx = ToolContext::new("c1", token);

    let out = child_agent
        .as_tool("research", "x")
        .call(json!({"task": "go"}), &ctx)
        .await
        .unwrap();

    assert!(out.is_error);
    assert!(out.content.contains("cancelled"), "{}", out.content);
    let ended = log.lock().unwrap().iter().any(|e| {
        matches!(
            &e.kind,
            HookKind::RunEnd { finish_reason, .. } if *finish_reason == FinishReason::Cancelled
        )
    });
    assert!(ended, "the child run saw its own cancellation");
}

// ---------------------------------------------------------------- usage

#[tokio::test]
async fn child_usage_is_counted_in_the_parent_exactly_once() {
    let child_model = Arc::new(MockModel::new(
        [Turn::text("answer").with_usage(used(5, 1))],
    ));
    let tool = child(child_model).as_tool("research", "x");
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "go")]).with_usage(used(100, 10)),
        Turn::text("done").with_usage(used(200, 20)),
    ]));

    let response = parent_with(parent_model, tool)
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.usage, used(305, 31));
    assert_eq!(response.context.usage, used(305, 31));
}

#[tokio::test]
async fn usage_of_concurrent_children_and_grandchildren_is_summed_once() {
    // lead -> two parallel "middle" calls; each middle delegates once to "leaf".
    let leaf_a = child(Arc::new(MockModel::new([
        Turn::text("a").with_usage(used(1, 1))
    ])));
    let leaf_b = child(Arc::new(MockModel::new([
        Turn::text("b").with_usage(used(2, 2))
    ])));
    let mid = |leaf: Agent, id: &str, usage: (u64, u64)| {
        Agent::builder(
            "middle",
            Arc::new(MockModel::new([
                Turn::tool_calls(vec![delegate(id, "leaf", "x")])
                    .with_usage(used(usage.0, usage.0)),
                Turn::text("m").with_usage(used(usage.1, usage.1)),
            ])),
        )
        .instructions("x")
        .tool(leaf.as_tool("leaf", "x"))
        .build()
        .unwrap()
    };
    // Two different middle agents behind two tool names keep each script deterministic.
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            delegate("p1", "mid_a", "x"),
            delegate("p2", "mid_b", "x"),
        ])
        .with_usage(used(1000, 0)),
        Turn::text("done").with_usage(used(2000, 0)),
    ]));
    let parent = Agent::builder("lead", parent_model)
        .instructions("x")
        .tool(mid(leaf_a, "m1", (10, 20)).as_tool("mid_a", "x"))
        .tool(mid(leaf_b, "m2", (30, 40)).as_tool("mid_b", "x"))
        .build()
        .unwrap();

    let response = parent.run("go", Context::new()).await.unwrap();

    // lead 3000 in. mid_a: 10+10 in/out then 20+20; leaf_a 1+1. mid_b: 30+30, 40+40; leaf_b 2+2.
    let input = 3000 + 10 + 20 + 1 + 30 + 40 + 2;
    let output = (10 + 20 + 1) + (30 + 40 + 2);
    assert_eq!(response.usage, used(input, output));
    assert_eq!(response.context.usage, used(input, output));
}

// ---------------------------------------------------------------- hooks

struct Collect(Arc<Mutex<Vec<HookEvent>>>);

#[async_trait]
impl Hook for Collect {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        self.0.lock().unwrap().push(event.clone());
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn child_hook_events_link_to_the_parent_run_and_call() {
    let parent_log = Arc::new(Mutex::new(Vec::new()));
    let child_log = Arc::new(Mutex::new(Vec::new()));
    let child_agent = Agent::builder("researcher", Arc::new(MockModel::from_texts(["a1", "a2"])))
        .instructions("x")
        .hook(Collect(child_log.clone()))
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            delegate("dup", "research", "one"),
            delegate("dup", "research", "two"),
        ]),
        Turn::text("done"),
    ]));
    let parent = Agent::builder("lead", parent_model)
        .instructions("x")
        .tool(child_agent.as_tool("research", "x"))
        .hook(Collect(parent_log.clone()))
        .build()
        .unwrap();

    parent.run("go", Context::new()).await.unwrap();

    let parent_events = parent_log.lock().unwrap().clone();
    assert!(parent_events.iter().all(|e| e.parent.is_none()));
    let parent_run = parent_events[0].run_id;

    let child_events = child_log.lock().unwrap().clone();
    let starts: Vec<_> = child_events
        .iter()
        .filter(|e| matches!(e.kind, HookKind::RunStart { .. }))
        .collect();
    assert_eq!(starts.len(), 2);
    let mut links = Vec::new();
    for event in &child_events {
        let link = event.parent.as_ref().expect("every child event is linked");
        assert_eq!(link.run_id, parent_run);
        assert_eq!(link.agent, "lead");
        assert_ne!(event.run_id, parent_run);
        if matches!(event.kind, HookKind::RunStart { .. }) {
            links.push((link.position, link.call_id.clone()));
        }
    }
    links.sort();
    // The reply repeated an id, so the second call was given its own.
    assert_eq!(links, [(0, "dup".to_owned()), (1, "dup-2".to_owned())]);
}

// ---------------------------------------------------------------- shared endpoint

fn limited(model: Arc<dyn ChatModel>, limit: &ConcurrencyLimit) -> Arc<dyn ChatModel> {
    Arc::new(
        Retry::builder(model)
            .policy(RetryPolicy::default())
            .limit(limit.clone())
            .build()
            .unwrap(),
    )
}

#[tokio::test]
async fn a_one_permit_endpoint_shared_by_parent_and_child_does_not_deadlock() {
    let limit = ConcurrencyLimit::new(1);
    let child_model = limited(Arc::new(MockModel::from_texts(["child answer"])), &limit);
    let tool = child(child_model).as_tool("research", "x");
    let parent_model = limited(
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![delegate("c1", "research", "go")]),
            Turn::text("done"),
        ])),
        &limit,
    );
    let parent = parent_with(parent_model, tool);

    let response = tokio::time::timeout(Duration::from_secs(5), parent.run("go", Context::new()))
        .await
        .expect("delegation must not deadlock on the shared permit")
        .unwrap();

    assert_eq!(response.text(), "done");
    assert_eq!(
        tool_results(&response.context.messages),
        [("c1".into(), "child answer".into(), false)]
    );
    assert_eq!(limit.available(), 1, "every permit is back");
}

#[tokio::test]
async fn parallel_children_queue_on_a_one_permit_endpoint_and_all_finish() {
    let limit = ConcurrencyLimit::new(1);
    let echo = Arc::new(Echo {
        requests: Mutex::new(Vec::new()),
    });
    let tool = child(limited(echo, &limit)).as_tool("research", "x");
    let parent_model = limited(
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![
                delegate("c1", "research", "a"),
                delegate("c2", "research", "b"),
            ]),
            Turn::text("done"),
        ])),
        &limit,
    );

    let response = tokio::time::timeout(
        Duration::from_secs(5),
        parent_with(parent_model, tool).run("go", Context::new()),
    )
    .await
    .unwrap()
    .unwrap();

    assert_eq!(tool_results(&response.context.messages).len(), 2);
    assert_eq!(limit.available(), 1);
}

/// A tool that reports it started and never finishes.
struct Hangs(Arc<Notify>);

#[async_trait]
impl Tool for Hangs {
    fn name(&self) -> &str {
        "hang"
    }
    fn description(&self) -> &str {
        "hangs"
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Result<tati::tool::ToolOutput, tati::tool::ToolError> {
        self.0.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn an_aborted_child_keeps_the_usage_it_already_spent() {
    let started = Arc::new(Notify::new());
    let child_agent = Agent::builder(
        "researcher",
        Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
            "k1",
            "hang",
            json!({}),
        )])
        .with_usage(used(7, 3))])),
    )
    .instructions("x")
    .tool(Hangs(started.clone()))
    .build()
    .unwrap();
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "go")]).with_usage(used(100, 10)),
        Turn::text("never"),
    ]));
    let parent = parent_with(parent_model, child_agent.as_tool("research", "x"));
    let cancel = CancellationToken::new();

    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { parent.run_with_cancel("go", Context::new(), cancel).await }
    });
    started.notified().await;
    cancel.cancel();
    let response = run.await.unwrap().unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.usage, used(107, 13));
    assert_eq!(response.context.usage, used(107, 13));
}

// ---------------------------------------------------------------- review fixes

/// Fails a hook-fault run end for agents it is registered on.
struct FailOn(fn(&HookKind) -> bool);

#[async_trait]
impl Hook for FailOn {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if (self.0)(&event.kind) {
            return Err(HookError::new("boom"));
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn usage_survives_cancelling_after_a_grandchild_finished() {
    let started = Arc::new(Notify::new());
    let leaf = child(Arc::new(MockModel::new([
        Turn::text("leaf").with_usage(used(1, 1))
    ])));
    let middle = Agent::builder(
        "middle",
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![delegate("m1", "leaf", "x")]).with_usage(used(10, 10)),
            Turn::tool_calls(vec![ToolCall::new("m2", "hang", json!({}))]).with_usage(used(20, 20)),
        ])),
    )
    .instructions("x")
    .tool(leaf.as_tool("leaf", "x"))
    .tool(Hangs(started.clone()))
    .build()
    .unwrap();
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "mid", "go")]).with_usage(used(100, 100)),
        Turn::text("never"),
    ]));
    let parent = parent_with(parent_model, middle.as_tool("mid", "x"));
    let cancel = CancellationToken::new();

    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { parent.run_with_cancel("go", Context::new(), cancel).await }
    });
    started.notified().await;
    cancel.cancel();
    let response = run.await.unwrap().unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(response.usage, used(131, 131));
    assert_eq!(response.context.usage, used(131, 131));
}

#[tokio::test]
async fn usage_survives_a_hook_failing_inside_the_child() {
    for fail in [
        (|k: &HookKind| matches!(k, HookKind::RunEnd { .. })) as fn(&HookKind) -> bool,
        |k: &HookKind| {
            matches!(
                k,
                HookKind::AfterModelCall {
                    message: Some(_),
                    ..
                }
            )
        },
    ] {
        let leaf = child(Arc::new(MockModel::new([
            Turn::text("leaf").with_usage(used(1, 1))
        ])));
        let middle = Agent::builder(
            "middle",
            Arc::new(MockModel::new([
                Turn::tool_calls(vec![delegate("m1", "leaf", "x")]).with_usage(used(10, 10)),
                Turn::text("m").with_usage(used(20, 20)),
            ])),
        )
        .instructions("x")
        .tool(leaf.as_tool("leaf", "x"))
        .hook(FailOn(fail))
        .build()
        .unwrap();
        let parent_model = Arc::new(MockModel::new([
            Turn::tool_calls(vec![delegate("c1", "mid", "go")]).with_usage(used(100, 100)),
            Turn::text("done").with_usage(used(200, 200)),
        ]));

        let response = parent_with(parent_model, middle.as_tool("mid", "x"))
            .run("go", Context::new())
            .await
            .unwrap();

        let (_, content, is_error) = tool_results(&response.context.messages).remove(0);
        assert!(is_error, "{content}");
        // Whatever the middle agent had received before the hook failed is counted.
        assert!(
            response.usage.input_tokens >= 300 + 10,
            "{:?}",
            response.usage
        );
        assert_eq!(response.context.usage, response.usage);
    }
}

/// Blocks its thread (not an await point) for a while.
struct Blocking(std::sync::mpsc::Sender<()>);

#[async_trait]
impl Tool for Blocking {
    fn name(&self) -> &str {
        "block"
    }
    fn description(&self) -> &str {
        "x"
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Result<tati::tool::ToolOutput, tati::tool::ToolError> {
        let _ = self.0.send(());
        std::thread::sleep(Duration::from_millis(1_500));
        Ok(tati::tool::ToolOutput::new("late"))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn immediate_cancel_does_not_wait_for_a_tool_blocked_in_sync_code() {
    let (tx, rx) = std::sync::mpsc::channel();
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("b1", "block", json!({}))]),
        Turn::text("never"),
    ]));
    let agent = Agent::builder("lead", model)
        .instructions("x")
        .tool(Blocking(tx))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { agent.run_with_cancel("go", Context::new(), cancel).await }
    });
    tokio::task::spawn_blocking(move || rx.recv())
        .await
        .unwrap()
        .unwrap();
    let began = std::time::Instant::now();
    cancel.cancel();
    let response = run.await.unwrap().unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert!(
        began.elapsed() < Duration::from_millis(700),
        "waited {:?}",
        began.elapsed()
    );
}

#[tokio::test]
async fn parent_links_differ_across_consecutive_turns_with_the_same_call_id() {
    let child_log = Arc::new(Mutex::new(Vec::new()));
    let child_agent = Agent::builder("researcher", Arc::new(MockModel::from_texts(["a", "b"])))
        .instructions("x")
        .hook(Collect(child_log.clone()))
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("dup", "research", "one")]),
        Turn::tool_calls(vec![delegate("dup", "research", "two")]),
        Turn::text("done"),
    ]));
    let parent = parent_with(parent_model, child_agent.as_tool("research", "x"));

    parent.run("go", Context::new()).await.unwrap();

    let links: Vec<_> = child_log
        .lock()
        .unwrap()
        .iter()
        .filter(|e| matches!(e.kind, HookKind::RunStart { .. }))
        .map(|e| e.parent.clone().unwrap())
        .collect();
    assert_eq!(links.len(), 2);
    assert_eq!(links[0].call_id, links[1].call_id);
    assert_eq!(links[0].position, links[1].position);
    assert_eq!((links[0].turn, links[1].turn), (1, 2));
}

#[tokio::test]
async fn usage_totals_saturate_instead_of_overflowing() {
    let child_model = Arc::new(MockModel::new([Turn::text("a").with_usage(used(5, 5))]));
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![delegate("c1", "research", "go")])
            .with_usage(used(u64::MAX, u64::MAX - 1)),
        Turn::text("done").with_usage(used(7, 7)),
    ]));
    let response = parent_with(parent_model, child(child_model).as_tool("research", "x"))
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.usage, used(u64::MAX, u64::MAX));
    assert_eq!(response.context.usage, used(u64::MAX, u64::MAX));
    assert_eq!(used(u64::MAX, 1).total_tokens(), u64::MAX);
}
