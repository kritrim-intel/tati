//! Seam: `Agent::run` with tool middleware and plugins, a mock model and recording tools.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, AgentBuildError, AgentBuilder, Context, Plugin};
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::runtime::{
    DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, ReplacementTool, ToolDenial,
};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, Next, Tool, ToolContext, ToolMiddleware, ToolOutput};
use tokio_util::sync::CancellationToken;

type Log = Arc<Mutex<Vec<String>>>;

fn log() -> Log {
    Arc::default()
}

fn note(log: &Log, text: impl Into<String>) {
    log.lock().unwrap().push(text.into());
}

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

/// A tool that notes when it runs.
fn work(name: &str, log: &Log) -> FunctionTool {
    let log = log.clone();
    let tag = name.to_owned();
    FunctionTool::new(name, "Does work.", move |_: NoArgs, _| {
        let log = log.clone();
        let tag = tag.clone();
        async move {
            note(&log, format!("tool {tag}"));
            Ok(ToolOutput::new(format!("{tag} done")))
        }
    })
}

fn call(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, name, json!({}))
}

fn agent(turns: impl IntoIterator<Item = Turn>) -> AgentBuilder {
    Agent::builder("helper", Arc::new(MockModel::new(turns))).instructions("Use the tools.")
}

fn one_call(name: &str) -> [Turn; 2] {
    [
        Turn::tool_calls(vec![call("c1", name)]),
        Turn::text("finished"),
    ]
}

/// Notes before and after, under its own name.
struct Around(&'static str, Log);

#[async_trait]
impl ToolMiddleware for Around {
    async fn call(&self, call: &ToolCall, _: &ToolContext, next: Next<'_>) -> ToolOutput {
        note(&self.1, format!("{} before {}", self.0, call.name));
        let output = next.run().await;
        note(&self.1, format!("{} after: {}", self.0, output.content));
        output
    }
}

fn results(context: &Context) -> Vec<String> {
    context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .map(|m| m.content().to_owned())
        .collect()
}

#[tokio::test]
async fn without_middleware_a_tool_runs_as_before() {
    let log = log();
    let response = agent(one_call("work"))
        .tool(work("work", &log))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(results(&response.context), ["work done"]);
    assert_eq!(*log.lock().unwrap(), ["tool work"]);
}

#[tokio::test]
async fn middleware_wraps_the_tool_first_registered_outermost() {
    let log = log();
    agent(one_call("work"))
        .tool(work("work", &log))
        .tool_middleware(Around("outer", log.clone()))
        .tool_middleware(Around("inner", log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(
        *log.lock().unwrap(),
        [
            "outer before work",
            "inner before work",
            "tool work",
            "inner after: work done",
            "outer after: work done",
        ]
    );
}

/// Answers without running the tool.
struct Cached(Log);

#[async_trait]
impl ToolMiddleware for Cached {
    async fn call(&self, call: &ToolCall, _: &ToolContext, _: Next<'_>) -> ToolOutput {
        note(&self.0, format!("cache hit for {}", call.name));
        ToolOutput::new("from cache")
    }
}

#[tokio::test]
async fn middleware_can_answer_without_running_the_tool() {
    let log = log();
    let response = agent(one_call("work"))
        .tool(work("work", &log))
        .tool_middleware(Cached(log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(results(&response.context), ["from cache"]);
    assert_eq!(*log.lock().unwrap(), ["cache hit for work"]);
}

/// Changes what the model sees.
struct Shout;

#[async_trait]
impl ToolMiddleware for Shout {
    async fn call(&self, _: &ToolCall, _: &ToolContext, next: Next<'_>) -> ToolOutput {
        let mut output = next.run().await;
        output.content = output.content.to_uppercase();
        output
    }
}

#[tokio::test]
async fn middleware_can_change_the_output() {
    let log = log();
    let response = agent(one_call("work"))
        .tool(work("work", &log))
        .tool_middleware(Shout)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(results(&response.context), ["WORK DONE"]);
}

struct Deny;

#[async_trait]
impl Hook for Deny {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match event.kind {
            HookKind::BeforeToolCall { .. } => {
                HookOutcome::DenyTool(ToolDenial::new(DenialReason::Policy, "not today"))
            }
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn a_denied_call_does_not_reach_middleware() {
    let log = log();
    agent(one_call("work"))
        .tool(work("work", &log))
        .hook(Deny)
        .tool_middleware(Around("m", log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert!(log.lock().unwrap().is_empty());
}

#[tokio::test]
async fn a_call_waiting_for_approval_does_not_reach_middleware_until_it_is_given() {
    let log = log();
    let agent = agent(one_call("work"))
        .tool(work("work", &log).with_approval(Approval::Always))
        .tool_middleware(Around("m", log.clone()))
        .build()
        .unwrap();
    let paused = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);
    assert!(log.lock().unwrap().is_empty(), "ran before it was approved");

    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    agent.resume(paused.context, answers).await.unwrap();

    assert_eq!(
        *log.lock().unwrap(),
        ["m before work", "tool work", "m after: work done"],
        "once, around the one execution"
    );
}

#[tokio::test]
async fn a_refused_approval_does_not_reach_middleware() {
    let log = log();
    let agent = agent(one_call("work"))
        .tool(work("work", &log).with_approval(Approval::Always))
        .tool_middleware(Around("m", log.clone()))
        .build()
        .unwrap();
    let paused = agent.run("go", Context::new()).await.unwrap();
    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!({"approved": false, "reason": "no"})))
        .collect();
    agent.resume(paused.context, answers).await.unwrap();

    assert!(log.lock().unwrap().is_empty());
}

/// Swaps in another tool for the call.
struct Swap(Arc<dyn Tool>);

#[async_trait]
impl Hook for Swap {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match event.kind {
            HookKind::BeforeToolCall { .. } => {
                HookOutcome::RunTool(ReplacementTool::shared(self.0.clone()))
            }
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn the_chain_ends_in_the_tool_a_hook_chose() {
    let log = log();
    agent(one_call("work"))
        .tool(work("work", &log))
        .hook(Swap(Arc::new(work("other", &log))))
        .tool_middleware(Around("m", log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(
        *log.lock().unwrap(),
        ["m before other", "tool other", "m after: other done"]
    );
}

/// Asks to run the call again, once.
struct RetryOnce(Mutex<bool>);

#[async_trait]
impl Hook for RetryOnce {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        let mut done = self.0.lock().unwrap();
        Ok(match event.kind {
            HookKind::AfterToolCall { .. } if !*done => {
                *done = true;
                HookOutcome::RetryTool
            }
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn a_retried_call_goes_through_middleware_again() {
    let log = log();
    agent(one_call("work"))
        .tool(work("work", &log))
        .hook(RetryOnce(Mutex::new(false)))
        .tool_middleware(Around("m", log.clone()))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    let seen = log.lock().unwrap().clone();
    assert_eq!(seen.iter().filter(|l| *l == "m before work").count(), 2);
}

#[tokio::test]
async fn a_direct_call_goes_through_middleware() {
    let log = log();
    agent([Turn::text("unused")])
        .tool(work("work", &log))
        .tool_middleware(Around("m", log.clone()))
        .build()
        .unwrap()
        .call_tool("work", json!({}), Context::new())
        .await
        .unwrap();

    assert_eq!(
        *log.lock().unwrap(),
        ["m before work", "tool work", "m after: work done"]
    );
}

/// Waits until the run is cancelled.
struct Hang(Log);

#[async_trait]
impl ToolMiddleware for Hang {
    async fn call(&self, _: &ToolCall, ctx: &ToolContext, _: Next<'_>) -> ToolOutput {
        note(&self.0, "hanging");
        ctx.cancellation.cancelled().await;
        note(&self.0, "saw the cancel");
        ToolOutput::error("cancelled")
    }
}

#[tokio::test]
async fn cancelling_a_run_reaches_middleware() {
    let log = log();
    let cancel = CancellationToken::new();
    let agent = agent(one_call("work"))
        .tool(work("work", &log))
        .tool_middleware(Hang(log.clone()))
        .build()
        .unwrap();
    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { agent.run_with_cancel("go", Context::new(), cancel).await }
    });
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while log.lock().unwrap().is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("middleware never started");
    cancel.cancel();
    let response = run.await.unwrap().unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert!(!log.lock().unwrap().contains(&"tool work".to_owned()));
}

// ----------------------------------------------------------------- plugins

struct Kit {
    name: &'static str,
    log: Log,
}

struct Seen(Log);

#[async_trait]
impl Hook for Seen {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::BeforeToolCall { .. }) {
            note(&self.0, "hook saw a call");
        }
        Ok(HookOutcome::Continue)
    }
}

impl Plugin for Kit {
    fn name(&self) -> &str {
        self.name
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(work("kit_tool", &self.log))]
    }

    fn hooks(&self) -> Vec<Arc<dyn Hook>> {
        vec![Arc::new(Seen(self.log.clone()))]
    }

    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> {
        vec![Arc::new(Around("plugin", self.log.clone()))]
    }

    fn instructions(&self) -> Option<String> {
        Some("Use kit_tool for kit work.".into())
    }
}

#[tokio::test]
async fn a_plugin_adds_tools_hooks_middleware_and_instructions() {
    let log = log();
    let model = Arc::new(MockModel::new(one_call("kit_tool")));
    let response = Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        .plugin(Kit {
            name: "kit",
            log: log.clone(),
        })
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(results(&response.context), ["kit_tool done"]);
    assert_eq!(
        *log.lock().unwrap(),
        [
            "hook saw a call",
            "plugin before kit_tool",
            "tool kit_tool",
            "plugin after: kit_tool done",
        ]
    );
    let request = &model.requests()[0];
    assert_eq!(
        request.messages[0],
        Message::system("Be brief.\n\nUse kit_tool for kit work.")
    );
    assert!(request.tools.iter().any(|t| t.name == "kit_tool"));
}

#[tokio::test]
async fn plugin_instructions_are_counted_by_the_context_budget() {
    use tati::runtime::{ContextBudget, ContextPolicy};

    struct Wordy;
    impl Plugin for Wordy {
        fn name(&self) -> &str {
            "wordy"
        }
        fn instructions(&self) -> Option<String> {
            Some("w".repeat(8_000))
        }
    }
    let model = Arc::new(MockModel::from_texts(["never sent"]));
    let response = Agent::builder("helper", model.clone())
        .instructions("Be brief.")
        .context_policy(ContextPolicy::new(ContextBudget::below_floor(1_000, 0)))
        .plugin(Wordy)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    assert_eq!(model.call_count(), 0);
}

fn built(plugins: Vec<Kit>, tool: Option<&Log>) -> Result<Agent, AgentBuildError> {
    let mut builder =
        Agent::builder("helper", Arc::new(MockModel::from_texts(["x"]))).instructions("Be brief.");
    if let Some(log) = tool {
        builder = builder.tool(work("kit_tool", log));
    }
    for plugin in plugins {
        builder = builder.plugin(plugin);
    }
    builder.build()
}

#[test]
fn a_plugin_that_cannot_be_added_is_a_build_error_naming_it() {
    let log = log();
    let kit = |name| Kit {
        name,
        log: log.clone(),
    };

    for (plugins, tool) in [(vec![kit("")], None), (vec![kit("kit")], Some(&log))] {
        let error = built(plugins, tool).err().expect("a build error");
        assert!(
            matches!(&error, AgentBuildError::Plugin { plugin, .. } if plugin.is_empty() || plugin == "kit"),
            "{error:?}"
        );
    }
    assert!(built(vec![kit("kit")], None).is_ok());
}

#[test]
fn a_repeated_plugin_name_is_a_build_error() {
    struct Bare;
    impl Plugin for Bare {
        fn name(&self) -> &str {
            "bare"
        }
    }
    let error = Agent::builder("helper", Arc::new(MockModel::from_texts(["x"])))
        .instructions("Be brief.")
        .plugin(Bare)
        .plugin(Bare)
        .build()
        .err()
        .expect("a build error");
    assert!(
        matches!(&error, AgentBuildError::Plugin { plugin, reason } if plugin == "bare" && reason.contains("another plugin")),
        "{error:?}"
    );
}

#[test]
fn a_plugin_that_fails_adds_none_of_its_tools() {
    struct Two(Log);
    impl Plugin for Two {
        fn name(&self) -> &str {
            "two"
        }
        fn tools(&self) -> Vec<Arc<dyn Tool>> {
            vec![
                Arc::new(work("taken", &self.0)),
                Arc::new(work("fresh", &self.0)),
            ]
        }
    }
    let log = log();
    let error = Agent::builder("helper", Arc::new(MockModel::from_texts(["x"])))
        .instructions("Be brief.")
        .tool(work("taken", &log))
        .plugin(Two(log.clone()))
        .tool(work("fresh", &log))
        .build()
        .err()
        .expect("a build error");
    assert!(
        matches!(&error, AgentBuildError::Plugin { plugin, .. } if plugin == "two"),
        "{error:?}"
    );
}
