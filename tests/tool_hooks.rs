//! Seam: `Agent::run` with hooks that change a tool call, its result or ask for a retry.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, AgentBuilder, Context};
use tati::message::{Message, ToolCall};
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome, ReplacementTool};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolContext, ToolOutput};
use tokio_util::sync::CancellationToken;

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Text {
    text: String,
}

/// Answers `<name>:<text>` and counts how often it ran.
fn echo(name: &'static str, runs: &Arc<AtomicUsize>) -> FunctionTool {
    let runs = runs.clone();
    FunctionTool::new(name, "Echoes.", move |args: Text, _: ToolContext| {
        runs.fetch_add(1, Ordering::SeqCst);
        async move { Ok(ToolOutput::new(format!("{name}:{}", args.text))) }
    })
}

/// A hook made of a closure.
struct On<F>(F);

#[async_trait]
impl<F> Hook for On<F>
where
    F: Fn(&HookEvent) -> HookOutcome + Send + Sync,
{
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok((self.0)(event))
    }
}

fn before(change: impl Fn(&ToolCall) -> HookOutcome + Send + Sync + 'static) -> impl Hook {
    On(move |event: &HookEvent| match &event.kind {
        HookKind::BeforeToolCall { call } => change(call),
        _ => HookOutcome::Continue,
    })
}

fn after(change: impl Fn(&ToolOutput, usize) -> HookOutcome + Send + Sync + 'static) -> impl Hook {
    On(move |event: &HookEvent| match &event.kind {
        HookKind::AfterToolCall { output, .. } => change(output, event.attempt),
        _ => HookOutcome::Continue,
    })
}

fn call(name: &str, text: &str) -> ToolCall {
    ToolCall::new("c1", name, json!({ "text": text }))
}

fn agent(runs: &Arc<AtomicUsize>) -> AgentBuilder {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("say", "hi")]),
        Turn::text("done"),
    ]));
    Agent::builder("a", model)
        .instructions("Use the tools.")
        .tool(echo("say", runs))
        .tool(echo("shout", runs))
}

async fn results(builder: AgentBuilder) -> (Vec<String>, Context) {
    let agent = builder.build().unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    let results = response
        .context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .map(|m| m.content().to_owned())
        .collect();
    (results, response.context)
}

#[tokio::test]
async fn a_hook_changes_the_arguments_and_later_hooks_see_them() {
    let runs = Arc::default();
    let seen: Arc<Mutex<Vec<String>>> = Arc::default();
    let log = seen.clone();
    let builder = agent(&runs)
        .hook(before(|_| {
            HookOutcome::ReplaceCall(ToolCall::new("ignored", "say", json!({"text": "bye"})))
        }))
        .hook(before(move |call| {
            log.lock().unwrap().push(call.arguments.to_string());
            HookOutcome::Continue
        }));

    let (results, context) = results(builder).await;

    assert_eq!(results, ["say:bye"]);
    assert_eq!(*seen.lock().unwrap(), [r#"{"text":"bye"}"#]);
    // The history keeps what the model asked, under its own id.
    let asked = context.messages.iter().flat_map(Message::tool_calls).next();
    assert_eq!(asked, Some(&call("say", "hi")));
}

#[tokio::test]
async fn changed_arguments_are_validated_again() {
    let runs: Arc<AtomicUsize> = Arc::default();
    let builder = agent(&runs).hook(before(|_| {
        HookOutcome::ReplaceCall(ToolCall::new("c1", "say", json!({"text": 7})))
    }));

    let (results, _) = results(builder).await;

    assert!(
        results[0].contains("invalid arguments for `say`"),
        "{results:?}"
    );
    assert_eq!(runs.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_hook_swaps_the_tool_by_name_or_by_object() {
    let runs: Arc<AtomicUsize> = Arc::default();
    let by_name = agent(&runs).hook(before(|call| {
        HookOutcome::ReplaceCall(ToolCall::new("c1", "SHOUT", call.arguments.clone()))
    }));
    assert_eq!(results(by_name).await.0, ["shout:hi"]);

    let unregistered = ReplacementTool::new(echo("whisper", &runs));
    let by_object = agent(&runs).hook(before(move |_| HookOutcome::RunTool(unregistered.clone())));
    assert_eq!(results(by_object).await.0, ["whisper:hi"]);
}

#[tokio::test]
async fn a_swapped_in_tool_keeps_its_approval_rule_and_stop_rule() {
    let runs: Arc<AtomicUsize> = Arc::default();
    let guarded = ReplacementTool::new(echo("wipe", &runs).with_approval(Approval::Always));
    let builder = agent(&runs).hook(before(move |_| HookOutcome::RunTool(guarded.clone())));
    let paused = builder
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();
    let asked = paused.interrupts().next().unwrap();
    assert_eq!(
        (asked.name.as_str(), asked.call.name.as_str()),
        ("approval", "wipe")
    );
    assert_eq!(runs.load(Ordering::SeqCst), 0);

    // `stop_at_tools` follows the tool that ran.
    let builder = agent(&runs).stop_at_tools(["shout"]).hook(before(|call| {
        HookOutcome::ReplaceCall(ToolCall::new("c1", "shout", call.arguments.clone()))
    }));
    let agent_ = builder.build().unwrap();
    let response = agent_.run("go", Context::new()).await.unwrap();
    assert_eq!(response.text(), "shout:hi");
}

#[tokio::test]
async fn a_hook_replaces_the_result() {
    let runs = Arc::default();
    let builder = agent(&runs)
        .hook(after(|_, _| {
            HookOutcome::ReplaceResult(ToolOutput::new("redacted"))
        }))
        .hook(after(|output, _| {
            assert_eq!(output.content, "redacted");
            HookOutcome::Continue
        }));

    assert_eq!(results(builder).await.0, ["redacted"]);
}

#[tokio::test]
async fn a_retry_runs_the_call_again_from_the_before_hooks() {
    let runs: Arc<AtomicUsize> = Arc::default();
    let builder = agent(&runs)
        .hook(On(|event: &HookEvent| match &event.kind {
            HookKind::BeforeToolCall { call } => HookOutcome::ReplaceCall(ToolCall::new(
                "c1",
                &call.name,
                json!({"text": format!("try{}", event.attempt)}),
            )),
            _ => HookOutcome::Continue,
        }))
        .hook(after(|_, attempt| {
            if attempt < 2 {
                HookOutcome::RetryTool
            } else {
                HookOutcome::Continue
            }
        }));

    let (results, _) = results(builder).await;

    assert_eq!(results, ["say:try2"]);
    assert_eq!(runs.load(Ordering::SeqCst), 3);
}

#[tokio::test]
async fn retries_are_bounded_per_run() {
    for (max, expected_runs) in [(None, 4), (Some(1), 2), (Some(0), 1)] {
        let runs: Arc<AtomicUsize> = Arc::default();
        let mut builder = agent(&runs).hook(after(|_, _| HookOutcome::RetryTool));
        if let Some(max) = max {
            builder = builder.max_tool_retries(max);
        }

        assert_eq!(results(builder).await.0, ["say:hi"]);
        assert_eq!(runs.load(Ordering::SeqCst), expected_runs, "{max:?}");
    }
}

#[tokio::test]
async fn a_cancel_before_the_retry_starts_keeps_the_result_of_the_run_that_happened() {
    let runs: Arc<AtomicUsize> = Arc::default();
    let token = CancellationToken::new();
    let cancel = token.clone();
    let agent = agent(&runs)
        .hook(On(move |event: &HookEvent| match &event.kind {
            HookKind::BeforeToolCall { .. } if event.attempt == 1 => {
                cancel.cancel();
                HookOutcome::Continue
            }
            HookKind::AfterToolCall { .. } => HookOutcome::RetryTool,
            _ => HookOutcome::Continue,
        }))
        .build()
        .unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), token)
        .await
        .unwrap();

    assert_eq!(
        response.context.messages.last().unwrap().content(),
        "say:hi"
    );
    assert_eq!(runs.load(Ordering::SeqCst), 1);
}
