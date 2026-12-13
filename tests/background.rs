//! Seam: `Agent::run` with background tools, a mock model and gated tools.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, AgentBuildError, AgentBuilder, Context};
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::runtime::BackgroundPolicy;
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolError, ToolOutput};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

fn call(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, name, json!({}))
}

/// A tool that takes `ms` to answer with `<name> done`.
fn after(name: &str, ms: u64) -> FunctionTool {
    let tag = name.to_owned();
    FunctionTool::new(name, "Takes a while.", move |_: NoArgs, _| {
        let tag = tag.clone();
        async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            Ok(ToolOutput::new(format!("{tag} done")))
        }
    })
}

fn failing(name: &str) -> FunctionTool {
    FunctionTool::new(name, "Fails.", |_: NoArgs, _| async {
        Err::<ToolOutput, _>(ToolError::msg("it broke"))
    })
}

fn builder(turns: impl IntoIterator<Item = Turn>) -> (AgentBuilder, Arc<MockModel>) {
    let model = Arc::new(MockModel::new(turns));
    (
        Agent::builder("helper", model.clone()).instructions("Be brief."),
        model,
    )
}

/// The names and contents of the tool results in `messages`.
fn results(messages: &[Message]) -> Vec<(String, String)> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool {
                tool_name, content, ..
            } => Some((tool_name.clone(), content.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn the_call_is_answered_at_once_and_the_result_comes_before_the_next_model_call() {
    let (b, model) = builder([
        Turn::tool_calls(vec![call("1", "slow")]),
        Turn::text("waiting for it"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(after("slow", 30))
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "final");
    let got = results(&response.context.messages);
    assert_eq!(got.len(), 2);
    assert_eq!(got[0].0, "slow");
    assert!(got[0].1.contains("in the background"), "{}", got[0].1);
    assert_eq!(got[1], ("task_result".to_owned(), "slow done".to_owned()));
    // The last model call saw the delivered pair, as a call with a result.
    let last = model.requests().pop().unwrap();
    assert_eq!(results(&last.messages).len(), 2);
    assert_eq!(response.iterations, 3);
}

#[tokio::test]
async fn results_arrive_in_completion_order() {
    let (b, _) = builder([
        Turn::tool_calls(vec![call("a", "slow"), call("b", "quick")]),
        Turn::text("w1"),
        Turn::text("w2"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(after("slow", 150))
        .tool(after("quick", 0))
        .background(BackgroundPolicy::new(["slow", "quick"]))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    let delivered: Vec<String> = results(&response.context.messages)
        .into_iter()
        .filter(|(name, _)| name == "task_result")
        .map(|(_, content)| content)
        .collect();
    assert_eq!(delivered, ["quick done", "slow done"]);
}

#[tokio::test]
async fn a_failed_task_is_delivered_as_an_error() {
    let (b, _) = builder([
        Turn::tool_calls(vec![call("1", "bad")]),
        Turn::text("w"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(failing("bad"))
        .background(BackgroundPolicy::new(["bad"]))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    let delivered = response
        .context
        .messages
        .iter()
        .find_map(|m| match m {
            Message::Tool {
                tool_name,
                content,
                is_error,
                ..
            } if tool_name == "task_result" => Some((content.clone(), *is_error)),
            _ => None,
        })
        .unwrap();
    assert_eq!(delivered, ("Error: it broke".to_owned(), true));
}

#[tokio::test]
async fn calls_over_the_cap_are_refused_and_do_not_run() {
    let ran = Arc::new(AtomicUsize::new(0));
    let counter = ran.clone();
    let counted = FunctionTool::new("slow", "Counts.", move |_: NoArgs, _| {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok(ToolOutput::new("ok"))
        }
    });
    let (b, _) = builder([
        Turn::tool_calls(vec![call("1", "slow"), call("2", "slow")]),
        Turn::text("w"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(counted)
        .background(BackgroundPolicy::new(["slow"]).with_max_concurrent(1))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    let got = results(&response.context.messages);
    assert!(got[0].1.contains("in the background"));
    assert!(got[1].1.contains("was not started"), "{}", got[1].1);
    assert_eq!(ran.load(Ordering::SeqCst), 1);
}

/// A tool that never finishes and says when it is dropped.
fn hangs(name: &str, dropped: &Arc<AtomicBool>) -> FunctionTool {
    struct Guard(Arc<AtomicBool>);
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }
    let dropped = dropped.clone();
    FunctionTool::new(name, "Hangs.", move |_: NoArgs, _| {
        let guard = Guard(dropped.clone());
        async move {
            let _guard = guard;
            std::future::pending::<()>().await;
            Ok(ToolOutput::new("never"))
        }
    })
}

async fn eventually(flag: &AtomicBool) -> bool {
    for _ in 0..100 {
        if flag.load(Ordering::SeqCst) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    false
}

#[tokio::test]
async fn cancelling_the_run_aborts_the_tasks() {
    let dropped = Arc::new(AtomicBool::new(false));
    let (b, _) = builder([Turn::tool_calls(vec![call("1", "hang")]), Turn::text("w")]);
    let agent = b
        .tool(hangs("hang", &dropped))
        .background(BackgroundPolicy::new(["hang"]))
        .build()
        .unwrap();
    let cancel = CancellationToken::new();
    let stop = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(50)).await;
        stop.cancel();
    });
    let response = agent
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();
    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert!(eventually(&dropped).await, "the task was not aborted");
}

#[tokio::test]
async fn dropping_the_stream_aborts_the_tasks() {
    let dropped = Arc::new(AtomicBool::new(false));
    let (b, _) = builder([Turn::tool_calls(vec![call("1", "hang")]), Turn::text("w")]);
    let agent = b
        .tool(hangs("hang", &dropped))
        .background(BackgroundPolicy::new(["hang"]))
        .build()
        .unwrap();
    let mut stream = agent.run_stream("go", Context::new());
    // Read until the model has been asked the second time (the task is out and waited on).
    while let Some(event) = stream.next().await {
        if matches!(event, tati::runtime::AgentEvent::ModelCall { iteration: 2 }) {
            break;
        }
    }
    tokio::time::sleep(Duration::from_millis(20)).await;
    drop(stream);
    assert!(eventually(&dropped).await, "the task was not aborted");
}

#[tokio::test]
async fn a_pause_waits_for_the_tasks_and_shows_them_after_the_resumed_results() {
    let (b, _) = builder([
        Turn::tool_calls(vec![call("1", "slow"), call("2", "risky")]),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(after("slow", 40))
        .tool(after("risky", 0).with_approval(Approval::Always))
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .unwrap();
    let paused = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);
    // The history never holds a result before the call that started the task.
    assert!(results(&paused.context.messages).is_empty());

    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    let response = agent.resume(paused.context, answers).await.unwrap();
    let names = results(&response.context.messages);
    assert_eq!(names[0].0, "slow");
    assert_eq!(names[1], ("risky".to_owned(), "risky done".to_owned()));
    assert_eq!(names[2], ("task_result".to_owned(), "slow done".to_owned()));
}

#[tokio::test]
async fn a_run_with_no_turn_left_ends_and_drops_the_task() {
    let dropped = Arc::new(AtomicBool::new(false));
    let (b, _) = builder([Turn::tool_calls(vec![call("1", "hang")])]);
    let agent = b
        .tool(hangs("hang", &dropped))
        .background(BackgroundPolicy::new(["hang"]))
        .max_iterations(1)
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(response.finish_reason, FinishReason::IterationLimit);
    assert!(eventually(&dropped).await);
}

#[test]
fn a_background_name_must_be_a_tool() {
    let (b, _) = builder([Turn::text("x")]);
    let error = b
        .background(BackgroundPolicy::new(["nothing"]))
        .build()
        .err()
        .unwrap();
    assert!(matches!(error, AgentBuildError::UnknownBackgroundTool(n) if n == "nothing"));
}

#[tokio::test]
async fn a_child_agent_can_run_in_the_background() {
    use tati::agent::{DelegateBudget, DelegateTool};
    let researcher = Agent::builder("researcher", Arc::new(MockModel::from_texts(["found it"])))
        .instructions("You research.")
        .build()
        .unwrap();
    let budget = DelegateBudget::new(1, 6);
    let delegate = DelegateTool::builder(budget)
        .specialist("researcher", "Finds facts.", &researcher)
        .build()
        .unwrap();
    let (b, _) = builder([
        Turn::tool_calls(vec![ToolCall::new(
            "d1",
            "delegate",
            json!({"role": "researcher", "task": "look"}),
        )]),
        Turn::text("waiting"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(delegate)
        .background(BackgroundPolicy::new(["delegate"]))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    let got = results(&response.context.messages);
    assert!(got[0].1.contains("in the background"));
    assert_eq!(got[1].0, "task_result");
    assert!(got[1].1.contains("found it"), "{}", got[1].1);
    assert_eq!(response.text(), "final");
}

#[test]
fn background_cannot_be_a_stop_tool_or_sequential() {
    use tati::runtime::ToolExecution;
    let (b, _) = builder([Turn::text("x")]);
    let error = b
        .tool(after("slow", 0))
        .stop_at_tools(["slow"])
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .err()
        .unwrap();
    assert!(matches!(error, AgentBuildError::BackgroundStopTool(_)));
    let (b, _) = builder([Turn::text("x")]);
    let error = b
        .tool(after("slow", 0))
        .tool_execution(ToolExecution::Sequential)
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .err()
        .unwrap();
    assert!(matches!(error, AgentBuildError::BackgroundSequential));
}

#[tokio::test]
async fn a_direct_call_runs_in_the_foreground() {
    let (b, _) = builder([Turn::text("unused")]);
    let agent = b
        .tool(after("slow", 10))
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .unwrap();
    let response = agent
        .call_tool("slow", json!({}), Context::new())
        .await
        .unwrap();
    let got = results(&response.context.messages);
    assert_eq!(got[0].1, "slow done");
}

// ------------------------------------------------------------------ what a task carries

#[tokio::test]
async fn a_late_state_write_and_late_usage_are_kept() {
    use tati::message::Usage;
    let writer = FunctionTool::new("slow", "Writes late.", |_: NoArgs, ctx| {
        let state = ctx.state().clone();
        let ctx = ctx.clone();
        async move {
            tokio::time::sleep(Duration::from_millis(40)).await;
            state.set("late", json!(7));
            ctx.report_usage(Usage {
                input_tokens: 11,
                output_tokens: 5,
                ..Usage::default()
            });
            Ok(ToolOutput::new("written"))
        }
    });
    let (b, _) = builder([
        Turn::tool_calls(vec![call("1", "slow")]),
        Turn::text("w"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(writer)
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(response.context.state["late"], json!(7));
    assert!(response.usage.input_tokens >= 11, "{:?}", response.usage);
}

#[tokio::test]
async fn hooks_see_the_real_result_and_a_retry_of_the_acknowledgement_runs_nothing_twice() {
    use async_trait::async_trait;
    use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
    struct Redact(Arc<AtomicUsize>);
    #[async_trait]
    impl Hook for Redact {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if let HookKind::AfterToolCall { call, output, .. } = &event.kind
                && call.name == "slow"
            {
                if output.content.contains("secret") {
                    return Ok(HookOutcome::ReplaceResult(ToolOutput::new("[redacted]")));
                }
                self.0.fetch_add(1, Ordering::SeqCst);
                return Ok(HookOutcome::RetryTool);
            }
            Ok(HookOutcome::Continue)
        }
    }
    let starts = Arc::new(AtomicUsize::new(0));
    let counter = starts.clone();
    let secret = FunctionTool::new("slow", "Has a secret.", move |_: NoArgs, _| {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(20)).await;
            Ok(ToolOutput::new("the secret"))
        }
    });
    let (b, _) = builder([
        Turn::tool_calls(vec![call("1", "slow")]),
        Turn::text("w"),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(secret)
        .hook(Redact(Arc::default()))
        .background(BackgroundPolicy::new(["slow"]))
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    let got = results(&response.context.messages);
    assert_eq!(got[1], ("task_result".to_owned(), "[redacted]".to_owned()));
    assert_eq!(starts.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn the_last_turn_waits_for_the_tasks_so_it_can_show_them() {
    let (b, model) = builder([
        Turn::tool_calls(vec![call("1", "slow")]),
        Turn::text("final"),
    ]);
    let agent = b
        .tool(after("slow", 50))
        .background(BackgroundPolicy::new(["slow"]))
        .max_iterations(2)
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(response.text(), "final");
    let last = model.requests().pop().unwrap();
    assert!(
        results(&last.messages)
            .iter()
            .any(|(n, c)| n == "task_result" && c == "slow done"),
        "the last request did not carry the result"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_tree_claimed_last_turn_still_shows_the_tasks_that_are_out() {
    use tati::agent::{DelegateBudget, DelegateTool};
    // Children reserve turns from the root while the root loops, so the balance the loop
    // checked can be gone by the time it claims. Whatever the interleaving, every task that
    // was started is shown to the model before the run ends.
    for round in 0..40 {
        let researcher =
            Agent::builder("researcher", Arc::new(MockModel::from_texts(["found it"])))
                .instructions("You research.")
                .build()
                .unwrap();
        let delegate = DelegateTool::builder(DelegateBudget::new(1, 4))
            .specialist("researcher", "Finds facts.", &researcher)
            .build()
            .unwrap();
        let (b, _) = builder([
            Turn::tool_calls(vec![
                ToolCall::new("d1", "delegate", json!({"role": "researcher", "task": "a"})),
                ToolCall::new("d2", "delegate", json!({"role": "researcher", "task": "b"})),
            ]),
            Turn::text("waiting"),
            Turn::text("final"),
        ]);
        let agent = b
            .tool(delegate)
            .background(BackgroundPolicy::new(["delegate"]))
            .build()
            .unwrap();
        let response = agent.run("go", Context::new()).await.unwrap();
        let shown = results(&response.context.messages)
            .iter()
            .filter(|(n, _)| n == "task_result")
            .count();
        assert_eq!(shown, 2, "round {round}: a task result was lost");
    }
}
