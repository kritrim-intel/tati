//! Seam: `Agent::run_stream` with tools that report progress, with `MockModel`.

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, AgentStream, CancelPolicy, Context, ToolExecution};
use tati::message::ToolCall;
use tati::model::FinishReason;
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolContext, ToolOutput};
use tokio::sync::{Notify, oneshot};
use tokio_util::sync::CancellationToken;

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

/// Reports `0..count`, yielding between reports so concurrent calls interleave.
fn counter(name: &str, count: usize) -> FunctionTool {
    FunctionTool::new(
        name,
        "Counts.",
        move |_: NoArgs, ctx: ToolContext| async move {
            for n in 0..count {
                ctx.report_progress(n).await;
                tokio::task::yield_now().await;
            }
            Ok(ToolOutput::new("done"))
        },
    )
}

fn agent(calls: &[&str], tools: Vec<FunctionTool>) -> tati::agent::AgentBuilder {
    let calls = calls
        .iter()
        .enumerate()
        .map(|(i, name)| ToolCall::new(format!("c{i}"), *name, json!({})))
        .collect();
    let model = Arc::new(MockModel::new([Turn::tool_calls(calls), Turn::text("end")]));
    let builder = Agent::builder("a", model).instructions("Use the tools.");
    tools.into_iter().fold(builder, |b, tool| b.tool(tool))
}

/// `(call id, Some(data))` for a report, `(call id, None)` for a result.
fn tool_event(event: &AgentEvent) -> Option<(String, Option<Value>)> {
    match event {
        AgentEvent::ToolProgress { call_id, data, .. } => {
            Some((call_id.clone(), Some(data.clone())))
        }
        AgentEvent::ToolResult { call_id, .. } => Some((call_id.clone(), None)),
        _ => None,
    }
}

async fn collect(mut stream: AgentStream) -> Vec<AgentEvent> {
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event);
    }
    events
}

/// One call's events: every report in order, then the result, then nothing.
fn expected(count: usize) -> Vec<Option<Value>> {
    (0..count).map(|n| Some(json!(n))).chain([None]).collect()
}

fn of_call(events: &[AgentEvent], id: &str) -> Vec<Option<Value>> {
    events
        .iter()
        .filter_map(tool_event)
        .filter(|(call, _)| call == id)
        .map(|(_, data)| data)
        .collect()
}

#[tokio::test]
async fn each_calls_reports_arrive_in_order_before_its_result() {
    // 200 is more than the event buffer, so reports have to wait for the reader.
    for execution in [ToolExecution::Concurrent, ToolExecution::Sequential] {
        let agent = agent(&["a", "b"], vec![counter("a", 200), counter("b", 3)])
            .tool_execution(execution)
            .build()
            .unwrap();

        let events = collect(agent.run_stream("go", Context::new())).await;

        assert_eq!(of_call(&events, "c0"), expected(200), "{execution:?}");
        assert_eq!(of_call(&events, "c1"), expected(3), "{execution:?}");
    }
}

#[tokio::test]
async fn run_without_a_stream_does_not_stall_on_reports() {
    let agent = agent(&["a"], vec![counter("a", 500)]).build().unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(response.text(), "end");
}

/// Reports "before", waits for `resume`, reports "after" and returns.
fn two_phase(resume: Arc<Notify>) -> FunctionTool {
    FunctionTool::new("slow", "Slow.", move |_: NoArgs, ctx: ToolContext| {
        let resume = resume.clone();
        async move {
            ctx.report_progress("before").await;
            resume.notified().await;
            ctx.report_progress("after").await;
            Ok(ToolOutput::new("done"))
        }
    })
}

async fn cancel_at_first_report(policy: CancelPolicy) -> (Vec<Option<Value>>, FinishReason) {
    let resume = Arc::new(Notify::new());
    let agent = agent(&["slow"], vec![two_phase(resume.clone())])
        .cancel_policy(policy)
        .build()
        .unwrap();
    let token = CancellationToken::new();
    let mut stream = agent.run_stream_with_cancel("go", Context::new(), token.clone());

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        if matches!(event, AgentEvent::ToolProgress { .. }) && !token.is_cancelled() {
            token.cancel();
            if policy == CancelPolicy::AfterToolBatch {
                resume.notify_one();
            }
        }
        events.push(event);
    }
    let Some(AgentEvent::Done(response)) = events.last() else {
        panic!("no Done: {events:?}");
    };
    (of_call(&events, "c0"), response.finish_reason.clone())
}

#[tokio::test]
async fn a_cancel_that_waits_for_tools_keeps_their_reports_coming() {
    let (events, reason) = cancel_at_first_report(CancelPolicy::AfterToolBatch).await;
    assert_eq!(
        events,
        vec![Some(json!("before")), Some(json!("after")), None]
    );
    assert_eq!(reason, FinishReason::Cancelled);
}

#[tokio::test]
async fn an_immediate_cancel_ends_with_the_reports_made_so_far() {
    let (events, reason) = cancel_at_first_report(CancelPolicy::Immediate).await;
    assert_eq!(events, vec![Some(json!("before")), None]);
    assert_eq!(reason, FinishReason::Cancelled);
}

#[tokio::test]
async fn an_immediate_cancel_does_not_wait_for_a_reader_that_stopped() {
    let flood = FunctionTool::new(
        "flood",
        "Never ends.",
        |_: NoArgs, ctx: ToolContext| async move {
            loop {
                ctx.report_progress("more").await;
            }
        },
    );
    let agent = agent(&["flood"], vec![flood])
        .cancel_policy(CancelPolicy::Immediate)
        .build()
        .unwrap();
    let token = CancellationToken::new();
    let stream = agent.run_stream_with_cancel("go", Context::new(), token.clone());
    // Nothing is read while the buffers fill up.
    tokio::time::sleep(Duration::from_millis(50)).await;
    token.cancel();

    let events = tokio::time::timeout(Duration::from_secs(5), collect(stream))
        .await
        .expect("the run ended");

    assert!(matches!(events.last(), Some(AgentEvent::Done(_))));
}

#[tokio::test]
async fn a_report_made_after_the_result_is_dropped() {
    let (done_tx, done_rx) = oneshot::channel();
    let done_tx = Arc::new(std::sync::Mutex::new(Some(done_tx)));
    let go = Arc::new(Notify::new());
    let gate = go.clone();
    let leaky = FunctionTool::new(
        "leaky",
        "Leaves a task.",
        move |_: NoArgs, ctx: ToolContext| {
            let gate = gate.clone();
            let done = done_tx.lock().unwrap().take();
            async move {
                tokio::spawn(async move {
                    gate.notified().await;
                    ctx.report_progress("late").await;
                    if let Some(done) = done {
                        let _ = done.send(());
                    }
                });
                Ok(ToolOutput::new("done"))
            }
        },
    );
    let agent = agent(&["leaky"], vec![leaky]).build().unwrap();
    let mut stream = agent.run_stream("go", Context::new());

    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        if matches!(event, AgentEvent::ToolResult { .. }) {
            go.notify_one();
        }
        events.push(event);
    }

    done_rx.await.expect("the late report returned");
    assert_eq!(of_call(&events, "c0"), vec![None]);
}

#[tokio::test]
async fn outside_a_run_reporting_does_nothing() {
    ToolContext::default().report_progress("ignored").await;
}
