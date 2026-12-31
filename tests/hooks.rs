//! Seam: `Agent::run` / `run_stream` with `MockModel`, recording tools and hooks. Hooks see
//! the same semantic events on both entry points; a hook can deny a tool call; retry,
//! overflow and repair are observed at their source.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, Context};
use tati::error::ModelError;
use tati::message::{Message, ToolCall, Usage};
use tati::model::{ChatModel, FinishReason, JitterMode, Retry, RetryPolicy};
use tati::runtime::{
    ContextBudget, ContextPolicy, DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome,
    ToolDenial, ToolRepairPolicy,
};
use tati::testing::{FixedJitter, ManualClock, MockModel, Turn};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

// ---------------------------------------------------------------- helpers

type Script = Box<dyn Fn(&HookEvent) -> Result<HookOutcome, HookError> + Send + Sync>;
type Log = Arc<Mutex<Vec<(&'static str, HookEvent)>>>;

/// A hook that logs every event under its tag and answers through a script.
struct Rec {
    tag: &'static str,
    log: Log,
    script: Script,
}

impl Rec {
    fn new(tag: &'static str, log: &Log) -> Self {
        Self {
            tag,
            log: log.clone(),
            script: Box::new(|_| Ok(HookOutcome::Continue)),
        }
    }

    fn answering(
        mut self,
        script: impl Fn(&HookEvent) -> Result<HookOutcome, HookError> + Send + Sync + 'static,
    ) -> Self {
        self.script = Box::new(script);
        self
    }
}

#[async_trait]
impl Hook for Rec {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        self.log.lock().unwrap().push((self.tag, event.clone()));
        (self.script)(event)
    }
}

fn new_log() -> Log {
    Arc::new(Mutex::new(Vec::new()))
}

fn events(log: &Log) -> Vec<HookEvent> {
    log.lock().unwrap().iter().map(|(_, e)| e.clone()).collect()
}

/// A short, run-independent description of an event.
fn label(event: &HookEvent) -> String {
    let at = format!("t{}a{}", event.turn, event.attempt);
    match &event.kind {
        HookKind::RunStart { .. } => "run_start".into(),
        HookKind::PrepareRequest => format!("prepare {at}"),
        HookKind::BeforeModelCall { .. } => format!("before_model {at}"),
        HookKind::AfterModelCall { .. } => format!("after_model {at}"),
        HookKind::Retry(r) => format!("retry {at} #{}", r.attempt),
        HookKind::ContextOverflow { recovering, .. } => format!("overflow {at} {recovering}"),
        HookKind::ToolRepair { .. } => format!("repair {at}"),
        HookKind::BeforeToolCall { call } => {
            format!(
                "before_tool t{} p{} {}",
                event.turn,
                event.position.unwrap(),
                call.name
            )
        }
        HookKind::AfterToolCall { call, .. } => {
            format!(
                "after_tool t{} p{} {}",
                event.turn,
                event.position.unwrap(),
                call.name
            )
        }
        HookKind::RunEnd { .. } => "run_end".into(),
        _ => "other".into(),
    }
}

fn labels(log: &Log) -> Vec<String> {
    events(log).iter().map(label).collect()
}

fn used(input: u64, output: u64) -> Usage {
    Usage {
        input_tokens: input,
        output_tokens: output,
        ..Usage::default()
    }
}

fn call(id: &str, name: &str, args: Value) -> ToolCall {
    ToolCall::new(id, name, args)
}

/// Counts how often it really ran.
struct Probe {
    name: &'static str,
    ran: Arc<AtomicUsize>,
}

impl Probe {
    fn tool(name: &'static str) -> (Arc<dyn Tool>, Arc<AtomicUsize>) {
        let ran = Arc::new(AtomicUsize::new(0));
        (
            Arc::new(Probe {
                name,
                ran: ran.clone(),
            }),
            ran,
        )
    }
}

#[async_trait]
impl Tool for Probe {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "probe"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.ran.fetch_add(1, Ordering::SeqCst);
        Ok(ToolOutput::new(format!("{} ran", self.name)))
    }
}

fn builder(model: Arc<dyn ChatModel>) -> tati::agent::AgentBuilder {
    Agent::builder("helper", model).instructions("Be brief.")
}

fn two_turn_model() -> Arc<MockModel> {
    Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "safe", json!({}))]).with_usage(used(10, 2)),
        Turn::text("done").with_usage(used(20, 3)),
    ]))
}

async fn drain(mut stream: tati::agent::AgentStream) -> Vec<AgentEvent> {
    let mut out = Vec::new();
    while let Some(event) = stream.next().await {
        out.push(event);
    }
    out
}

// ---------------------------------------------------------------- events

#[tokio::test]
async fn run_and_run_stream_produce_the_same_semantic_events() {
    let mut seen = Vec::new();
    for streamed in [false, true] {
        let log = new_log();
        let (safe, _) = Probe::tool("safe");
        let agent = builder(two_turn_model())
            .tool_shared(safe)
            .hook(Rec::new("a", &log))
            .build()
            .unwrap();
        if streamed {
            drain(agent.run_stream("go", Context::new())).await;
        } else {
            agent.run("go", Context::new()).await.unwrap();
        }
        seen.push(labels(&log));
    }

    assert_eq!(seen[0], seen[1]);
    assert_eq!(
        seen[0],
        [
            "run_start",
            "prepare t1a0",
            "before_model t1a1",
            "after_model t1a1",
            "before_tool t1 p0 safe",
            "after_tool t1 p0 safe",
            "prepare t2a0",
            "before_model t2a1",
            "after_model t2a1",
            "run_end",
        ]
    );
}

#[tokio::test]
async fn events_carry_ids_request_finish_reason_and_usage() {
    let log = new_log();
    let (safe, _) = Probe::tool("safe");
    let mock = two_turn_model();
    let agent = builder(mock.clone())
        .tool_shared(safe)
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();
    let all = events(&log);

    // One run id, the agent name, on every event.
    assert!(all.iter().all(|e| e.run_id == all[0].run_id));
    assert!(all.iter().all(|e| e.agent == "helper"));
    // The request is exactly what the model received.
    let sent: Vec<_> = all
        .iter()
        .filter_map(|e| match &e.kind {
            HookKind::BeforeModelCall { request } => Some(request.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(sent, mock.requests());
    // Finish reason and usage of the first call.
    let HookKind::AfterModelCall {
        finish_reason,
        usage,
        message,
        error,
        ..
    } = &all
        .iter()
        .find(|e| matches!(e.kind, HookKind::AfterModelCall { .. }))
        .unwrap()
        .kind
    else {
        unreachable!()
    };
    assert_eq!(finish_reason, &Some(FinishReason::ToolUse));
    assert_eq!(*usage, used(10, 2));
    assert!(message.is_some() && error.is_none());
    // The run-end event matches the response.
    let HookKind::RunEnd {
        finish_reason,
        usage,
        iterations,
        error,
    } = &all.last().unwrap().kind
    else {
        panic!("last event is not run_end")
    };
    assert_eq!(finish_reason, &response.finish_reason);
    assert_eq!(*usage, response.usage);
    assert_eq!(*iterations, 2);
    assert!(error.is_none());
}

#[tokio::test]
async fn two_runs_get_different_run_ids() {
    let log = new_log();
    let agent = builder(Arc::new(MockModel::from_texts(["a", "b"])))
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();
    agent.run("one", Context::new()).await.unwrap();
    agent.run("two", Context::new()).await.unwrap();
    let all = events(&log);
    assert_ne!(all.first().unwrap().run_id, all.last().unwrap().run_id);
}

#[tokio::test]
async fn hooks_run_in_registration_order_for_every_event() {
    let log = new_log();
    let agent = builder(Arc::new(MockModel::from_texts(["hi"])))
        .hook(Rec::new("first", &log))
        .hook(Rec::new("second", &log))
        .build()
        .unwrap();
    agent.run("go", Context::new()).await.unwrap();

    let tags: Vec<_> = log.lock().unwrap().iter().map(|(t, _)| *t).collect();
    assert_eq!(tags.len() % 2, 0);
    for pair in tags.chunks(2) {
        assert_eq!(pair, ["first", "second"]);
    }
}

#[tokio::test]
async fn the_request_event_shows_the_projected_request() {
    let log = new_log();
    let mock = Arc::new(MockModel::from_texts(["ok"]));
    let policy = ContextPolicy::new(ContextBudget::below_floor(500, 100));
    let agent = builder(mock.clone())
        .context_policy(policy)
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();
    let old: Vec<Message> = (0..6)
        .flat_map(|i| {
            [
                Message::user(format!("q{i} {}", "w".repeat(400))),
                Message::assistant(format!("a{i} {}", "w".repeat(400))),
            ]
        })
        .collect();

    let response = agent
        .run("the task", Context::with_messages(old))
        .await
        .unwrap();

    let HookKind::BeforeModelCall { request } = &events(&log)
        .into_iter()
        .find(|e| matches!(e.kind, HookKind::BeforeModelCall { .. }))
        .unwrap()
        .kind
    else {
        unreachable!()
    };
    assert_eq!(request, &mock.requests()[0]);
    assert!(request.messages.len() < response.context.messages.len());
}

// ---------------------------------------------------------------- denial

#[tokio::test]
async fn a_denied_tool_call_never_runs_and_the_model_sees_a_paired_error() {
    let log = new_log();
    let (safe, safe_ran) = Probe::tool("safe");
    let (danger, danger_ran) = Probe::tool("danger");
    let mock = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "danger", json!({})),
            call("c2", "safe", json!({})),
        ]),
        Turn::text("understood"),
    ]));
    let agent = builder(mock.clone())
        .tool_shared(safe)
        .tool_shared(danger)
        .hook(Rec::new("a", &log).answering(|e| match &e.kind {
            HookKind::BeforeToolCall { call } if call.name == "danger" => Ok(
                HookOutcome::DenyTool(ToolDenial::new(DenialReason::Policy, "not on a Friday")),
            ),
            _ => Ok(HookOutcome::Continue),
        }))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(danger_ran.load(Ordering::SeqCst), 0);
    assert_eq!(safe_ran.load(Ordering::SeqCst), 1, "siblings still run");
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    // History pairs every call with a result, in call order; the denial is an error result.
    let results: Vec<_> = response
        .context
        .messages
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
        .collect();
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].0, "c1");
    assert!(results[0].2);
    assert!(results[0].1.contains("denied (policy)") && results[0].1.contains("not on a Friday"));
    assert_eq!(results[1], ("c2".into(), "safe ran".into(), false));
    // The next request carried it to the model.
    assert!(
        mock.requests()[1]
            .messages
            .iter()
            .any(|m| m.content().contains("not on a Friday"))
    );
    // After-hooks fire for the denied call too, with the denial attached.
    let denied = events(&log)
        .into_iter()
        .find_map(|e| match e.kind {
            HookKind::AfterToolCall { call, denial, .. } if call.name == "danger" => denial,
            _ => None,
        })
        .unwrap();
    assert_eq!(denied.reason, DenialReason::Policy);
}

#[tokio::test]
async fn the_first_denial_wins_and_later_hooks_skip_the_denied_call() {
    let log = new_log();
    let (danger, _) = Probe::tool("danger");
    let mock = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "danger", json!({}))]),
        Turn::text("ok"),
    ]));
    let deny = |e: &HookEvent| match &e.kind {
        HookKind::BeforeToolCall { .. } => Ok(HookOutcome::DenyTool(ToolDenial::new(
            DenialReason::Permission,
            "no",
        ))),
        _ => Ok(HookOutcome::Continue),
    };
    let agent = builder(mock)
        .tool_shared(danger)
        .hook(Rec::new("gate", &log).answering(deny))
        .hook(Rec::new("late", &log))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    let before: Vec<_> = log
        .lock()
        .unwrap()
        .iter()
        .filter(|(_, e)| matches!(e.kind, HookKind::BeforeToolCall { .. }))
        .map(|(t, _)| *t)
        .collect();
    assert_eq!(before, ["gate"]);
}

// ---------------------------------------------------------------- faults and cancellation

#[tokio::test]
async fn a_hook_error_is_a_framework_error_on_both_entry_points() {
    let fail = |e: &HookEvent| match &e.kind {
        HookKind::BeforeModelCall { .. } => Err(HookError::new("disk full")),
        _ => Ok(HookOutcome::Continue),
    };
    let make = || {
        let mock = Arc::new(MockModel::from_texts(["never"]));
        let agent = builder(mock.clone())
            .hook(Rec::new("a", &new_log()).answering(fail))
            .build()
            .unwrap();
        (agent, mock)
    };

    let (agent, mock) = make();
    let err = agent.run("go", Context::new()).await.unwrap_err();
    assert!(
        matches!(&err, tati::Error::Hook(e) if e.message() == "disk full"),
        "{err:?}"
    );
    assert_eq!(mock.call_count(), 0, "the model was never called");

    let (agent, _) = make();
    let streamed = drain(agent.run_stream("go", Context::new())).await;
    assert!(
        matches!(streamed.last(), Some(AgentEvent::HookFailed(e)) if e.message() == "disk full"),
        "{:?}",
        streamed.last()
    );
    assert!(!streamed.iter().any(|e| matches!(e, AgentEvent::Done(_))));
}

#[tokio::test]
async fn explicit_cancellation_still_reaches_the_run_end_hook() {
    let log = new_log();
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    let agent = builder(Arc::new(MockModel::from_texts(["never"])))
        .hook(Rec::new("a", &log).answering(move |e| {
            if matches!(e.kind, HookKind::RunStart { .. }) {
                trigger.cancel();
            }
            Ok(HookOutcome::Continue)
        }))
        .build()
        .unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    let all = events(&log);
    let HookKind::RunEnd { finish_reason, .. } = &all.last().unwrap().kind else {
        panic!("the final hook event is not run_end: {:?}", labels(&log))
    };
    assert_eq!(finish_reason, &FinishReason::Cancelled);
}

#[tokio::test]
async fn dropping_the_stream_aborts_at_once_without_a_run_end() {
    struct Guard(Arc<AtomicUsize>);
    impl Drop for Guard {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }
    struct Stuck {
        started: Arc<Notify>,
        dropped: Arc<AtomicUsize>,
        log: Log,
    }
    #[async_trait]
    impl Hook for Stuck {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            self.log.lock().unwrap().push(("stuck", event.clone()));
            if matches!(event.kind, HookKind::BeforeModelCall { .. }) {
                let _guard = Guard(self.dropped.clone());
                self.started.notify_one();
                std::future::pending::<()>().await;
            }
            Ok(HookOutcome::Continue)
        }
    }

    let log = new_log();
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicUsize::new(0));
    let agent = builder(Arc::new(MockModel::from_texts(["never"])))
        .hook(Stuck {
            started: started.clone(),
            dropped: dropped.clone(),
            log: log.clone(),
        })
        .build()
        .unwrap();

    let stream = agent.run_stream("go", Context::new());
    started.notified().await;
    drop(stream);
    tokio::time::timeout(Duration::from_secs(2), async {
        while dropped.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the stuck hook was dropped");

    assert!(
        !labels(&log).iter().any(|l| l == "run_end"),
        "{:?}",
        labels(&log)
    );
}

// ---------------------------------------------------------------- observations

fn transport() -> Turn {
    Turn::error(ModelError::Transport("refused".into()))
}

fn retrying(inner: Arc<dyn ChatModel>, clock: Arc<ManualClock>) -> Arc<dyn ChatModel> {
    Arc::new(
        Retry::builder(inner)
            .policy(
                RetryPolicy::default()
                    .with_max_attempts(4)
                    .with_initial_delay(Duration::from_millis(100))
                    .with_jitter(JitterMode::None),
            )
            .clock(clock)
            .jitter(Arc::new(FixedJitter(0.5)))
            .build()
            .unwrap(),
    )
}

#[tokio::test]
async fn retry_attempts_and_backoff_are_observed_inside_the_model_call() {
    let mut seen = Vec::new();
    for streamed in [false, true] {
        let log = new_log();
        let clock = Arc::new(ManualClock::new());
        let mock = Arc::new(MockModel::new([transport(), transport(), Turn::text("up")]));
        let agent = builder(retrying(mock.clone(), clock))
            .hook(Rec::new("a", &log))
            .build()
            .unwrap();
        if streamed {
            drain(agent.run_stream("go", Context::new())).await;
        } else {
            agent.run("go", Context::new()).await.unwrap();
        }
        seen.push(events(&log));
        assert_eq!(mock.call_count(), 3);
    }

    for all in &seen {
        let ls: Vec<_> = all.iter().map(label).collect();
        assert_eq!(
            ls,
            [
                "run_start",
                "prepare t1a0",
                "before_model t1a1",
                "retry t1a1 #1",
                "retry t1a1 #2",
                "after_model t1a1",
                "run_end"
            ]
        );
        let delays: Vec<_> = all
            .iter()
            .filter_map(|e| match &e.kind {
                HookKind::Retry(r) => Some(r.delay),
                _ => None,
            })
            .collect();
        assert_eq!(
            delays,
            [Duration::from_millis(100), Duration::from_millis(200)]
        );
    }
}

#[tokio::test]
async fn a_retry_observer_injected_into_retry_sees_each_backoff() {
    use tati::model::{ChatRequest, RetryControl, RetryEvent, RetryObserver};

    struct Count(Mutex<Vec<RetryEvent>>);
    #[async_trait]
    impl RetryObserver for Count {
        async fn on_retry(&self, event: &RetryEvent) -> RetryControl {
            self.0.lock().unwrap().push(event.clone());
            RetryControl::Continue
        }
    }
    let observer = Arc::new(Count(Mutex::new(Vec::new())));
    let mock = Arc::new(MockModel::new([transport(), Turn::text("up")]));
    let model = Retry::builder(mock)
        .policy(RetryPolicy::default().with_initial_delay(Duration::from_millis(100)))
        .clock(Arc::new(ManualClock::new()))
        .jitter(Arc::new(FixedJitter(0.0)))
        .observer(observer.clone())
        .build()
        .unwrap();

    model
        .chat(ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap();

    let seen = observer.0.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].attempt, 1);
    assert!(matches!(seen[0].error, ModelError::Transport(_)));
}

#[tokio::test]
async fn an_error_after_streamed_output_is_not_retried_and_not_observed() {
    let log = new_log();
    let mock = Arc::new(MockModel::new([
        Turn::text("partial").fail_mid_stream(ModelError::Transport("cut".into())),
        Turn::text("never used"),
    ]));
    let agent = builder(retrying(mock.clone(), Arc::new(ManualClock::new())))
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(mock.call_count(), 1);
    assert!(!labels(&log).iter().any(|l| l.starts_with("retry")));
}

#[tokio::test]
async fn context_overflow_and_the_smaller_retry_are_observed() {
    let log = new_log();
    let mock = Arc::new(MockModel::new([
        Turn::error(ModelError::ContextOverflow("too long".into())),
        Turn::text("ok"),
    ]));
    let policy = ContextPolicy::new(ContextBudget::below_floor(4_000, 100));
    let agent = builder(mock)
        .context_policy(policy)
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();
    let old: Vec<Message> = (0..6)
        .flat_map(|i| {
            [
                Message::user(format!("q{i} {}", "w".repeat(400))),
                Message::assistant(format!("a{i} {}", "w".repeat(400))),
            ]
        })
        .collect();

    agent.run("go", Context::with_messages(old)).await.unwrap();

    assert_eq!(
        labels(&log),
        [
            "run_start",
            "prepare t1a0",
            "before_model t1a1",
            "after_model t1a1",
            "overflow t1a1 true",
            "before_model t1a2",
            "after_model t1a2",
            "run_end"
        ]
    );
}

#[tokio::test]
async fn a_tool_repair_is_observed_with_its_problem() {
    let log = new_log();
    let (safe, _) = Probe::tool("safe");
    let mock = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "nope", json!({}))]),
        Turn::text("fixed"),
    ]));
    let agent = builder(mock)
        .tool_shared(safe)
        .tool_repair(ToolRepairPolicy::new(1))
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    let problem = events(&log)
        .into_iter()
        .find_map(|e| match e.kind {
            HookKind::ToolRepair { problem } => Some(problem),
            _ => None,
        })
        .expect("a repair event");
    assert!(problem.contains("nope"), "{problem}");
}

// ---------------------------------------------------------------- request contribution

fn contributing(text: String) -> impl Fn(&HookEvent) -> Result<HookOutcome, HookError> {
    move |e| match e.kind {
        HookKind::PrepareRequest => Ok(HookOutcome::AddToRequest(text.clone())),
        _ => Ok(HookOutcome::Continue),
    }
}

#[tokio::test]
async fn hook_text_joins_the_system_prompt_and_is_seen_in_the_request_event() {
    let log = new_log();
    let mock = Arc::new(MockModel::from_texts(["ok"]));
    let agent = builder(mock.clone())
        .hook(Rec::new("a", &log).answering(contributing("Today is Monday.".into())))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    let system = mock.requests()[0].messages[0].content().to_owned();
    assert!(system.starts_with("Be brief."), "{system}");
    assert!(system.ends_with("Today is Monday."), "{system}");
    assert!(
        events(&log)
            .iter()
            .any(|e| matches!(&e.kind, HookKind::BeforeModelCall { request } if request == &mock.requests()[0]))
    );
}

#[tokio::test]
async fn hook_text_is_capped() {
    let mock = Arc::new(MockModel::from_texts(["ok"]));
    let agent = builder(mock.clone())
        .hook(Rec::new("a", &new_log()).answering(contributing("é".repeat(10_000))))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    let system = mock.requests()[0].messages[0].content().to_owned();
    let added = system.strip_prefix("Be brief.").unwrap().trim_start();
    assert_eq!(added.chars().count(), tati::runtime::MAX_CONTRIBUTION_CHARS);
}

#[tokio::test]
async fn hook_text_cannot_bypass_the_budget() {
    let mock = Arc::new(MockModel::from_texts(["never"]));
    // 300 tokens fit the protected payload; the contribution (about 750 tokens) does not.
    let policy = ContextPolicy::new(ContextBudget::below_floor(600, 100));
    let agent = builder(mock.clone())
        .context_policy(policy)
        .hook(Rec::new("a", &new_log()).answering(contributing("w".repeat(3_000))))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    assert!(matches!(
        response.error,
        Some(ModelError::ContextBudgetExceeded { .. })
    ));
    assert_eq!(mock.call_count(), 0, "nothing was sent");
}

// ---------------------------------------------------------------- review fixes

use tati::agent::CancelPolicy;
use tati::model::{
    ChatRequest, ChatResponse, ChatStream, ConcurrencyLimit, OpenAiCompatClient, ToolCallMode,
};

mod common;
use common::{StubReply, StubServer, completion};

struct DropGuard(Arc<AtomicUsize>);
impl Drop for DropGuard {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A tool that ignores its cancellation token and never finishes.
struct Hangs {
    started: Arc<Notify>,
    dropped: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for Hangs {
    fn name(&self) -> &str {
        "slow"
    }
    fn description(&self) -> &str {
        "hangs"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let _guard = DropGuard(self.dropped.clone());
        self.started.notify_one();
        std::future::pending::<()>().await;
        Ok(ToolOutput::new("never"))
    }
}

/// A tool whose calls need approval, which the loop turns into an error result.
struct NeedsApproval;

#[async_trait]
impl Tool for NeedsApproval {
    fn name(&self) -> &str {
        "needs"
    }
    fn description(&self) -> &str {
        "needs approval"
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    fn approval(&self) -> tati::tool::Approval {
        tati::tool::Approval::Always
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("ran"))
    }
}

/// Fails the first call per task text with a transport error, then answers.
struct FlakyOnce {
    failed: Mutex<Vec<String>>,
}

#[async_trait]
impl ChatModel for FlakyOnce {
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
        let key = request.messages.last().unwrap().content().to_owned();
        let first = {
            let mut failed = self.failed.lock().unwrap();
            let first = !failed.contains(&key);
            failed.push(key);
            first
        };
        tokio::task::yield_now().await;
        if first {
            return Err(ModelError::Transport("refused".into()));
        }
        MockModel::new([Turn::text("ok")]).chat(request).await
    }
}

fn retry_with(inner: Arc<dyn ChatModel>, limit: Option<ConcurrencyLimit>) -> Arc<Retry> {
    let mut builder = Retry::builder(inner)
        .policy(
            RetryPolicy::default()
                .with_initial_delay(Duration::from_millis(100))
                .with_jitter(JitterMode::None),
        )
        .clock(Arc::new(ManualClock::new()));
    if let Some(limit) = limit {
        builder = builder.limit(limit);
    }
    Arc::new(builder.build().unwrap())
}

fn retry_labels(log: &Log) -> Vec<(u64, u32)> {
    events(log)
        .iter()
        .filter_map(|e| match &e.kind {
            HookKind::Retry(r) => Some((e.run_id, r.attempt)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_fault_in_the_first_retry_hook_stops_before_the_next_attempt() {
    let mock = Arc::new(MockModel::new([transport(), Turn::text("never")]));
    let agent = builder(retrying(mock.clone(), Arc::new(ManualClock::new())))
        .hook(Rec::new("a", &new_log()).answering(|e| match e.kind {
            HookKind::Retry(_) => Err(HookError::new("stop")),
            _ => Ok(HookOutcome::Continue),
        }))
        .build()
        .unwrap();

    let err = agent.run("go", Context::new()).await.unwrap_err();

    assert!(matches!(err, tati::Error::Hook(_)), "{err:?}");
    assert_eq!(mock.call_count(), 1, "no second attempt was sent");
}

#[tokio::test]
async fn the_endpoint_permit_is_free_while_a_retry_hook_runs() {
    let limit = ConcurrencyLimit::new(1);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let probe = limit.clone();
    let sink = seen.clone();
    let mock = Arc::new(MockModel::new([transport(), Turn::text("up")]));
    let agent = builder(retry_with(mock, Some(limit)))
        .hook(Rec::new("a", &new_log()).answering(move |e| {
            if matches!(e.kind, HookKind::Retry(_)) {
                sink.lock().unwrap().push(probe.available());
            }
            Ok(HookOutcome::Continue)
        }))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    assert_eq!(*seen.lock().unwrap(), [1]);
}

#[tokio::test]
async fn overlapping_runs_on_one_retry_model_each_see_only_their_own_backoffs() {
    let shared: Arc<dyn ChatModel> = retry_with(
        Arc::new(FlakyOnce {
            failed: Mutex::new(Vec::new()),
        }),
        None,
    );
    let (log_a, log_b) = (new_log(), new_log());
    let a = builder(shared.clone())
        .hook(Rec::new("a", &log_a))
        .build()
        .unwrap();
    let b = builder(shared).hook(Rec::new("b", &log_b)).build().unwrap();

    let (ra, rb) = tokio::join!(
        a.run("task a", Context::new()),
        b.run("task b", Context::new())
    );
    ra.unwrap();
    rb.unwrap();

    for log in [&log_a, &log_b] {
        let own = events(log)[0].run_id;
        assert_eq!(retry_labels(log), [(own, 1)]);
    }
}

/// Polls an unrelated `Retry` call inline before delegating the real call.
struct Meddler {
    inner: Arc<dyn ChatModel>,
    other: Arc<Retry>,
}

#[async_trait]
impl ChatModel for Meddler {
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
        self.inner.chat(request).await
    }
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        self.other
            .chat(ChatRequest::new(vec![Message::user("unrelated")]))
            .await?;
        self.inner.chat_stream(request).await
    }
}

/// Hands the real call to another task.
struct Spawner(Arc<dyn ChatModel>);

#[async_trait]
impl ChatModel for Spawner {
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
        self.0.chat(request).await
    }
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let model = self.0.clone();
        tokio::spawn(async move { model.chat_stream(request).await })
            .await
            .map_err(|e| ModelError::Transport(e.to_string()))?
    }
}

#[tokio::test]
async fn an_unrelated_retry_polled_inline_is_not_attributed_to_the_run() {
    let log = new_log();
    let other = retry_with(
        Arc::new(MockModel::new([transport(), Turn::text("fine")])),
        None,
    );
    let model = Arc::new(Meddler {
        inner: Arc::new(MockModel::from_texts(["ok"])),
        other,
    });
    let agent = builder(model).hook(Rec::new("a", &log)).build().unwrap();

    agent.run("go", Context::new()).await.unwrap();

    assert!(retry_labels(&log).is_empty(), "{:?}", labels(&log));
}

#[tokio::test]
async fn backoffs_survive_a_wrapper_that_spawns_the_call() {
    let log = new_log();
    let inner = retry_with(
        Arc::new(MockModel::new([transport(), Turn::text("ok")])),
        None,
    );
    let agent = builder(Arc::new(Spawner(inner)))
        .hook(Rec::new("a", &log))
        .build()
        .unwrap();

    agent.run("go", Context::new()).await.unwrap();

    assert_eq!(retry_labels(&log).len(), 1, "{:?}", labels(&log));
}

#[tokio::test]
async fn a_hook_awaiting_after_a_tool_does_not_block_cancelling_a_sibling() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicUsize::new(0));
    let hook_in = Arc::new(Notify::new());
    let gate = Arc::new(Notify::new());
    let (fast, _) = Probe::tool("fast");

    struct Gated {
        hook_in: Arc<Notify>,
        gate: Arc<Notify>,
    }
    #[async_trait]
    impl Hook for Gated {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(&event.kind, HookKind::AfterToolCall { call, .. } if call.name == "fast") {
                self.hook_in.notify_one();
                self.gate.notified().await;
            }
            Ok(HookOutcome::Continue)
        }
    }

    let mock = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "fast", json!({})),
            call("c2", "slow", json!({})),
        ]),
        Turn::text("never"),
    ]));
    let agent = builder(mock)
        .tool_shared(fast)
        .tool(Hangs {
            started: started.clone(),
            dropped: dropped.clone(),
        })
        .hook(Gated {
            hook_in: hook_in.clone(),
            gate: gate.clone(),
        })
        .build()
        .unwrap();
    let cancel = CancellationToken::new();

    let run = tokio::spawn({
        let cancel = cancel.clone();
        async move { agent.run_with_cancel("go", Context::new(), cancel).await }
    });
    started.notified().await;
    hook_in.notified().await;
    cancel.cancel();

    tokio::time::timeout(Duration::from_secs(2), async {
        while dropped.load(Ordering::SeqCst) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the sibling tool was aborted while the hook was still waiting");
    gate.notify_one();
    let response = run.await.unwrap().unwrap();
    assert_eq!(response.finish_reason, FinishReason::Cancelled);
}

#[tokio::test]
async fn a_hook_that_cancels_while_preparing_yields_cancelled_not_a_budget_error() {
    let mock = Arc::new(MockModel::from_texts(["never"]));
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    let policy = ContextPolicy::new(ContextBudget::below_floor(600, 100));
    let agent = builder(mock.clone())
        .context_policy(policy)
        .hook(Rec::new("a", &new_log()).answering(move |e| {
            if matches!(e.kind, HookKind::PrepareRequest) {
                trigger.cancel();
                return Ok(HookOutcome::AddToRequest("w".repeat(3_000)));
            }
            Ok(HookOutcome::Continue)
        }))
        .build()
        .unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(mock.call_count(), 0);
}

#[tokio::test]
async fn a_hook_that_cancels_before_dispatch_launches_no_later_tool() {
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    let (later, later_ran) = Probe::tool("later");
    let mock = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "needs", json!({})),
            call("c2", "later", json!({})),
        ]),
        Turn::text("never"),
    ]));
    let agent = builder(mock)
        .tool(NeedsApproval)
        .tool_shared(later)
        .cancel_policy(CancelPolicy::AfterToolBatch)
        .hook(Rec::new("deny", &new_log()).answering(|e| {
            Ok(match &e.kind {
                HookKind::BeforeToolCall { call } if call.name == "needs" => {
                    HookOutcome::DenyTool(ToolDenial::new(DenialReason::Policy, "no"))
                }
                _ => HookOutcome::Continue,
            })
        }))
        .hook(Rec::new("a", &new_log()).answering(move |e| {
            if matches!(&e.kind, HookKind::AfterToolCall { call, .. } if call.name == "needs") {
                trigger.cancel();
            }
            Ok(HookOutcome::Continue)
        }))
        .build()
        .unwrap();

    let response = agent
        .run_with_cancel("go", Context::new(), cancel)
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Cancelled);
    assert_eq!(later_ran.load(Ordering::SeqCst), 0);
    assert_valid_pairs(&response.context.messages);
}

fn assert_valid_pairs(messages: &[Message]) {
    let calls: usize = messages.iter().map(|m| m.tool_calls().len()).sum();
    let results = messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .count();
    assert_eq!(calls, results);
}

fn prompt_json_agent(stub: &StubServer, policy: Option<ContextPolicy>, hook: Rec) -> Agent {
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .tool_call_mode(ToolCallMode::PromptJson)
        .build()
        .unwrap();
    let (safe, _) = Probe::tool("safe");
    let mut b = builder(Arc::new(client)).tool_shared(safe).hook(hook);
    if let Some(policy) = policy {
        b = b.context_policy(policy);
    }
    b.build().unwrap()
}

fn answer() -> StubReply {
    StubReply::json(completion("m", "{\"final\": \"ok\"}", "stop", (5, 1)))
}

#[tokio::test]
async fn the_request_event_matches_what_the_prompt_json_client_puts_on_the_wire() {
    let stub = StubServer::start(vec![answer()]).await;
    let log = new_log();
    let agent = prompt_json_agent(&stub, None, Rec::new("a", &log));

    agent.run("go", Context::new()).await.unwrap();

    let body = stub.requests()[0].body.clone();
    let wire: Vec<(String, String)> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap().to_owned(),
                m["content"].as_str().unwrap_or_default().to_owned(),
            )
        })
        .collect();
    let seen = events(&log)
        .into_iter()
        .find_map(|e| match e.kind {
            HookKind::BeforeModelCall { request } => Some(request),
            _ => None,
        })
        .unwrap();
    let observed: Vec<(String, String)> = seen
        .messages
        .iter()
        .map(|m| {
            let role = match m {
                Message::System { .. } => "system",
                Message::User { .. } => "user",
                Message::Assistant { .. } => "assistant",
                _ => "tool",
            };
            (role.to_owned(), m.content().to_owned())
        })
        .collect();
    assert_eq!(observed, wire);
    assert!(body.get("tools").is_none());
    assert!(seen.tools.is_empty());
}

#[tokio::test]
async fn hook_text_cannot_use_up_room_the_prompt_json_protocol_needs() {
    // Find how big the protocol text is, then leave only a sliver of headroom for it.
    let stub = StubServer::start(vec![answer()]).await;
    prompt_json_agent(&stub, None, Rec::new("a", &new_log()))
        .run("go", Context::new())
        .await
        .unwrap();
    let system = stub.requests()[0].body["messages"][0]["content"]
        .as_str()
        .unwrap()
        .len();
    let protocol_tokens = (system - "Be brief.".len()) / 4;
    assert!(protocol_tokens > 50, "{protocol_tokens}");

    let stub = StubServer::start(vec![answer()]).await;
    // Room for the plain request and the contribution, but not for the protocol text too.
    let window = 100 + 100 + protocol_tokens / 2;
    let policy = ContextPolicy::new(ContextBudget::below_floor(window, 100));
    let agent = prompt_json_agent(
        &stub,
        Some(policy),
        Rec::new("a", &new_log()).answering(contributing("w".repeat(400))),
    );

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::ContextWindowExceeded);
    assert!(stub.requests().is_empty(), "nothing was sent");
}

#[tokio::test]
async fn the_request_event_carries_the_clients_default_options_even_through_retry() {
    use tati::model::{GenerationOptions, Thinking};

    for wrap in [false, true] {
        let stub = StubServer::start(vec![answer()]).await;
        let client = OpenAiCompatClient::builder(tati::model::LLAMA_SERVER_URL, "m")
            .dialect(tati::model::LlamaServerDialect)
            .base_url(stub.base_url())
            .default_options(GenerationOptions {
                temperature: Some(0.7),
                top_k: Some(20),
                thinking: Some(Thinking::Off),
                ..Default::default()
            })
            .build()
            .unwrap();
        let model: Arc<dyn ChatModel> = if wrap {
            Arc::new(Retry::builder(Arc::new(client)).build().unwrap())
        } else {
            Arc::new(client)
        };
        let log = new_log();
        let agent = builder(model).hook(Rec::new("a", &log)).build().unwrap();

        agent.run("go", Context::new()).await.unwrap();

        let seen = events(&log)
            .into_iter()
            .find_map(|e| match e.kind {
                HookKind::BeforeModelCall { request } => Some(request),
                _ => None,
            })
            .unwrap();
        let body = stub.requests()[0].body.clone();
        assert_eq!(seen.options.temperature, Some(0.7), "retry wrapped: {wrap}");
        assert_eq!(seen.options.top_k, Some(20));
        assert_eq!(seen.options.thinking, Some(Thinking::Off));
        // What the hook saw is what went on the wire.
        assert_eq!(body["temperature"], 0.7);
        assert_eq!(body["top_k"], 20);
        assert_eq!(
            body["chat_template_kwargs"],
            json!({"enable_thinking": false})
        );
    }
}
