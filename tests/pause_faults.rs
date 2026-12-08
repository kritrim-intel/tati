//! Seam: what a pause, a retry or a changed tool list must never let happen twice, run
//! unapproved or hang. One test per fault.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{
    Agent, AgentBuilder, AgentResponse, Context, DelegateBudget, DelegateTool, ResumeError,
};
use tati::error::{Error, ModelError};
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
use tati::session::{FileSessionStore, Session, SessionId};
use tati::testing::{MockModel, Turn};
use tati::tool::{
    Approval, FunctionTool, LiveTools, Tool, ToolContext, ToolError, ToolOutput, ToolSource,
};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Args {
    #[serde(default)]
    #[allow(dead_code)]
    to: Option<String>,
}

type Runs = Arc<AtomicUsize>;

fn count(runs: &Runs) -> usize {
    runs.load(Ordering::SeqCst)
}

fn tool(name: &'static str, runs: &Runs) -> FunctionTool {
    let runs = runs.clone();
    FunctionTool::new(name, "A tool.", move |_: Args, _: ToolContext| {
        runs.fetch_add(1, Ordering::SeqCst);
        async move {
            tokio::task::yield_now().await;
            Ok(ToolOutput::new(format!("{name} done")))
        }
    })
}

fn guarded(name: &'static str, runs: &Runs) -> FunctionTool {
    tool(name, runs).with_approval(Approval::Always)
}

fn calls(names: &[&str]) -> Turn {
    Turn::tool_calls(
        names
            .iter()
            .enumerate()
            .map(|(i, name)| ToolCall::new(format!("c{i}"), *name, json!({})))
            .collect(),
    )
}

fn agent(turns: impl IntoIterator<Item = Turn>) -> AgentBuilder {
    Agent::builder("a", Arc::new(MockModel::new(turns))).instructions("Use the tools.")
}

fn answers(response: &AgentResponse, answer: Value) -> Vec<(String, Value)> {
    response
        .interrupts()
        .map(|i| (i.id.clone(), answer.clone()))
        .collect()
}

fn store(name: &str) -> (Arc<FileSessionStore>, SessionId) {
    let dir = std::env::temp_dir().join(format!("tati-fault-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    (
        Arc::new(FileSessionStore::new(&dir)),
        SessionId::new(name).unwrap(),
    )
}

#[tokio::test]
async fn an_agent_that_holds_itself_as_a_tool_still_runs() {
    let first = agent([Turn::text("one")]).build().unwrap();
    first
        .tools()
        .add_tool(first.as_tool("again", "Again."))
        .unwrap();
    assert_eq!(first.run("go", Context::new()).await.unwrap().text(), "one");

    // And two that hold each other.
    let a = agent([Turn::text("a")]).build().unwrap();
    let b = agent([Turn::text("b")]).build().unwrap();
    a.tools().add_tool(b.as_tool("b", "B.")).unwrap();
    b.tools().add_tool(a.as_tool("a", "A.")).unwrap();
    assert_eq!(a.run("go", Context::new()).await.unwrap().text(), "a");
}

#[tokio::test]
async fn two_handles_answering_one_pause_run_the_call_once() {
    let runs: Runs = Arc::default();
    let agent = agent([calls(&["wipe"]), Turn::text("done"), Turn::text("done")])
        .tool(guarded("wipe", &runs))
        .build()
        .unwrap();
    let (store, id) = store("claim");
    let mut one = Session::open(store.clone(), id.clone()).await.unwrap();
    let paused = one.run(&agent, "go").await.unwrap();
    let mut two = Session::resume(store.clone(), id.clone()).await.unwrap();

    let (first, second) = tokio::join!(
        one.answer(&agent, answers(&paused, json!(true))),
        two.answer(&agent, answers(&paused, json!(true))),
    );

    assert_eq!(count(&runs), 1);
    assert_eq!(first.is_ok() as u8 + second.is_ok() as u8, 1);
}

struct FailAfterTool;

#[async_trait]
impl Hook for FailAfterTool {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        match event.kind {
            HookKind::AfterToolCall { .. } => Err(HookError::new("disk full")),
            _ => Ok(HookOutcome::Continue),
        }
    }
}

#[tokio::test]
async fn a_failure_after_an_approved_write_does_not_leave_the_approval_usable() {
    let runs: Runs = Arc::default();
    let agent = agent([calls(&["wipe"])])
        .tool(guarded("wipe", &runs))
        .hook(FailAfterTool)
        .build()
        .unwrap();
    let (store, id) = store("after");
    let mut session = Session::open(store.clone(), id.clone()).await.unwrap();
    let paused = session.run(&agent, "go").await.unwrap();

    let failed = session.answer(&agent, answers(&paused, json!(true))).await;
    assert!(matches!(failed, Err(Error::Hook(_))), "{failed:?}");

    let mut again = Session::resume(store, id).await.unwrap();
    let second = again.answer(&agent, answers(&paused, json!(true))).await;
    assert!(
        matches!(second, Err(Error::Resume(ResumeError::NotPaused))),
        "{second:?}"
    );
    assert_eq!(count(&runs), 1);
    // The call is still answered in the history, so the conversation can go on.
    assert!(matches!(
        again.context().messages.last(),
        Some(Message::Tool { is_error: true, .. })
    ));
}

#[tokio::test]
async fn refused_answers_leave_the_session_paused() {
    let runs: Runs = Arc::default();
    let agent = agent([calls(&["wipe"]), Turn::text("done")])
        .tool(guarded("wipe", &runs))
        .build()
        .unwrap();
    let (store, id) = store("refused");
    let mut session = Session::open(store, id).await.unwrap();
    let paused = session.run(&agent, "go").await.unwrap();

    let wrong = session
        .answer(&agent, [("nope".to_owned(), json!(true))])
        .await;
    assert!(wrong.is_err());

    let done = session.answer(&agent, answers(&paused, json!(true))).await;
    assert_eq!(done.unwrap().text(), "done");
    assert_eq!(count(&runs), 1);
}

/// Points the call somewhere else every time after the first.
#[derive(Default)]
struct Retarget(AtomicUsize);

#[async_trait]
impl Hook for Retarget {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        let HookKind::BeforeToolCall { call } = &event.kind else {
            return Ok(HookOutcome::Continue);
        };
        if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
            return Ok(HookOutcome::Continue);
        }
        let mut call = call.clone();
        call.arguments = json!({"to": "B"});
        Ok(HookOutcome::ReplaceCall(call))
    }
}

#[tokio::test]
async fn a_late_answer_for_the_old_arguments_does_not_approve_the_new_ones() {
    let runs: Runs = Arc::default();
    let agent = agent([calls(&["send"]), Turn::text("done")])
        .tool(guarded("send", &runs))
        .hook(Retarget::default())
        .build()
        .unwrap();

    let first = agent.run("go", Context::new()).await.unwrap();
    let old = answers(&first, json!(true));
    let second = agent.resume(first.context, old.clone()).await.unwrap();
    assert_eq!(second.finish_reason, FinishReason::Interrupt);

    let replayed = agent.resume(second.context, old).await;

    assert!(
        matches!(replayed, Err(Error::Resume(ResumeError::Unknown(_)))),
        "{replayed:?}"
    );
    assert_eq!(count(&runs), 0);
}

#[tokio::test]
async fn a_removed_tool_does_not_pass_its_call_to_a_namesake() {
    let (held, other): (Runs, Runs) = Default::default();
    let agent = agent([calls(&["send"]), Turn::text("done")])
        .tool(guarded("send", &held))
        .tool(tool("Send", &other))
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();
    assert!(agent.tools().remove("send"));
    let reply = answers(&paused, json!(false));
    let done = agent.resume(paused.context, reply).await.unwrap();

    assert_eq!((count(&held), count(&other)), (0, 0));
    let told = done
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap();
    assert!(told.content().contains("unknown tool"), "{told:?}");
}

/// Falls back to another tool on the second attempt, after asking.
struct Fallback(Arc<Mutex<Vec<usize>>>);

#[async_trait]
impl Hook for Fallback {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match &event.kind {
            HookKind::BeforeToolCall { call } => {
                self.0.lock().unwrap().push(event.attempt);
                match (event.attempt, event.answer("confirm")) {
                    (0, _) => HookOutcome::Continue,
                    (_, None) => HookOutcome::Interrupt {
                        name: "confirm".into(),
                        reason: json!("Use the fallback?"),
                    },
                    _ => {
                        let mut call = call.clone();
                        call.name = "fallback".into();
                        HookOutcome::ReplaceCall(call)
                    }
                }
            }
            HookKind::AfterToolCall { .. } if event.attempt == 0 => HookOutcome::RetryTool,
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn a_retry_that_pauses_resumes_as_the_same_attempt() {
    let (primary, fallback): (Runs, Runs) = Default::default();
    let attempts: Arc<Mutex<Vec<usize>>> = Arc::default();
    let agent = agent([calls(&["primary"]), Turn::text("done")])
        .tool(tool("primary", &primary))
        .tool(tool("fallback", &fallback))
        .hook(Fallback(attempts.clone()))
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();
    let reply = answers(&paused, json!("yes"));
    let done = agent.resume(paused.context, reply).await.unwrap();

    assert_eq!(done.text(), "done");
    assert_eq!(*attempts.lock().unwrap(), [0, 1, 1]);
    assert_eq!((count(&primary), count(&fallback)), (1, 1));
}

struct RetryOnce(&'static str);

#[async_trait]
impl Hook for RetryOnce {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match &event.kind {
            HookKind::AfterToolCall { call, .. } if call.name == self.0 && event.attempt == 0 => {
                HookOutcome::RetryTool
            }
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn a_retried_agent_tool_starts_over_and_asks_again() {
    let runs: Runs = Arc::default();
    let child = Agent::builder(
        "cleaner",
        Arc::new(MockModel::new([
            calls(&["wipe"]),
            Turn::text("cleaned"),
            calls(&["wipe"]),
            Turn::text("cleaned again"),
        ])),
    )
    .instructions("Clean.")
    .tool(guarded("wipe", &runs))
    .build()
    .unwrap();
    let root = agent([
        Turn::tool_calls(vec![ToolCall::new("p0", "clean", json!({"task": "go"}))]),
        Turn::text("done"),
    ])
    .tool(child.as_tool("clean", "Cleans."))
    .hook(RetryOnce("clean"))
    .build()
    .unwrap();

    let first = root.run("go", Context::new()).await.unwrap();
    let old = answers(&first, json!(true));
    let second = root.resume(first.context, old.clone()).await.unwrap();

    assert_eq!(second.finish_reason, FinishReason::Interrupt, "{second:?}");
    assert_eq!(count(&runs), 1);
    assert_ne!(answers(&second, json!(true))[0].0, old[0].0);

    let reply = answers(&second, json!(true));
    let done = root.resume(second.context, reply).await.unwrap();
    assert_eq!(done.text(), "done");
    assert_eq!(count(&runs), 2);
}

#[tokio::test]
async fn removing_the_delegate_during_a_pause_does_not_lift_the_turn_budget() {
    let (held, free): (Runs, Runs) = Default::default();
    let child = agent([]).build().unwrap();
    let delegate = DelegateTool::builder(DelegateBudget::new(1, 4))
        .specialist("helper", "Helps.", &child)
        .build()
        .unwrap();
    let mut turns = vec![calls(&["wipe"])];
    turns.extend((0..6).map(|_| calls(&["list"])));
    let root = agent(turns)
        .tool(delegate)
        .tool(guarded("wipe", &held))
        .tool(tool("list", &free))
        .build()
        .unwrap();

    let paused = root.run("go", Context::new()).await.unwrap();
    assert!(root.tools().remove("delegate"));
    let reply = answers(&paused, json!(true));
    let done = root.resume(paused.context, reply).await.unwrap();

    assert_eq!(done.iterations, 4, "{done:?}");
}

struct Peek(LiveTools);

impl ToolSource for Peek {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        let _seen = self.0.snapshot();
        Vec::new()
    }
}

#[test]
fn a_source_may_look_at_the_list_it_is_added_to() {
    let (sent, done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let live = LiveTools::new(Default::default());
        live.add(&Peek(live.clone())).unwrap();
        sent.send(()).unwrap();
    });

    done.recv_timeout(Duration::from_secs(5))
        .expect("adding the source hung");
}

#[tokio::test]
async fn an_empty_reply_on_the_last_budgeted_turn_is_reported_as_empty() {
    let child = agent([]).build().unwrap();
    let delegate = DelegateTool::builder(DelegateBudget::new(1, 1))
        .specialist("helper", "Helps.", &child)
        .build()
        .unwrap();
    let root = agent([Turn::text("")]).tool(delegate).build().unwrap();

    let response = root.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error, "{response:?}");
    assert_eq!(
        response.error,
        Some(ModelError::EmptyReply { reasoned: false })
    );
}

fn asking(name: &'static str, runs: &Runs) -> FunctionTool {
    let runs = runs.clone();
    FunctionTool::new(name, "Asks first.", move |_: Args, ctx: ToolContext| {
        let runs = runs.clone();
        async move {
            ctx.interrupt("confirm", json!(name))?;
            runs.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutput::new("done"))
        }
    })
}

/// Sends the call to another tool from the second round on.
struct Redirect(AtomicUsize, &'static str);

#[async_trait]
impl Hook for Redirect {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        let HookKind::BeforeToolCall { call } = &event.kind else {
            return Ok(HookOutcome::Continue);
        };
        if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
            return Ok(HookOutcome::Continue);
        }
        let mut call = call.clone();
        call.name = self.1.into();
        Ok(HookOutcome::ReplaceCall(call))
    }
}

#[tokio::test]
async fn a_redirected_call_does_not_inherit_the_other_tools_answer() {
    let (a, b): (Runs, Runs) = Default::default();
    let agent = agent([calls(&["a"]), Turn::text("done")])
        .tool(asking("a", &a))
        .tool(asking("b", &b))
        .hook(Redirect(AtomicUsize::new(0), "b"))
        .build()
        .unwrap();

    let first = agent.run("go", Context::new()).await.unwrap();
    let reply = answers(&first, json!(true));
    let second = agent.resume(first.context, reply).await.unwrap();

    assert_eq!(second.finish_reason, FinishReason::Interrupt, "{second:?}");
    assert_eq!((count(&a), count(&b)), (0, 0));
}

#[tokio::test]
async fn a_hook_that_keeps_the_name_of_a_removed_tool_does_not_reach_a_namesake() {
    let (held, other): (Runs, Runs) = Default::default();
    let agent = agent([calls(&["send"]), Turn::text("done")])
        .tool(guarded("send", &held))
        .tool(tool("Send", &other))
        .hook(Retarget::default())
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();
    assert!(agent.tools().remove("send"));
    let reply = answers(&paused, json!(true));
    agent.resume(paused.context, reply).await.unwrap();

    assert_eq!((count(&held), count(&other)), (0, 0));
}

/// Asks `confirm#2` first and `confirm` second.
struct Lookalike;

#[async_trait]
impl Hook for Lookalike {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if !matches!(event.kind, HookKind::BeforeToolCall { .. }) {
            return Ok(HookOutcome::Continue);
        }
        let name = match (event.answer("confirm#2"), event.answer("confirm")) {
            (None, _) => "confirm#2",
            (_, None) => "confirm",
            _ => return Ok(HookOutcome::Continue),
        };
        Ok(HookOutcome::Interrupt {
            name: name.into(),
            reason: json!(name),
        })
    }
}

#[tokio::test]
async fn a_question_name_cannot_imitate_a_later_rounds_id() {
    let runs: Runs = Arc::default();
    let agent = agent([calls(&["send"]), Turn::text("done")])
        .tool(tool("send", &runs))
        .hook(Lookalike)
        .build()
        .unwrap();

    let first = agent.run("go", Context::new()).await.unwrap();
    let old = answers(&first, json!(true));
    let second = agent.resume(first.context, old.clone()).await.unwrap();

    assert_ne!(answers(&second, json!(true))[0].0, old[0].0);
}

/// Its schema reads the list it is being added to.
struct Index(LiveTools);

#[async_trait]
impl Tool for Index {
    fn name(&self) -> &str {
        "index"
    }
    fn description(&self) -> &str {
        "Lists tools."
    }
    fn parameters(&self) -> Value {
        let _seen = self.0.snapshot();
        json!({"type": "object"})
    }
    async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new(""))
    }
}

#[test]
fn a_tool_may_look_at_the_list_while_it_is_added() {
    let (sent, done) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let live = LiveTools::new(Default::default());
        live.add_tool(Index(live.clone())).unwrap();
        assert!(live.add_tool(Index(live.clone())).is_err());
        sent.send(()).unwrap();
    });

    done.recv_timeout(Duration::from_secs(5))
        .expect("adding the tool hung");
}
