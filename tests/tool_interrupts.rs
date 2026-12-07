//! Seam: `Agent::run` pausing on a question and `Agent::resume` carrying on.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{
    Agent, AgentBuilder, AgentResponse, Context, DelegateBudget, DelegateTool, ResumeError,
};
use tati::error::Error;
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome, ToolExecution};
use tati::session::{FileSessionStore, Session, SessionId};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolContext, ToolOutput};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

type Runs = Arc<AtomicUsize>;

fn tool(name: &'static str, runs: &Runs) -> FunctionTool {
    let runs = runs.clone();
    FunctionTool::new(name, "A tool.", move |_: NoArgs, _: ToolContext| {
        runs.fetch_add(1, Ordering::SeqCst);
        async move { Ok(ToolOutput::new(format!("{name} done"))) }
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

fn results(context: &Context) -> Vec<&str> {
    context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .map(Message::content)
        .collect()
}

#[tokio::test]
async fn approval_pauses_and_finished_siblings_do_not_run_again() {
    let (free, held): (Runs, Runs) = Default::default();
    let agent = agent([calls(&["wipe", "list"]), Turn::text("done")])
        .tool(guarded("wipe", &held))
        .tool(tool("list", &free))
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(paused.finish_reason, FinishReason::Interrupt);
    assert_eq!(
        (held.load(Ordering::SeqCst), free.load(Ordering::SeqCst)),
        (0, 1)
    );
    // The unanswered reply stays out of the history.
    assert_eq!(paused.context.messages.len(), 1);

    let reply = answers(&paused, json!(true));
    let done = agent.resume(paused.context, reply).await.unwrap();

    assert_eq!(done.text(), "done");
    assert_eq!(results(&done.context), ["wipe done", "list done"]);
    assert_eq!(
        (held.load(Ordering::SeqCst), free.load(Ordering::SeqCst)),
        (1, 1)
    );
    assert_eq!(done.iterations, 2);
}

#[tokio::test]
async fn a_rejected_call_does_not_run_and_the_model_is_told_why() {
    let held: Runs = Arc::default();
    let agent = agent([calls(&["wipe"]), Turn::text("ok")])
        .tool(guarded("wipe", &held))
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();
    let reply = answers(&paused, json!({"approved": false, "reason": "too risky"}));
    let done = agent.resume(paused.context, reply).await.unwrap();

    assert!(results(&done.context)[0].contains("too risky"));
    assert_eq!(held.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn stale_duplicate_and_missing_answers_are_rejected() {
    let held: Runs = Arc::default();
    let agent = agent([calls(&["wipe"])])
        .tool(guarded("wipe", &held))
        .build()
        .unwrap();
    let paused = agent.run("go", Context::new()).await.unwrap();
    let id = paused.interrupts().next().unwrap().id.clone();

    for (given, expected) in [
        (
            vec![("nope".to_owned(), json!(true))],
            ResumeError::Unknown("nope".into()),
        ),
        (
            vec![(id.clone(), json!(true)), (id.clone(), json!(true))],
            ResumeError::Duplicate(id.clone()),
        ),
        (vec![], ResumeError::Unanswered(id.clone())),
    ] {
        let error = agent
            .resume(paused.context.clone(), given)
            .await
            .unwrap_err();
        assert!(
            matches!(&error, Error::Resume(e) if *e == expected),
            "{error}"
        );
    }
    let new_task = agent.run("again", paused.context.clone()).await;
    assert!(matches!(new_task, Err(Error::Resume(ResumeError::Paused))));
    let unpaused = agent.resume(Context::new(), vec![]).await;
    assert!(matches!(
        unpaused,
        Err(Error::Resume(ResumeError::NotPaused))
    ));
    assert_eq!(held.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_tool_asks_and_runs_again_from_the_start_with_the_answer() {
    let starts: Runs = Arc::default();
    let counter = starts.clone();
    let ask = FunctionTool::new("ask", "Asks.", move |_: NoArgs, ctx: ToolContext| {
        let counter = counter.clone();
        async move {
            counter.fetch_add(1, Ordering::SeqCst);
            let city = ctx.interrupt("city", "Which city?")?;
            let day = ctx.interrupt("day", "Which day?")?;
            Ok(ToolOutput::new(format!("{city} {day}")))
        }
    });
    let agent = agent([calls(&["ask"]), Turn::text("done")])
        .tool(ask)
        .build()
        .unwrap();

    let first = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(first.interrupts().next().unwrap().reason, "Which city?");
    let reply = answers(&first, json!("Oslo"));
    let second = agent.resume(first.context, reply).await.unwrap();
    assert_eq!(second.interrupts().next().unwrap().name, "day");
    let reply = answers(&second, json!("Monday"));
    let done = agent.resume(second.context, reply).await.unwrap();

    assert_eq!(results(&done.context), [r#""Oslo" "Monday""#]);
    assert_eq!(starts.load(Ordering::SeqCst), 3);
}

/// Asks before any `send` call and denies it on anything but `"yes"`.
struct Confirm;

#[async_trait]
impl Hook for Confirm {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match &event.kind {
            HookKind::BeforeToolCall { .. } => match event.answer("confirm") {
                None => HookOutcome::Interrupt {
                    name: "confirm".into(),
                    reason: json!("Send it?"),
                },
                Some(answer) if answer == "yes" => HookOutcome::Continue,
                Some(_) => HookOutcome::DenyTool(tati::agent::ToolDenial::new(
                    tati::agent::DenialReason::Other,
                    "declined",
                )),
            },
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn a_hook_asks_and_reads_the_answer() {
    for (answer, ran) in [("yes", 1), ("no", 0)] {
        let runs: Runs = Arc::default();
        let agent = agent([calls(&["send"]), Turn::text("done")])
            .tool(tool("send", &runs))
            .hook(Confirm)
            .build()
            .unwrap();

        let paused = agent.run("go", Context::new()).await.unwrap();
        let reply = answers(&paused, json!(answer));
        let done = agent.resume(paused.context, reply).await.unwrap();

        assert_eq!(done.text(), "done");
        assert_eq!(runs.load(Ordering::SeqCst), ran, "{answer}");
    }
}

#[tokio::test]
async fn sequential_execution_holds_back_the_calls_after_a_waiting_one() {
    let (first, held, last): (Runs, Runs, Runs) = Default::default();
    let agent = agent([calls(&["read", "wipe", "log"]), Turn::text("done")])
        .tool(tool("read", &first))
        .tool(guarded("wipe", &held))
        .tool(tool("log", &last))
        .tool_execution(ToolExecution::Sequential)
        .build()
        .unwrap();

    let paused = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(
        (first.load(Ordering::SeqCst), last.load(Ordering::SeqCst)),
        (1, 0)
    );
    let reply = answers(&paused, json!(true));
    let done = agent.resume(paused.context, reply).await.unwrap();

    assert_eq!(
        results(&done.context),
        ["read done", "wipe done", "log done"]
    );
    assert_eq!(first.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn a_pause_survives_a_restart_through_a_session() {
    let dir = std::env::temp_dir().join(format!("tati-pause-{}", std::process::id()));
    let store = Arc::new(FileSessionStore::new(&dir));
    let id = SessionId::new("pause").unwrap();
    let held: Runs = Arc::default();
    let build = |turns: Vec<Turn>| agent(turns).tool(guarded("wipe", &held)).build().unwrap();

    let reply = {
        let mut session = Session::open(store.clone(), id.clone()).await.unwrap();
        let paused = session
            .run(&build(vec![calls(&["wipe"])]), "go")
            .await
            .unwrap();
        answers(&paused, json!(true))
    };
    let mut session = Session::resume(store.clone(), id).await.unwrap();
    let done = session
        .answer(&build(vec![Turn::text("done")]), reply)
        .await
        .unwrap();

    assert_eq!(done.text(), "done");
    assert!(session.context().pause.is_none());
    assert_eq!(held.load(Ordering::SeqCst), 1);
    std::fs::remove_dir_all(dir).ok();
}

#[tokio::test]
async fn abandoning_a_pause_leaves_a_valid_history() {
    let (free, held): (Runs, Runs) = Default::default();
    let agent = agent([calls(&["list", "wipe"])])
        .tool(tool("list", &free))
        .tool(guarded("wipe", &held))
        .build()
        .unwrap();
    let mut context = agent.run("go", Context::new()).await.unwrap().context;

    context.abandon_pause();

    assert!(context.pause.is_none());
    assert_eq!(results(&context)[0], "list done");
    assert!(results(&context)[1].contains("abandoned"));
}

#[tokio::test]
async fn a_pause_inside_a_delegated_agent_reaches_the_root_and_resumes() {
    let held: Runs = Arc::default();
    let child_model = Arc::new(MockModel::new([calls(&["wipe"]), Turn::text("cleaned")]));
    let child = Agent::builder("cleaner", child_model.clone())
        .instructions("Clean.")
        .tool(guarded("wipe", &held))
        .build()
        .unwrap();
    let root = agent([
        Turn::tool_calls(vec![ToolCall::new("p0", "clean", json!({"task": "go"}))]),
        Turn::text("done"),
    ])
    .tool(child.as_tool("clean", "Cleans."))
    .build()
    .unwrap();

    let paused = root.run("go", Context::new()).await.unwrap();

    let asked = paused.interrupts().next().unwrap();
    assert_eq!(
        (asked.agent.as_str(), asked.call.name.as_str()),
        ("cleaner", "wipe")
    );
    // Round-trip the whole context as another process would see it.
    let stored = serde_json::to_string(&paused.context).unwrap();
    let restored: Context = serde_json::from_str(&stored).unwrap();
    let reply = answers(&paused, json!(true));
    let done = root.resume(restored, reply).await.unwrap();

    assert_eq!(done.text(), "done");
    assert_eq!(results(&done.context), ["cleaned"]);
    assert_eq!(held.load(Ordering::SeqCst), 1);
    // The child resumed where it was: one request before the pause, one after.
    assert_eq!(child_model.call_count(), 2);
}

#[tokio::test]
async fn turns_used_before_a_pause_still_count_against_the_delegation_budget() {
    let held: Runs = Arc::default();
    let child = Agent::builder(
        "cleaner",
        Arc::new(MockModel::new([calls(&["wipe"]), Turn::text("cleaned")])),
    )
    .instructions("Clean.")
    .tool(guarded("wipe", &held))
    .build()
    .unwrap();
    // Four turns for the tree: two for the root and two for the child. The root's second is
    // its last, so the call it makes there is not run.
    let delegate = DelegateTool::builder(DelegateBudget::new(1, 4))
        .specialist("cleaner", "Cleans.", &child)
        .build()
        .unwrap();
    let hand_off = ToolCall::new("p0", "delegate", json!({"role": "cleaner", "task": "go"}));
    let root = agent([
        Turn::tool_calls(vec![hand_off]),
        calls(&["delegate"]),
        Turn::text("never"),
    ])
    .tool(delegate)
    .build()
    .unwrap();

    let paused = root.run("go", Context::new()).await.unwrap();
    let reply = answers(&paused, json!(true));
    let done = root.resume(paused.context, reply).await.unwrap();

    assert_eq!(held.load(Ordering::SeqCst), 1);
    assert_eq!(done.finish_reason, FinishReason::IterationLimit, "{done:?}");
}
