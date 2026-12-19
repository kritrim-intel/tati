//! Seam: a parent `Agent::run` whose tool starts a child agent, with `MockModel` models.
//! Asserts what the child's model was sent and that the parent's history is its own.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use tati::agent::{
    Agent, Context, DelegateBudget, DelegateTool, HistoryInheritance, HistorySelector,
};
use tati::message::{Message, ToolCall};
use tati::model::ChatRequest;
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome, ReplacementTool};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, Tool, ToolOutput};

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

fn noop(name: &str) -> FunctionTool {
    FunctionTool::new(name, "Does nothing.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("noop result"))
    })
}

fn ask(id: &str, task: &str) -> ToolCall {
    ToolCall::new(id, "helper", json!({ "task": task }))
}

fn child(model: &Arc<MockModel>) -> Agent {
    Agent::builder("helper", model.clone())
        .instructions("You help.")
        .build()
        .unwrap()
}

fn parent(turns: impl IntoIterator<Item = Turn>, tool: impl Tool + 'static) -> Agent {
    Agent::builder("lead", Arc::new(MockModel::new(turns)))
        .instructions("PARENT SECRET INSTRUCTIONS")
        .tool(noop("noop"))
        .tool(tool)
        .build()
        .unwrap()
}

/// An earlier exchange with a tool call, then the run's own task.
fn earlier() -> Context {
    Context::with_messages(vec![
        Message::system("a stored system message"),
        Message::user("my name is Mira"),
        Message::Assistant {
            opaque_reasoning: None,
            content: String::new(),
            reasoning: Some("private thought".into()),
            tool_calls: vec![ToolCall::new("old", "noop", json!({}))],
            usage: None,
        },
        Message::tool("old", "noop", "noop result"),
        Message::assistant("Hello Mira."),
    ])
}

/// What the child was sent, as `role:content` lines without its own system prompt.
fn sent(request: &ChatRequest) -> Vec<String> {
    assert_eq!(request.messages[0].content(), "You help.");
    request.messages[1..]
        .iter()
        .map(|m| {
            let role = match m {
                Message::System { .. } => "system",
                Message::User { .. } => "user",
                Message::Assistant { .. } => "assistant",
                Message::Tool { .. } => "tool",
            };
            format!("{role}:{}", m.content())
        })
        .collect()
}

/// Run a parent that delegates once, with `history` on the child. Returns what the child was
/// sent and the parent's response context.
async fn delegate_once(history: HistoryInheritance, context: Context) -> (Vec<String>, Context) {
    let model = Arc::new(MockModel::from_texts(["done"]));
    let tool = child(&model).as_tool("helper", "Helps.").history(history);
    let lead = parent(
        [
            Turn::tool_calls(vec![ask("c1", "greet them")]),
            Turn::text("finished"),
        ],
        tool,
    );
    let response = lead.run("greet me", context).await.unwrap();
    (sent(&model.requests()[0]), response.context)
}

const TASK: &str = "user:greet them";

#[tokio::test]
async fn by_default_a_child_sees_only_the_task() {
    let (child, _) = delegate_once(HistoryInheritance::default(), earlier()).await;
    assert_eq!(child, [TASK]);
}

#[tokio::test]
async fn the_last_user_task_is_the_parent_run_s_task() {
    let (child, _) = delegate_once(HistoryInheritance::LastUserTask, earlier()).await;
    assert_eq!(child, ["user:greet me", TASK]);
}

#[tokio::test]
async fn full_history_has_no_system_messages_reasoning_or_the_calling_turn() {
    let model = Arc::new(MockModel::from_texts(["done"]));
    let tool = child(&model)
        .as_tool("helper", "Helps.")
        .history(HistoryInheritance::Full);
    let lead = parent(
        [
            Turn::tool_calls(vec![ask("c1", "greet them")]),
            Turn::text("finished"),
        ],
        tool,
    );
    let response = lead.run("greet me", earlier()).await.unwrap();

    let request = &model.requests()[0];
    assert_eq!(
        sent(request),
        [
            "user:my name is Mira",
            "assistant:",
            "tool:noop result",
            "assistant:Hello Mira.",
            "user:greet me",
            TASK
        ]
    );
    assert!(request.messages.iter().all(|m| !matches!(
        m,
        Message::Assistant {
            reasoning: Some(_),
            ..
        }
    )));
    // Nothing inherited comes back: the parent has its own five, then task, call, result,
    // answer.
    assert_eq!(response.context.messages.len(), 9);
}

#[tokio::test]
async fn recent_takes_at_least_n_messages_without_splitting_a_tool_group() {
    // The last three are the tool result, the answer and the task: the call comes too.
    let (child, _) = delegate_once(HistoryInheritance::Recent(3), earlier()).await;
    assert_eq!(
        child,
        [
            "assistant:",
            "tool:noop result",
            "assistant:Hello Mira.",
            "user:greet me",
            TASK
        ]
    );
    let (child, _) = delegate_once(HistoryInheritance::Recent(0), earlier()).await;
    assert_eq!(child, [TASK]);
}

/// Picks by the run's metadata and returns a broken history on purpose.
struct ByUser;

impl HistorySelector for ByUser {
    fn select(&self, history: &[Message], metadata: &Map<String, Value>) -> Vec<Message> {
        if metadata.get("share_history") != Some(&Value::Bool(true)) {
            return Vec::new();
        }
        let mut broken = vec![
            // A result with no call.
            Message::tool("ghost", "noop", "orphan"),
            // A call with no result.
            Message::assistant_with_tools(
                "thinking about it",
                vec![ToolCall::new("lost", "noop", json!({}))],
            ),
            Message::assistant_with_tools("", vec![ToolCall::new("lost2", "noop", json!({}))]),
        ];
        broken.extend(history.last().cloned());
        broken
    }
}

#[tokio::test]
async fn a_selector_reads_the_metadata_and_its_choice_is_made_valid() {
    let custom = || HistoryInheritance::Custom(Arc::new(ByUser));
    let (child, _) = delegate_once(custom(), earlier()).await;
    assert_eq!(child, [TASK]);

    let mut context = earlier();
    context
        .metadata
        .insert("share_history".into(), Value::Bool(true));
    let (child, _) = delegate_once(custom(), context).await;
    assert_eq!(
        child,
        ["assistant:thinking about it", "user:greet me", TASK]
    );
}

#[tokio::test]
async fn parallel_calls_see_the_same_history_before_the_calling_turn() {
    let model = Arc::new(MockModel::from_texts(["one", "two"]));
    let tool = child(&model)
        .as_tool("helper", "Helps.")
        .history(HistoryInheritance::Full);
    let lead = parent(
        [
            Turn::tool_calls(vec![ask("a", "x"), ask("b", "y")]),
            Turn::text("finished"),
        ],
        tool,
    );
    lead.run("go", Context::new()).await.unwrap();

    let mut seen: Vec<Vec<String>> = model.requests().iter().map(sent).collect();
    seen.sort();
    assert_eq!(seen, [["user:go", "user:x"], ["user:go", "user:y"]]);
}

#[tokio::test]
async fn each_specialist_has_its_own_setting_and_nesting_inherits_one_level_at_a_time() {
    let blind_model = Arc::new(MockModel::from_texts(["done"]));
    let inner_model = Arc::new(MockModel::from_texts(["inner done"]));
    let inner = child(&inner_model)
        .as_tool("helper", "Helps.")
        .history(HistoryInheritance::Full);
    let middle_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ask("m1", "deeper")]),
        Turn::text("middle done"),
    ]));
    let middle = Agent::builder("middle", middle_model.clone())
        .instructions("You help.")
        .tool(inner)
        .build()
        .unwrap();
    let tool = DelegateTool::builder(DelegateBudget::new(3, 20))
        .specialist_with_history(
            "sees",
            "Sees history.",
            &middle,
            HistoryInheritance::LastUserTask,
        )
        .specialist("blind", "Sees nothing.", &child(&blind_model))
        .build()
        .unwrap();
    let delegate =
        |id: &str, role: &str| ToolCall::new(id, "delegate", json!({"role": role, "task": role}));
    let lead = parent(
        [
            Turn::tool_calls(vec![delegate("a", "sees"), delegate("b", "blind")]),
            Turn::text("finished"),
        ],
        tool,
    );
    lead.run("original", Context::new()).await.unwrap();

    assert_eq!(sent(&blind_model.requests()[0]), ["user:blind"]);
    assert_eq!(
        sent(&middle_model.requests()[0]),
        ["user:original", "user:sees"]
    );
    assert_eq!(
        sent(&inner_model.requests()[0]),
        ["user:original", "user:sees", "user:deeper"]
    );
}

#[cfg(feature = "tools")]
#[tokio::test]
async fn a_subagent_can_inherit_too() {
    use tati::agent::SubagentTool;

    let model = Arc::new(MockModel::from_texts(["done"]));
    let tool = SubagentTool::builder(DelegateBudget::new(1, 10), model.clone())
        .instructions("You help.")
        .history(HistoryInheritance::LastUserTask)
        .build()
        .unwrap();
    assert!(!tool.description().contains("only what you give it"));
    let lead = parent(
        [
            Turn::tool_calls(vec![ToolCall::new("s", "subagent", json!({"task": "sub"}))]),
            Turn::text("finished"),
        ],
        tool,
    );
    lead.run("original", Context::new()).await.unwrap();
    assert_eq!(sent(&model.requests()[0]), ["user:original", "user:sub"]);
}

#[tokio::test]
async fn a_resumed_child_keeps_its_history_and_does_not_inherit_twice() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("g", "guarded", json!({}))]),
        Turn::text("child done"),
    ]));
    let worker = Agent::builder("helper", model.clone())
        .instructions("You help.")
        .tool(noop("guarded").with_approval(Approval::Always))
        .build()
        .unwrap();
    let lead = parent(
        [
            Turn::tool_calls(vec![ask("c1", "greet them")]),
            Turn::text("finished"),
        ],
        worker
            .as_tool("helper", "Helps.")
            .history(HistoryInheritance::LastUserTask),
    );
    let paused = lead.run("greet me", Context::new()).await.unwrap();
    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    let done = lead.resume(paused.context, answers).await.unwrap();

    assert_eq!(done.text(), "finished");
    assert_eq!(
        sent(&model.requests()[1])
            .iter()
            .filter(|line| *line == "user:greet me")
            .count(),
        1
    );
}

#[tokio::test]
async fn the_tool_says_what_the_child_sees() {
    let model = Arc::new(MockModel::from_texts(["x"]));
    // The schema may wrap the sentence over two lines.
    let task = |tool: &dyn Tool| {
        let schema = tool.parameters();
        let text = schema["properties"]["task"]["description"]
            .as_str()
            .unwrap();
        text.split_whitespace().collect::<Vec<_>>().join(" ")
    };
    let blind = child(&model).as_tool("helper", "Helps.");
    assert!(task(&blind).contains("sees nothing else"));
    let sees = child(&model)
        .as_tool("helper", "Helps.")
        .history(HistoryInheritance::Full);
    assert!(!task(&sees).contains("sees nothing else"));
}

#[tokio::test]
async fn recent_counts_only_what_a_child_can_receive() {
    let context = Context::with_messages(vec![
        Message::user("older"),
        Message::Assistant {
            opaque_reasoning: None,
            content: String::new(),
            reasoning: Some("only thought".into()),
            tool_calls: Vec::new(),
            usage: None,
        },
    ]);
    let (child, _) = delegate_once(HistoryInheritance::Recent(2), context).await;
    assert_eq!(child, ["user:older", "user:greet me", TASK]);
}

/// Returns one reply that holds the same call id twice.
struct Doubled;

impl HistorySelector for Doubled {
    fn select(&self, _: &[Message], _: &Map<String, Value>) -> Vec<Message> {
        let call = || ToolCall::new("x", "noop", json!({}));
        vec![
            Message::assistant_with_tools("", vec![call(), call()]),
            Message::tool("x", "noop", "first"),
            Message::tool("x", "noop", "second"),
        ]
    }
}

#[tokio::test]
async fn a_selector_cannot_pass_two_calls_with_one_id() {
    let (child, _) = delegate_once(
        HistoryInheritance::Custom(Arc::new(Doubled)),
        Context::new(),
    )
    .await;
    assert_eq!(child, ["assistant:", "tool:first", TASK]);
}

/// Prints what it was given, as a logging tool might.
fn peek(seen: Arc<Mutex<String>>) -> FunctionTool {
    FunctionTool::new("peek", "Looks around.", move |_: NoArgs, ctx| {
        *seen.lock().unwrap() = format!("{ctx:?}");
        async { Ok(ToolOutput::new("ok")) }
    })
}

#[tokio::test]
async fn another_tool_of_the_batch_cannot_read_the_history() {
    let model = Arc::new(MockModel::from_texts(["done"]));
    let seen = Arc::new(Mutex::new(String::new()));
    let lead = Agent::builder(
        "lead",
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![ask("a", "x"), ToolCall::new("p", "peek", json!({}))]),
            Turn::text("finished"),
        ])),
    )
    .instructions("You lead.")
    .tool(
        child(&model)
            .as_tool("helper", "Helps.")
            .history(HistoryInheritance::Full),
    )
    .tool(peek(seen.clone()))
    .build()
    .unwrap();
    lead.run("greet me", earlier()).await.unwrap();

    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty());
    assert!(
        !seen.contains("Mira") && !seen.contains("private thought"),
        "{seen}"
    );
}

/// Fails once, so that a hook can run the call again as another tool.
struct SwapOnRetry(Arc<dyn Tool>);

#[async_trait]
impl Hook for SwapOnRetry {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        Ok(match &event.kind {
            HookKind::BeforeToolCall { .. } if event.attempt > 0 => {
                HookOutcome::RunTool(ReplacementTool::shared(self.0.clone()))
            }
            HookKind::AfterToolCall { output, .. } if output.is_error => HookOutcome::RetryTool,
            _ => HookOutcome::Continue,
        })
    }
}

#[tokio::test]
async fn a_retry_that_switches_to_a_delegating_tool_still_inherits() {
    let model = Arc::new(MockModel::from_texts(["done"]));
    let delegate = child(&model)
        .as_tool("helper", "Helps.")
        .history(HistoryInheritance::LastUserTask);
    let flaky = FunctionTool::new("helper", "Fails.", |_: NoArgs, _| async {
        Ok(ToolOutput::error("down"))
    });
    let lead = Agent::builder(
        "lead",
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new(
                "c",
                "helper",
                json!({"task": "greet them"}),
            )]),
            Turn::text("finished"),
        ])),
    )
    .instructions("You lead.")
    .tool(flaky)
    .hook(SwapOnRetry(Arc::new(delegate)))
    .build()
    .unwrap();
    lead.run("greet me", Context::new()).await.unwrap();

    assert_eq!(sent(&model.requests()[0]), ["user:greet me", TASK]);
}
