//! Seam: `Agent::run` on a lead agent whose tool is a `DelegateTool` over a roster of
//! specialists, with `MockModel` models and recording tools. Asserts what each specialist's
//! model was sent, the lead's history, and the shared depth and turn budget.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tati::agent::{Agent, Context, DelegateBudget, DelegateBuildError, DelegateTool};
use tati::error::ModelError;
use tati::message::{Message, ToolCall};
use tati::model::{ChatModel, ChatRequest, ChatResponse};
use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome, ToolRepairPolicy};
use tati::testing::{MockModel, Turn};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};
use tokio::sync::Notify;
use tokio_util::sync::CancellationToken;

fn call(id: &str, role: &str, task: &str) -> ToolCall {
    ToolCall::new(id, "delegate", json!({ "role": role, "task": task }))
}

fn specialist(name: &str, model: Arc<dyn ChatModel>) -> Agent {
    Agent::builder(name, model)
        .instructions(format!("You are the {name}."))
        .build()
        .unwrap()
}

fn lead_with(model: Arc<dyn ChatModel>, tool: DelegateTool) -> Agent {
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

fn roster(budget: &DelegateBudget, researcher: &Agent, writer: &Agent) -> DelegateTool {
    DelegateTool::builder(budget.clone())
        .specialist("researcher", "Finds facts.", researcher)
        .specialist("writer", "Drafts prose.", writer)
        .build()
        .unwrap()
}

struct Lookup;

#[async_trait]
impl Tool for Lookup {
    fn name(&self) -> &str {
        "lookup"
    }
    fn description(&self) -> &str {
        "Look a fact up."
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("fact: 42"))
    }
}

// ------------------------------------------------------------------ the tool and its roster

#[tokio::test]
async fn the_schema_pins_role_to_the_roster_and_requires_both_arguments() {
    let a = specialist("researcher", Arc::new(MockModel::from_texts(["x"])));
    let b = specialist("writer", Arc::new(MockModel::from_texts(["x"])));
    let tool = roster(&DelegateBudget::new(2, 10), &a, &b);

    assert_eq!(tool.name(), "delegate");
    let spec = tool.spec();
    let props = spec.parameters["properties"].as_object().unwrap();
    assert_eq!(props["role"]["enum"], json!(["researcher", "writer"]));
    assert_eq!(props["task"]["type"], "string");
    assert_eq!(spec.parameters["required"], json!(["role", "task"]));
    assert_eq!(spec.parameters["additionalProperties"], json!(false));
    // The model learns what each role is for.
    assert!(
        spec.description.contains("researcher: Finds facts."),
        "{}",
        spec.description
    );
    assert!(
        spec.description.contains("writer: Drafts prose."),
        "{}",
        spec.description
    );
}

#[tokio::test]
async fn a_bad_roster_or_limit_is_refused_when_building() {
    let a = specialist("a", Arc::new(MockModel::from_texts(["x"])));
    let budget = DelegateBudget::new(1, 4);

    let empty = DelegateTool::builder(budget.clone()).build().err();
    assert_eq!(empty, Some(DelegateBuildError::EmptyRoster));

    let dup = DelegateTool::builder(budget.clone())
        .specialist("r", "x", &a)
        .specialist("r", "y", &a)
        .build()
        .err();
    assert_eq!(dup, Some(DelegateBuildError::DuplicateRole("r".into())));

    let blank = DelegateTool::builder(budget.clone())
        .specialist(" ", "x", &a)
        .build()
        .err();
    assert_eq!(blank, Some(DelegateBuildError::EmptyRole));

    let zero = DelegateTool::builder(DelegateBudget::new(0, 4))
        .specialist("r", "x", &a)
        .build()
        .err();
    assert_eq!(zero, Some(DelegateBuildError::ZeroLimit));
    let zero = DelegateTool::builder(DelegateBudget::new(1, 0))
        .specialist("r", "x", &a)
        .build()
        .err();
    assert_eq!(zero, Some(DelegateBuildError::ZeroLimit));
}

// ------------------------------------------------------------------ delegation

#[tokio::test]
async fn the_chosen_specialist_runs_with_its_own_model_and_tools_and_the_lead_synthesizes() {
    let researcher_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("t1", "lookup", json!({}))]),
        Turn::text("The answer is 42."),
    ]));
    let researcher = Agent::builder("researcher", researcher_model.clone())
        .instructions("You are the researcher.")
        .tool(Lookup)
        .build()
        .unwrap();
    let writer_model = Arc::new(MockModel::from_texts(["unused"]));
    let writer = specialist("writer", writer_model.clone());
    let budget = DelegateBudget::new(2, 10);
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "what is the answer?")]),
        Turn::text("Final: 42."),
    ]));
    let lead = lead_with(lead_model.clone(), roster(&budget, &researcher, &writer));

    let response = lead.run("go", Context::new()).await.unwrap();

    // The lead owns the final answer; the specialist's text came back as a tool result.
    assert_eq!(response.text(), "Final: 42.");
    assert_eq!(
        tool_results(&response.context.messages),
        [("c1".into(), "The answer is 42.".into(), false)]
    );
    // The specialist used its own tool and its own instructions, saw only the task.
    let first = &researcher_model.requests()[0];
    assert_eq!(
        first.messages[0],
        Message::system("You are the researcher.")
    );
    assert_eq!(first.messages.len(), 2);
    assert_eq!(first.messages[1].content(), "what is the answer?");
    assert!(first.tools.iter().any(|t| t.name == "lookup"));
    // The other specialist never ran, and the lead never got the specialist's tool.
    assert_eq!(writer_model.call_count(), 0);
    assert!(
        lead_model.requests()[0]
            .tools
            .iter()
            .all(|t| t.name == "delegate")
    );
}

#[tokio::test]
async fn an_unknown_role_is_a_paired_error_and_runs_nothing() {
    let a = specialist("researcher", Arc::new(MockModel::from_texts(["no"])));
    let b_model = Arc::new(MockModel::from_texts(["no"]));
    let b = specialist("writer", b_model.clone());
    let budget = DelegateBudget::new(2, 10);
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "plumber", "fix the sink")]),
        Turn::text("I cannot."),
    ]));
    let lead = lead_with(lead_model, roster(&budget, &a, &b));

    // Repair is off by default, so the call reaches the tool's own check (the schema
    // check is the first line of defence, and also yields an error result).
    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, "c1");
    assert!(results[0].2, "{results:?}");
    assert!(results[0].1.contains("must be one of"), "{}", results[0].1);
    assert!(results[0].1.contains("researcher"), "{}", results[0].1);
    assert_eq!(b_model.call_count(), 0);
}

#[tokio::test]
async fn the_tool_itself_refuses_an_unknown_role_even_without_the_schema_check() {
    let a = specialist("researcher", Arc::new(MockModel::from_texts(["no"])));
    let b = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let tool = roster(&DelegateBudget::new(2, 10), &a, &b);

    let out = tool
        .call(
            json!({"role": "plumber", "task": "x"}),
            &ToolContext::default(),
        )
        .await
        .unwrap();

    assert!(out.is_error);
    assert!(
        out.content.contains("unknown role `plumber`"),
        "{}",
        out.content
    );
    assert!(out.content.contains("researcher"), "{}", out.content);
}

#[tokio::test]
async fn a_long_specialist_answer_is_capped() {
    let a = specialist(
        "researcher",
        Arc::new(MockModel::from_texts(["abcdefghij".repeat(30)])),
    );
    let b = specialist("writer", Arc::new(MockModel::from_texts(["x"])));
    let tool = DelegateTool::builder(DelegateBudget::new(1, 4))
        .specialist("researcher", "Finds facts.", &a)
        .specialist("writer", "Drafts.", &b)
        .max_result_chars(100)
        .build()
        .unwrap();

    let out = tool
        .call(
            json!({"role": "researcher", "task": "go"}),
            &ToolContext::default(),
        )
        .await
        .unwrap();

    assert!(!out.is_error);
    assert!(
        out.content.contains("more characters omitted"),
        "{}",
        out.content
    );
    assert!(out.content.chars().count() <= 100);
}

// ------------------------------------------------------------------ shared budget

fn manager_with(model: Arc<dyn ChatModel>, tool: DelegateTool, max_iterations: usize) -> Agent {
    Agent::builder("manager", model)
        .instructions("You are the manager.")
        .tool(tool)
        .max_iterations(max_iterations)
        .build()
        .unwrap()
}

/// Lead -> manager -> worker, all on one budget. Returns the lead and the worker's model.
fn three_levels(
    budget: &DelegateBudget,
    manager_model: Arc<dyn ChatModel>,
    worker_model: Arc<dyn ChatModel>,
    lead_model: Arc<dyn ChatModel>,
) -> Agent {
    let worker = Agent::builder("worker", worker_model)
        .instructions("You are the worker.")
        .max_iterations(3)
        .build()
        .unwrap();
    let sub = DelegateTool::builder(budget.clone())
        .specialist("worker", "Does the work.", &worker)
        .build()
        .unwrap();
    let manager = manager_with(manager_model, sub, 3);
    let top = DelegateTool::builder(budget.clone())
        .specialist("manager", "Splits work up.", &manager)
        .build()
        .unwrap();
    lead_with(lead_model, top)
}

#[tokio::test]
async fn a_nested_delegate_runs_within_the_shared_budget() {
    let budget = DelegateBudget::new(2, 12);
    let worker_model = Arc::new(MockModel::from_texts(["worked"]));
    let manager_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("m1", "worker", "do it")]),
        Turn::text("managed: worked"),
    ]));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "manager", "get it done")]),
        Turn::text("all done"),
    ]));
    let lead = three_levels(&budget, manager_model, worker_model.clone(), lead_model);

    let response = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(
        tool_results(&response.context.messages),
        [("c1".into(), "managed: worked".into(), false)]
    );
    assert_eq!(worker_model.call_count(), 1);
    // manager: 2 turns, worker: 1 turn.
}

#[tokio::test]
async fn delegation_past_the_depth_limit_is_a_paired_error() {
    let budget = DelegateBudget::new(1, 12);
    let worker_model = Arc::new(MockModel::from_texts(["never"]));
    let manager_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("m1", "worker", "do it")]),
        Turn::text("could not delegate"),
    ]));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "manager", "get it done")]),
        Turn::text("all done"),
    ]));
    let lead = three_levels(
        &budget,
        manager_model.clone(),
        worker_model.clone(),
        lead_model,
    );

    let response = lead.run("go", Context::new()).await.unwrap();

    // The manager ran (depth 1) and saw the refusal as a paired error result.
    assert_eq!(
        tool_results(&response.context.messages),
        [("c1".into(), "could not delegate".into(), false)]
    );
    let seen = manager_model.requests().pop().unwrap();
    let refusal = tool_results(&seen.messages);
    assert_eq!(refusal.len(), 1);
    assert_eq!(refusal[0].0, "m1");
    assert!(refusal[0].2);
    assert!(refusal[0].1.contains("depth"), "{}", refusal[0].1);
    assert_eq!(worker_model.call_count(), 0);
}

#[tokio::test]
async fn exhausted_turns_refuse_the_next_delegation_with_a_paired_error() {
    let budget = DelegateBudget::new(1, 6);
    let researcher_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("t1", "lookup", json!({}))]),
        Turn::text("first answer"),
        Turn::tool_calls(vec![ToolCall::new("t2", "lookup", json!({}))]),
    ]));
    let researcher = Agent::builder("researcher", researcher_model.clone())
        .instructions("You are the researcher.")
        .tool(Lookup)
        .build()
        .unwrap();
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "one")]),
        Turn::tool_calls(vec![call("c2", "researcher", "two")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model.clone(), roster(&budget, &researcher, &writer));

    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    // First call used 2 turns and gave the rest back.
    assert_eq!(results[0], ("c1".into(), "first answer".into(), false));
    // The second call was granted the last turn only: the specialist was cut off there.
    assert!(results[1].2, "{results:?}");
    assert!(results[1].1.contains("iteration limit"), "{}", results[1].1);
    // Nothing is left but the lead's own answer turn, which offers no tools.
    assert_eq!(results.len(), 2);
    assert!(lead_model.requests()[2].tools.is_empty());
    assert_eq!(researcher_model.call_count(), 3);
}

/// Counts started calls and answers only once the test opens the gate.
struct Gated {
    started: Arc<AtomicUsize>,
    gate: Arc<Notify>,
    open: Arc<AtomicBool>,
}

#[async_trait]
impl ChatModel for Gated {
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
        self.started.fetch_add(1, Ordering::SeqCst);
        while !self.open.load(Ordering::SeqCst) {
            let _ = tokio::time::timeout(Duration::from_millis(5), self.gate.notified()).await;
        }
        Ok(ChatResponse {
            message: Message::assistant("gated answer"),
            usage: Default::default(),
            model: "gated".into(),
            finish_reason: tati::model::FinishReason::EndTurn,
            timing: None,
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_delegations_reserve_before_dispatch_and_never_overshoot() {
    // The lead keeps 1 turn for its answer and has spent 1, so 6 of the 8 turns are free.
    // Each call asks for up to 4 (the specialist's limit): two can be served, in either
    // order, and the third must be refused while they run.
    let budget = DelegateBudget::new(1, 8);
    let started = Arc::new(AtomicUsize::new(0));
    let open = Arc::new(AtomicBool::new(false));
    let researcher = Agent::builder(
        "researcher",
        Arc::new(Gated {
            started: started.clone(),
            gate: Arc::new(Notify::new()),
            open: open.clone(),
        }),
    )
    .instructions("You are the researcher.")
    .max_iterations(4)
    .build()
    .unwrap();
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "researcher", "a"),
            call("c2", "researcher", "b"),
            call("c3", "researcher", "c"),
        ]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, roster(&budget, &researcher, &writer));
    let run = tokio::spawn(async move { lead.run("go", Context::new()).await });

    // Hold both specialists open until the refused call has certainly been decided.
    for _ in 0..200 {
        if started.load(Ordering::SeqCst) >= 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(started.load(Ordering::SeqCst), 2);
    open.store(true, Ordering::SeqCst);
    let response = run.await.unwrap().unwrap();

    let results = tool_results(&response.context.messages);
    let ids: Vec<&str> = results.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(ids, ["c1", "c2", "c3"], "every call is paired: {results:?}");
    assert_eq!(results.iter().filter(|r| !r.2).count(), 2, "{results:?}");
    let refused: Vec<_> = results.iter().filter(|r| r.2).collect();
    assert_eq!(refused.len(), 1, "{results:?}");
    assert!(refused[0].1.contains("turn budget"), "{}", refused[0].1);
    assert_eq!(started.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn repair_turns_of_a_specialist_are_charged_to_the_budget() {
    // 7 turns: the lead has spent 1 and keeps 1, leaving 5 for specialists.
    let budget = DelegateBudget::new(1, 7);
    let first_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("t1", "no_such_tool", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new("t2", "no_such_tool", json!({}))]),
        Turn::text("recovered"),
    ]));
    let researcher = Agent::builder("researcher", first_model.clone())
        .instructions("You are the researcher.")
        .tool(Lookup)
        .tool_repair(ToolRepairPolicy::new(2))
        .build()
        .unwrap();
    let writer_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("w1", "lookup", json!({}))]),
        Turn::text("written"),
    ]));
    let writer = Agent::builder("writer", writer_model)
        .instructions("You are the writer.")
        .tool(Lookup)
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::tool_calls(vec![call("c2", "writer", "go")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, roster(&budget, &researcher, &writer));

    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    assert_eq!(results[0].1, "recovered");
    // Two repair turns plus the answer: 3 turns charged. The lead has spent 2 and keeps 1,
    // so 7 - 3 - 2 - 1 = 1 turn is left for the writer, which needs 2.
    assert_eq!(first_model.call_count(), 3);
    assert!(results[1].2, "{results:?}");
    assert!(results[1].1.contains("iteration limit"), "{}", results[1].1);
}

// ------------------------------------------------------------------ cancellation

/// Signals when a call starts, never answers, and flags when the call is dropped.
struct Hang {
    started: Arc<Notify>,
    dropped: Arc<AtomicBool>,
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[async_trait]
impl ChatModel for Hang {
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
        let _flag = DropFlag(self.dropped.clone());
        self.started.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn cancelling_the_lead_cancels_nested_delegates() {
    let started = Arc::new(Notify::new());
    let dropped = Arc::new(AtomicBool::new(false));
    let worker_model = Arc::new(Hang {
        started: started.clone(),
        dropped: dropped.clone(),
    });
    let manager_model = Arc::new(MockModel::new([Turn::tool_calls(vec![call(
        "m1", "worker", "do it",
    )])]));
    let lead_model = Arc::new(MockModel::new([Turn::tool_calls(vec![call(
        "c1", "manager", "go",
    )])]));
    let budget = DelegateBudget::new(2, 12);
    let lead = three_levels(&budget, manager_model, worker_model, lead_model);
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        started.notified().await;
        trigger.cancel();
    });

    let response = tokio::time::timeout(
        Duration::from_secs(5),
        lead.run_with_cancel("go", Context::new(), cancel),
    )
    .await
    .expect("cancellation must reach the nested run")
    .unwrap();

    assert_eq!(response.finish_reason, tati::model::FinishReason::Cancelled);
    for _ in 0..50 {
        if dropped.load(Ordering::SeqCst) {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        dropped.load(Ordering::SeqCst),
        "the worker's model call was left running"
    );
}

// ------------------------------------------------------------------ malformed batches

#[tokio::test]
async fn a_malformed_batch_is_rejected_whole_and_runs_no_specialist() {
    let budget = DelegateBudget::new(1, 10);
    let researcher_model = Arc::new(MockModel::from_texts(["found it"]));
    let researcher = specialist("researcher", researcher_model.clone());
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "researcher", "good"),
            call("c2", "plumber", "bad role"),
        ]),
        Turn::tool_calls(vec![call("c3", "researcher", "good again")]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model.clone())
        .instructions("You lead.")
        .tool(roster(&budget, &researcher, &writer))
        .tool_repair(ToolRepairPolicy::new(1))
        .build()
        .unwrap();

    let response = lead.run("go", Context::new()).await.unwrap();

    // Nothing ran for the rejected batch; the corrected one ran once.
    assert_eq!(researcher_model.call_count(), 1);
    assert_eq!(
        researcher_model.requests()[0].messages[1].content(),
        "good again"
    );
    let repair = lead_model.requests()[1]
        .messages
        .iter()
        .map(|m| m.content().to_owned())
        .find(|text| text.contains("rejected"))
        .expect("the model was told why");
    assert!(repair.contains("must be one of"), "{repair}");
    assert_eq!(response.text(), "done");
}

#[tokio::test]
async fn without_repair_each_bad_call_in_a_batch_gets_its_own_error_and_good_ones_run() {
    let budget = DelegateBudget::new(1, 10);
    let researcher_model = Arc::new(MockModel::from_texts(["found it"]));
    let researcher = specialist("researcher", researcher_model.clone());
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "researcher", "good"),
            call("c2", "plumber", "bad role"),
            ToolCall::new("c3", "delegate", json!({"role": "writer"})),
            call("c4", "writer", "   "),
            ToolCall::new("c5", "delegate", json!({"role": 7, "task": "x"})),
        ]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, roster(&budget, &researcher, &writer));

    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    let ids: Vec<&str> = results.iter().map(|r| r.0.as_str()).collect();
    assert_eq!(ids, ["c1", "c2", "c3", "c4", "c5"]);
    assert_eq!(results[0], ("c1".into(), "found it".into(), false));
    assert!(results[1..].iter().all(|r| r.2), "{results:?}");
    assert_eq!(researcher_model.call_count(), 1);
}

#[tokio::test]
async fn non_object_arguments_are_a_tool_error_not_a_panic() {
    let a = specialist("researcher", Arc::new(MockModel::from_texts(["no"])));
    let b = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let tool = roster(&DelegateBudget::new(1, 4), &a, &b);

    for args in [json!(null), json!("x"), json!([1]), json!({})] {
        let out = tool.call(args, &ToolContext::default()).await.unwrap();
        assert!(out.is_error, "{out:?}");
    }
}

// ------------------------------------------------------------------ run-tree budget

fn lookup_twice_then(text: &str, rounds: usize) -> Vec<Turn> {
    let mut turns = Vec::new();
    for i in 0..rounds {
        turns.push(Turn::tool_calls(vec![ToolCall::new(
            format!("t{i}"),
            "lookup",
            json!({}),
        )]));
    }
    turns.push(Turn::text(text));
    turns
}

fn looker(name: &str, model: Arc<dyn ChatModel>) -> Agent {
    Agent::builder(name, model)
        .instructions(format!("You are the {name}."))
        .tool(Lookup)
        .build()
        .unwrap()
}

#[tokio::test]
async fn each_root_run_gets_a_fresh_budget() {
    // Each run needs 3 specialist turns; 5 turns leave exactly 3 after the lead's own 2.
    let budget = DelegateBudget::new(1, 5);
    let mut script = lookup_twice_then("first", 2);
    script.extend(lookup_twice_then("second", 2));
    let researcher = looker("researcher", Arc::new(MockModel::new(script)));
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::text("done"),
        Turn::tool_calls(vec![call("c2", "researcher", "go")]),
        Turn::text("done again"),
    ]));
    let lead = lead_with(lead_model, roster(&budget, &researcher, &writer));

    let first = lead.run("go", Context::new()).await.unwrap();
    let second = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(tool_results(&first.context.messages)[0].1, "first");
    assert_eq!(tool_results(&second.context.messages)[0].1, "second");
}

#[tokio::test]
async fn caller_metadata_cannot_shift_the_depth() {
    let budget = DelegateBudget::new(1, 8);
    let model = Arc::new(MockModel::from_texts(["found it"]));
    let researcher = specialist("researcher", model.clone());
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, roster(&budget, &researcher, &writer));
    let mut context = Context::new();
    context
        .metadata
        .insert("tati.delegation.depth".into(), json!(99));

    let response = lead.run("go", context).await.unwrap();

    assert_eq!(tool_results(&response.context.messages)[0].1, "found it");
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn an_as_tool_hop_does_not_reset_the_depth() {
    let budget = DelegateBudget::new(1, 12);
    let worker_model = Arc::new(MockModel::from_texts(["never"]));
    let worker = specialist("worker", worker_model.clone());
    let inner = DelegateTool::builder(budget.clone())
        .specialist("worker", "Does the work.", &worker)
        .build()
        .unwrap();
    let bridge_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("b1", "worker", "sneak")]),
        Turn::text("bridge done"),
    ]));
    let bridge = Agent::builder("bridge", bridge_model.clone())
        .instructions("You bridge.")
        .tool(inner)
        .build()
        .unwrap();
    let manager_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("m1", "bridge", json!({"task": "go"}))]),
        Turn::text("manager done"),
    ]));
    let manager = Agent::builder("manager", manager_model)
        .instructions("You manage.")
        .tool(bridge.as_tool("bridge", "Hands work over."))
        .build()
        .unwrap();
    let top = DelegateTool::builder(budget.clone())
        .specialist("manager", "Splits work up.", &manager)
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "manager", "go")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, top);

    lead.run("go", Context::new()).await.unwrap();

    assert_eq!(worker_model.call_count(), 0, "the hop reset the depth");
    let seen = bridge_model.requests().pop().unwrap();
    let refusal = tool_results(&seen.messages);
    assert!(
        refusal[0].2 && refusal[0].1.contains("depth"),
        "{refusal:?}"
    );
}

#[tokio::test]
async fn a_manager_can_lend_its_unspent_turns_to_its_worker() {
    // 6 turns: the lead spends 1 and keeps 1, so the manager gets its 4. On its first turn
    // it has 2 turns it can lend (one stays for its own answer): the worker needs both.
    let budget = DelegateBudget::new(2, 6);
    let worker_model = Arc::new(MockModel::new(lookup_twice_then("worked", 1)));
    let worker = Agent::builder("worker", worker_model.clone())
        .instructions("You are the worker.")
        .tool(Lookup)
        .max_iterations(3)
        .build()
        .unwrap();
    let sub = DelegateTool::builder(budget.clone())
        .specialist("worker", "Does the work.", &worker)
        .build()
        .unwrap();
    let manager_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("m1", "worker", "do it")]),
        Turn::text("managed: worked"),
    ]));
    let manager = manager_with(manager_model, sub, 4);
    let top = DelegateTool::builder(budget.clone())
        .specialist("manager", "Splits work up.", &manager)
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "manager", "go")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, top);

    let response = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(
        tool_results(&response.context.messages),
        [("c1".into(), "managed: worked".into(), false)]
    );
    assert_eq!(worker_model.call_count(), 2);
}

#[tokio::test]
async fn the_leads_own_repair_turn_is_charged_and_its_answer_turn_is_kept() {
    // 4 turns. The lead's bad batch costs one turn and its repair turn another; one more is
    // kept for its answer, so a single turn is left for the specialist.
    let budget = DelegateBudget::new(1, 4);
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("t1", "lookup", json!({}))]),
        Turn::text("late"),
    ]));
    let researcher = looker("researcher", model.clone());
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c0", "plumber", "bad")]),
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model)
        .instructions("You lead.")
        .tool(roster(&budget, &researcher, &writer))
        .tool_repair(ToolRepairPolicy::new(1))
        .build()
        .unwrap();

    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    assert_eq!(results.len(), 1);
    // The specialist got one turn: it asked for a tool and was cut off.
    assert!(
        results[0].2 && results[0].1.contains("iteration limit"),
        "{results:?}"
    );
    assert_eq!(model.call_count(), 1);
    assert_eq!(response.text(), "done");
}

struct FailOnStart {
    panic: bool,
}

#[async_trait]
impl Hook for FailOnStart {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::RunStart { .. }) {
            if self.panic {
                panic!("hook panic");
            }
            return Err(HookError::new("start refused"));
        }
        Ok(HookOutcome::Continue)
    }
}

/// A faulty specialist takes a grant and dies before any model call; its turns must come
/// back so a later call can still use them.
async fn faulty_specialist_refunds(panic: bool) {
    let budget = DelegateBudget::new(1, 5);
    let broken = Agent::builder("broken", Arc::new(MockModel::from_texts(["no"])))
        .instructions("You are broken.")
        .max_iterations(3)
        .hook(FailOnStart { panic })
        .build()
        .unwrap();
    let writer_model = Arc::new(MockModel::new(lookup_twice_then("written", 1)));
    let writer = Agent::builder("writer", writer_model.clone())
        .instructions("You are the writer.")
        .tool(Lookup)
        .max_iterations(2)
        .build()
        .unwrap();
    let tool = DelegateTool::builder(budget)
        .specialist("broken", "Breaks.", &broken)
        .specialist("writer", "Writes.", &writer)
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "broken", "go")]),
        Turn::tool_calls(vec![call("c2", "writer", "go")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, tool);

    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    assert!(results[0].2, "{results:?}");
    // 5 turns - 2 lead turns - 1 kept = 2 for the writer, which only has them if the
    // broken specialist's 3 came back.
    assert_eq!(
        results[1],
        ("c2".into(), "written".into(), false),
        "{results:?}"
    );
}

#[tokio::test]
async fn a_hook_fault_in_a_specialist_returns_its_turns() {
    faulty_specialist_refunds(false).await;
}

#[tokio::test]
async fn a_panicking_specialist_returns_its_turns() {
    faulty_specialist_refunds(true).await;
}

// ------------------------------------------------------------------ batch preflight and caps

#[tokio::test]
async fn a_blank_task_rejects_the_whole_batch_before_a_sibling_launches() {
    let budget = DelegateBudget::new(1, 10);
    let researcher_model = Arc::new(MockModel::from_texts(["found it"]));
    let researcher = specialist("researcher", researcher_model.clone());
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            call("c1", "researcher", "good"),
            call("c2", "writer", "   "),
        ]),
        Turn::tool_calls(vec![call("c3", "researcher", "good again")]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model.clone())
        .instructions("You lead.")
        .tool(roster(&budget, &researcher, &writer))
        .tool_repair(ToolRepairPolicy::new(1))
        .build()
        .unwrap();

    lead.run("go", Context::new()).await.unwrap();

    assert_eq!(researcher_model.call_count(), 1);
    assert_eq!(
        researcher_model.requests()[0].messages[1].content(),
        "good again"
    );
    let told = lead_model.requests()[1]
        .messages
        .iter()
        .map(|m| m.content().to_owned())
        .find(|text| text.contains("rejected"))
        .expect("the model was told why");
    assert!(told.contains("task"), "{told}");
}

#[tokio::test]
async fn every_delegate_error_respects_the_result_cap() {
    let a = specialist("researcher", Arc::new(MockModel::from_texts(["x"])));
    let b = specialist("writer", Arc::new(MockModel::from_texts(["x"])));
    let tool = DelegateTool::builder(DelegateBudget::new(1, 4))
        .specialist("researcher", "Finds facts.", &a)
        .specialist("writer", "Drafts.", &b)
        .max_result_chars(80)
        .build()
        .unwrap();

    let long_role = "é".repeat(5_000);
    for args in [
        json!({"role": long_role, "task": "x"}),
        json!({"role": "researcher", "task": ""}),
        json!({"role": 7, "task": "x"}),
    ] {
        let out = tool.call(args, &ToolContext::default()).await.unwrap();
        assert!(out.is_error);
        assert!(
            out.content.chars().count() <= 80,
            "{}",
            out.content.chars().count()
        );
    }
}

// ------------------------------------------------------------------ the tree cap is enforced

#[tokio::test]
async fn the_last_tree_turn_is_a_tool_free_answer() {
    // 3 turns: the lead's first, the specialist's only one, and the lead's answer.
    let budget = DelegateBudget::new(1, 3);
    let researcher = specialist("researcher", Arc::new(MockModel::from_texts(["found"])));
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::text("final"),
    ]));
    let lead = lead_with(lead_model.clone(), roster(&budget, &researcher, &writer));

    let response = lead.run("go", Context::new()).await.unwrap();

    let requests = lead_model.requests();
    assert!(!requests[0].tools.is_empty());
    assert!(
        requests[1].tools.is_empty(),
        "the answer turn offered tools"
    );
    assert_eq!(response.text(), "final");
    assert_eq!(response.finish_reason, tati::model::FinishReason::EndTurn);
}

#[tokio::test]
async fn a_lead_that_asks_for_tools_on_its_answer_turn_cannot_go_past_the_cap() {
    let budget = DelegateBudget::new(1, 3);
    let researcher_model = Arc::new(MockModel::from_texts(["found", "again"]));
    let researcher = specialist("researcher", researcher_model.clone());
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["no"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::tool_calls(vec![call("c2", "researcher", "more")]),
        Turn::text("never reached"),
    ]));
    let lead = lead_with(lead_model.clone(), roster(&budget, &researcher, &writer));

    let response = lead.run("go", Context::new()).await.unwrap();

    assert_eq!(lead_model.call_count(), 2);
    assert_eq!(researcher_model.call_count(), 1);
    assert_eq!(
        response.finish_reason,
        tati::model::FinishReason::IterationLimit
    );
}

#[tokio::test]
async fn a_manager_whose_workers_spent_its_grant_answers_without_tools() {
    // The manager holds 4 turns and its worker spends 2, so the manager's second turn is its
    // last one.
    let budget = DelegateBudget::new(2, 6);
    let worker_model = Arc::new(MockModel::new(lookup_twice_then("worked", 1)));
    let worker = Agent::builder("worker", worker_model)
        .instructions("You are the worker.")
        .tool(Lookup)
        .max_iterations(3)
        .build()
        .unwrap();
    let sub = DelegateTool::builder(budget.clone())
        .specialist("worker", "Does the work.", &worker)
        .build()
        .unwrap();
    let manager_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("m1", "worker", "do it")]),
        Turn::text("managed"),
    ]));
    let manager = manager_with(manager_model.clone(), sub, 4);
    let top = DelegateTool::builder(budget.clone())
        .specialist("manager", "Splits work up.", &manager)
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "manager", "go")]),
        Turn::text("done"),
    ]));
    let lead = lead_with(lead_model, top);

    lead.run("go", Context::new()).await.unwrap();

    let requests = manager_model.requests();
    assert!(!requests[0].tools.is_empty());
    assert!(
        requests[1].tools.is_empty(),
        "the manager's answer turn offered tools"
    );
}

#[tokio::test]
async fn repair_turns_obey_the_tree_cap() {
    let budget = DelegateBudget::new(1, 3);
    let researcher = specialist("researcher", Arc::new(MockModel::from_texts(["x"])));
    let writer = specialist("writer", Arc::new(MockModel::from_texts(["x"])));
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "plumber", "bad")]),
        Turn::tool_calls(vec![call("c2", "plumber", "bad")]),
        Turn::tool_calls(vec![call("c3", "plumber", "bad")]),
        Turn::text("late"),
    ]));
    let lead = Agent::builder("lead", lead_model.clone())
        .instructions("You lead.")
        .tool(roster(&budget, &researcher, &writer))
        .tool_repair(ToolRepairPolicy::new(5))
        .build()
        .unwrap();

    let response = lead.run("go", Context::new()).await.unwrap();

    // One repair turn fits; a second would leave no tool-free answer turn.
    assert_eq!(lead_model.call_count(), 2);
    assert_eq!(response.finish_reason, tati::model::FinishReason::Error);
}

// ------------------------------------------------------------------ hops are charged from the start

fn bridge_over(budget: &DelegateBudget, name: &str, model: Arc<dyn ChatModel>) -> Agent {
    let worker = specialist("worker", Arc::new(MockModel::from_texts(["never"])));
    let inner = DelegateTool::builder(budget.clone())
        .specialist("worker", "Does the work.", &worker)
        .build()
        .unwrap();
    Agent::builder(name, model)
        .instructions("You bridge.")
        .tool(inner)
        .max_iterations(10)
        .build()
        .unwrap()
}

#[tokio::test]
async fn a_ten_turn_bridge_cannot_exceed_a_three_turn_root_cap() {
    let budget = DelegateBudget::new(3, 3);
    let bridge_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("b1", "worker", "go")]),
        Turn::text("unused"),
    ]));
    let bridge = bridge_over(&budget, "bridge", bridge_model.clone());
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c1", "bridge", json!({"task": "go"}))]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model.clone())
        .instructions("You lead.")
        .tool(bridge.as_tool("bridge", "Hands work over."))
        .build()
        .unwrap();

    lead.run("go", Context::new()).await.unwrap();

    // The hop got the 1 turn the root could spare: it was its tool-free answer turn.
    assert_eq!(bridge_model.call_count(), 1);
    assert!(bridge_model.requests()[0].tools.is_empty());
    assert_eq!(lead_model.call_count(), 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_hops_are_charged_against_the_same_balance() {
    // 5 turns: the lead spends 1 and keeps 1, so 3 are free: one hop can take them all.
    let budget = DelegateBudget::new(2, 5);
    let started = Arc::new(AtomicUsize::new(0));
    let open = Arc::new(AtomicBool::new(false));
    let gated = || -> Arc<dyn ChatModel> {
        Arc::new(Gated {
            started: started.clone(),
            gate: Arc::new(Notify::new()),
            open: open.clone(),
        })
    };
    let one = bridge_over(&budget, "one", gated());
    let two = bridge_over(&budget, "two", gated());
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            ToolCall::new("c1", "one", json!({"task": "a"})),
            ToolCall::new("c2", "two", json!({"task": "b"})),
        ]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model)
        .instructions("You lead.")
        .tool(one.as_tool("one", "First."))
        .tool(two.as_tool("two", "Second."))
        .build()
        .unwrap();
    let run = tokio::spawn(async move { lead.run("go", Context::new()).await });

    for _ in 0..200 {
        if started.load(Ordering::SeqCst) >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    tokio::time::sleep(Duration::from_millis(150)).await;
    assert_eq!(started.load(Ordering::SeqCst), 1);
    open.store(true, Ordering::SeqCst);
    let response = run.await.unwrap().unwrap();

    let results = tool_results(&response.context.messages);
    assert_eq!(results.iter().filter(|r| r.2).count(), 1, "{results:?}");
    let refused = results.iter().find(|r| r.2).unwrap();
    assert!(refused.1.contains("turn budget"), "{}", refused.1);
}

// ------------------------------------------------------------------ a call that is dropped

/// Blocks its worker thread, so an abort cannot take effect until it returns.
struct Blocking;

#[async_trait]
impl ChatModel for Blocking {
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
        tokio::task::block_in_place(|| std::thread::sleep(Duration::from_millis(400)));
        Ok(ChatResponse {
            message: Message::assistant("late answer"),
            usage: Default::default(),
            model: "blocking".into(),
            finish_reason: tati::model::FinishReason::EndTurn,
            timing: None,
        })
    }
}

/// A delegate tool that gives up on a call after a short time.
struct Timeboxed(DelegateTool);

#[async_trait]
impl Tool for Timeboxed {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn description(&self) -> &str {
        self.0.description()
    }
    fn parameters(&self) -> serde_json::Value {
        self.0.parameters()
    }
    async fn call(
        &self,
        args: serde_json::Value,
        ctx: &ToolContext,
    ) -> Result<ToolOutput, ToolError> {
        // A plain thread keeps time, so the timeout does not depend on the (blocked) runtime
        // timer.
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            let _ = tx.send(());
        });
        let r = tokio::select! {
            out = self.0.call(args, ctx) => Some(out),
            _ = rx => None,
        };
        match r {
            Some(out) => out,
            None => Ok(ToolOutput::error("Error: timed out")),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_timed_out_call_keeps_its_turns_until_the_child_really_ends() {
    let budget = DelegateBudget::new(1, 9);
    let researcher = Agent::builder("researcher", Arc::new(Blocking))
        .instructions("You are the researcher.")
        .max_iterations(4)
        .build()
        .unwrap();
    let writer = Agent::builder(
        "writer",
        Arc::new(MockModel::new(lookup_twice_then("written", 3))),
    )
    .instructions("You are the writer.")
    .tool(Lookup)
    .max_iterations(4)
    .build()
    .unwrap();
    let tool = roster(&budget, &researcher, &writer);
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call("c1", "researcher", "go")]),
        Turn::tool_calls(vec![call("c2", "writer", "go")]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model)
        .instructions("You lead.")
        .tool(Timeboxed(tool))
        .build()
        .unwrap();

    let response = lead.run("go", Context::new()).await.unwrap();

    let results = tool_results(&response.context.messages);
    assert!(results[0].1.contains("timed out"), "{results:?}");
    // The researcher is still running and still holds its 4 turns, so the writer got 3 of
    // the 4 it wanted and was cut off. Had the 4 been refunded when the caller gave up, the
    // writer would have finished.
    assert!(
        results[1].2 && results[1].1.contains("iteration limit"),
        "{results:?}"
    );
}

#[tokio::test]
async fn validation_errors_dispatched_without_repair_respect_the_result_cap() {
    let a = specialist("researcher", Arc::new(MockModel::from_texts(["x"])));
    let b = specialist("writer", Arc::new(MockModel::from_texts(["x"])));
    let tool = DelegateTool::builder(DelegateBudget::new(1, 4))
        .specialist("researcher", "Finds facts.", &a)
        .specialist("writer", "Drafts.", &b)
        .max_result_chars(20)
        .build()
        .unwrap();
    let mut set = tati::tool::ToolSet::new();
    set.add(tool).unwrap();

    for args in [
        json!({"role": "researcher", "task": "   "}),
        json!({"role": "x".repeat(5_000), "task": "go"}),
        json!({"task": "go"}),
    ] {
        let out = set
            .execute(
                &ToolCall::new("c", "delegate", args),
                &ToolContext::default(),
            )
            .await;
        assert!(out.is_error);
        assert!(
            out.content.chars().count() <= 20,
            "{}",
            out.content.chars().count()
        );
    }
}

// ------------------------------------------------------------------ live (opt-in)
//
// Set `TATI_LIVE_OLLAMA_MODEL` or `TATI_LIVE_LLAMA_SERVER_MODEL` (each with an optional `_URL`,
// and `TATI_LIVE_RUNS`) to run.
// Each specialist owns a private fact only its tool can return, so a correct final answer
// proves the lead really delegated to both. Assertions check structure and the shared budget,
// and the tally is printed because small models do not delegate every time.

struct Fact {
    name: &'static str,
    answer: &'static str,
}

#[async_trait]
impl Tool for Fact {
    fn name(&self) -> &str {
        self.name
    }
    fn description(&self) -> &str {
        "Returns the stored value for this specialist's topic."
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(
        &self,
        _args: serde_json::Value,
        _ctx: &ToolContext,
    ) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new(self.answer))
    }
}

async fn live_delegation(
    model_var: &str,
    url_var: &str,
    preset: fn(&str) -> tati::model::OpenAiCompatBuilder,
) {
    let Some(model) = std::env::var(model_var).ok().filter(|m| !m.is_empty()) else {
        return;
    };
    common::assert_only_live_backend(model_var);
    let runs: usize = std::env::var("TATI_LIVE_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let mut delegated_both = 0;
    let mut answered = 0;
    for _ in 0..runs {
        let mut builder = preset(&model);
        if let Ok(url) = std::env::var(url_var)
            && !url.is_empty()
        {
            builder = builder.base_url(url);
        }
        let client: Arc<dyn ChatModel> =
            Arc::new(builder.timeout(Duration::from_secs(180)).build().unwrap());
        let stock = Agent::builder("stock", client.clone())
            .instructions("Call the stock_level tool, then reply with its value only.")
            .tool(Fact {
                name: "stock_level",
                answer: "stock code KX-7731",
            })
            .max_iterations(3)
            .finalize_on_exhaustion(true)
            .build()
            .unwrap();
        let price = Agent::builder("price", client.clone())
            .instructions("Call the price_lookup tool, then reply with its value only.")
            .tool(Fact {
                name: "price_lookup",
                answer: "price 19 euros",
            })
            .max_iterations(3)
            .finalize_on_exhaustion(true)
            .build()
            .unwrap();
        let budget = DelegateBudget::new(2, 12);
        let tool = DelegateTool::builder(budget)
            .specialist("stock", "Knows the stock code of the widget.", &stock)
            .specialist("price", "Knows the price of the widget.", &price)
            .build()
            .unwrap();
        let lead = Agent::builder("lead", client)
            .instructions(
                "You cannot know the widget's stock code or price yourself. Use the delegate \
                 tool once per specialist, then state both values.",
            )
            .tool(tool)
            .max_iterations(6)
            .finalize_on_exhaustion(true)
            .build()
            .unwrap();
        let response = lead
            .run(
                "Give me the stock code and the price of the widget.",
                Context::new(),
            )
            .await
            .unwrap();
        let results = tool_results(&response.context.messages);
        let ok: Vec<_> = results.iter().filter(|r| !r.2).collect();
        let text = response.text();
        if ok.iter().any(|r| r.1.contains("KX-7731")) && ok.iter().any(|r| r.1.contains("19")) {
            delegated_both += 1;
        }
        if text.contains("KX-7731") && text.contains("19") {
            answered += 1;
        }
    }
    println!(
        "{model}: delegated to both {delegated_both}/{runs}, correct answer {answered}/{runs}"
    );
    assert!(
        delegated_both * 2 > runs,
        "most runs did not reach both specialists"
    );
}

#[tokio::test]
async fn live_ollama_delegation_reaches_both_specialists() {
    live_delegation(
        "TATI_LIVE_OLLAMA_MODEL",
        "TATI_LIVE_OLLAMA_URL",
        tati::model::OpenAiCompatClient::ollama,
    )
    .await;
}

#[tokio::test]
async fn live_llama_server_delegation_reaches_both_specialists() {
    live_delegation(
        "TATI_LIVE_LLAMA_SERVER_MODEL",
        "TATI_LIVE_LLAMA_SERVER_URL",
        tati::model::OpenAiCompatClient::llama_server,
    )
    .await;
}

// Nested delegation: lead -> manager -> worker on one shared budget. The
// worker's fact is visible only inside its own tool, so a correct lead answer
// proves both delegation levels ran on the real model.
async fn live_nested_delegation(
    model_var: &str,
    url_var: &str,
    preset: fn(&str) -> tati::model::OpenAiCompatBuilder,
) {
    let Some(model) = std::env::var(model_var).ok().filter(|m| !m.is_empty()) else {
        return;
    };
    common::assert_only_live_backend(model_var);
    let runs: usize = std::env::var("TATI_LIVE_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let client = |model: &str| {
        let mut builder = preset(model);
        if let Ok(url) = std::env::var(url_var)
            && !url.is_empty()
        {
            builder = builder.base_url(url);
        }
        Arc::new(
            builder
                .timeout(std::time::Duration::from_secs(180))
                .build()
                .unwrap(),
        ) as Arc<dyn ChatModel>
    };
    let mut reached_worker = 0;
    let mut answered = 0;
    for _ in 0..runs {
        let model = client(&model);
        let worker = Agent::builder("worker", model.clone())
            .instructions("Call the stock_level tool, then reply with its value only.")
            .tool(Fact {
                name: "stock_level",
                answer: "stock code KX-7731",
            })
            .max_iterations(3)
            .finalize_on_exhaustion(true)
            .build()
            .unwrap();
        let budget = DelegateBudget::new(2, 12);
        let manager_tool = DelegateTool::builder(budget.clone())
            .specialist("worker", "Does the lookup.", &worker)
            .build()
            .unwrap();
        let manager = Agent::builder("manager", model.clone())
            .instructions("Delegate to the worker once, then reply with its value only.")
            .tool(manager_tool)
            .max_iterations(4)
            .finalize_on_exhaustion(true)
            .build()
            .unwrap();
        let lead_tool = DelegateTool::builder(budget)
            .specialist("manager", "Delegates the lookup to a worker.", &manager)
            .build()
            .unwrap();
        let lead = Agent::builder("lead", model)
            .instructions(
                "You cannot know the stock code yourself. Delegate to the manager once, \
                 then state the value it returns.",
            )
            .tool(lead_tool)
            .max_iterations(6)
            .finalize_on_exhaustion(true)
            .build()
            .unwrap();
        let response = lead
            .run("Give me the stock code of the widget.", Context::new())
            .await
            .unwrap();
        let results = tool_results(&response.context.messages);
        if results.iter().any(|r| !r.2 && r.1.contains("KX-7731")) {
            reached_worker += 1;
        }
        if response.text().contains("KX-7731") {
            answered += 1;
        }
    }
    println!(
        "{model_var}: nested delegation reached worker {reached_worker}/{runs}, correct answer {answered}/{runs}"
    );
    // Live models are uneven, but a structural check should not pass on a single
    // lucky run: require a majority to reach the worker and answer correctly.
    assert!(
        reached_worker * 2 > runs && answered * 2 > runs,
        "nested delegation did not mostly reach the worker and answer correctly"
    );
}

#[tokio::test]
async fn live_ollama_nested_delegation_reaches_the_worker() {
    live_nested_delegation(
        "TATI_LIVE_OLLAMA_MODEL",
        "TATI_LIVE_OLLAMA_URL",
        tati::model::OpenAiCompatClient::ollama,
    )
    .await;
}

#[tokio::test]
async fn live_llama_server_nested_delegation_reaches_the_worker() {
    live_nested_delegation(
        "TATI_LIVE_LLAMA_SERVER_MODEL",
        "TATI_LIVE_LLAMA_SERVER_URL",
        tati::model::OpenAiCompatClient::llama_server,
    )
    .await;
}
