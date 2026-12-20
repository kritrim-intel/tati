//! Agent steps in workflows, driven by `MockModel`.

use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tati::{
    agent::{Agent, AgentEvent, Hook, HookError, HookEvent, HookKind, HookOutcome},
    error::ModelError,
    message::{Message, ToolCall, Usage},
    model::FinishReason,
    output::OutputConstraint,
    testing::{MockModel, Turn},
    workflow::{
        AgentStep, StepError, StepOutcome, StepSchemas, Workflow, WorkflowEvent, WorkflowEventKind,
        function_step,
    },
};
use tokio_util::sync::CancellationToken;

fn agent(name: &str, model: Arc<MockModel>) -> Arc<Agent> {
    Arc::new(
        Agent::builder(name, model)
            .instructions("be brief")
            .build()
            .unwrap(),
    )
}

fn last_user(model: &MockModel) -> String {
    let requests = model.requests();
    requests
        .last()
        .unwrap()
        .messages
        .iter()
        .rev()
        .find(|m| matches!(m, Message::User { .. }))
        .unwrap()
        .content()
        .to_owned()
}

#[tokio::test]
async fn string_input_is_the_task_and_text_is_the_output() {
    let model = Arc::new(MockModel::from_texts(["Paris."]));
    let wf = Workflow::builder("w")
        .step(AgentStep::new("ask", agent("a", model.clone())))
        .build()
        .unwrap();
    let out = wf
        .run(json!("Capital of France?"), CancellationToken::new())
        .await;
    assert_eq!(out.value(), Some(&json!("Paris.")));
    assert_eq!(last_user(&model), "Capital of France?");
}

#[tokio::test]
async fn json_input_becomes_compact_json_task_or_custom_task() {
    let model = Arc::new(MockModel::from_texts(["a", "b"]));
    let step = AgentStep::new("ask", agent("a", model.clone()));
    let wf = Workflow::builder("w").step(step).build().unwrap();
    wf.run(json!({"city": "Paris"}), CancellationToken::new())
        .await;
    assert_eq!(last_user(&model), r#"{"city":"Paris"}"#);

    let step = AgentStep::new("ask", agent("a", model.clone()))
        .task_with(|v: &Value| format!("Describe {}", v["city"].as_str().unwrap_or("?")));
    let wf = Workflow::builder("w").step(step).build().unwrap();
    wf.run(json!({"city": "Paris"}), CancellationToken::new())
        .await;
    assert_eq!(last_user(&model), "Describe Paris");
}

fn plan_constraint() -> OutputConstraint {
    OutputConstraint::json_schema(
        "plan",
        json!({"type":"object","properties":{"title":{"type":"string"}},"required":["title"]}),
    )
    .unwrap()
}

#[tokio::test]
async fn mixed_pipeline_passes_decoded_structured_output_to_the_next_step() {
    let model = Arc::new(MockModel::from_texts([r#"```json
{"title":"Trip"}
```"#]));
    let wf = Workflow::builder("w")
        .step(function_step("prep", |v, _| async move {
            Ok(json!(format!("plan a {}", v.as_str().unwrap_or(""))))
        }))
        .step_checked(
            AgentStep::new("plan", agent("planner", model)).output(plan_constraint()),
            StepSchemas::new().output(
                json!({"type":"object","properties":{"title":{"type":"string"}},"required":["title"]}),
            ),
        )
        .step(function_step("shout", |v, _| async move {
            Ok(json!(v["title"].as_str().unwrap_or("").to_uppercase()))
        }))
        .build()
        .unwrap();
    let out = wf.run(json!("trip"), CancellationToken::new()).await;
    assert_eq!(out.value(), Some(&json!("TRIP")));
    assert_eq!(
        out.step("plan"),
        Some(&StepOutcome::Completed(json!({"title":"Trip"})))
    );
}

#[tokio::test]
async fn invalid_structured_output_fails_the_step_and_stops_the_workflow() {
    let model = Arc::new(MockModel::from_texts([r#"{"title": 7}"#]));
    let wf = Workflow::builder("w")
        .step(AgentStep::new("plan", agent("p", model)).output(plan_constraint()))
        .step(function_step("after", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    let out = wf.run(json!("x"), CancellationToken::new()).await;
    assert!(matches!(
        out.step("plan"),
        Some(StepOutcome::Failed(StepError::Output(_)))
    ));
    assert_eq!(out.step("after"), Some(&StepOutcome::NotRun));
}

#[tokio::test]
async fn model_failure_and_unfinished_runs_fail_the_step() {
    let model = Arc::new(MockModel::new([Turn::error(ModelError::Auth("no".into()))]));
    let wf = Workflow::builder("w")
        .step(AgentStep::new("ask", agent("a", model)))
        .build()
        .unwrap();
    let out = wf.run(json!("x"), CancellationToken::new()).await;
    assert_eq!(
        out.step("ask"),
        Some(&StepOutcome::Failed(StepError::Model(ModelError::Auth(
            "no".into()
        ))))
    );

    let model = Arc::new(MockModel::new([
        Turn::text("cut").with_finish_reason(FinishReason::MaxTokens)
    ]));
    let wf = Workflow::builder("w")
        .step(AgentStep::new("ask", agent("a", model)))
        .build()
        .unwrap();
    let out = wf.run(json!("x"), CancellationToken::new()).await;
    assert_eq!(
        out.step("ask"),
        Some(&StepOutcome::Failed(StepError::Incomplete(
            FinishReason::MaxTokens
        )))
    );
}

struct CancelOnModelCall(CancellationToken);

#[async_trait::async_trait]
impl Hook for CancelOnModelCall {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::BeforeModelCall { .. }) {
            self.0.cancel();
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn a_cancelled_agent_run_is_a_cancelled_step() {
    let cancel = CancellationToken::new();
    let agent = Arc::new(
        Agent::builder("a", Arc::new(MockModel::from_texts(["never"])))
            .instructions("x")
            .hook(CancelOnModelCall(cancel.clone()))
            .build()
            .unwrap(),
    );
    let wf = Workflow::builder("w")
        .step(AgentStep::new("ask", agent))
        .step(function_step("after", |v, _| async move { Ok(v) }))
        .build()
        .unwrap();
    let out = wf.run(json!("x"), cancel).await;
    assert_eq!(out.step("ask"), Some(&StepOutcome::Cancelled));
    assert_eq!(out.step("after"), Some(&StepOutcome::NotRun));
}

struct HangOnStart;

#[async_trait::async_trait]
impl Hook for HangOnStart {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if matches!(event.kind, HookKind::RunStart { .. }) {
            std::future::pending::<()>().await;
        }
        Ok(HookOutcome::Continue)
    }
}

#[tokio::test]
async fn cancellation_wins_over_a_hook_that_never_returns() {
    let cancel = CancellationToken::new();
    let agent = Arc::new(
        Agent::builder("a", Arc::new(MockModel::from_texts(["x"])))
            .instructions("x")
            .hook(HangOnStart)
            .build()
            .unwrap(),
    );
    let wf = Workflow::builder("w")
        .step(function_step("first", |v, _| async move { Ok(v) }))
        .step(AgentStep::new("ask", agent))
        .build()
        .unwrap();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        trigger.cancel();
    });
    let out = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        wf.run(json!("x"), cancel),
    )
    .await
    .expect("workflow hung on a pending hook");
    assert_eq!(out.step("first"), Some(&StepOutcome::Completed(json!("x"))));
    assert_eq!(out.step("ask"), Some(&StepOutcome::Cancelled));
}

fn usage(i: u64, o: u64) -> Usage {
    Usage {
        input_tokens: i,
        output_tokens: o,
        cached_tokens: 0,
    }
}

#[tokio::test]
async fn a_delegating_agent_works_as_a_step_across_repeated_runs() {
    let child_model = Arc::new(MockModel::new([
        Turn::text("Paris.").with_usage(usage(5, 1)),
        Turn::text("Paris.").with_usage(usage(5, 1)),
    ]));
    let specialist = Agent::builder("researcher", child_model.clone())
        .instructions("research")
        .build()
        .unwrap();
    let call = || {
        Turn::tool_calls(vec![ToolCall::new(
            "c1",
            "ask_researcher",
            json!({"task": "capital of France"}),
        )])
        .with_usage(usage(10, 2))
    };
    let lead_model = Arc::new(MockModel::new([
        call(),
        Turn::text("The capital is Paris.").with_usage(usage(20, 3)),
        call(),
        Turn::text("The capital is Paris.").with_usage(usage(20, 3)),
    ]));
    let lead = Arc::new(
        Agent::builder("lead", lead_model.clone())
            .instructions("lead")
            .tool(specialist.as_tool("ask_researcher", "Look things up."))
            .build()
            .unwrap(),
    );
    let dones: Arc<Mutex<Vec<(String, String, Usage)>>> = Arc::default();
    let sink = dones.clone();
    let wf = Workflow::builder("w")
        .observer(move |e: &WorkflowEvent| {
            if let WorkflowEventKind::Agent(AgentEvent::Done(r)) = &e.kind {
                sink.lock()
                    .unwrap()
                    .push((e.workflow.clone(), e.step.clone(), r.usage));
            }
        })
        .step(AgentStep::new("lead", lead))
        .build()
        .unwrap();
    for _ in 0..2 {
        let out = wf.run(json!("capital?"), CancellationToken::new()).await;
        assert_eq!(out.value(), Some(&json!("The capital is Paris.")));
    }
    // The child saw only the delegated task, with a fresh history each time.
    for request in child_model.requests() {
        let users: Vec<_> = request
            .messages
            .iter()
            .filter(|m| matches!(m, Message::User { .. }))
            .map(|m| m.content().to_owned())
            .collect();
        assert_eq!(users, ["capital of France"]);
    }
    assert_eq!(child_model.call_count(), 2);
    // The lead's follow-up request carries the tool result under the original call id.
    let followups: Vec<_> = lead_model
        .requests()
        .into_iter()
        .filter(|r| r.messages.iter().any(|m| matches!(m, Message::Tool { .. })))
        .collect();
    assert_eq!(followups.len(), 2);
    for request in &followups {
        assert!(request.messages.iter().any(|m| matches!(
            m,
            Message::Tool { call_id, content, is_error: false, .. }
                if call_id == "c1" && content == "Paris."
        )));
    }
    // Each Done is tagged and counts the child's usage once.
    let dones = dones.lock().unwrap();
    assert_eq!(dones.len(), 2);
    for (workflow, step, u) in dones.iter() {
        assert_eq!((workflow.as_str(), step.as_str()), ("w", "lead"));
        assert_eq!(u, &usage(35, 6));
    }
}

#[tokio::test]
async fn events_carry_workflow_and_step_names() {
    let seen: Arc<Mutex<Vec<WorkflowEvent>>> = Arc::default();
    let sink = seen.clone();
    let wf = Workflow::builder("research")
        .observer(move |e: &WorkflowEvent| sink.lock().unwrap().push(e.clone()))
        .step(function_step("prep", |v, _| async move { Ok(v) }))
        .step(AgentStep::new(
            "ask",
            agent("a", Arc::new(MockModel::from_texts(["ok"]))),
        ))
        .build()
        .unwrap();
    wf.run(json!("x"), CancellationToken::new()).await;
    let events = seen.lock().unwrap();
    assert!(events.iter().all(|e| e.workflow == "research"));
    let kinds: Vec<(String, &'static str)> = events
        .iter()
        .map(|e| {
            let k = match &e.kind {
                WorkflowEventKind::StepStarted => "started",
                WorkflowEventKind::Agent(AgentEvent::Done(_)) => "agent-done",
                WorkflowEventKind::Agent(_) => "agent",
                WorkflowEventKind::StepFinished(_) => "finished",
                _ => "other",
            };
            (e.step.clone(), k)
        })
        .collect();
    assert_eq!(kinds.first(), Some(&("prep".to_owned(), "started")));
    assert!(kinds.contains(&("prep".to_owned(), "finished")));
    assert!(kinds.contains(&("ask".to_owned(), "agent")));
    assert!(kinds.contains(&("ask".to_owned(), "agent-done")));
    assert!(!kinds.contains(&("prep".to_owned(), "agent")));
    assert_eq!(kinds.last(), Some(&("ask".to_owned(), "finished")));
}

#[tokio::test]
async fn agent_steps_share_the_workflow_token_budget() {
    use std::num::NonZeroUsize;
    use tati::runtime::RunLimits;

    let first = Arc::new(MockModel::new([Turn::text("first").with_usage(Usage {
        input_tokens: 4,
        output_tokens: 2,
        cached_tokens: 1,
    })]));
    let second = Arc::new(MockModel::new([Turn::text("second").with_usage(Usage {
        input_tokens: 5,
        output_tokens: 3,
        cached_tokens: 2,
    })]));
    let blocked = Arc::new(MockModel::new([Turn::text("unexpected")]));
    let workflow = Workflow::builder("budget")
        .step(AgentStep::new("first", agent("first", first.clone())))
        .parallel(
            "group",
            vec![
                Box::new(AgentStep::new("second", agent("second", second.clone()))),
                Box::new(AgentStep::new("blocked", agent("blocked", blocked.clone()))),
            ],
        )
        .parallel_limit(NonZeroUsize::new(1).unwrap())
        .token_limits(RunLimits::default().output_tokens(5))
        .build()
        .unwrap();
    let result = workflow
        .run_measured(json!("work"), CancellationToken::new())
        .await;
    assert_eq!(
        result.outcome.step("group"),
        Some(&StepOutcome::Failed(StepError::Incomplete(
            FinishReason::TokenLimit
        )))
    );
    assert_eq!(
        result.usage,
        Usage {
            input_tokens: 9,
            output_tokens: 5,
            cached_tokens: 3
        }
    );
    assert!(!result.usage_incomplete);
    assert_eq!(
        (
            first.call_count(),
            second.call_count(),
            blocked.call_count()
        ),
        (1, 1, 0)
    );
}
