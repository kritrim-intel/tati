//! Seam: `Agent::run` / `run_stream` against the stub OpenAI-compatible server, with bounded
//! tool-call repair. The stub plays a small model that sometimes emits a broken tool call.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, Context, ToolRepairPolicy};
use tati::error::ModelError;
use tati::message::Message;
use tati::model::{ChatModel, FinishReason, OpenAiCompatClient, ToolCallMode};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

use common::{RecordedRequest, StubReply, StubServer, chunk};

fn native(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(&stub.base_url(), "m")
            .build()
            .unwrap(),
    )
}

fn prompt_json(stub: &StubServer) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(&stub.base_url(), "m")
            .tool_call_mode(ToolCallMode::PromptJson)
            .build()
            .unwrap(),
    )
}

/// Counts how many times it actually ran.
#[derive(Clone, Default)]
struct Add {
    runs: Arc<AtomicUsize>,
}

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object",
               "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        let a = args["a"].as_i64().unwrap_or(0);
        let b = args["b"].as_i64().unwrap_or(0);
        Ok(ToolOutput::new((a + b).to_string()))
    }
}

/// A streamed reply that calls tools with the given raw argument strings.
fn sse_calls(calls: &[(&str, &str)], finish: &str) -> StubReply {
    let mut events = Vec::new();
    for (i, (name, args)) in calls.iter().enumerate() {
        events.push(chunk(
            "m",
            json!({"tool_calls": [{"index": i, "id": format!("c{i}"), "type": "function",
                                   "function": {"name": name, "arguments": args}}]}),
            None,
        ));
    }
    events.push(chunk("m", json!({}), Some(finish)));
    events.push(json!({"model": "m", "choices": [],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 2}}));
    StubReply::sse(events)
}

fn sse_text(text: &str) -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": text}), None),
        chunk("m", json!({}), Some("stop")),
        json!({"model": "m", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}}),
    ])
}

const GOOD: &str = r#"{"a":2,"b":3}"#;
const BROKEN: &str = r#"{"a":2,"b":"#;

fn agent(model: Arc<dyn ChatModel>, add: &Add) -> Agent {
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(add.clone())
        .build()
        .unwrap()
}

#[tokio::test]
async fn malformed_arguments_without_a_policy_are_a_distinct_invalid_tool_call_error() {
    let stub = StubServer::start(vec![sse_calls(&[("add", BROKEN)], "tool_calls")]).await;
    let add = Add::default();

    let response = agent(native(&stub), &add)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(
        matches!(response.error, Some(ModelError::InvalidToolCall { .. })),
        "{:?}",
        response.error
    );
    assert_eq!(stub.requests().len(), 1, "no repair turn by default");
    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
}

fn last_user(request: &RecordedRequest) -> String {
    let messages = request.body["messages"].as_array().unwrap();
    let last = messages.last().unwrap();
    assert_eq!(last["role"], "user");
    last["content"].as_str().unwrap().to_owned()
}

#[tokio::test]
async fn a_malformed_call_gets_a_corrective_turn_and_the_run_recovers() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_calls(&[("add", GOOD)], "tool_calls"),
        sse_text("The sum is 5."),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 2)
        .run("add 2 and 3", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "The sum is 5.");
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(response.iterations, 3, "the repair spent an iteration");
    assert_eq!(
        add.runs.load(Ordering::SeqCst),
        1,
        "only the repaired call ran"
    );

    let reqs = stub.requests();
    assert_eq!(reqs.len(), 3);
    let corrective = last_user(&reqs[1]);
    assert!(corrective.contains("not valid JSON"), "{corrective}");
    assert!(corrective.contains("add"), "{corrective}");
    // The rejected reply is in the repair request as plain text, with no tool call.
    let assistant = &reqs[1].body["messages"][2];
    assert_eq!(assistant["role"], "assistant");
    assert!(
        assistant.get("tool_calls").is_none_or(|c| c.is_null()),
        "{assistant}"
    );
    assert!(assistant["content"].as_str().unwrap().contains(BROKEN));

    assert_valid_tool_history(&response.context.messages);
}

fn agent_with_repair(model: Arc<dyn ChatModel>, add: &Add, attempts: usize) -> Agent {
    Agent::builder("helper", model)
        .instructions("Be brief.")
        .tool(add.clone())
        .tool_repair(ToolRepairPolicy::new(attempts))
        .build()
        .unwrap()
}

/// Every assistant tool call is followed by exactly one result per call, in order.
fn assert_valid_tool_history(messages: &[Message]) {
    let mut i = 0;
    while i < messages.len() {
        let calls = messages[i].tool_calls();
        i += 1;
        for expected in calls {
            match messages.get(i) {
                Some(Message::Tool { call_id, .. }) => assert_eq!(call_id, &expected.id),
                other => panic!("call {} has no result, found {other:?}", expected.id),
            }
            i += 1;
        }
    }
}

#[tokio::test]
async fn an_exhausted_repair_budget_ends_the_run_with_the_invalid_tool_call_error() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_text("never reached"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidToolCall { .. })
    ));
    assert_eq!(stub.requests().len(), 2, "one original call, one repair");
    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn repairs_consume_the_run_iteration_budget() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_text("never reached"),
    ])
    .await;
    let add = Add::default();
    let agent = Agent::builder("helper", native(&stub))
        .instructions("Be brief.")
        .tool(add.clone())
        .max_iterations(2)
        .tool_repair(ToolRepairPolicy::new(10))
        .build()
        .unwrap();

    let response = agent.run("add", Context::new()).await.unwrap();

    assert_eq!(response.iterations, 2);
    assert_eq!(
        stub.requests().len(),
        2,
        "no repair beyond the iteration limit"
    );
    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidToolCall { .. })
    ));
}

#[tokio::test]
async fn a_reply_cut_by_the_token_limit_is_not_repaired() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", BROKEN)], "length"),
        sse_text("never reached"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 3)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(stub.requests().len(), 1);
    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn a_dispatched_batch_is_never_run_again_by_a_later_repair() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", GOOD)], "tool_calls"),
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_text("done"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 2)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "done");
    assert_eq!(
        add.runs.load(Ordering::SeqCst),
        1,
        "the first batch ran once"
    );
    let results = response
        .context
        .messages
        .iter()
        .filter(|m| matches!(m, Message::Tool { .. }))
        .count();
    assert_eq!(results, 1);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn run_stream_announces_each_repair() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_text("ok"),
    ])
    .await;
    let add = Add::default();
    let mut stream = agent_with_repair(native(&stub), &add, 1).run_stream("add", Context::new());

    let mut repairs = Vec::new();
    while let Some(event) = stream.next().await {
        if let AgentEvent::ToolRepair { iteration, problem } = event {
            repairs.push((iteration, problem));
        }
    }

    assert_eq!(repairs.len(), 1);
    assert_eq!(repairs[0].0, 1);
    assert!(repairs[0].1.contains("not valid JSON"));
}

const WRONG_TYPE: &str = r#"{"a":"two","b":3}"#;

#[tokio::test]
async fn arguments_failing_validation_are_repaired_without_dispatching() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", WRONG_TYPE)], "tool_calls"),
        sse_calls(&[("add", GOOD)], "tool_calls"),
        sse_text("5"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "5");
    assert_eq!(add.runs.load(Ordering::SeqCst), 1);
    let corrective = last_user(&stub.requests()[1]);
    assert!(
        corrective.contains("invalid arguments for `add`"),
        "{corrective}"
    );
    assert!(
        corrective.contains("/a"),
        "names the offending field: {corrective}"
    );
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn one_bad_call_rejects_the_whole_batch_so_the_good_call_never_runs() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", GOOD), ("add", WRONG_TYPE)], "tool_calls"),
        sse_text("gave up"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(
        add.runs.load(Ordering::SeqCst),
        0,
        "zero dispatch from a rejected batch"
    );
    assert_eq!(response.text(), "gave up");
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn an_unknown_tool_name_is_repaired_too() {
    let stub = StubServer::start(vec![
        sse_calls(&[("subtract", GOOD)], "tool_calls"),
        sse_text("ok"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "ok");
    assert!(last_user(&stub.requests()[1]).contains("unknown tool `subtract`"));
}

#[tokio::test]
async fn an_exhausted_budget_on_a_rejected_batch_ends_the_run_and_dispatches_nothing() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", GOOD), ("add", WRONG_TYPE)], "tool_calls"),
        sse_calls(&[("add", GOOD), ("add", WRONG_TYPE)], "tool_calls"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidToolCall { .. })
    ));
    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn without_a_policy_an_invalid_batch_keeps_the_old_behavior() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", GOOD), ("add", WRONG_TYPE)], "tool_calls"),
        sse_text("done"),
    ])
    .await;
    let add = Add::default();

    let response = agent(native(&stub), &add)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "done");
    assert_eq!(
        add.runs.load(Ordering::SeqCst),
        1,
        "valid call ran, bad one became data"
    );
}

#[tokio::test]
async fn a_truncated_reply_with_invalid_arguments_is_not_repaired() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", WRONG_TYPE)], "length"),
        sse_text("done"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 3)
        .run("add", Context::new())
        .await
        .unwrap();

    // Truncation is never repaired and never dispatched: the run ends with `MaxTokens`.
    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    assert_eq!(stub.requests().len(), 1, "no corrective turn");
    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_valid_tool_history(&response.context.messages);
}

fn last_user_text(request: &RecordedRequest) -> String {
    request.body["messages"]
        .as_array()
        .unwrap()
        .last()
        .and_then(|m| m["content"].as_str())
        .unwrap_or_default()
        .to_owned()
}

// ------------------------------------------------------------ prompt-JSON envelope

#[tokio::test]
async fn a_malformed_envelope_gets_a_corrective_turn() {
    let stub = StubServer::start(vec![
        sse_text(r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":"#),
        sse_text(r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}"#),
        sse_text(r#"{"answer":"5"}"#),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(prompt_json(&stub), &add, 2)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "5");
    assert_eq!(add.runs.load(Ordering::SeqCst), 1);
    assert_eq!(response.iterations, 3);
    let corrective = last_user_text(&stub.requests()[1]);
    assert!(
        corrective.contains("malformed tool-call envelope"),
        "{corrective}"
    );
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn an_envelope_with_invalid_arguments_is_rejected_before_dispatch() {
    let stub = StubServer::start(vec![
        sse_text(
            r#"{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}},{"name":"add","arguments":{"a":"x","b":3}}]}"#,
        ),
        sse_text(r#"{"answer":"sorry"}"#),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(prompt_json(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    assert_eq!(response.text(), "sorry");
    assert!(last_user_text(&stub.requests()[1]).contains("invalid arguments for `add`"));
}

#[tokio::test]
async fn a_truncated_envelope_is_not_repaired() {
    let stub = StubServer::start(vec![
        StubReply::sse(vec![
            chunk(
                "m",
                json!({"role": "assistant", "content": r#"{"tool_calls":[{"name":"add","argum"#}),
                None,
            ),
            chunk("m", json!({}), Some("length")),
        ]),
        sse_text("never reached"),
    ])
    .await;
    let add = Add::default();

    let response = agent_with_repair(prompt_json(&stub), &add, 3)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(stub.requests().len(), 1);
}

// ------------------------------------------------- finalization and whole-reply notes

#[tokio::test]
async fn no_repair_is_granted_when_the_only_turn_left_is_the_tool_free_finalization() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_calls(&[("add", BROKEN)], "tool_calls"),
        sse_text("finalized"),
    ])
    .await;
    let add = Add::default();
    let agent = Agent::builder("helper", native(&stub))
        .instructions("Be brief.")
        .tool(add.clone())
        .max_iterations(3)
        .finalize_on_exhaustion(true)
        .tool_repair(ToolRepairPolicy::new(5))
        .build()
        .unwrap();

    let response = agent.run("add", Context::new()).await.unwrap();

    // Iteration 1 may be repaired (iteration 2 still offers tools); iteration 2 may not,
    // because iteration 3 is the tool-free finalization turn.
    assert_eq!(stub.requests().len(), 2);
    assert_eq!(response.finish_reason, FinishReason::Error);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidToolCall { .. })
    ));
    assert_valid_tool_history(&response.context.messages);
}

#[tokio::test]
async fn a_rejected_batch_before_finalization_ends_the_run_with_nothing_dispatched() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", GOOD), ("add", WRONG_TYPE)], "tool_calls"),
        sse_text("finalized"),
    ])
    .await;
    let add = Add::default();
    let agent = Agent::builder("helper", native(&stub))
        .instructions("Be brief.")
        .tool(add.clone())
        .max_iterations(2)
        .finalize_on_exhaustion(true)
        .tool_repair(ToolRepairPolicy::new(5))
        .build()
        .unwrap();

    let response = agent.run("add", Context::new()).await.unwrap();

    assert_eq!(stub.requests().len(), 1);
    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    assert!(matches!(
        response.error,
        Some(ModelError::InvalidToolCall { .. })
    ));
}

const THREE: [(&str, &str); 3] = [
    ("add", r#"{"a":1,"b":1}"#),
    ("add", BROKEN),
    ("add", r#"{"a":3,"b":3}"#),
];

#[tokio::test]
async fn a_streamed_batch_with_one_malformed_call_keeps_every_call_in_the_repair_history() {
    let stub = StubServer::start(vec![sse_calls(&THREE, "tool_calls"), sse_text("ok")]).await;
    let add = Add::default();

    let response = agent_with_repair(native(&stub), &add, 1)
        .run("add", Context::new())
        .await
        .unwrap();

    assert_eq!(add.runs.load(Ordering::SeqCst), 0);
    let assistant = stub.requests()[1].body["messages"][2]["content"]
        .as_str()
        .unwrap()
        .to_owned();
    for id in ["c0", "c1", "c2"] {
        assert!(assistant.contains(id), "{id} missing: {assistant}");
    }
    for args in [THREE[0].1, THREE[1].1, THREE[2].1] {
        assert!(assistant.contains(args), "{args} missing: {assistant}");
    }
    assert_eq!(response.text(), "ok");
}

#[tokio::test]
async fn a_non_streamed_reply_with_one_malformed_call_reports_every_call() {
    let calls: Vec<Value> = THREE
        .iter()
        .enumerate()
        .map(|(i, (name, args))| {
            json!({"id": format!("c{i}"), "type": "function",
                   "function": {"name": name, "arguments": args}})
        })
        .collect();
    let stub = StubServer::start(vec![StubReply::json(json!({
        "model": "m",
        "choices": [{"message": {"role": "assistant", "content": "adding",
                                 "tool_calls": calls},
                     "finish_reason": "tool_calls"}],
    }))])
    .await;
    let client = OpenAiCompatClient::builder(&stub.base_url(), "m")
        .build()
        .unwrap();

    let err = client
        .chat(tati::model::ChatRequest::new(vec![Message::user("x")]))
        .await
        .unwrap_err();

    let ModelError::InvalidToolCall { message, reply } = err else {
        panic!("expected InvalidToolCall, got {err:?}");
    };
    assert!(reply.starts_with("adding"), "{reply}");
    for token in ["c0", "c1", "c2", THREE[0].1, THREE[1].1, THREE[2].1] {
        assert!(reply.contains(token), "{token} missing: {reply}");
    }
    assert!(message.contains("add"), "{message}");
}

/// `add`, but refusing a negative `a`: a rule only `check_args` states.
struct NonNegativeAdd(Add);

#[async_trait]
impl Tool for NonNegativeAdd {
    fn name(&self) -> &str {
        self.0.name()
    }
    fn description(&self) -> &str {
        self.0.description()
    }
    fn parameters(&self) -> Value {
        self.0.parameters()
    }
    fn check_args(&self, args: &Value) -> Result<(), String> {
        match args["a"].as_i64() {
            Some(a) if a < 0 => Err("`a` must not be negative".into()),
            _ => Ok(()),
        }
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        self.0.call(args, ctx).await
    }
}

#[tokio::test]
async fn without_repair_a_failed_check_args_stops_only_its_own_call() {
    let stub = StubServer::start(vec![
        sse_calls(&[("add", r#"{"a":-1,"b":3}"#), ("add", GOOD)], "tool_calls"),
        sse_text("done"),
    ])
    .await;
    let add = Add::default();
    let agent = Agent::builder("helper", native(&stub))
        .instructions("Be brief.")
        .tool(NonNegativeAdd(add.clone()))
        .build()
        .unwrap();

    let response = agent.run("add", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(add.runs.load(Ordering::SeqCst), 1, "the good sibling ran");
    let results: Vec<(&str, bool)> = response
        .context
        .messages
        .iter()
        .filter_map(|m| match m {
            Message::Tool {
                content, is_error, ..
            } => Some((content.as_str(), *is_error)),
            _ => None,
        })
        .collect();
    assert_eq!(
        results,
        [
            (
                "Error: invalid arguments for `add`: `a` must not be negative",
                true
            ),
            ("5", false)
        ]
    );
}
