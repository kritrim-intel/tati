//! Seam: the ready-made agent tools (`sleep`, `stop`, `handoff_to_user`, `notebook`,
//! `subagent`) used the way an application uses them: on an `Agent` with a `MockModel`, or
//! called through a `ToolSet`.
#![cfg(feature = "tools")]

use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tati::agent::{Agent, Context, DelegateBudget};
use tati::message::{Message, ToolCall};
use tati::model::FinishReason;
use tati::testing::{MockModel, Turn};
use tati::tool::{Tool, ToolContext, ToolSet};
use tati::vended_tools::{
    HANDOFF_QUESTION, NOTEBOOK_STATE_KEY, SubagentBuildError, SubagentTool, handoff_to_user,
    notebook, notebook_with, sleep, stop,
};
use tokio_util::sync::CancellationToken;

async fn run_tool(tool: impl Tool + 'static, args: Value) -> (String, bool) {
    let mut tools = ToolSet::new();
    tools.add(tool).unwrap();
    let name = tools.names().next().unwrap().to_owned();
    let out = tools
        .execute(&ToolCall::new("c", name, args), &ToolContext::default())
        .await;
    (out.content, out.is_error)
}

fn results(messages: &[Message]) -> Vec<(String, String, bool)> {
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

// ------------------------------------------------------------------------------ sleep

#[tokio::test]
async fn sleep_waits_and_says_so() {
    let started = Instant::now();
    let (text, error) = run_tool(sleep(), json!({"seconds": 0.2})).await;

    assert!(!error, "{text}");
    assert!(started.elapsed() >= Duration::from_millis(190));
    assert!(text.contains("Waited"), "{text}");
}

#[tokio::test]
async fn sleep_refuses_what_is_not_a_wait_within_the_cap() {
    let capped = sleep().max(Duration::from_secs(5));
    assert_eq!(capped.parameters()["properties"]["seconds"]["maximum"], 5.0);

    for bad in [json!(-1), json!(6), json!(1e300), json!("soon")] {
        let (text, error) =
            run_tool(sleep().max(Duration::from_secs(5)), json!({"seconds": bad})).await;
        assert!(error, "{bad}: {text}");
    }
}

#[tokio::test]
async fn cancelling_ends_a_sleep_at_once() {
    let cancel = CancellationToken::new();
    let ctx = ToolContext::new("c", cancel.clone());
    let started = Instant::now();
    let tool = sleep();
    let (waiting, ()) = tokio::join!(tool.call(json!({"seconds": 30}), &ctx), async {
        tokio::time::sleep(Duration::from_millis(100)).await;
        cancel.cancel();
    });

    assert!(waiting.unwrap().is_error);
    assert!(started.elapsed() < Duration::from_secs(5));
}

// ------------------------------------------------------------------------------- stop

fn stopper(turns: Vec<Turn>) -> (Agent, Arc<MockModel>) {
    let model = Arc::new(MockModel::new(turns));
    let agent = Agent::builder("a", model.clone())
        .instructions("Help.")
        .tool(stop())
        .build()
        .unwrap();
    (agent, model)
}

#[tokio::test]
async fn stop_ends_the_run_with_its_message_and_no_further_model_call() {
    let (agent, model) = stopper(vec![
        Turn::tool_calls(vec![ToolCall::new(
            "s",
            "stop",
            json!({"message": "All done."}),
        )]),
        Turn::text("never asked"),
    ]);

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "All done.");
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn stop_without_a_message_still_gives_a_final_answer_and_cuts_a_long_one() {
    let (agent, _) = stopper(vec![Turn::tool_calls(vec![ToolCall::new(
        "s",
        "stop",
        json!({}),
    )])]);
    assert_eq!(
        agent.run("go", Context::new()).await.unwrap().text(),
        "Done."
    );

    // The schema keeps the model to the limit; the tool cuts a message that gets past it.
    let long = "x".repeat(5_000);
    let output = stop()
        .max_chars(100)
        .call(json!({"message": long}), &ToolContext::default())
        .await
        .unwrap();
    assert!(!output.is_error);
    assert!(
        output.content.chars().count() < 200,
        "{}",
        output.content.len()
    );
    let (text, rejected) =
        run_tool(stop().max_chars(100), json!({"message": "x".repeat(101)})).await;
    assert!(!rejected, "a long message ends the run, cut: {text}");
}

// ---------------------------------------------------------------------- handoff_to_user

#[tokio::test]
async fn a_handoff_pauses_the_run_and_the_reply_is_the_result() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "h",
            "handoff_to_user",
            json!({"message": "Which region?"}),
        )]),
        Turn::text("Using eu."),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("Help.")
        .tool(handoff_to_user())
        .build()
        .unwrap();

    let paused = agent.run("deploy", Context::new()).await.unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);
    let question = paused.interrupts().next().unwrap();
    assert_eq!(question.name, HANDOFF_QUESTION);
    assert_eq!(question.reason["message"], "Which region?");

    let id = question.id.clone();
    let done = agent
        .resume(paused.context, [(id, json!("eu"))])
        .await
        .unwrap();
    assert_eq!(done.text(), "Using eu.");
    assert_eq!(
        results(&done.context.messages),
        [("h".into(), "eu".into(), false)]
    );
}

#[tokio::test]
async fn a_blank_handoff_message_is_an_error_not_a_pause() {
    let (text, error) = run_tool(handoff_to_user(), json!({"message": "  "})).await;
    assert!(error, "{text}");
}

// ---------------------------------------------------------------------------- notebook

async fn nb(tools: &ToolSet, ctx: &ToolContext, args: Value) -> (String, bool) {
    let out = tools
        .execute(&ToolCall::new("c", "notebook", args), ctx)
        .await;
    (out.content, out.is_error)
}

fn notebooks() -> ToolSet {
    let mut tools = ToolSet::new();
    tools.add(notebook()).unwrap();
    tools
}

#[tokio::test]
async fn notebooks_are_created_read_changed_listed_and_cleared() {
    let tools = notebooks();
    let ctx = ToolContext::default();

    assert_eq!(
        nb(&tools, &ctx, json!({"action": "list"})).await.0,
        "(no notebooks)"
    );
    nb(
        &tools,
        &ctx,
        json!({"action": "create", "name": "plan", "text": "one\ntwo"}),
    )
    .await;
    nb(
        &tools,
        &ctx,
        json!({"action": "append", "name": "plan", "text": "three"}),
    )
    .await;
    nb(
        &tools,
        &ctx,
        json!({"action": "replace", "name": "plan", "old_text": "two", "new_text": "2"}),
    )
    .await;
    nb(
        &tools,
        &ctx,
        json!({"action": "insert", "name": "plan", "after_line": 0, "text": "zero"}),
    )
    .await;

    assert_eq!(
        nb(&tools, &ctx, json!({"action": "read", "name": "plan"}))
            .await
            .0,
        "1\tzero\n2\tone\n3\t2\n4\tthree"
    );
    assert_eq!(
        nb(
            &tools,
            &ctx,
            json!({"action": "read", "name": "plan", "start_line": 2, "end_line": 3})
        )
        .await
        .0,
        "2\tone\n3\t2"
    );
    assert_eq!(nb(&tools, &ctx, json!({"action": "list"})).await.0, "plan");
    nb(&tools, &ctx, json!({"action": "clear", "name": "plan"})).await;
    assert!(
        nb(&tools, &ctx, json!({"action": "read", "name": "plan"}))
            .await
            .1
    );
}

#[tokio::test]
async fn notebook_mistakes_are_errors_and_change_nothing() {
    let tools = notebooks();
    let ctx = ToolContext::default();
    nb(
        &tools,
        &ctx,
        json!({"action": "create", "name": "n", "text": "a a"}),
    )
    .await;

    for bad in [
        json!({"action": "read"}),
        json!({"action": "append", "name": "missing", "text": "x"}),
        json!({"action": "replace", "name": "n", "old_text": "zzz", "new_text": "x"}),
        json!({"action": "replace", "name": "n", "old_text": "a", "new_text": "b"}),
        json!({"action": "insert", "name": "n", "after_line": 9, "text": "x"}),
        json!({"action": "append", "name": "n"}),
    ] {
        assert!(nb(&tools, &ctx, bad.clone()).await.1, "{bad}");
    }
    assert_eq!(
        nb(&tools, &ctx, json!({"action": "read", "name": "n"}))
            .await
            .0,
        "1\ta a"
    );
}

#[tokio::test]
async fn a_notebook_refuses_to_grow_past_its_limit() {
    let mut tools = ToolSet::new();
    tools.add(notebook_with(10)).unwrap();
    let ctx = ToolContext::default();

    let (text, error) = nb(
        &tools,
        &ctx,
        json!({"action": "create", "name": "n", "text": "x".repeat(11)}),
    )
    .await;
    assert!(error && text.contains("limit"), "{text}");
}

#[tokio::test]
async fn concurrent_writes_to_one_notebook_are_all_kept() {
    let tools = Arc::new(notebooks());
    let ctx = ToolContext::default();
    nb(&tools, &ctx, json!({"action": "create", "name": "n"})).await;

    let writes = (0..20).map(|i| {
        let (tools, ctx) = (tools.clone(), ctx.clone());
        tokio::spawn(async move {
            nb(
                &tools,
                &ctx,
                json!({"action": "append", "name": "n", "text": format!("line{i}")}),
            )
            .await
        })
    });
    for write in writes {
        assert!(!write.await.unwrap().1);
    }

    let read = nb(
        &tools,
        &ctx,
        json!({"action": "read", "name": "n", "end_line": 100}),
    )
    .await
    .0;
    for i in 0..20 {
        assert!(read.contains(&format!("line{i}")), "line{i} lost:\n{read}");
    }
}

#[tokio::test]
async fn notebooks_travel_with_the_context() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "c",
            "notebook",
            json!({"action": "create", "name": "plan", "text": "step 1"}),
        )]),
        Turn::text("noted"),
        Turn::tool_calls(vec![ToolCall::new(
            "d",
            "notebook",
            json!({"action": "read", "name": "plan"}),
        )]),
        Turn::text("read it"),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("Help.")
        .tool(notebook())
        .build()
        .unwrap();

    let first = agent.run("note", Context::new()).await.unwrap();
    assert!(first.context.state[NOTEBOOK_STATE_KEY]["plan"].is_string());
    let second = agent.run("recall", first.context).await.unwrap();

    let read = results(&second.context.messages).pop().unwrap();
    assert_eq!(read.1, "1\tstep 1");
}

// ---------------------------------------------------------------------------- subagent

struct Marker(&'static str);

#[async_trait::async_trait]
impl Tool for Marker {
    fn name(&self) -> &str {
        self.0
    }
    fn description(&self) -> &str {
        "A tool."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(
        &self,
        _: Value,
        _: &ToolContext,
    ) -> Result<tati::tool::ToolOutput, tati::tool::ToolError> {
        Ok(tati::tool::ToolOutput::new(format!("{} ran", self.0)))
    }
}

fn parent(model: Arc<MockModel>, tool: SubagentTool) -> Agent {
    Agent::builder("parent", model)
        .instructions("Lead.")
        .tool(tool)
        .build()
        .unwrap()
}

fn subagent_call(args: Value) -> Turn {
    Turn::tool_calls(vec![ToolCall::new("s", "subagent", args)])
}

#[tokio::test]
async fn a_subagent_gets_the_task_the_instructions_and_only_the_tools_chosen() {
    let child_model = Arc::new(MockModel::from_texts(["child answer"]));
    let tool = SubagentTool::builder(DelegateBudget::new(2, 10), child_model.clone())
        .instructions("Be brief.")
        .tool(Marker("alpha"))
        .tool(Marker("beta"))
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        subagent_call(
            json!({"task": "do it", "instructions": "Act as a poet.", "tools": ["beta"]}),
        ),
        Turn::text("final"),
    ]));

    let response = parent(parent_model.clone(), tool)
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "final");
    assert_eq!(
        results(&response.context.messages),
        [("s".into(), "child answer".into(), false)]
    );
    let seen = &child_model.requests()[0];
    assert_eq!(
        seen.messages[0],
        Message::system("Be brief.\n\nAct as a poet.")
    );
    assert_eq!(seen.messages[1].content(), "do it");
    let names: Vec<&str> = seen.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["beta"]);
}

#[tokio::test]
async fn the_schema_offers_only_the_pool_and_a_stranger_is_refused() {
    let model = Arc::new(MockModel::from_texts(["x"]));
    let tool = SubagentTool::builder(DelegateBudget::new(1, 5), model)
        .tool(Marker("alpha"))
        .build()
        .unwrap();
    let schema = tool.parameters();
    assert_eq!(
        schema["properties"]["tools"]["items"]["enum"],
        json!(["alpha"])
    );
    assert_eq!(schema["required"], json!(["task"]));

    assert!(
        tool.check_args(&json!({"task": "t", "tools": ["rm"]}))
            .unwrap_err()
            .contains("unknown tool")
    );
    assert!(tool.check_args(&json!({"task": " "})).is_err());
    assert!(
        tool.check_args(&json!({"task": "t", "instructions": "x".repeat(3000)}))
            .is_err()
    );
    assert!(tool.check_args(&json!({"task": "t"})).is_ok());
}

#[tokio::test]
async fn a_bad_pool_or_budget_is_refused_when_building() {
    let model = Arc::new(MockModel::from_texts(["x"]));
    let twice = SubagentTool::builder(DelegateBudget::new(1, 5), model.clone())
        .tool(Marker("a"))
        .tool(Marker("a"))
        .build()
        .err();
    assert!(
        matches!(twice, Some(SubagentBuildError::Pool(_))),
        "{twice:?}"
    );

    let zero = SubagentTool::builder(DelegateBudget::new(0, 5), model)
        .build()
        .err();
    assert_eq!(zero, Some(SubagentBuildError::ZeroLimit));
}

#[tokio::test]
async fn subagents_stay_inside_the_depth_and_turn_budget() {
    // Depth 1: the parent may start a subagent, a subagent may not start another.
    let model = Arc::new(MockModel::new([
        // the subagent tries to start its own subagent
        subagent_call(json!({"task": "again"})),
        Turn::text("could not"),
    ]));
    let inner = SubagentTool::builder(DelegateBudget::new(1, 20), model.clone())
        .build()
        .unwrap();
    let outer = SubagentTool::builder(DelegateBudget::new(1, 20), model.clone())
        .tool(inner)
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        subagent_call(json!({"task": "go deeper"})),
        Turn::text("end"),
    ]));

    let response = parent(parent_model, outer)
        .run("go", Context::new())
        .await
        .unwrap();

    // The refusal reached the subagent as an error result it could read.
    let seen = model.requests().pop().unwrap();
    let refusal = results(&seen.messages);
    assert!(
        refusal[0].2 && refusal[0].1.contains("depth"),
        "{refusal:?}"
    );
    assert_eq!(response.text(), "end");
}

#[tokio::test]
async fn the_whole_tree_never_takes_more_model_turns_than_the_budget() {
    let child_model = Arc::new(MockModel::from_texts(["a", "b", "c", "d", "e", "f"]));
    let tool = SubagentTool::builder(DelegateBudget::new(1, 4), child_model.clone())
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        subagent_call(json!({"task": "one"})),
        subagent_call(json!({"task": "two"})),
        subagent_call(json!({"task": "three"})),
        Turn::text("end"),
    ]));

    let response = parent(parent_model.clone(), tool)
        .run("go", Context::new())
        .await
        .unwrap();

    let total = parent_model.call_count() + child_model.call_count();
    assert!(total <= 4, "{total} model turns for a budget of 4");
    // The parent may be cut off by the budget too; what matters is that nothing overspent.
    drop(response);
}

#[tokio::test]
async fn a_long_subagent_answer_is_cut() {
    let model = Arc::new(MockModel::from_texts(["y".repeat(5_000)]));
    let tool = SubagentTool::builder(DelegateBudget::new(1, 10), model)
        .max_result_chars(100)
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        subagent_call(json!({"task": "t"})),
        Turn::text("ok"),
    ]));

    let response = parent(parent_model, tool)
        .run("go", Context::new())
        .await
        .unwrap();

    assert!(results(&response.context.messages)[0].1.chars().count() < 300);
}

#[tokio::test]
async fn a_subagent_that_asks_the_user_pauses_the_parent_and_resumes() {
    let child_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "h",
            "handoff_to_user",
            json!({"message": "Which?"}),
        )]),
        Turn::text("picked blue"),
    ]));
    let tool = SubagentTool::builder(DelegateBudget::new(1, 10), child_model)
        .tool(handoff_to_user())
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        subagent_call(json!({"task": "choose"})),
        Turn::text("done"),
    ]));
    let agent = parent(parent_model, tool);

    let paused = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);
    let first = paused.interrupts().next().unwrap();
    // The question keeps its own name, so an app tells a handoff from a subagent too.
    assert_eq!(first.question, HANDOFF_QUESTION);
    let id = first.id.clone();
    let done = agent
        .resume(paused.context, [(id, json!("blue"))])
        .await
        .unwrap();

    assert_eq!(done.text(), "done");
    assert_eq!(results(&done.context.messages)[0].1, "picked blue");
}

#[tokio::test]
async fn an_empty_tool_list_grants_nothing_and_leaving_it_out_grants_all() {
    for (args, expected) in [
        (json!({"task": "t", "tools": []}), vec![]),
        (json!({"task": "t"}), vec!["alpha", "beta"]),
    ] {
        let child_model = Arc::new(MockModel::from_texts(["ok"]));
        let tool = SubagentTool::builder(DelegateBudget::new(2, 10), child_model.clone())
            .tool(Marker("alpha"))
            .tool(Marker("beta"))
            .build()
            .unwrap();
        let model = Arc::new(MockModel::new([subagent_call(args), Turn::text("final")]));
        parent(model, tool).run("go", Context::new()).await.unwrap();
        let seen = &child_model.requests()[0];
        let names: Vec<&str> = seen.tools.iter().map(|t| t.name.as_str()).collect();
        assert_eq!(names, expected);
    }
}

#[tokio::test]
async fn a_short_sleep_cap_is_kept() {
    let tool = sleep().max(Duration::from_millis(100));
    assert_eq!(tool.parameters()["properties"]["seconds"]["maximum"], 0.1);
    let (_, error) = run_tool(tool, json!({"seconds": 0.9})).await;
    assert!(error);
}

#[tokio::test]
async fn a_failed_notebook_change_leaves_the_state_as_it_was() {
    let ctx = ToolContext::default();
    let tool = notebook();
    assert!(
        tool.call(
            json!({"action": "append", "name": "nope", "text": "x"}),
            &ctx
        )
        .await
        .is_err()
    );
    assert!(ctx.state().snapshot().is_empty());

    ctx.state().set(NOTEBOOK_STATE_KEY, json!("not an object"));
    assert!(
        tool.call(
            json!({"action": "append", "name": "nope", "text": "x"}),
            &ctx
        )
        .await
        .is_err()
    );
    assert_eq!(
        ctx.state().get(NOTEBOOK_STATE_KEY),
        Some(json!("not an object"))
    );
}

#[tokio::test]
async fn inserting_keeps_the_line_endings_of_the_other_lines() {
    let ctx = ToolContext::default();
    ctx.state()
        .set(NOTEBOOK_STATE_KEY, json!({"n": "alpha\r\nbeta\r\n"}));
    notebook()
        .call(
            json!({"action": "insert", "name": "n", "after_line": 1, "text": "new"}),
            &ctx,
        )
        .await
        .unwrap();
    assert_eq!(
        ctx.state().get(NOTEBOOK_STATE_KEY),
        Some(json!({"n": "alpha\r\nnew\nbeta\r\n"}))
    );
}
