#![cfg(feature = "eval")]

use std::{num::NonZeroUsize, sync::Arc};

use serde_json::{Value, json};
use tati::{
    agent::Agent,
    error::ModelError,
    eval::{
        Check, ExpectedToolCall, JudgeResult, TrajectoryEvent,
        conversation::{
            ConversationCase, ConversationReport, ConversationSuite, ConversationTurn,
            ConversationTurnResult, judge_conversation,
        },
    },
    message::{Message, ToolCall},
    model::FinishReason,
    testing::{MockModel, Turn},
    tool::{Approval, FunctionTool, ToolContext, ToolOutput},
};

fn turn(task: &str, checks: Vec<Check>) -> ConversationTurn {
    ConversationTurn {
        task: task.into(),
        checks,
    }
}

fn case(name: &str, turns: Vec<ConversationTurn>) -> ConversationCase {
    ConversationCase {
        name: name.into(),
        turns,
        rubric: None,
    }
}

#[tokio::test]
async fn carries_only_the_current_cases_history_and_rejudges_saved_evidence() {
    let model = Arc::new(MockModel::from_texts([
        "Noted.", "Oslo", "Fresh", "Noted.", "Oslo", "Fresh",
    ]));
    let agent = Agent::builder("recall", model.clone())
        .instructions("Remember the city.")
        .build()
        .unwrap();
    let judge = Arc::new(MockModel::from_texts([
        r#"{"pass":true,"reason":"The city matches."}"#,
        r#"{"pass":true,"reason":"The city matches."}"#,
        r#"{"pass":false,"reason":"A different rubric."}"#,
    ]));
    let mut recall = case(
        "recall",
        vec![
            turn("I live in Oslo.", vec![]),
            turn("Which city?", vec![Check::AnswerEquals("Oslo".into())]),
        ],
    );
    recall.rubric = Some("Did the second answer recall the original city?".into());
    let suite = ConversationSuite {
        cases: vec![
            recall,
            case("fresh", vec![turn("Is this a fresh case?", vec![])]),
        ],
        judge: Some(judge.clone()),
    };
    let report = suite
        .run_repeated(&agent, NonZeroUsize::new(2).unwrap())
        .await;
    assert!(report.runs.iter().flatten().all(|result| result.passed()));
    let requests = model.requests();
    for index in [1, 4] {
        assert!(
            matches!(&requests[index].messages[1], Message::User { content, .. } if content == "I live in Oslo.")
        );
        assert!(
            matches!(&requests[index].messages[2], Message::Assistant { content, .. } if content == "Noted.")
        );
        assert_eq!(requests[index].messages[3].content(), "Which city?");
    }
    for index in [0, 2, 3, 5] {
        assert_eq!(requests[index].messages.len(), 2);
    }
    let judge_requests = judge.requests();
    let evidence: Value = serde_json::from_str(judge_requests[0].messages[1].content()).unwrap();
    assert_eq!(evidence["turns"][0]["task"], "I live in Oslo.");
    assert_eq!(evidence["turns"][1]["answer"], "Oslo");
    assert_eq!(
        evidence["turns"][1]["messages"].as_array().unwrap().len(),
        2
    );
    let restored: ConversationReport =
        serde_json::from_str(&serde_json::to_string(&report).unwrap()).unwrap();
    assert_eq!(restored, report);
    assert!(matches!(
        judge_conversation(&restored.runs[0][0], "New rubric", Some(judge.as_ref())).await,
        Some(JudgeResult::Verdict { pass: false, .. })
    ));
    assert_eq!(model.call_count(), 6);
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct Lookup {
    key: String,
}

fn lookup(approval: Approval) -> FunctionTool {
    FunctionTool::new(
        "lookup",
        "Look up a value.",
        |args: Lookup, _: ToolContext| async move { Ok(ToolOutput::new(args.key)) },
    )
    .with_approval(approval)
}

#[tokio::test]
async fn scoped_tool_checks_work_when_a_later_turn_reuses_a_tool_call_id() {
    let agent = Agent::builder(
        "tools",
        Arc::new(MockModel::new([
            Turn::tool_calls(vec![ToolCall::new(
                "same",
                "lookup",
                json!({"key":"first"}),
            )]),
            Turn::text("One"),
            Turn::tool_calls(vec![ToolCall::new(
                "same",
                "lookup",
                json!({"key":"second"}),
            )]),
            Turn::text("Two"),
        ])),
    )
    .instructions("Look up the requested value.")
    .tool(lookup(Approval::Never))
    .build()
    .unwrap();
    let scripted = ["first", "second"].map(|key| {
        turn(
            key,
            vec![
                Check::ToolCallsWithArguments(vec![ExpectedToolCall {
                    name: "lookup".into(),
                    arguments: json!({"key":key}),
                }]),
                Check::ToolResultEquals {
                    tool_name: "lookup".into(),
                    content: key.into(),
                },
                Check::NoToolErrors,
            ],
        )
    });
    let report = ConversationSuite {
        cases: vec![case("lookups", scripted.into())],
        judge: None,
    }
    .run_repeated(&agent, NonZeroUsize::MIN)
    .await;
    assert!(report.runs[0][0].passed(), "{report:#?}");
}

#[tokio::test]
async fn pauses_and_execution_errors_skip_remaining_turns_and_leave_other_cases_running() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("a", "lookup", json!({"key":"private"}))]),
        Turn::error(ModelError::Transport("offline".into())),
        Turn::text("OK"),
    ]));
    let agent = Agent::builder("isolated", model.clone())
        .instructions("Help.")
        .tool(lookup(Approval::Always))
        .build()
        .unwrap();
    let judge = Arc::new(MockModel::new([]));
    let mut pause = case(
        "pause",
        vec![turn("Look it up", vec![]), turn("skip me", vec![])],
    );
    pause.rubric = Some("No interruptions".into());
    let mut fail = case(
        "fail",
        vec![turn("Fail", vec![]), turn("skip me too", vec![])],
    );
    fail.rubric = pause.rubric.clone();
    let report = ConversationSuite {
        cases: vec![
            pause,
            fail,
            case(
                "fresh",
                vec![turn("Continue", vec![Check::AnswerEquals("OK".into())])],
            ),
        ],
        judge: Some(judge.clone()),
    }
    .run_repeated(&agent, NonZeroUsize::MIN)
    .await;
    let results = &report.runs[0];
    let ConversationTurnResult::Attempted { trajectory, .. } = &results[0].turns[0] else {
        panic!("expected pause")
    };
    assert_eq!(trajectory.finish_reason, Some(FinishReason::Interrupt));
    assert!(matches!(
        &trajectory.events[0],
        TrajectoryEvent::ModelResponse { .. }
    ));
    let ConversationTurnResult::Attempted { trajectory, .. } = &results[1].turns[0] else {
        panic!("expected error")
    };
    assert!(
        trajectory
            .execution_error
            .as_deref()
            .is_some_and(|error| error.contains("offline"))
    );
    for result in &results[..2] {
        assert!(matches!(
            result.turns[1],
            ConversationTurnResult::Skipped { stopped_at: 0, .. }
        ));
        assert!(result.judge.is_none());
        assert!(!result.passed());
    }
    assert!(results[2].passed());
    assert_eq!(model.call_count(), 3);
    assert_eq!(judge.call_count(), 0);
}

#[tokio::test]
async fn failed_checks_continue_and_usage_remains_scoped_to_each_turn() {
    use tati::message::Usage;
    let agent = Agent::builder(
        "budget",
        Arc::new(MockModel::new([
            Turn::text("One").with_usage(Usage {
                input_tokens: 11,
                cached_tokens: 0,
                output_tokens: 2,
            }),
            Turn::text("Two").with_usage(Usage {
                input_tokens: 13,
                cached_tokens: 0,
                output_tokens: 3,
            }),
        ])),
    )
    .instructions("Follow the script.")
    .build()
    .unwrap();
    let report = ConversationSuite {
        cases: vec![case(
            "budget",
            vec![
                turn(
                    "First",
                    vec![Check::MaxInputTokens(10), Check::AnswerEquals("One".into())],
                ),
                turn(
                    "Second",
                    vec![Check::MaxTotalTokens(16), Check::AnswerEquals("Two".into())],
                ),
            ],
        )],
        judge: None,
    }
    .run_repeated(&agent, NonZeroUsize::MIN)
    .await;
    let result = &report.runs[0][0];
    assert!(!result.passed());
    for (index, input) in [11, 13].into_iter().enumerate() {
        let ConversationTurnResult::Attempted { trajectory, checks } = &result.turns[index] else {
            panic!("turn was skipped")
        };
        assert_eq!(trajectory.usage.unwrap().input_tokens, input);
        assert!(trajectory.usage_complete);
        assert_eq!(
            checks.iter().map(|check| check.passed).collect::<Vec<_>>(),
            vec![index == 1, true]
        );
        assert!(checks.iter().all(|check| check.error.is_none()));
    }
}

#[tokio::test]
async fn malformed_tool_call_check_matches_a_single_turn_suite() {
    use tati::eval::{Case, Suite};
    let build = || {
        Agent::builder(
            "repair",
            Arc::new(MockModel::new([
                Turn::error(ModelError::InvalidToolCall {
                    message: "bad".into(),
                    reply: "malformed".into(),
                }),
                Turn::text("Recovered"),
            ])),
        )
        .instructions("Answer.")
        .tool_repair(tati::agent::ToolRepairPolicy::new(1))
        .tool(lookup(Approval::Never))
        .build()
        .unwrap()
    };
    let checks = vec![Check::ToolCalls(vec![])];
    let single = Suite {
        cases: vec![Case {
            name: "repair".into(),
            task: "Try".into(),
            checks: checks.clone(),
            rubric: None,
        }],
        judge: None,
    }
    .run_detailed(&build())
    .await;
    let multi = ConversationSuite {
        cases: vec![case("repair", vec![turn("Try", checks)])],
        judge: None,
    }
    .run_repeated(&build(), NonZeroUsize::MIN)
    .await;
    let ConversationTurnResult::Attempted { trajectory, checks } = &multi.runs[0][0].turns[0]
    else {
        panic!("turn was skipped")
    };
    for captured in [trajectory.as_ref(), &single.cases[0].trajectory] {
        assert_eq!(captured.finish_reason, Some(FinishReason::EndTurn));
        assert_eq!(captured.answer.as_deref(), Some("Recovered"));
        assert!(
            captured
                .events
                .iter()
                .any(|event| matches!(event, TrajectoryEvent::ToolRepair { .. }))
        );
        assert!(captured.tool_calls_incomplete);
    }
    assert_eq!(checks, &single.cases[0].checks);
    assert!(!checks[0].passed);
    assert!(checks[0].error.is_none());
}
