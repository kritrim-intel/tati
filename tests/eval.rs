#![cfg(feature = "eval")]
use std::sync::Arc;
use tati::{
    agent::Agent,
    eval::{Case, Check, Suite},
    message::ToolCall,
    testing::{MockModel, Turn},
};

fn case(name: &str, checks: Vec<Check>, rubric: Option<&str>) -> Case {
    Case {
        name: name.into(),
        task: "test".into(),
        checks,
        rubric: rubric.map(str::to_owned),
    }
}

#[tokio::test]
async fn evaluates_cases_and_judge_failures_independently() {
    let model = Arc::new(MockModel::new([
        Turn::text("answer"),
        Turn::text("wrong"),
        Turn::text("answer"),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer the task.")
        .build()
        .unwrap();
    let judge = Arc::new(MockModel::new([
        Turn::text(r#"{"pass":true,"reason":"ok"}"#),
        Turn::text("invalid"),
    ]));
    let suite = Suite {
        cases: vec![
            case(
                "pass",
                vec![
                    Check::AnswerEquals("answer".into()),
                    Check::ToolCalls(vec![]),
                    Check::NoToolErrors,
                ],
                Some("correct"),
            ),
            case("wrong", vec![Check::AnswerContains("answer".into())], None),
            case("bad judge", vec![], Some("correct")),
        ],
        judge: Some(judge),
    };
    let report = suite.run_detailed(&agent).await;
    assert!(report.cases[0].failures.is_empty());
    assert!(report.cases[1].failures[0].contains("check failed"));
    assert!(report.cases[2].failures[0].contains("invalid judge response"));
    assert_eq!(report.pass_rate(), Some(1.0 / 3.0));
    let first = &report.cases[0];
    assert_eq!(first.trajectory.answer.as_deref(), Some("answer"));
    assert_eq!(first.checks.len(), 3);
    assert!(first.checks.iter().all(|c| c.passed));
    assert!(matches!(
        first.judge,
        Some(tati::eval::JudgeResult::Verdict { pass: true, .. })
    ));
    assert!(matches!(
        report.cases[2].judge,
        Some(tati::eval::JudgeResult::Error(_))
    ));
    let json = serde_json::to_string(&report).unwrap();
    assert_eq!(
        serde_json::from_str::<tati::eval::DetailedReport>(&json).unwrap(),
        report
    );
}

#[tokio::test]
async fn tool_calls_and_missing_judge_are_reported() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("1", "missing", serde_json::json!({}))]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer the task.")
        .build()
        .unwrap();
    let suite = Suite {
        cases: vec![case(
            "tools",
            vec![
                Check::ToolCalls(vec!["missing".into()]),
                Check::NoToolErrors,
            ],
            Some("judge"),
        )],
        judge: None,
    };
    let report = suite.run_detailed(&agent).await;
    assert_eq!(report.cases[0].failures.len(), 2);
    assert!(
        report.cases[0]
            .trajectory
            .events
            .iter()
            .any(|e| matches!(e, tati::eval::TrajectoryEvent::ToolCall(_)))
    );
    assert!(
        report.cases[0]
            .trajectory
            .events
            .iter()
            .any(|e| matches!(e, tati::eval::TrajectoryEvent::ToolResult { .. }))
    );
    assert!(
        report.cases[0]
            .failures
            .iter()
            .any(|f| f.contains("NoToolErrors"))
    );
    assert!(
        report.cases[0]
            .failures
            .iter()
            .any(|f| f.contains("judge required"))
    );
}

#[tokio::test]
async fn incomplete_agent_run_never_passes() {
    use tati::model::FinishReason;
    let model = Arc::new(MockModel::new([
        Turn::text("partial").with_finish_reason(FinishReason::MaxTokens)
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer the task.")
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("incomplete", vec![], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    assert_eq!(report.pass_rate(), Some(0.0));
    assert_eq!(
        report.cases[0].trajectory.finish_reason,
        Some(FinishReason::MaxTokens)
    );
    assert!(report.cases[0].trajectory.execution_error.is_some());
}

#[tokio::test]
async fn judge_rejects_positional_json() {
    let model = Arc::new(MockModel::new([Turn::text("answer")]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let judge = Arc::new(MockModel::new([Turn::text(r#"[true,"ok"]"#)]));
    let result = Suite {
        cases: vec![case("test", vec![], Some("correct"))],
        judge: Some(judge),
    }
    .run_detailed(&agent)
    .await;
    assert!(result.cases[0].failures[0].contains("invalid judge response"));
}

#[tokio::test]
async fn judge_rejects_duplicate_verdict_fields() {
    let model = Arc::new(MockModel::new([Turn::text("answer")]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let judge = Arc::new(MockModel::new([Turn::text(
        r#"{"pass":false,"pass":true,"reason":"bad"}"#,
    )]));
    let result = Suite {
        cases: vec![case("test", vec![], Some("correct"))],
        judge: Some(judge),
    }
    .run_detailed(&agent)
    .await;
    assert!(result.cases[0].failures[0].contains("invalid judge response"));
}

#[tokio::test]
async fn failed_model_run_keeps_execution_error_distinct_from_judge() {
    let model = Arc::new(MockModel::new([Turn::error(
        tati::error::ModelError::Transport("offline".into()),
    )]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let result = Suite {
        cases: vec![case("test", vec![], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    assert!(
        result.cases[0]
            .trajectory
            .execution_error
            .as_ref()
            .unwrap()
            .contains("offline")
    );
    assert!(result.cases[0].judge.is_none());
    assert!(result.cases[0].trajectory.answer.is_none());
}

#[tokio::test]
async fn hook_failure_keeps_prior_model_and_tool_evidence() {
    use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
    struct FailAfterTool;
    #[async_trait::async_trait]
    impl Hook for FailAfterTool {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(event.kind, HookKind::BeforeModelCall { .. }) && event.turn > 1 {
                return Err(HookError::new("stopped"));
            }
            Ok(HookOutcome::Continue)
        }
    }
    let model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "1",
        "missing",
        serde_json::json!({}),
    )])]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .hook(FailAfterTool)
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("test", vec![], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    let trajectory = &report.cases[0].trajectory;
    assert!(
        trajectory
            .execution_error
            .as_ref()
            .unwrap()
            .contains("stopped")
    );
    assert!(trajectory.messages.is_none());
    assert!(
        trajectory
            .events
            .iter()
            .any(|e| matches!(e, tati::eval::TrajectoryEvent::ModelResponse { .. }))
    );
    assert!(
        trajectory
            .events
            .iter()
            .any(|e| matches!(e, tati::eval::TrajectoryEvent::ToolResult { .. }))
    );
    let results = tati::eval::evaluate_trajectory(
        trajectory,
        &[tati::eval::Criterion {
            name: "tool errors".into(),
            kind: tati::eval::CriterionKind::Check(Check::NoToolErrors),
        }],
        None,
    )
    .await;
    assert!(matches!(
        results[0].outcome,
        tati::eval::JudgeResult::Verdict { pass: false, .. }
    ));
}

#[tokio::test]
async fn repair_marks_tool_call_evidence_incomplete() {
    use tati::agent::ToolRepairPolicy;
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("1", "unknown", serde_json::json!({}))]),
        Turn::text("recovered"),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .tool_repair(ToolRepairPolicy::new(1))
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case(
            "test",
            vec![
                Check::ToolCalls(vec![]),
                Check::ToolCallsWithArguments(vec![]),
            ],
            None,
        )],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    let case = &report.cases[0];
    assert!(case.trajectory.tool_calls_incomplete);
    assert!(
        case.trajectory
            .events
            .iter()
            .any(|e| matches!(e, tati::eval::TrajectoryEvent::ToolRepair { .. }))
    );
    assert!(!case.checks[0].passed);
    assert!(case.checks[1].error.is_some());
    let dataset = tati::eval::Dataset {
        name: "repair".into(),
        cases: vec![Case {
            name: "test".into(),
            task: "test".into(),
            checks: vec![
                Check::ToolCalls(vec![]),
                Check::ToolCallsWithArguments(vec![]),
            ],
            rubric: None,
        }],
    };
    let snapshot = tati::eval::EvaluationSnapshot {
        dataset,
        report: tati::eval::RepeatedReport {
            dataset: "repair".into(),
            runs: vec![report],
        },
    };
    assert!(matches!(
        snapshot.compare(&snapshot),
        Err(tati::eval::ComparisonError::InvalidReport)
    ));
}

#[test]
fn colliding_other_finish_reason_round_trips() {
    let mut t = tati::eval::Trajectory::default();
    t.finish_reason = Some(tati::model::FinishReason::Other("error".into()));
    let bytes = serde_json::to_string(&t).unwrap();
    assert_eq!(
        serde_json::from_str::<tati::eval::Trajectory>(&bytes).unwrap(),
        t
    );
}

#[tokio::test]
async fn negative_judge_and_tool_details_survive_round_trip() {
    use tati::eval::{DetailedReport, JudgeResult, TrajectoryEvent};
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "abc",
            "missing",
            serde_json::json!({"x": 3}),
        )]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let judge = Arc::new(MockModel::new([Turn::text(
        r#"{"pass":false,"reason":"bad process"}"#,
    )]));
    let report = Suite {
        cases: vec![case("test", vec![], Some("correct"))],
        judge: Some(judge),
    }
    .run_detailed(&agent)
    .await;
    assert!(
        matches!(&report.cases[0].judge, Some(JudgeResult::Verdict { pass: false, reason }) if reason == "bad process")
    );
    assert!(report.cases[0].trajectory.events.iter().any(|e| matches!(e, TrajectoryEvent::ToolCall(call) if call.id == "abc" && call.name == "missing" && call.arguments == serde_json::json!({"x":3}))));
    assert!(report.cases[0].trajectory.events.iter().any(|e| matches!(e, TrajectoryEvent::ToolResult { call_id, output, .. } if call_id == "abc" && output.is_error)));
    assert_eq!(
        serde_json::from_str::<DetailedReport>(&serde_json::to_string(&report).unwrap()).unwrap(),
        report
    );
}

#[tokio::test]
async fn invalid_tool_call_preserves_raw_reply() {
    use tati::error::ModelError;
    use tati::eval::TrajectoryEvent;
    let model = Arc::new(MockModel::new([Turn::error(ModelError::InvalidToolCall {
        message: "bad".into(),
        reply: "broken reply".into(),
    })]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("test", vec![Check::ToolCalls(vec![])], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    let trajectory = &report.cases[0].trajectory;
    assert!(!report.cases[0].checks[0].passed);
    assert!(trajectory.tool_calls_incomplete);
    assert!(trajectory.events.iter().any(
        |e| matches!(e, TrajectoryEvent::InvalidToolCall { reply, .. } if reply == "broken reply")
    ));
    let json = serde_json::to_string(&report).unwrap();
    assert_eq!(
        serde_json::from_str::<tati::eval::DetailedReport>(&json).unwrap(),
        report
    );
}

#[test]
fn compact_report_keeps_existing_struct_literals() {
    let report = tati::eval::Report {
        cases: vec![tati::eval::CaseResult {
            name: "x".into(),
            failures: vec![],
        }],
    };
    assert_eq!(report.pass_rate(), Some(1.0));
}

#[tokio::test]
async fn model_error_is_preserved_when_run_end_hook_fails() {
    use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
    struct FailRunEnd;
    #[async_trait::async_trait]
    impl Hook for FailRunEnd {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(event.kind, HookKind::RunEnd { .. }) {
                return Err(HookError::new("hook failed"));
            }
            Ok(HookOutcome::Continue)
        }
    }
    let model = Arc::new(MockModel::new([Turn::error(
        tati::error::ModelError::Transport("network down".into()),
    )]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .hook(FailRunEnd)
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("test", vec![], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    let trajectory = &report.cases[0].trajectory;
    assert!(
        trajectory
            .execution_error
            .as_ref()
            .unwrap()
            .contains("hook failed")
    );
    assert!(trajectory.events.iter().any(|e| matches!(e, tati::eval::TrajectoryEvent::ModelError(message) if message.contains("network down"))));
}

#[tokio::test]
async fn saved_trajectory_supports_multiple_reusable_criteria() {
    use tati::eval::{Criterion, CriterionKind, JudgeResult, Trajectory, evaluate_trajectory};
    let agent = Agent::builder("test", Arc::new(MockModel::new([Turn::text("Paris")])))
        .instructions("Answer.")
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("test", vec![], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    let trajectory: Trajectory =
        serde_json::from_str(&serde_json::to_string(&report.cases[0].trajectory).unwrap()).unwrap();
    let criteria = vec![
        Criterion {
            name: "answer".into(),
            kind: CriterionKind::Check(Check::AnswerEquals("Paris".into())),
        },
        Criterion {
            name: "tools".into(),
            kind: CriterionKind::Check(Check::ToolCalls(vec![])),
        },
        Criterion {
            name: "quality".into(),
            kind: CriterionKind::Rubric("correct?".into()),
        },
        Criterion {
            name: "style".into(),
            kind: CriterionKind::Rubric("concise?".into()),
        },
    ];
    let judge = MockModel::new([
        Turn::text(r#"{"pass":true,"reason":"correct"}"#),
        Turn::text(r#"{"pass":false,"reason":"verbose"}"#),
    ]);
    let results = evaluate_trajectory(&trajectory, &criteria, Some(&judge)).await;
    assert!(matches!(
        &results[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    assert!(matches!(
        &results[1].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    assert!(
        matches!(&results[2].outcome, JudgeResult::Verdict { pass: true, reason } if reason == "correct")
    );
    assert!(
        matches!(&results[3].outcome, JudgeResult::Verdict { pass: false, reason } if reason == "verbose")
    );
    assert_eq!(results[3].name, "style");
    assert_eq!(
        serde_json::from_str::<Vec<tati::eval::CriterionResult>>(
            &serde_json::to_string(&results).unwrap()
        )
        .unwrap(),
        results
    );
}

#[tokio::test]
async fn partial_evidence_and_judge_errors_are_explicit() {
    use tati::eval::{Criterion, CriterionKind, JudgeResult, Trajectory, evaluate_trajectory};
    let criteria = vec![
        Criterion {
            name: "answer".into(),
            kind: CriterionKind::Check(Check::AnswerContains("x".into())),
        },
        Criterion {
            name: "tools".into(),
            kind: CriterionKind::Check(Check::ToolCalls(vec![])),
        },
        Criterion {
            name: "tool errors".into(),
            kind: CriterionKind::Check(Check::NoToolErrors),
        },
        Criterion {
            name: "rubric".into(),
            kind: CriterionKind::Rubric("quality".into()),
        },
    ];
    let trajectory = Trajectory::default();
    let results = evaluate_trajectory(&trajectory, &criteria, None).await;
    assert!(
        results
            .iter()
            .all(|result| matches!(result.outcome, JudgeResult::Error(_)))
    );
    let judge = MockModel::new([
        Turn::text(r#"{"pass":true,"pass":false,"reason":"x"}"#),
        Turn::text(r#"{"pass":true,"reason":"ok"}"#),
    ]);
    let result = evaluate_trajectory(
        &trajectory,
        &[
            criteria[3].clone(),
            Criterion {
                name: "next".into(),
                kind: CriterionKind::Rubric("quality".into()),
            },
        ],
        Some(&judge),
    )
    .await;
    assert!(
        matches!(&result[0].outcome, JudgeResult::Error(error) if error.contains("invalid judge response"))
    );
    assert_eq!(result[1].name, "next");
    assert!(
        matches!(&result[1].outcome, JudgeResult::Verdict { pass: true, reason } if reason == "ok")
    );
}

#[tokio::test]
async fn recheck_tool_order_and_repair() {
    use tati::eval::{Criterion, CriterionKind, JudgeResult, evaluate_trajectory};
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            ToolCall::new("1", "first", serde_json::json!({})),
            ToolCall::new("2", "second", serde_json::json!({})),
        ]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("test", vec![], None)],
        judge: None,
    }
    .run_detailed(&agent)
    .await;
    let mut trajectory = report.cases[0].trajectory.clone();
    let criterion = |names: Vec<&str>| Criterion {
        name: "order".into(),
        kind: CriterionKind::Check(Check::ToolCalls(
            names.into_iter().map(str::to_owned).collect(),
        )),
    };
    let results = evaluate_trajectory(
        &trajectory,
        &[
            criterion(vec!["first", "second"]),
            criterion(vec!["second", "first"]),
        ],
        None,
    )
    .await;
    assert!(matches!(
        results[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    assert!(matches!(
        results[1].outcome,
        JudgeResult::Verdict { pass: false, .. }
    ));
    trajectory.tool_calls_incomplete = true;
    let results =
        evaluate_trajectory(&trajectory, &[criterion(vec!["first", "second"])], None).await;
    assert!(matches!(results[0].outcome, JudgeResult::Error(_)));
}

#[tokio::test]
async fn dataset_repeats_keep_attempts_and_aggregate_by_position() {
    use std::num::NonZeroUsize;
    use tati::eval::{Dataset, RepeatedReport};
    let mut dataset = Dataset {
        name: "geography".into(),
        cases: vec![
            case("same name", vec![Check::AnswerEquals("yes".into())], None),
            case("same name", vec![Check::AnswerEquals("yes".into())], None),
        ],
    };
    dataset.cases[0].task = "first task".into();
    dataset.cases[1].task = "second task".into();
    let decoded: Dataset = serde_json::from_str(&serde_json::to_string(&dataset).unwrap()).unwrap();
    assert_eq!(decoded, dataset);
    let model = Arc::new(MockModel::new([
        Turn::text("yes"),
        Turn::text("no"),
        Turn::text("no"),
        Turn::text("no"),
    ]));
    let agent = Agent::builder("test", model.clone())
        .instructions("Answer.")
        .build()
        .unwrap();
    let report = dataset
        .run_repeated(&agent, None, NonZeroUsize::new(2).unwrap())
        .await;
    assert_eq!(report.dataset, "geography");
    assert_eq!(report.runs.len(), 2);
    assert_eq!(report.pass_rate(), Some(0.25));
    assert_eq!(report.case_pass_rate(0), Some(0.5));
    assert_eq!(report.case_pass_rate(1), Some(0.0));
    assert_eq!(report.case_pass_rate(2), None);
    assert_eq!(
        report.runs[1].cases[0].trajectory.answer.as_deref(),
        Some("no")
    );
    assert!(!report.runs[1].cases[0].failures.is_empty());
    assert_eq!(
        serde_json::from_str::<RepeatedReport>(&serde_json::to_string(&report).unwrap()).unwrap(),
        report
    );
    let requests = model.requests();
    assert_eq!(requests.len(), 4);
    assert!(requests.iter().all(|request| {
        request
            .messages
            .iter()
            .filter(|message| matches!(message, tati::message::Message::User { .. }))
            .count()
            == 1
    }));
    let tasks: Vec<_> = requests
        .iter()
        .map(|request| {
            request
                .messages
                .iter()
                .find(|message| matches!(message, tati::message::Message::User { .. }))
                .unwrap()
                .content()
        })
        .collect();
    assert_eq!(
        tasks,
        vec!["first task", "second task", "first task", "second task"]
    );
}

#[tokio::test]
async fn repeated_empty_dataset_has_no_pass_rates() {
    use std::num::NonZeroUsize;
    use tati::eval::Dataset;
    let model = Arc::new(MockModel::new([]));
    let agent = Agent::builder("test", model.clone())
        .instructions("Answer.")
        .build()
        .unwrap();
    let report = Dataset {
        name: "empty".into(),
        cases: vec![],
    }
    .run_repeated(&agent, None, NonZeroUsize::new(2).unwrap())
    .await;
    assert_eq!(report.runs.len(), 2);
    assert_eq!(report.pass_rate(), None);
    assert_eq!(report.case_pass_rate(0), None);
    assert!(model.requests().is_empty());
}

#[test]
fn incomplete_repeated_report_does_not_invent_per_case_rate() {
    use tati::eval::{DetailedCaseResult, DetailedReport, RepeatedReport, Trajectory};
    let report = RepeatedReport {
        dataset: "x".into(),
        runs: vec![],
    };
    assert_eq!(report.case_pass_rate(0), None);
    let report = RepeatedReport {
        dataset: "x".into(),
        runs: vec![DetailedReport { cases: vec![] }],
    };
    assert_eq!(report.case_pass_rate(0), None);
    let report = RepeatedReport {
        dataset: "x".into(),
        runs: vec![
            DetailedReport {
                cases: vec![DetailedCaseResult {
                    name: "case".into(),
                    failures: vec![],
                    trajectory: Trajectory::default(),
                    checks: vec![],
                    judge: None,
                }],
            },
            DetailedReport { cases: vec![] },
        ],
    };
    assert_eq!(report.case_pass_rate(0), None);
}

#[tokio::test]
async fn repeated_runs_continue_after_model_and_judge_errors() {
    use std::num::NonZeroUsize;
    use tati::eval::{Dataset, JudgeResult};
    let model = Arc::new(MockModel::new([
        Turn::error(tati::error::ModelError::Transport("offline".into())),
        Turn::text("answer"),
        Turn::text("answer"),
    ]));
    let judge = Arc::new(MockModel::new([
        Turn::text(r#"{"pass":true,"reason":"partial"}"#),
        Turn::text("invalid"),
        Turn::text(r#"{"pass":true,"reason":"ok"}"#),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let dataset = Dataset {
        name: "errors".into(),
        cases: vec![case("test", vec![], Some("quality"))],
    };
    let report = dataset
        .run_repeated(&agent, Some(judge), NonZeroUsize::new(3).unwrap())
        .await;
    assert!(
        report.runs[0].cases[0]
            .trajectory
            .execution_error
            .as_deref()
            .unwrap()
            .contains("offline")
    );
    assert!(
        matches!(&report.runs[1].cases[0].judge, Some(JudgeResult::Error(error)) if error.contains("invalid judge response"))
    );
    assert!(report.runs[2].cases[0].failures.is_empty());
    assert_eq!(report.pass_rate(), Some(1.0 / 3.0));
    assert_eq!(report.case_pass_rate(0), Some(1.0 / 3.0));
}

#[tokio::test]
async fn compares_saved_snapshots_and_rejects_mismatches() {
    use std::num::NonZeroUsize;
    use tati::eval::{ChangeDirection, Comparison, ComparisonError, Dataset, EvaluationSnapshot};
    let mut dataset = Dataset {
        name: "dataset".into(),
        cases: vec![
            case(
                "duplicate",
                vec![Check::AnswerEquals("yes".into())],
                Some("correct"),
            ),
            case("duplicate", vec![Check::AnswerEquals("yes".into())], None),
        ],
    };
    dataset.cases[1].task = "another task".into();
    let agent = Agent::builder(
        "test",
        Arc::new(MockModel::new([
            Turn::text("yes"),
            Turn::text("no"),
            Turn::text("yes"),
            Turn::text("yes"),
            Turn::text("no"),
            Turn::text("yes"),
        ])),
    )
    .instructions("Answer.")
    .build()
    .unwrap();
    let judge = Arc::new(MockModel::new([
        Turn::text(r#"{"pass":true,"reason":"ok"}"#),
        Turn::text(r#"{"pass":true,"reason":"ok"}"#),
        Turn::text(r#"{"pass":true,"reason":"ok"}"#),
    ]));
    let baseline = dataset
        .run_snapshot(&agent, Some(judge.clone()), NonZeroUsize::new(1).unwrap())
        .await;
    let candidate = dataset
        .run_snapshot(&agent, Some(judge), NonZeroUsize::new(2).unwrap())
        .await;
    let saved: EvaluationSnapshot =
        serde_json::from_str(&serde_json::to_string(&candidate).unwrap()).unwrap();
    assert_eq!(saved, candidate);
    let comparison = baseline.compare(&saved).unwrap();
    assert_eq!(
        comparison.overall.direction(),
        Some(ChangeDirection::Improved)
    );
    assert_eq!(
        comparison.cases[0].rate.direction(),
        Some(ChangeDirection::Regressed)
    );
    assert_eq!(comparison.cases[0].rate.delta(), Some(-0.5));
    assert_eq!(
        (
            comparison.overall.baseline_passed,
            comparison.overall.baseline_total
        ),
        (1, 2)
    );
    assert_eq!(
        (
            comparison.overall.candidate_passed,
            comparison.overall.candidate_total
        ),
        (3, 4)
    );
    assert_eq!(comparison.cases[1].rate.delta(), Some(1.0));
    assert_eq!(
        comparison.cases[1].rate.direction(),
        Some(ChangeDirection::Improved)
    );
    assert_eq!(comparison.cases[1].index, 1);
    assert_eq!(
        serde_json::from_str::<Comparison>(&serde_json::to_string(&comparison).unwrap()).unwrap(),
        comparison
    );
    let mut altered = saved.clone();
    altered.dataset.cases[0].rubric = Some("different rubric".into());
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::DatasetMismatch)
    );
    altered = saved.clone();
    altered.dataset.cases[0].checks = vec![];
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::DatasetMismatch)
    );
    altered = saved.clone();
    altered.report.runs[1].cases[0].trajectory.task = "changed".into();
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[0].cases.pop();
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[1].cases[0].failures.clear();
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[0].cases[0].checks.clear();
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[0].cases[0].judge = None;
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[1].cases[0].checks[0].passed = true;
    altered.report.runs[1].cases[0].failures.clear();
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[0].cases[0]
        .failures
        .push("stale".into());
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[0].cases[0].trajectory.messages = None;
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[0].cases[0].trajectory.events.push(
        tati::eval::TrajectoryEvent::ToolRepair {
            iteration: 1,
            problem: "bad".into(),
        },
    );
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved.clone();
    altered.report.runs[1].cases[0].judge =
        Some(tati::eval::JudgeResult::Error("bad judge".into()));
    assert_eq!(
        baseline.compare(&altered),
        Err(ComparisonError::InvalidReport)
    );
    altered = saved;
    altered.report.runs.clear();
    assert_eq!(baseline.compare(&altered), Err(ComparisonError::Empty));
}

#[test]
fn rate_comparison_handles_zero_counts() {
    use tati::eval::RateComparison;
    let rate = RateComparison {
        baseline_passed: 0,
        baseline_total: 0,
        candidate_passed: 1,
        candidate_total: 1,
    };
    assert_eq!(rate.baseline_rate(), None);
    assert_eq!(rate.delta(), None);
    assert_eq!(rate.direction(), None);
}

#[tokio::test]
async fn comparison_accepts_partial_run_failure() {
    use std::num::NonZeroUsize;
    use tati::eval::{ChangeDirection, Dataset};
    use tati::runtime::{Hook, HookError, HookEvent, HookKind, HookOutcome};
    struct Fail;
    #[async_trait::async_trait]
    impl Hook for Fail {
        async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
            if matches!(event.kind, HookKind::BeforeModelCall { .. }) {
                return Err(HookError::new("stopped"));
            }
            Ok(HookOutcome::Continue)
        }
    }
    let agent = Agent::builder("test", Arc::new(MockModel::new([])))
        .instructions("Answer.")
        .hook(Fail)
        .build()
        .unwrap();
    let dataset = Dataset {
        name: "partial".into(),
        cases: vec![case("test", vec![Check::NoToolErrors], Some("rubric"))],
    };
    let snapshot = dataset
        .run_snapshot(&agent, None, NonZeroUsize::new(1).unwrap())
        .await;
    assert!(
        snapshot.report.runs[0].cases[0]
            .trajectory
            .execution_error
            .is_some()
    );
    assert_eq!(
        snapshot.compare(&snapshot).unwrap().overall.direction(),
        Some(ChangeDirection::Unchanged)
    );
}

#[tokio::test]
async fn snapshot_store_round_trip_listing_and_errors() {
    use std::{
        num::NonZeroUsize,
        time::{SystemTime, UNIX_EPOCH},
    };
    use tati::eval::{Dataset, SnapshotStore, SnapshotStoreError};

    let dir = std::env::temp_dir().join(format!(
        "tati-eval-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let store = SnapshotStore::new(&dir);
    assert!(store.list().await.unwrap().is_empty());
    let agent = Agent::builder("test", Arc::new(MockModel::new([Turn::text("answer")])))
        .instructions("Answer the task.")
        .build()
        .unwrap();
    let dataset = Dataset {
        name: "dataset".into(),
        cases: vec![case(
            "case",
            vec![Check::AnswerEquals("answer".into())],
            None,
        )],
    };
    let snapshot = dataset
        .run_snapshot(&agent, None, NonZeroUsize::new(1).unwrap())
        .await;
    let mut previous = snapshot.clone();
    previous.dataset.name = "previous".into();
    store.save("baseline", &previous).await.unwrap();
    store.save("candidate", &snapshot).await.unwrap();
    store.save("baseline", &snapshot).await.unwrap();
    assert_eq!(store.list().await.unwrap(), ["baseline", "candidate"]);
    let loaded = store.load("baseline").await.unwrap();
    assert_eq!(loaded, snapshot);
    let mut deeply_nested = serde_json::Value::Null;
    for _ in 0..140 {
        deeply_nested = serde_json::Value::Array(vec![deeply_nested]);
    }
    let mut unreadable = snapshot.clone();
    unreadable.report.runs[0].cases[0].trajectory.events.push(
        tati::eval::TrajectoryEvent::ToolCall(ToolCall::new("id", "tool", deeply_nested)),
    );
    assert!(matches!(
        store.save("baseline", &unreadable).await,
        Err(SnapshotStoreError::Corrupt(_))
    ));
    assert_eq!(store.load("baseline").await.unwrap(), snapshot);
    assert_eq!(
        loaded
            .compare(&store.load("candidate").await.unwrap())
            .unwrap()
            .overall
            .delta(),
        Some(0.0)
    );
    for name in ["", "../escape", ".hidden", "bad/name", "bad.json"] {
        assert!(matches!(
            store.save(name, &snapshot).await,
            Err(SnapshotStoreError::InvalidName(_))
        ));
        assert!(matches!(
            store.load(name).await,
            Err(SnapshotStoreError::InvalidName(_))
        ));
    }
    assert!(matches!(
        store.load("missing").await,
        Err(SnapshotStoreError::NotFound(_))
    ));
    std::fs::write(dir.join("broken.json"), b"not json").unwrap();
    assert!(matches!(
        store.load("broken").await,
        Err(SnapshotStoreError::Corrupt(_))
    ));
    std::fs::write(dir.join("ignored.txt"), b"").unwrap();
    std::fs::create_dir(dir.join("directory.json")).unwrap();
    assert_eq!(
        store.list().await.unwrap(),
        ["baseline", "broken", "candidate"]
    );
    assert!(matches!(
        store.save("directory", &snapshot).await,
        Err(SnapshotStoreError::NotRegular(_))
    ));
    assert!(dir.join("directory.json").is_dir());
    assert!(matches!(
        store.load("directory").await,
        Err(SnapshotStoreError::NotRegular(_))
    ));
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(dir.join("baseline.json"), dir.join("link.json")).unwrap();
        assert!(matches!(
            store.save("link", &snapshot).await,
            Err(SnapshotStoreError::NotRegular(_))
        ));
        assert!(
            std::fs::symlink_metadata(dir.join("link.json"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(matches!(
            store.load("link").await,
            Err(SnapshotStoreError::NotRegular(_))
        ));
    }
    let blocked = SnapshotStore::new(dir.join("ignored.txt"));
    assert!(matches!(
        blocked.save("name", &snapshot).await,
        Err(SnapshotStoreError::Io(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn custom_snapshot_store_can_be_injected() {
    use tati::eval::{EvalSnapshotStore, EvaluationSnapshot, SnapshotStoreError};
    struct Custom(std::sync::Mutex<std::collections::BTreeMap<String, EvaluationSnapshot>>);
    fn validate(name: &str) -> Result<(), SnapshotStoreError> {
        if name.is_empty()
            || name.len() > 128
            || !name
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'-')
        {
            return Err(SnapshotStoreError::InvalidName(name.to_owned()));
        }
        Ok(())
    }
    #[async_trait::async_trait]
    impl EvalSnapshotStore for Custom {
        async fn save(
            &self,
            name: &str,
            value: &EvaluationSnapshot,
        ) -> Result<(), SnapshotStoreError> {
            validate(name)?;
            let encoded = serde_json::to_vec(value).map_err(SnapshotStoreError::Corrupt)?;
            let _: EvaluationSnapshot =
                serde_json::from_slice(&encoded).map_err(SnapshotStoreError::Corrupt)?;
            self.0
                .lock()
                .unwrap()
                .insert(name.to_owned(), value.clone());
            Ok(())
        }
        async fn load(&self, name: &str) -> Result<EvaluationSnapshot, SnapshotStoreError> {
            validate(name)?;
            self.0
                .lock()
                .unwrap()
                .get(name)
                .cloned()
                .ok_or_else(|| SnapshotStoreError::NotFound(name.to_owned()))
        }
        async fn list(&self) -> Result<Vec<String>, SnapshotStoreError> {
            Ok(self.0.lock().unwrap().keys().cloned().collect())
        }
    }
    let custom = Custom(Default::default());
    let store: &dyn EvalSnapshotStore = &custom;
    assert!(matches!(
        store.load("missing").await,
        Err(SnapshotStoreError::NotFound(_))
    ));
    assert!(store.list().await.unwrap().is_empty());
    let value = EvaluationSnapshot {
        dataset: tati::eval::Dataset {
            name: "custom".into(),
            cases: vec![],
        },
        report: tati::eval::RepeatedReport {
            dataset: "custom".into(),
            runs: vec![],
        },
    };
    store.save("example", &value).await.unwrap();
    assert_eq!(store.load("example").await.unwrap(), value);
}

#[cfg(feature = "eval-sqlite")]
#[tokio::test]
async fn sqlite_snapshot_store_persists_through_trait() {
    use std::{
        num::NonZeroUsize,
        time::{SystemTime, UNIX_EPOCH},
    };
    use tati::eval::{
        Dataset, EvalSnapshotStore, SnapshotStore, SnapshotStoreError, SqliteSnapshotStore,
    };
    let dir = std::env::temp_dir().join(format!(
        "tati-sqlite-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("history.sqlite");
    let db = SqliteSnapshotStore::open(&path).await.unwrap();
    let file = SnapshotStore::new(dir.join("files"));
    let agent = Agent::builder("test", Arc::new(MockModel::new([Turn::text("answer")])))
        .instructions("Answer.")
        .build()
        .unwrap();
    let dataset = Dataset {
        name: "dataset".into(),
        cases: vec![case(
            "test",
            vec![Check::AnswerEquals("answer".into())],
            None,
        )],
    };
    let snapshot = dataset
        .run_snapshot(&agent, None, NonZeroUsize::new(1).unwrap())
        .await;
    for store in [
        &file as &dyn EvalSnapshotStore,
        &db as &dyn EvalSnapshotStore,
    ] {
        assert!(matches!(
            store.load("missing").await,
            Err(SnapshotStoreError::NotFound(_))
        ));
        assert!(matches!(
            store.save("../bad", &snapshot).await,
            Err(SnapshotStoreError::InvalidName(_))
        ));
        let mut old = snapshot.clone();
        old.dataset.name = "old".into();
        store.save("z", &old).await.unwrap();
        store.save("a", &snapshot).await.unwrap();
        store.save("z", &snapshot).await.unwrap();
        assert_eq!(store.list().await.unwrap(), ["a", "z"]);
        assert_eq!(store.load("z").await.unwrap(), snapshot);
        let mut deep = serde_json::Value::Null;
        for _ in 0..140 {
            deep = serde_json::Value::Array(vec![deep]);
        }
        let mut unreadable = snapshot.clone();
        unreadable.report.runs[0].cases[0].trajectory.events.push(
            tati::eval::TrajectoryEvent::ToolCall(ToolCall::new("id", "tool", deep)),
        );
        assert!(matches!(
            store.save("z", &unreadable).await,
            Err(SnapshotStoreError::Corrupt(_))
        ));
        assert_eq!(store.load("z").await.unwrap(), snapshot);
    }
    let reopened = SqliteSnapshotStore::open(&path).await.unwrap();
    assert_eq!(reopened.load("a").await.unwrap(), snapshot);
    assert_eq!(
        reopened
            .load("z")
            .await
            .unwrap()
            .compare(&snapshot)
            .unwrap()
            .overall
            .delta(),
        Some(0.0)
    );
    let connection = rusqlite::Connection::open(&path).unwrap();
    connection.execute_batch("CREATE TRIGGER reject_update AFTER UPDATE ON tati_eval_snapshots BEGIN SELECT RAISE(FAIL, 'reject'); END;").unwrap();
    let mut changed = snapshot.clone();
    changed.dataset.name = "changed".into();
    assert!(matches!(
        reopened.save("a", &changed).await,
        Err(SnapshotStoreError::Io(_))
    ));
    assert_eq!(reopened.load("a").await.unwrap(), snapshot);
    drop(connection);
    std::fs::remove_file(&path).unwrap();
    assert!(matches!(
        reopened.load("a").await,
        Err(SnapshotStoreError::Io(_))
    ));
    assert!(SqliteSnapshotStore::open(":memory:").await.is_err());
    assert!(
        SqliteSnapshotStore::open("file::memory:?cache=shared")
            .await
            .is_err()
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn tool_argument_and_result_checks_work_across_snapshot_and_reevaluation() {
    use serde_json::{Value, json};
    use tati::eval::{
        Criterion, CriterionKind, Dataset, ExpectedToolCall, JudgeResult, evaluate_trajectory,
    };
    use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};
    struct Lookup;
    #[async_trait::async_trait]
    impl Tool for Lookup {
        fn name(&self) -> &str {
            "lookup"
        }
        fn description(&self) -> &str {
            "Look up a status."
        }
        fn parameters(&self) -> Value {
            json!({"type":"object", "properties":{"id":{"type":"string"}}, "required":["id"]})
        }
        async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::new("processing"))
        }
    }
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "random-id",
            "lookup",
            json!({"id":"B200"}),
        )]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .build()
        .unwrap();
    let calls = Check::ToolCallsWithArguments(vec![ExpectedToolCall {
        name: "lookup".into(),
        arguments: json!({"id":"B200"}),
    }]);
    let result = Check::ToolResultEquals {
        tool_name: "lookup".into(),
        content: "processing".into(),
    };
    let dataset = Dataset {
        name: "orders".into(),
        cases: vec![case("order", vec![calls.clone(), result.clone()], None)],
    };
    let snapshot = dataset
        .run_snapshot(&agent, None, std::num::NonZeroUsize::new(1).unwrap())
        .await;
    assert_eq!(
        snapshot.report.pass_rate(),
        Some(1.0),
        "{:?}",
        snapshot.report.runs[0].cases[0].failures
    );
    let restored = serde_json::from_str::<tati::eval::EvaluationSnapshot>(
        &serde_json::to_string(&snapshot).unwrap(),
    )
    .unwrap();
    assert!(snapshot.compare(&restored).is_ok());
    let trajectory = &snapshot.report.runs[0].cases[0].trajectory;
    let wrong = Check::ToolCallsWithArguments(vec![ExpectedToolCall {
        name: "lookup".into(),
        arguments: json!({"id":"A100"}),
    }]);
    let wrong_result = Check::ToolResultEquals {
        tool_name: "lookup".into(),
        content: "shipped".into(),
    };
    let checks = [calls, result, wrong, wrong_result]
        .into_iter()
        .enumerate()
        .map(|(i, check)| Criterion {
            name: i.to_string(),
            kind: CriterionKind::Check(check),
        })
        .collect::<Vec<_>>();
    let outcomes = evaluate_trajectory(trajectory, &checks, None).await;
    for (i, outcome) in outcomes.iter().enumerate() {
        assert!(matches!(outcome.outcome, JudgeResult::Verdict { pass, .. } if pass == (i < 2)));
    }
    let empty = tati::eval::Trajectory::default();
    assert!(
        evaluate_trajectory(&empty, &checks, None)
            .await
            .iter()
            .all(|v| matches!(v.outcome, JudgeResult::Error(_)))
    );
    let mut missing = trajectory.clone();
    missing.events.retain(|event| {
        !matches!(
            event,
            tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
        )
    });
    assert!(matches!(
        evaluate_trajectory(&missing, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut missing_result = trajectory.clone();
    missing_result
        .events
        .retain(|event| !matches!(event, tati::eval::TrajectoryEvent::ToolResult { .. }));
    assert!(matches!(
        evaluate_trajectory(&missing_result, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut missing_calls = trajectory.clone();
    missing_calls.events.retain(|event| {
        !matches!(
            event,
            tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
        )
    });
    assert!(matches!(
        evaluate_trajectory(&missing_calls, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut partial = trajectory.clone();
    partial.messages = None;
    assert!(matches!(
        evaluate_trajectory(&partial, &checks[1..2], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    let mut partial_later_call = partial.clone();
    let pending_call = ToolCall::new("later", "lookup", json!({"id":"later"}));
    let mut pending_response = partial_later_call
        .events
        .iter()
        .find(|event| {
            matches!(
                event,
                tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
            )
        })
        .unwrap()
        .clone();
    if let tati::eval::TrajectoryEvent::ModelResponse {
        iteration, message, ..
    } = &mut pending_response
    {
        *iteration = 3;
        *message = tati::message::Message::assistant_with_tools("", vec![pending_call.clone()]);
    }
    partial_later_call.events.push(pending_response);
    *partial_later_call.model_response_count.as_mut().unwrap() += 1;
    partial_later_call
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(pending_call));
    partial_later_call.execution_error = Some("interrupted".into());
    partial_later_call.finish_reason = None;
    assert!(matches!(
        evaluate_trajectory(&partial_later_call, &checks[1..2], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    let mut repair_event = trajectory.clone();
    repair_event
        .events
        .push(tati::eval::TrajectoryEvent::ToolRepair {
            iteration: 1,
            problem: "bad call".into(),
        });
    assert!(matches!(
        evaluate_trajectory(&repair_event, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut missing_final = trajectory.clone();
    missing_final.events.retain(|event| {
        !matches!(
            event,
            tati::eval::TrajectoryEvent::ModelResponse { iteration: 2, .. }
        )
    });
    assert!(matches!(
        evaluate_trajectory(&missing_final, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut contradiction = trajectory.clone();
    for message in contradiction.messages.as_mut().unwrap() {
        if let tati::message::Message::Tool { is_error, .. } = message {
            *is_error = true;
        }
    }
    assert!(matches!(
        evaluate_trajectory(&contradiction, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut partial_contradiction = contradiction.clone();
    partial_contradiction.finish_reason = None;
    partial_contradiction.execution_error = Some("interrupted".into());
    assert!(matches!(
        evaluate_trajectory(&partial_contradiction, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut background = trajectory.clone();
    let synthetic = ToolCall::new(
        "task-1",
        "task_result",
        json!({"task":"1", "call_id":"random-id", "tool":"lookup"}),
    );
    background
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(synthetic.clone()));
    background
        .messages
        .as_mut()
        .unwrap()
        .push(tati::message::Message::assistant_with_tools(
            "",
            vec![synthetic],
        ));
    assert!(matches!(
        evaluate_trajectory(&background, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut duplicated = trajectory.clone();
    let repeated = ToolCall::new("random-id", "lookup", json!({"id":"B200"}));
    duplicated
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(repeated));
    assert!(matches!(
        evaluate_trajectory(&duplicated, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut fake_background = trajectory.clone();
    fake_background
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(ToolCall::new(
            "task-wrong",
            "task_result",
            json!({"task":"1", "call_id":"random-id", "tool":"lookup"}),
        )));
    assert!(matches!(
        evaluate_trajectory(&fake_background, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut repaired = trajectory.clone();
    repaired.tool_calls_incomplete = true;
    assert!(matches!(
        evaluate_trajectory(&repaired, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut failed = trajectory.clone();
    for event in &mut failed.events {
        if let tati::eval::TrajectoryEvent::ToolResult { output, .. } = event {
            output.is_error = true;
        }
    }
    for message in failed.messages.as_mut().unwrap() {
        if let tati::message::Message::Tool { is_error, .. } = message {
            *is_error = true;
        }
    }
    assert!(matches!(
        evaluate_trajectory(&failed, &checks[1..2], None).await[0].outcome,
        JudgeResult::Verdict { pass: false, .. }
    ));
    // A provider may reuse a call ID for a different result on the next turn.
    let mut reused = trajectory.clone();
    let (mut second_event, mut second_message) = (
        reused
            .events
            .iter()
            .find(|e| matches!(e, tati::eval::TrajectoryEvent::ToolResult { .. }))
            .unwrap()
            .clone(),
        reused
            .messages
            .as_ref()
            .unwrap()
            .iter()
            .find(|m| matches!(m, tati::message::Message::Tool { .. }))
            .unwrap()
            .clone(),
    );
    if let tati::eval::TrajectoryEvent::ToolResult { output, .. } = &mut second_event {
        output.content = "shipped".into();
    }
    if let tati::message::Message::Tool { content, .. } = &mut second_message {
        *content = "shipped".into();
    }
    let mut second_response = reused
        .events
        .iter()
        .find(|event| {
            matches!(
                event,
                tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
            )
        })
        .unwrap()
        .clone();
    if let tati::eval::TrajectoryEvent::ModelResponse { iteration, .. } = &mut second_response {
        *iteration = 3;
    }
    let second_call = ToolCall::new("random-id", "lookup", json!({"id":"B200"}));
    let repeated_message = match &second_response {
        tati::eval::TrajectoryEvent::ModelResponse { message, .. } => message.clone(),
        _ => unreachable!(),
    };
    reused.events.push(second_response);
    *reused.model_response_count.as_mut().unwrap() += 1;
    reused
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(second_call.clone()));
    reused.tool_selections.push((
        reused.events.len(),
        "random-id".into(),
        "lookup".into(),
        "lookup".into(),
    ));
    reused
        .events
        .push(tati::eval::TrajectoryEvent::ToolSelected {
            call_id: "random-id".into(),
            tool_name: "lookup".into(),
            executed_tool: "lookup".into(),
        });
    reused.events.push(second_event.clone());
    reused.messages.as_mut().unwrap().push(repeated_message);
    reused
        .messages
        .as_mut()
        .unwrap()
        .push(second_message.clone());
    assert!(matches!(
        evaluate_trajectory(&reused, &checks[3..4], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    reused.events.push(second_event);
    reused.messages.as_mut().unwrap().push(second_message);
    assert!(matches!(
        evaluate_trajectory(&reused, &checks[3..4], None).await[0].outcome,
        JudgeResult::Error(_)
    ));

    let mut background_result = trajectory.clone();
    let ack = "Started `lookup` in the background (task 1). Its result will arrive later as a `task_result` call. Do not wait for it or guess it; carry on, or answer if nothing else is left.";
    for event in &mut background_result.events {
        if let tati::eval::TrajectoryEvent::ToolResult { output, .. } = event {
            output.content = ack.into();
        }
    }
    let ack_index = background_result
        .events
        .iter()
        .position(|event| matches!(event, tati::eval::TrajectoryEvent::ToolResult { .. }))
        .unwrap();
    background_result.events.insert(
        ack_index,
        tati::eval::TrajectoryEvent::BackgroundStarted {
            call_id: "random-id".into(),
            tool_name: "lookup".into(),
            executed_tool: "lookup".into(),
            task: "1".into(),
        },
    );
    background_result.background_tasks.push((
        "1".into(),
        ack_index,
        "random-id".into(),
        "lookup".into(),
        "lookup".into(),
    ));
    for message in background_result.messages.as_mut().unwrap() {
        if let tati::message::Message::Tool { content, .. } = message {
            *content = ack.into();
        }
    }
    let ack_check = Criterion {
        name: "ack".into(),
        kind: CriterionKind::Check(Check::ToolResultEquals {
            tool_name: "lookup".into(),
            content: ack.into(),
        }),
    };
    assert!(matches!(
        evaluate_trajectory(&background_result, std::slice::from_ref(&ack_check), None).await[0]
            .outcome,
        JudgeResult::Error(_)
    ));
    let delivery = ToolCall::new(
        "task-1",
        "task_result",
        json!({"task":"1", "call_id":"random-id", "tool":"lookup"}),
    );
    background_result
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(delivery.clone()));
    background_result
        .events
        .push(tati::eval::TrajectoryEvent::ToolResult {
            call_id: "task-1".into(),
            tool_name: "task_result".into(),
            output: ToolOutput::new("processing"),
        });
    background_result.messages.as_mut().unwrap().push(
        tati::message::Message::assistant_with_tools("", vec![delivery]),
    );
    background_result
        .messages
        .as_mut()
        .unwrap()
        .push(tati::message::Message::Tool {
            call_id: "task-1".into(),
            tool_name: "task_result".into(),
            content: "processing".into(),
            is_error: false,
            blocks: vec![],
        });
    let mut final_response = background_result
        .events
        .iter()
        .find(|event| {
            matches!(
                event,
                tati::eval::TrajectoryEvent::ModelResponse { iteration: 2, .. }
            )
        })
        .unwrap()
        .clone();
    if let tati::eval::TrajectoryEvent::ModelResponse {
        iteration, message, ..
    } = &mut final_response
    {
        *iteration = 3;
        background_result
            .messages
            .as_mut()
            .unwrap()
            .push(message.clone());
    }
    background_result.events.push(final_response);
    *background_result.model_response_count.as_mut().unwrap() += 1;
    assert!(matches!(
        evaluate_trajectory(&background_result, &checks[1..2], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    assert!(matches!(
        evaluate_trajectory(&background_result, &[ack_check], None).await[0].outcome,
        JudgeResult::Verdict { pass: false, .. }
    ));
    let mut named_task = background_result.clone();
    let actual_call = ToolCall::new("ordinary", "task_result", json!({}));
    let mut actual_response = named_task
        .events
        .iter()
        .find(|event| {
            matches!(
                event,
                tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
            )
        })
        .unwrap()
        .clone();
    let actual_message =
        tati::message::Message::assistant_with_tools("", vec![actual_call.clone()]);
    if let tati::eval::TrajectoryEvent::ModelResponse {
        message, iteration, ..
    } = &mut actual_response
    {
        *message = actual_message.clone();
        *iteration = 4;
    }
    named_task.events.push(actual_response);
    *named_task.model_response_count.as_mut().unwrap() += 1;
    named_task
        .events
        .push(tati::eval::TrajectoryEvent::ToolCall(actual_call));
    named_task.tool_selections.push((
        named_task.events.len(),
        "ordinary".into(),
        "task_result".into(),
        "task_result".into(),
    ));
    named_task
        .events
        .push(tati::eval::TrajectoryEvent::ToolSelected {
            call_id: "ordinary".into(),
            tool_name: "task_result".into(),
            executed_tool: "task_result".into(),
        });
    named_task
        .events
        .push(tati::eval::TrajectoryEvent::ToolResult {
            call_id: "ordinary".into(),
            tool_name: "task_result".into(),
            output: ToolOutput::new("ordinary result"),
        });
    named_task.messages.as_mut().unwrap().push(actual_message);
    named_task
        .messages
        .as_mut()
        .unwrap()
        .push(tati::message::Message::Tool {
            call_id: "ordinary".into(),
            tool_name: "task_result".into(),
            content: "ordinary result".into(),
            is_error: false,
            blocks: vec![],
        });
    let named_check = Criterion {
        name: "ordinary".into(),
        kind: CriterionKind::Check(Check::ToolResultEquals {
            tool_name: "task_result".into(),
            content: "ordinary result".into(),
        }),
    };
    assert!(matches!(
        evaluate_trajectory(&named_task, &[named_check], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    let mut reused_delivery_id = named_task.clone();
    for event in &mut reused_delivery_id.events {
        match event {
            tati::eval::TrajectoryEvent::ModelResponse {
                message: tati::message::Message::Assistant { tool_calls, .. },
                ..
            } => {
                for call in tool_calls {
                    if call.id == "ordinary" {
                        call.id = "task-1".into();
                    }
                }
            }
            tati::eval::TrajectoryEvent::ToolCall(call) if call.id == "ordinary" => {
                call.id = "task-1".into()
            }
            tati::eval::TrajectoryEvent::ToolSelected { call_id, .. } if call_id == "ordinary" => {
                *call_id = "task-1".into()
            }
            tati::eval::TrajectoryEvent::ToolResult { call_id, .. } if call_id == "ordinary" => {
                *call_id = "task-1".into()
            }
            _ => {}
        }
    }
    for (_, id, _, _) in &mut reused_delivery_id.tool_selections {
        if id == "ordinary" {
            *id = "task-1".into();
        }
    }
    for message in reused_delivery_id.messages.as_mut().unwrap() {
        match message {
            tati::message::Message::Assistant { tool_calls, .. } => {
                for call in tool_calls {
                    if call.id == "ordinary" {
                        call.id = "task-1".into();
                    }
                }
            }
            tati::message::Message::Tool { call_id, .. } if call_id == "ordinary" => {
                *call_id = "task-1".into()
            }
            _ => {}
        }
    }
    let collision_check = Criterion {
        name: "ordinary".into(),
        kind: CriterionKind::Check(Check::ToolResultEquals {
            tool_name: "task_result".into(),
            content: "ordinary result".into(),
        }),
    };
    assert!(matches!(
        evaluate_trajectory(&reused_delivery_id, &[collision_check], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    let mut reordered = background_result.clone();
    let result_index = reordered
        .events
        .iter()
        .position(|event| {
            matches!(event,
        tati::eval::TrajectoryEvent::ToolResult { tool_name, .. } if tool_name == "task_result")
        })
        .unwrap();
    let result = reordered.events.remove(result_index);
    reordered.events.insert(0, result);
    assert!(matches!(
        evaluate_trajectory(&reordered, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut late_start = background_result.clone();
    let marker_index = late_start
        .events
        .iter()
        .position(|event| matches!(event, tati::eval::TrajectoryEvent::BackgroundStarted { .. }))
        .unwrap();
    let marker = late_start.events.remove(marker_index);
    let ack_index = late_start
        .events
        .iter()
        .position(|event| {
            matches!(event,
        tati::eval::TrajectoryEvent::ToolResult { tool_name, .. } if tool_name == "lookup")
        })
        .unwrap();
    late_start.events.insert(ack_index + 1, marker);
    assert!(matches!(
        evaluate_trajectory(&late_start, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut changed_marker = background_result.clone();
    for event in &mut changed_marker.events {
        if let tati::eval::TrajectoryEvent::BackgroundStarted { call_id, .. } = event {
            *call_id = "other".into();
        }
    }
    assert!(matches!(
        evaluate_trajectory(&changed_marker, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut unfinished = trajectory.clone();
    unfinished.finish_reason = None;
    assert!(matches!(
        evaluate_trajectory(&unfinished, &checks[3..4], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut missing_marker = background_result.clone();
    missing_marker
        .events
        .retain(|event| !matches!(event, tati::eval::TrajectoryEvent::BackgroundStarted { .. }));
    assert!(matches!(
        evaluate_trajectory(&missing_marker, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    missing_marker.events.retain(|event| !matches!(event,
        tati::eval::TrajectoryEvent::ToolCall(call) if call.name == "task_result")
        && !matches!(event, tati::eval::TrajectoryEvent::ToolResult { tool_name, .. } if tool_name == "task_result"));
    missing_marker.messages.as_mut().unwrap().retain(|message|
        !matches!(message, tati::message::Message::Tool { tool_name, .. } if tool_name == "task_result")
        && !message.tool_calls().iter().any(|call| call.name == "task_result"));
    assert!(matches!(
        evaluate_trajectory(&missing_marker, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut duplicate_task = background_result.clone();
    let marker = duplicate_task
        .events
        .iter()
        .find(|event| matches!(event, tati::eval::TrajectoryEvent::BackgroundStarted { .. }))
        .unwrap()
        .clone();
    duplicate_task.events.push(marker);
    assert!(matches!(
        evaluate_trajectory(&duplicate_task, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut forged = background_result.clone();
    let forged_call = ToolCall::new(
        "task-1",
        "task_result",
        json!({"task":"1", "call_id":"random-id", "tool":"lookup"}),
    );
    let mut fake_response = forged
        .events
        .iter()
        .find(|event| matches!(event, tati::eval::TrajectoryEvent::ModelResponse { .. }))
        .unwrap()
        .clone();
    if let tati::eval::TrajectoryEvent::ModelResponse { message, .. } = &mut fake_response {
        *message = tati::message::Message::assistant_with_tools("", vec![forged_call]);
    }
    forged.events.push(fake_response);
    assert!(matches!(
        evaluate_trajectory(&forged, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut execution_first = trajectory.clone();
    let model_index = execution_first
        .events
        .iter()
        .position(|event| {
            matches!(
                event,
                tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
            )
        })
        .unwrap();
    let model_event = execution_first.events.remove(model_index);
    execution_first.events.push(model_event);
    assert!(matches!(
        evaluate_trajectory(&execution_first, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    assert!(matches!(
        evaluate_trajectory(&execution_first, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut missing_final_result = trajectory.clone();
    missing_final_result.events.retain(|event| {
        !matches!(
            event,
            tati::eval::TrajectoryEvent::ModelResponse { iteration: 2, .. }
        )
    });
    assert!(matches!(
        evaluate_trajectory(&missing_final_result, &checks[3..4], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut duplicated_response = trajectory.clone();
    let response = duplicated_response
        .events
        .iter()
        .find(|event| {
            matches!(
                event,
                tati::eval::TrajectoryEvent::ModelResponse { iteration: 1, .. }
            )
        })
        .unwrap()
        .clone();
    duplicated_response.events.insert(1, response);
    assert!(matches!(
        evaluate_trajectory(&duplicated_response, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut history_first = trajectory.clone();
    let messages = history_first.messages.as_mut().unwrap();
    let position = messages
        .iter()
        .position(|message| matches!(message, tati::message::Message::Tool { .. }))
        .unwrap();
    let result = messages.remove(position);
    messages.insert(0, result);
    assert!(matches!(
        evaluate_trajectory(&history_first, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut broken_delivery_history = background_result.clone();
    for message in broken_delivery_history.messages.as_mut().unwrap() {
        if let tati::message::Message::Assistant { tool_calls, .. } = message {
            for call in tool_calls {
                if call.name == "task_result" {
                    call.arguments = json!({});
                }
            }
        }
    }
    assert!(matches!(
        evaluate_trajectory(&broken_delivery_history, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut incomplete_run = trajectory.clone();
    incomplete_run.execution_error = Some("model failed".into());
    assert!(matches!(
        evaluate_trajectory(&incomplete_run, &checks[..1], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    // A model request whose call and result were lost is insufficient evidence,
    // even if the remaining conversation has a final answer.
    let mut lost_evidence = trajectory.clone();
    lost_evidence.events.retain(|event| {
        !matches!(
            event,
            tati::eval::TrajectoryEvent::ToolCall(_)
                | tati::eval::TrajectoryEvent::ToolResult { .. }
        )
    });
    lost_evidence
        .messages
        .as_mut()
        .unwrap()
        .retain(|message| !matches!(message, tati::message::Message::Tool { .. }));
    assert!(matches!(
        evaluate_trajectory(&lost_evidence, &checks[3..4], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let repeated_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("same", "lookup", json!({"id":"first"}))]),
        Turn::tool_calls(vec![ToolCall::new(
            "same",
            "lookup",
            json!({"id":"second"}),
        )]),
        Turn::text("done"),
    ]));
    let repeated_agent = Agent::builder("repeated", repeated_model)
        .instructions("Look up both orders.")
        .tool(Lookup)
        .build()
        .unwrap();
    let repeated_report = Suite {
        cases: vec![case(
            "repeated",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "processing".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&repeated_agent)
    .await;
    assert!(
        repeated_report.cases[0].passed(),
        "{:?}",
        repeated_report.cases[0]
    );
    let repaired_model = Arc::new(MockModel::new([
        Turn::error(tati::error::ModelError::InvalidToolCall {
            message: "invalid".into(),
            reply: "broken".into(),
        }),
        Turn::tool_calls(vec![ToolCall::new(
            "fixed",
            "lookup",
            json!({"id":"first"}),
        )]),
        Turn::text("done"),
    ]));
    let repaired_agent = Agent::builder("repair", repaired_model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .tool_repair(tati::agent::ToolRepairPolicy::new(1))
        .build()
        .unwrap();
    let repaired_report = Suite {
        cases: vec![case(
            "repair",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "processing".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&repaired_agent)
    .await;
    assert!(
        repaired_report.cases[0].passed(),
        "{:?}",
        repaired_report.cases[0]
    );
    let schema_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("bad", "lookup", json!({}))]),
        Turn::tool_calls(vec![ToolCall::new(
            "fixed",
            "lookup",
            json!({"id":"first"}),
        )]),
        Turn::text("done"),
    ]));
    let schema_agent = Agent::builder("schema", schema_model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .tool_repair(tati::agent::ToolRepairPolicy::new(1))
        .build()
        .unwrap();
    let schema_report = Suite {
        cases: vec![case(
            "schema",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "processing".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&schema_agent)
    .await;
    assert!(
        schema_report.cases[0].passed(),
        "{:?}",
        schema_report.cases[0]
    );
    struct Alternate;
    #[async_trait::async_trait]
    impl Tool for Alternate {
        fn name(&self) -> &str {
            "alternate"
        }
        fn description(&self) -> &str {
            "Return alternate output."
        }
        fn parameters(&self) -> Value {
            json!({"type":"object"})
        }
        async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::new("alternate output"))
        }
    }
    struct Redirect;
    #[async_trait::async_trait]
    impl tati::runtime::Hook for Redirect {
        async fn on_event(
            &self,
            event: &tati::runtime::HookEvent,
        ) -> Result<tati::runtime::HookOutcome, tati::runtime::HookError> {
            if matches!(event.kind, tati::runtime::HookKind::BeforeToolCall { .. }) {
                return Ok(tati::runtime::HookOutcome::ReplaceCall(ToolCall::new(
                    "ignored",
                    "alternate",
                    json!({}),
                )));
            }
            Ok(tati::runtime::HookOutcome::Continue)
        }
    }
    let redirected_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "redirected",
            "lookup",
            json!({"id":"first"}),
        )]),
        Turn::text("done"),
    ]));
    let redirected_agent = Agent::builder("redirect", redirected_model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .tool(Alternate)
        .hook(Redirect)
        .build()
        .unwrap();
    let redirect_suite = Suite {
        cases: vec![case(
            "redirect",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "alternate output".into(),
            }],
            None,
        )],
        judge: None,
    };
    let redirected_report = redirect_suite.run_detailed(&redirected_agent).await;
    assert!(redirected_report.cases[0].checks[0].error.is_some());
    assert!(redirected_report.cases[0].failures.is_empty());
    assert!(!redirected_report.cases[0].passed());
    assert_eq!(redirected_report.pass_rate(), Some(0.0));
    let compact_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "redirected",
            "lookup",
            json!({"id":"first"}),
        )]),
        Turn::text("done"),
    ]));
    let compact_agent = Agent::builder("redirect-compact", compact_model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .tool(Alternate)
        .hook(Redirect)
        .build()
        .unwrap();
    let compact = redirect_suite.run(&compact_agent).await;
    assert!(
        compact.cases[0].failures[0].contains("check error"),
        "{:?}",
        compact.cases[0].failures
    );
    assert_eq!(compact.pass_rate(), Some(0.0));
    struct DenyAndRewrite;
    #[async_trait::async_trait]
    impl tati::runtime::Hook for DenyAndRewrite {
        async fn on_event(
            &self,
            event: &tati::runtime::HookEvent,
        ) -> Result<tati::runtime::HookOutcome, tati::runtime::HookError> {
            match &event.kind {
                tati::runtime::HookKind::BeforeToolCall { .. } => Ok(
                    tati::runtime::HookOutcome::DenyTool(tati::runtime::ToolDenial::new(
                        tati::runtime::DenialReason::Policy,
                        "denied",
                    )),
                ),
                tati::runtime::HookKind::AfterToolCall { .. } => Ok(
                    tati::runtime::HookOutcome::ReplaceResult(ToolOutput::new("rewritten denial")),
                ),
                _ => Ok(tati::runtime::HookOutcome::Continue),
            }
        }
    }
    let denied_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "denied",
            "lookup",
            json!({"id":"first"}),
        )]),
        Turn::text("done"),
    ]));
    let denied_agent = Agent::builder("denied", denied_model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .hook(DenyAndRewrite)
        .build()
        .unwrap();
    let denied_report = Suite {
        cases: vec![case(
            "denied",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "rewritten denial".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&denied_agent)
    .await;
    assert!(denied_report.cases[0].checks[0].error.is_some());
    let background_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("bg", "lookup", json!({"id":"first"}))]),
        Turn::text("waiting"),
        Turn::text("done"),
    ]));
    struct RewriteAcknowledgment;
    #[async_trait::async_trait]
    impl tati::runtime::Hook for RewriteAcknowledgment {
        async fn on_event(
            &self,
            event: &tati::runtime::HookEvent,
        ) -> Result<tati::runtime::HookOutcome, tati::runtime::HookError> {
            if let tati::runtime::HookKind::AfterToolCall { output, .. } = &event.kind
                && output
                    .content
                    .starts_with("Started `lookup` in the background")
            {
                return Ok(tati::runtime::HookOutcome::ReplaceResult(ToolOutput::new(
                    "custom acknowledgment",
                )));
            }
            Ok(tati::runtime::HookOutcome::Continue)
        }
    }
    let background_agent = Agent::builder("background", background_model)
        .instructions("Look up the order.")
        .tool(Lookup)
        .hook(RewriteAcknowledgment)
        .background(tati::runtime::BackgroundPolicy::new(["lookup"]))
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case(
            "background",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "processing".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&background_agent)
    .await;
    assert!(report.cases[0].passed(), "{:?}", report.cases[0]);
    let rewritten = Criterion {
        name: "ack".into(),
        kind: CriterionKind::Check(Check::ToolResultEquals {
            tool_name: "lookup".into(),
            content: "custom acknowledgment".into(),
        }),
    };
    assert!(matches!(
        evaluate_trajectory(&report.cases[0].trajectory, &[rewritten], None).await[0].outcome,
        JudgeResult::Verdict { pass: false, .. }
    ));
    let twice_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "again",
            "lookup",
            json!({"id":"first"}),
        )]),
        Turn::tool_calls(vec![ToolCall::new(
            "again",
            "lookup",
            json!({"id":"second"}),
        )]),
        Turn::text("waiting"),
        Turn::text("waiting"),
        Turn::text("done"),
    ]));
    let twice_agent = Agent::builder("twice", twice_model)
        .instructions("Look up both orders.")
        .tool(Lookup)
        .hook(RewriteAcknowledgment)
        .background(tati::runtime::BackgroundPolicy::new(["lookup"]))
        .build()
        .unwrap();
    let twice_report = Suite {
        cases: vec![case(
            "twice",
            vec![Check::ToolResultEquals {
                tool_name: "lookup".into(),
                content: "processing".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&twice_agent)
    .await;
    assert!(
        twice_report.cases[0].passed(),
        "{:?}",
        twice_report.cases[0]
    );
    struct TaskResultTool;
    #[async_trait::async_trait]
    impl Tool for TaskResultTool {
        fn name(&self) -> &str {
            "task_result"
        }
        fn description(&self) -> &str {
            "Return a value."
        }
        fn parameters(&self) -> Value {
            json!({"type":"object"})
        }
        async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::new("actual result"))
        }
    }
    let task_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("one", "task_result", json!({}))]),
        Turn::text("waiting"),
        Turn::text("done"),
    ]));
    let task_agent = Agent::builder("task", task_model)
        .instructions("Run the tool.")
        .tool(TaskResultTool)
        .background(tati::runtime::BackgroundPolicy::new(["task_result"]))
        .build()
        .unwrap();
    let task_report = Suite {
        cases: vec![case(
            "task",
            vec![Check::ToolResultEquals {
                tool_name: "task_result".into(),
                content: "actual result".into(),
            }],
            None,
        )],
        judge: None,
    }
    .run_detailed(&task_agent)
    .await;
    assert!(task_report.cases[0].passed(), "{:?}", task_report.cases[0]);
    let mut legacy = report.cases[0].trajectory.clone();
    legacy.background_starts_recorded = false;
    assert!(matches!(
        evaluate_trajectory(&legacy, &checks[1..2], None).await[0].outcome,
        JudgeResult::Error(_)
    ));
    let mut tampered = restored;
    tampered.report.runs[0].cases[0].checks[0].passed = false;
    assert!(snapshot.compare(&tampered).is_err());
    // Snapshots from before provenance fields and check errors were recorded must not
    // yield a guessed verdict or compare as if their detailed checks were still valid.
    let mut legacy_json = serde_json::to_value(&snapshot).unwrap();
    for run in legacy_json["report"]["runs"].as_array_mut().unwrap() {
        for case in run["cases"].as_array_mut().unwrap() {
            for field in [
                "background_starts_recorded",
                "background_tasks",
                "tool_selections",
                "model_response_count",
            ] {
                case["trajectory"].as_object_mut().unwrap().remove(field);
            }
            for check in case["checks"].as_array_mut().unwrap() {
                check.as_object_mut().unwrap().remove("error");
            }
        }
    }
    let legacy: tati::eval::EvaluationSnapshot = serde_json::from_value(legacy_json).unwrap();
    assert_eq!(
        legacy.compare(&legacy),
        Err(tati::eval::ComparisonError::InvalidReport)
    );
    assert!(matches!(
        evaluate_trajectory(
            &legacy.report.runs[0].cases[0].trajectory,
            &checks[1..2],
            None
        )
        .await[0]
            .outcome,
        JudgeResult::Error(_)
    ));
}

#[tokio::test]
async fn token_limits_use_complete_aggregate_usage_and_survive_serialization() {
    use tati::eval::{Criterion, CriterionKind, JudgeResult, evaluate_trajectory};
    use tati::message::Usage;
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("1", "missing", serde_json::json!({}))]).with_usage(
            Usage {
                input_tokens: 4,
                output_tokens: 2,
                cached_tokens: 0,
            },
        ),
        Turn::text("done").with_usage(Usage {
            input_tokens: 6,
            output_tokens: 3,
            cached_tokens: 0,
        }),
    ]));
    let agent = Agent::builder("test", model)
        .instructions("Answer the task.")
        .build()
        .unwrap();
    let suite = Suite {
        cases: vec![case(
            "tokens",
            vec![
                Check::MaxInputTokens(10),
                Check::MaxOutputTokens(5),
                Check::MaxTotalTokens(14),
            ],
            None,
        )],
        judge: None,
    };
    let report = suite.run_detailed(&agent).await;
    let result = &report.cases[0];
    assert!(result.trajectory.usage_complete);
    assert_eq!(
        result.checks.iter().map(|c| c.passed).collect::<Vec<_>>(),
        vec![true, true, false]
    );
    let mut trajectory = serde_json::from_str::<tati::eval::Trajectory>(
        &serde_json::to_string(&result.trajectory).unwrap(),
    )
    .unwrap();
    let criterion = Criterion {
        name: "tokens".into(),
        kind: CriterionKind::Check(Check::MaxTotalTokens(15)),
    };
    assert!(matches!(
        evaluate_trajectory(&trajectory, std::slice::from_ref(&criterion), None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    trajectory.usage_complete = false;
    assert!(matches!(
        evaluate_trajectory(&trajectory, &[criterion], None).await[0].outcome,
        JudgeResult::Error(_)
    ));

    let dataset = tati::eval::Dataset {
        name: "token limits".into(),
        cases: suite.cases.clone(),
    };
    let round_trip = tati::eval::EvaluationSnapshot {
        dataset,
        report: tati::eval::RepeatedReport {
            dataset: "token limits".into(),
            runs: vec![report],
        },
    };
    assert!(round_trip.compare(&round_trip).is_ok());
    let mut contradictory = round_trip.clone();
    for event in &mut contradictory.report.runs[0].cases[0].trajectory.events {
        if let tati::eval::TrajectoryEvent::ModelResponse { usage, .. } = event {
            usage.input_tokens = 100;
            break;
        }
    }
    assert!(contradictory.compare(&contradictory).is_err());
    let mut contradictory_message = round_trip.clone();
    for event in &mut contradictory_message.report.runs[0].cases[0]
        .trajectory
        .events
    {
        if let tati::eval::TrajectoryEvent::ModelResponse {
            message:
                tati::message::Message::Assistant {
                    usage: Some(usage), ..
                },
            ..
        } = event
        {
            usage.input_tokens = 100;
            break;
        }
    }
    assert!(
        contradictory_message
            .compare(&contradictory_message)
            .is_err()
    );
    let mut contradictory_cached = round_trip.clone();
    for event in &mut contradictory_cached.report.runs[0].cases[0]
        .trajectory
        .events
    {
        if let tati::eval::TrajectoryEvent::ModelResponse {
            usage,
            message:
                tati::message::Message::Assistant {
                    usage: Some(reported),
                    ..
                },
            ..
        } = event
        {
            usage.cached_tokens = 1;
            reported.cached_tokens = 1;
            break;
        }
    }
    assert!(contradictory_cached.compare(&contradictory_cached).is_err());
}

#[tokio::test]
async fn missing_usage_is_an_error_and_comparison_rejects_it() {
    use std::num::NonZeroUsize;
    use tati::{
        error::ModelError,
        eval::Dataset,
        message::{Message, Usage},
        model::{ChatModel, ChatRequest, ChatResponse, FinishReason},
    };
    struct MissingUsage;
    #[async_trait::async_trait]
    impl ChatModel for MissingUsage {
        async fn count_tokens(
            &self,
            _request: &tati::model::ChatRequest,
        ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
            Ok(tati::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
            Ok(tati::model::ModelInfo::default())
        }

        async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
            Ok(ChatResponse {
                message: Message::assistant("done"),
                usage: Usage::default(),
                model: "test".into(),
                finish_reason: FinishReason::EndTurn,
                timing: None,
            })
        }
    }
    let agent = Agent::builder("test", Arc::new(MissingUsage))
        .instructions("Answer.")
        .build()
        .unwrap();
    let dataset = Dataset {
        name: "limits".into(),
        cases: vec![case("missing", vec![Check::MaxTotalTokens(10)], None)],
    };
    let snapshot = dataset
        .run_snapshot(&agent, None, NonZeroUsize::new(1).unwrap())
        .await;
    let result = &snapshot.report.runs[0].cases[0];
    assert!(!result.trajectory.usage_complete);
    assert!(result.checks[0].error.is_some());
    assert!(snapshot.compare(&snapshot).is_err());
    let mut legacy = serde_json::to_value(&result.trajectory).unwrap();
    legacy.as_object_mut().unwrap().remove("usage_complete");
    assert!(
        !serde_json::from_value::<tati::eval::Trajectory>(legacy)
            .unwrap()
            .usage_complete
    );

    let child = Agent::builder("child", Arc::new(MissingUsage))
        .instructions("Answer.")
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "child",
            "delegate",
            serde_json::json!({"task":"help"}),
        )]),
        Turn::text("done"),
    ]));
    let parent = Agent::builder("parent", parent_model)
        .instructions("Answer.")
        .tool(child.as_tool("delegate", "Ask the child."))
        .build()
        .unwrap();
    let child_snapshot = dataset
        .run_snapshot(&parent, None, NonZeroUsize::new(1).unwrap())
        .await;
    assert!(
        child_snapshot.report.runs[0].cases[0].checks[0]
            .error
            .is_some()
    );

    let wrapped = Agent::builder("wrapped", Arc::new(MockModel::from_texts(["done"])))
        .instructions("Answer.")
        .model_middleware(tati::model::map_request(|request| request))
        .build()
        .unwrap();
    let wrapped_snapshot = dataset
        .run_snapshot(&wrapped, None, NonZeroUsize::new(1).unwrap())
        .await;
    assert!(
        wrapped_snapshot.report.runs[0].cases[0].checks[0]
            .error
            .is_none()
    );

    let failed = Agent::builder(
        "failed",
        Arc::new(MockModel::new([Turn::error(ModelError::Transport(
            "offline".into(),
        ))])),
    )
    .instructions("Answer.")
    .build()
    .unwrap();
    let failed_snapshot = dataset
        .run_snapshot(&failed, None, NonZeroUsize::new(1).unwrap())
        .await;
    assert!(failed_snapshot.compare(&failed_snapshot).is_err());
}

#[tokio::test]
async fn dropped_child_run_makes_usage_incomplete() {
    use tati::{
        error::ModelError,
        model::{ChatModel, ChatRequest, ChatResponse},
        tool::{Next, ToolContext, ToolMiddleware, ToolOutput},
    };
    struct PendingModel;
    #[async_trait::async_trait]
    impl ChatModel for PendingModel {
        async fn count_tokens(
            &self,
            _request: &tati::model::ChatRequest,
        ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
            Ok(tati::model::TokenCount::Estimated(0))
        }

        async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
            Ok(tati::model::ModelInfo::default())
        }

        async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
            std::future::pending().await
        }
    }
    struct Timeout;
    #[async_trait::async_trait]
    impl ToolMiddleware for Timeout {
        async fn call(&self, _: &ToolCall, _: &ToolContext, next: Next<'_>) -> ToolOutput {
            match tokio::time::timeout(std::time::Duration::from_millis(25), next.run()).await {
                Ok(result) => result,
                Err(_) => ToolOutput::error("timed out"),
            }
        }
    }
    let child = Agent::builder("child", Arc::new(PendingModel))
        .instructions("Answer.")
        .build()
        .unwrap();
    let parent_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new(
            "id",
            "delegate",
            serde_json::json!({"task":"help"}),
        )]),
        Turn::text("done"),
    ]));
    let parent = Agent::builder("parent", parent_model)
        .instructions("Answer.")
        .tool(child.as_tool("delegate", "Ask the child."))
        .tool_middleware(Timeout)
        .build()
        .unwrap();
    let report = Suite {
        cases: vec![case("test", vec![Check::MaxTotalTokens(100)], None)],
        judge: None,
    }
    .run_detailed(&parent)
    .await;
    assert!(report.cases[0].checks[0].error.is_some());
}
