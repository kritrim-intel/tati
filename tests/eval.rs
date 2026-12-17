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
        cases: vec![case("test", vec![Check::ToolCalls(vec![])], None)],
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
}

#[test]
fn colliding_other_finish_reason_round_trips() {
    let t = tati::eval::Trajectory {
        finish_reason: Some(tati::model::FinishReason::Other("error".into())),
        ..Default::default()
    };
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
        JudgeResult::Verdict { pass: true, .. }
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
    reused.events.push(second_event);
    reused.messages.as_mut().unwrap().push(second_message);
    assert!(matches!(
        evaluate_trajectory(&reused, &checks[1..2], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));

    let mut background_result = trajectory.clone();
    let ack = "Started `lookup` in the background (task 1). Its result will arrive later as a `task_result` call. Do not wait for it or guess it; carry on, or answer if nothing else is left.";
    for event in &mut background_result.events {
        if let tati::eval::TrajectoryEvent::ToolResult { output, .. } = event {
            output.content = ack.into();
        }
    }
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
    assert!(matches!(
        evaluate_trajectory(&background_result, &checks[1..2], None).await[0].outcome,
        JudgeResult::Verdict { pass: true, .. }
    ));
    assert!(matches!(
        evaluate_trajectory(&background_result, &[ack_check], None).await[0].outcome,
        JudgeResult::Verdict { pass: false, .. }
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
    let mut tampered = restored;
    tampered.report.runs[0].cases[0].checks[0].passed = false;
    assert!(snapshot.compare(&tampered).is_err());
}
