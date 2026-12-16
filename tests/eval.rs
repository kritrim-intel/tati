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
    let report = suite.run(&agent).await;
    assert!(report.cases[0].failures.is_empty());
    assert!(report.cases[1].failures[0].contains("check failed"));
    assert!(report.cases[2].failures[0].contains("invalid judge response"));
    assert_eq!(report.pass_rate(), Some(1.0 / 3.0));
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
    let report = suite.run(&agent).await;
    assert_eq!(report.cases[0].failures.len(), 2);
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
    .run(&agent)
    .await;
    assert_eq!(report.pass_rate(), Some(0.0));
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
    .run(&agent)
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
    .run(&agent)
    .await;
    assert!(result.cases[0].failures[0].contains("invalid judge response"));
}
