#![cfg(feature = "eval")]

use std::{num::NonZeroUsize, sync::Arc};

use serde_json::{Value, json};
use tati::{
    agent::Agent,
    error::ModelError,
    eval::{
        Case, Dataset, EvaluationSnapshot,
        pairwise::{
            PairwiseComparison, PairwiseCounts, PairwiseError, PairwiseOutcome, PairwisePlan,
            SavedVariant, UnscoredReason,
        },
    },
    message::{ToolCall, Usage},
    model::FinishReason,
    testing::{MockModel, Turn},
};

fn dataset() -> Dataset {
    Dataset {
        name: "geography-suite".into(),
        cases: vec![
            Case {
                name: "z-case".into(),
                task: "Capital of Japan?".into(),
                checks: vec![],
                rubric: None,
            },
            Case {
                name: "a-case".into(),
                task: "Capital of Norway?".into(),
                checks: vec![],
                rubric: Some("Prefer Oslo.".into()),
            },
        ],
    }
}

async fn snapshot(dataset: &Dataset, model: Arc<MockModel>, repeats: usize) -> EvaluationSnapshot {
    let agent = Agent::builder("candidate", model)
        .instructions("Answer briefly.")
        .build()
        .unwrap();
    dataset
        .run_snapshot(&agent, None, NonZeroUsize::new(repeats).unwrap())
        .await
}

fn plan(
    first: &EvaluationSnapshot,
    second: &EvaluationSnapshot,
) -> Result<PairwisePlan, PairwiseError> {
    PairwisePlan::from_snapshots(
        SavedVariant::new("variant-one", first),
        SavedVariant::new("variant-two", second),
        "Prefer the correct capital.",
        true,
    )
}

#[tokio::test]
async fn aligns_saved_cases_and_repeats_and_rejudges_when_reloaded() {
    let data = dataset();
    let first_model = Arc::new(MockModel::from_texts(["Tokyo", "Oslo", "Tokyo", "Oslo"]));
    let first = snapshot(&data, first_model.clone(), 2).await;
    let mut reversed = data.clone();
    reversed.cases.reverse();
    let second_model = Arc::new(MockModel::from_texts([
        "Bergen", "Tokyo", "Bergen", "Kyoto",
    ]));
    let second = snapshot(&reversed, second_model.clone(), 2).await;
    let judge = MockModel::new([
        Turn::text(r#"{"winner":"left","reason":"Oslo is correct"}"#).with_usage(Usage {
            input_tokens: 18,
            output_tokens: 5,
            cached_tokens: 0,
        }),
        Turn::text(r#"{"winner":"right","reason":"Oslo is correct again"}"#),
        Turn::text(r#"{"winner":"tie","reason":"Both say Tokyo"}"#),
        Turn::text(r#"{"winner":"left","reason":"Prefer this presentation"}"#),
    ])
    .with_name("mock-judge");
    let report = plan(&first, &second)
        .unwrap()
        .judge("rubric-v1", &judge)
        .await;
    let rows = &report.judgments;
    assert_eq!(
        rows.iter()
            .map(|row| (row.case_id.as_str(), row.repeat))
            .collect::<Vec<_>>(),
        [("a-case", 0), ("a-case", 1), ("z-case", 0), ("z-case", 1)]
    );
    assert_eq!(rows[0].reply.as_ref().unwrap().model, "mock-judge");
    assert_eq!(rows[0].reply.as_ref().unwrap().usage.input_tokens, 18);
    assert_eq!(rows[0].rationale, "Oslo is correct");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(
            row.presentation.as_ref().unwrap().left,
            if matches!(index, 0 | 3) {
                "variant-one"
            } else {
                "variant-two"
            }
        );
    }
    assert_eq!(
        report.counts("variant-one"),
        Some(PairwiseCounts {
            wins: 3,
            losses: 0,
            ties: 1,
            unscored: 0
        })
    );
    assert_eq!(
        report.counts("variant-two"),
        Some(PairwiseCounts {
            wins: 0,
            losses: 3,
            ties: 1,
            unscored: 0
        })
    );
    assert_eq!(report.counts("unknown"), None);
    let requests = judge.requests();
    let payloads: Vec<Value> = requests
        .iter()
        .map(|request| serde_json::from_str(request.messages[1].content()).unwrap())
        .collect();
    assert_eq!(
        payloads[0],
        json!({"task":"Capital of Norway?","rubric":"Prefer Oslo.","left":"Oslo","right":"Bergen"})
    );
    assert_eq!(payloads[1]["right"], "Oslo");
    assert_eq!(payloads[2]["rubric"], "Prefer the correct capital.");

    let mut missing = serde_json::to_value(&report).unwrap();
    missing["plan"]["pairs"].as_array_mut().unwrap().remove(0);
    missing["judgments"].as_array_mut().unwrap().remove(0);
    assert!(serde_json::from_value::<PairwiseComparison>(missing).is_err());
    let saved = serde_json::to_string(&report).unwrap();
    let restored: PairwiseComparison = serde_json::from_str(&saved).unwrap();
    assert_eq!(restored, report);
    let replay_judge = MockModel::from_texts(std::iter::repeat_n(
        r#"{"winner":"tie","reason":"New judge"}"#,
        4,
    ));
    let replayed = restored.plan.judge("rubric-v2", &replay_judge).await;
    assert_eq!(replayed.judge_id, "rubric-v2");
    assert_eq!(replayed.counts("variant-one").unwrap().ties, 4);
    assert_eq!(replay_judge.requests(), requests);
    assert_eq!(first_model.call_count(), 4);
    assert_eq!(second_model.call_count(), 4);
}

#[tokio::test]
async fn reports_missing_and_incomplete_pairs_without_a_judge_call() {
    let data = dataset();
    let first = snapshot(
        &data,
        Arc::new(MockModel::from_texts(["Tokyo", "Oslo", "Tokyo", "Oslo"])),
        2,
    )
    .await;
    let mut second = snapshot(
        &data,
        Arc::new(MockModel::new([
            Turn::text("Partial").with_finish_reason(FinishReason::MaxTokens),
            Turn::text("Oslo"),
        ])),
        1,
    )
    .await;
    second.report.runs[0]
        .cases
        .retain(|case| case.name == "z-case");
    let judge = MockModel::new([]);
    let report = plan(&first, &second).unwrap().judge("unused", &judge).await;
    assert_eq!(judge.call_count(), 0);
    assert_eq!(report.counts("variant-one").unwrap().unscored, 4);
    assert!(
        report
            .judgments
            .iter()
            .all(|row| row.presentation.is_none() && row.reply.is_none())
    );
    assert_eq!(
        report.judgments[0].outcome,
        PairwiseOutcome::Unscored(UnscoredReason::MissingEvidence)
    );
    assert_eq!(
        report.judgments[2].outcome,
        PairwiseOutcome::Unscored(UnscoredReason::IncompleteEvidence)
    );
}

#[tokio::test]
async fn rejects_incompatible_definitions_and_ambiguous_evidence() {
    let data = dataset();
    let first = snapshot(&data, Arc::new(MockModel::from_texts(["Tokyo", "Oslo"])), 1).await;
    let mut second = first.clone();
    second.dataset.cases[0].rubric = Some("Different rubric".into());
    assert_eq!(plan(&first, &second), Err(PairwiseError::DatasetMismatch));
    second = first.clone();
    second.report.runs[0].cases[0].trajectory.task = "wrong task".into();
    assert!(matches!(
        plan(&first, &second),
        Err(PairwiseError::IncompatibleEvidence { .. })
    ));
    second = first.clone();
    let duplicate = second.report.runs[0].cases[0].clone();
    second.report.runs[0].cases.push(duplicate);
    assert!(matches!(
        plan(&first, &second),
        Err(PairwiseError::IncompatibleEvidence { .. })
    ));
    second = first.clone();
    second.dataset.cases[1].name = second.dataset.cases[0].name.clone();
    assert!(matches!(
        plan(&first, &second),
        Err(PairwiseError::InvalidCaseId { .. })
    ));
}

#[tokio::test]
async fn judge_failures_and_invalid_replies_are_unscored() {
    let data = dataset();
    let saved = snapshot(
        &data,
        Arc::new(MockModel::from_texts(std::iter::repeat_n("Answer", 8))),
        4,
    )
    .await;
    let judge = MockModel::new([
        Turn::text(r#"{"winner":"variant-one","reason":"Unknown label"}"#),
        Turn::text(r#"{"winner":"left","winner":"right","reason":"Duplicate key"}"#),
        Turn::text(r#"["tie","Positional array"]"#),
        Turn::text(r#"{"winner":"tie","reason":" "}"#),
        Turn::text(r#"{"winner":"tie","reason":"Partial"}"#)
            .with_finish_reason(FinishReason::MaxTokens),
        Turn::tool_calls(vec![ToolCall::new("x", "tool", json!({}))]),
        Turn::error(ModelError::Transport("offline".into())),
        Turn::text(r#"{"winner":"tie","reason":"Equivalent"}"#),
    ]);
    let report = plan(&saved, &saved).unwrap().judge("strict", &judge).await;
    for row in &report.judgments[..6] {
        assert_eq!(
            row.outcome,
            PairwiseOutcome::Unscored(UnscoredReason::InvalidVerdict)
        );
        assert!(row.reply.is_some());
    }
    assert_eq!(
        report.judgments[6].outcome,
        PairwiseOutcome::Unscored(UnscoredReason::JudgeError)
    );
    assert!(report.judgments[6].reply.is_none());
    assert_eq!(
        report.counts("variant-one"),
        Some(PairwiseCounts {
            wins: 0,
            losses: 0,
            ties: 1,
            unscored: 7
        })
    );
}

#[tokio::test]
async fn explicit_repeat_ids_align_reordered_runs_across_a_missing_middle_repeat() {
    let mut data = dataset();
    data.cases.truncate(1);
    let first = snapshot(
        &data,
        Arc::new(MockModel::from_texts(["first-0", "first-1", "first-2"])),
        3,
    )
    .await;
    let mut second = snapshot(
        &data,
        Arc::new(MockModel::from_texts(["second-0", "second-1", "second-2"])),
        3,
    )
    .await;
    second.report.runs.remove(1);
    second.report.runs.reverse();
    let make_plan = |ids| {
        PairwisePlan::from_snapshots(
            SavedVariant::new("first", &first),
            SavedVariant::new("second", &second).with_repeat_ids(ids),
            "Compare answers.",
            true,
        )
    };
    assert!(matches!(
        make_plan(&[2, 2]),
        Err(PairwiseError::IncompatibleEvidence { .. })
    ));
    assert!(matches!(
        make_plan(&[2]),
        Err(PairwiseError::IncompatibleEvidence { .. })
    ));
    let judge = MockModel::from_texts(std::iter::repeat_n(
        r#"{"winner":"tie","reason":"Equivalent"}"#,
        2,
    ));
    let comparison = make_plan(&[2, 0]).unwrap().judge("offline", &judge).await;
    assert_eq!(
        comparison
            .judgments
            .iter()
            .map(|row| row.repeat)
            .collect::<Vec<_>>(),
        [0, 1, 2]
    );
    assert_eq!(
        comparison.judgments[1].outcome,
        PairwiseOutcome::Unscored(UnscoredReason::MissingEvidence)
    );
    let requests = judge.requests();
    let last: Value = serde_json::from_str(requests[1].messages[1].content()).unwrap();
    assert_eq!(last["left"], "second-2");
    assert_eq!(last["right"], "first-2");
}

#[tokio::test]
async fn single_repeat_is_balanced_and_corrupt_replay_plans_are_rejected() {
    let data = dataset();
    let saved = snapshot(&data, Arc::new(MockModel::from_texts(["Tokyo", "Oslo"])), 1).await;
    let judge = MockModel::from_texts(std::iter::repeat_n(
        r#"{"winner":"tie","reason":"Equivalent"}"#,
        2,
    ));
    let comparison = plan(&saved, &saved).unwrap().judge("offline", &judge).await;
    assert_eq!(
        comparison.judgments[0].presentation.as_ref().unwrap().left,
        "variant-one"
    );
    assert_eq!(
        comparison.judgments[1].presentation.as_ref().unwrap().left,
        "variant-two"
    );

    let serialized = serde_json::to_value(comparison).unwrap();
    let mut corrupt = serialized.clone();
    corrupt["plan"]["second_variant"] = corrupt["plan"]["first_variant"].clone();
    assert!(serde_json::from_value::<PairwiseComparison>(corrupt).is_err());
    let mut corrupt = serialized.clone();
    corrupt["judgments"][0]["outcome"] = json!({"Winner":{"variant_id":"unknown"}});
    assert!(serde_json::from_value::<PairwiseComparison>(corrupt).is_err());
    let mut corrupt = serialized.clone();
    corrupt["judgments"][1] = corrupt["judgments"][0].clone();
    assert!(serde_json::from_value::<PairwiseComparison>(corrupt).is_err());
    let mut corrupt = serialized;
    corrupt["plan"]["pairs"][1] = corrupt["plan"]["pairs"][0].clone();
    assert!(serde_json::from_value::<PairwiseComparison>(corrupt).is_err());
}

#[tokio::test]
async fn an_unscored_case_does_not_consume_a_presentation_starting_side() {
    let mut data = dataset();
    data.cases.push(Case {
        name: "m-case".into(),
        task: "Capital of France?".into(),
        checks: vec![],
        rubric: None,
    });
    let first = snapshot(
        &data,
        Arc::new(MockModel::from_texts(std::iter::repeat_n("Answer", 6))),
        2,
    )
    .await;
    let mut second = first.clone();
    for run in &mut second.report.runs {
        run.cases.retain(|case| case.name != "m-case");
    }
    let judge = MockModel::from_texts(std::iter::repeat_n(
        r#"{"winner":"tie","reason":"Equivalent"}"#,
        4,
    ));
    let comparison = plan(&first, &second)
        .unwrap()
        .judge("offline", &judge)
        .await;
    for repeat in 0..2 {
        let left: Vec<_> = comparison
            .judgments
            .iter()
            .filter(|row| row.repeat == repeat)
            .filter_map(|row| row.presentation.as_ref().map(|order| order.left.as_str()))
            .collect();
        assert_eq!(left.len(), 2);
        assert_ne!(left[0], left[1]);
    }
}
