//! Compare two local configurations on the same held-out cases.
use std::{num::NonZeroUsize, sync::Arc};

use serde_json::json;
use tati::{
    agent::Agent,
    eval::{
        Check,
        benchmark::{
            BenchmarkPairwise, BenchmarkPlan, BenchmarkRegistry, BenchmarkResult,
            BenchmarkSelection, BenchmarkVariant,
        },
        conversation::{ConversationCase, ConversationTurn},
        datasets::DatasetBundle,
        import::{FieldMapping, Records, Source, import_dataset},
        splits::{Partition, SplitConfig, holdout_split},
    },
    testing::MockModel,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let records = [
        json!({"id":"dev-one","task":"Capital of Norway?","checks":[{"AnswerEquals":"Oslo"}],"label":{"group":"dev"}}),
        json!({"id":"dev-two","task":"Capital of France?","checks":[{"AnswerEquals":"Paris"}],"label":{"group":"dev"}}),
        json!({"id":"test-one","task":"Capital of Japan?","checks":[{"AnswerEquals":"Tokyo"}],"label":{"group":"test"}}),
        json!({"id":"test-two","task":"Capital of Italy?","checks":[{"AnswerEquals":"Rome"}],"label":{"group":"test"}}),
    ];
    let dataset = import_dataset(
        "geography",
        &[Source {
            name: "local-geography",
            records: Records::Memory(&records),
            mapping: &FieldMapping {
                id: "id".into(),
                task: "task".into(),
                checks: Some("checks".into()),
                rubric: None,
                metadata: Some("label".into()),
            },
        }],
    )?;
    let split = holdout_split(
        &dataset,
        &SplitConfig {
            group_by: Some("group".into()),
            ..SplitConfig::train_test(7, 0.5)
        },
    )?;
    let recall_id = split.test[1].clone();
    let bundle = DatasetBundle {
        dataset,
        sets: [("held-out".into(), split.eval_set(Partition::Test)?)].into(),
    };
    let selection = BenchmarkSelection::from_eval_set(
        &bundle,
        "held-out",
        vec![ConversationCase {
            name: recall_id,
            turns: vec![
                ConversationTurn {
                    task: "My city is Oslo.".into(),
                    checks: vec![],
                },
                ConversationTurn {
                    task: "Which city did I tell you?".into(),
                    checks: vec![Check::AnswerEquals("Oslo".into())],
                },
            ],
            rubric: None,
        }],
    )?;
    let correct_capital = match &selection.cases[0] {
        tati::eval::benchmark::BenchmarkCase::Single(case) => match &case.checks[0] {
            Check::AnswerEquals(value) => value.clone(),
            _ => return Err("expected a reference answer".into()),
        },
        _ => return Err("expected a single-turn case".into()),
    };
    let plan = BenchmarkPlan {
        name: "held-out-geography".into(),
        selection,
        variants: [
            BenchmarkVariant {
                id: "baseline".into(),
                factory: "baseline-mock".into(),
            },
            BenchmarkVariant {
                id: "candidate".into(),
                factory: "candidate-mock".into(),
            },
        ]
        .into(),
        repeats: NonZeroUsize::MIN,
        max_concurrent: NonZeroUsize::MIN,
        judge: None,
        pairwise: Some(BenchmarkPairwise {
            judge: "mock-judge".into(),
            fallback_rubric: "Prefer the correct capital.".into(),
        }),
    };
    let plan: BenchmarkPlan = serde_json::from_slice(&serde_json::to_vec(&plan)?)?;
    let mut registry = BenchmarkRegistry::default();
    registry.register_variant("baseline-mock", "baseline-v1", || {
        Agent::builder(
            "baseline",
            Arc::new(MockModel::from_texts(["Unknown", "Noted", "Unknown"])),
        )
        .instructions("Answer from the conversation.")
        .build()
        .map_err(|error| error.to_string())
    })?;
    registry.register_variant("candidate-mock", "candidate-v1", move || {
        Agent::builder(
            "candidate",
            Arc::new(MockModel::from_texts([
                correct_capital.as_str(),
                "Noted",
                "Oslo",
            ])),
        )
        .instructions("Answer from the conversation.")
        .build()
        .map_err(|error| error.to_string())
    })?;
    registry.register_judge("mock-judge", || {
        Ok(Arc::new(MockModel::from_texts([
            r#"{"winner":"right","reason":"The candidate gave the correct capital."}"#,
        ])))
    })?;
    let result = registry.run(&plan).await?;
    let restored: BenchmarkResult = serde_json::from_slice(&serde_json::to_vec(&result)?)?;
    println!(
        "Baseline: {:?}; candidate: {:?}",
        restored.counts("baseline"),
        restored.counts("candidate")
    );
    println!(
        "Single-turn comparison: {:?}",
        restored.compare("baseline", "candidate")?.overall
    );
    Ok(())
}
