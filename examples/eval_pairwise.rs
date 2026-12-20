//! Judge two saved evaluation snapshots with blinded labels.
use std::{num::NonZeroUsize, sync::Arc};

use tati::{
    agent::Agent,
    eval::{
        Case, Dataset, EvaluationSnapshot,
        pairwise::{PairwiseComparison, PairwisePlan, SavedVariant},
    },
    testing::MockModel,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = Dataset {
        name: "geography".into(),
        cases: vec![Case {
            name: "norway-capital".into(),
            task: "What is the capital of Norway?".into(),
            checks: vec![],
            rubric: None,
        }],
    };
    let baseline = Agent::builder("baseline", Arc::new(MockModel::from_texts(["Bergen"])))
        .instructions("Answer the question.")
        .build()?;
    let candidate = Agent::builder("candidate", Arc::new(MockModel::from_texts(["Oslo"])))
        .instructions("Answer the question.")
        .build()?;
    let first = dataset
        .run_snapshot(&baseline, None, NonZeroUsize::MIN)
        .await;
    let second = dataset
        .run_snapshot(&candidate, None, NonZeroUsize::MIN)
        .await;
    let saved_first: EvaluationSnapshot = serde_json::from_slice(&serde_json::to_vec(&first)?)?;
    let saved_second: EvaluationSnapshot = serde_json::from_slice(&serde_json::to_vec(&second)?)?;

    let plan = PairwisePlan::from_snapshots(
        SavedVariant::new("baseline", &saved_first),
        SavedVariant::new("candidate", &saved_second),
        "Prefer the correct capital.",
        true,
    )?;
    let judge = MockModel::from_texts([r#"{"winner":"right","reason":"Oslo is the capital."}"#]);
    let comparison = plan.judge("offline-geography-judge", &judge).await;
    let saved = serde_json::to_string(&comparison)?;
    let reloaded: PairwiseComparison = serde_json::from_str(&saved)?;
    println!("Candidate: {:?}", reloaded.counts("candidate"));
    Ok(())
}
