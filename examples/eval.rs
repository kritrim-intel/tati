//! Offline evaluation example. Run with `cargo run --features eval --example eval`.
use std::{num::NonZeroUsize, sync::Arc};
use tati::{
    agent::Agent,
    eval::{
        Case, Check, Criterion, CriterionKind, Dataset, EvalSnapshotStore, SnapshotStore,
        Trajectory, evaluate_trajectory,
    },
    testing::{MockModel, Turn},
};

struct TempDirectory(std::path::PathBuf);

impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(MockModel::new([
        Turn::text("Paris"),
        Turn::text("Paris"),
        Turn::text("Paris"),
        Turn::text("Paris"),
    ]));
    let judge = Arc::new(MockModel::new([
        Turn::text(r#"{"pass":true,"reason":"Correct answer"}"#),
        Turn::text(r#"{"pass":true,"reason":"Correct answer"}"#),
        Turn::text(r#"{"pass":true,"reason":"Correct answer"}"#),
        Turn::text(r#"{"pass":true,"reason":"Correct answer"}"#),
    ]));
    let agent = Agent::builder("geography", model)
        .instructions("Answer questions.")
        .build()?;
    let dataset = Dataset {
        name: "geography".into(),
        cases: vec![Case {
            name: "capital".into(),
            task: "Capital of France?".into(),
            checks: vec![
                Check::AnswerEquals("Paris".into()),
                Check::MaxTotalTokens(1000),
            ],
            rubric: Some("Is the answer correct?".into()),
        }],
    };
    let json = serde_json::to_string(&dataset)?;
    let dataset: Dataset = serde_json::from_str(&json)?;
    let repeats = NonZeroUsize::new(2).ok_or("repeat count must be nonzero")?;
    let baseline = dataset
        .run_snapshot(&agent, Some(judge.clone()), repeats)
        .await;
    let candidate = dataset.run_snapshot(&agent, Some(judge), repeats).await;
    // Choose a directory for your own evaluations. These files contain trajectory data.
    let directory = std::env::temp_dir().join(format!(
        "tati-eval-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    std::fs::create_dir(&directory)?;
    let directory = TempDirectory(directory);
    let store = SnapshotStore::new(&directory.0);
    let store: &dyn EvalSnapshotStore = &store;
    store.save("baseline", &baseline).await?;
    store.save("candidate", &candidate).await?;
    println!("saved snapshots: {:?}", store.list().await?);
    #[cfg(feature = "eval-sqlite")]
    {
        let sqlite =
            tati::eval::SqliteSnapshotStore::open(directory.0.join("history.sqlite")).await?;
        let backend: &dyn EvalSnapshotStore = &sqlite;
        backend.save("baseline", &baseline).await?;
        println!("SQLite snapshots: {:?}", backend.list().await?);
    }
    let comparison = store
        .load("baseline")
        .await?
        .compare(&store.load("candidate").await?)?;
    println!("comparison: {}", serde_json::to_string_pretty(&comparison)?);
    let report = &candidate.report;
    println!("{}", serde_json::to_string_pretty(&report)?);
    println!("pass rate: {:?}", report.pass_rate());
    println!("first case pass rate: {:?}", report.case_pass_rate(0));
    let saved = serde_json::to_string(&report.runs[0].cases[0].trajectory)?;
    let trajectory: Trajectory = serde_json::from_str(&saved)?;
    let criteria = [Criterion {
        name: "answer mentions Paris".into(),
        kind: CriterionKind::Check(Check::AnswerContains("Paris".into())),
    }];
    let results = evaluate_trajectory(&trajectory, &criteria, None).await;
    println!("re-evaluation: {}", serde_json::to_string_pretty(&results)?);
    Ok(())
}
