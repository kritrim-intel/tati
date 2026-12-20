//! Import labeled records, then run them offline with a mock model.
use std::{num::NonZeroUsize, sync::Arc};
use tati::{
    agent::Agent,
    eval::import::{FieldMapping, Records, Source, import_dataset},
    testing::{MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mapping = FieldMapping {
        id: "id".into(),
        task: "question".into(),
        checks: Some("checks".into()),
        rubric: None,
        metadata: Some("labels".into()),
    };
    let imported = import_dataset(
        "geography",
        &[Source {
            name: "geography.jsonl",
            records: Records::JsonLines(
                r#"{"id":"fr-capital","question":"Capital of France?","checks":[{"AnswerEquals":"Paris"}],"labels":{"country":"FR"}}"#,
            ),
            mapping: &mapping,
        }],
    )?;
    let agent = Agent::builder("geography", Arc::new(MockModel::new([Turn::text("Paris")])))
        .instructions("Answer the question.")
        .build()?;
    let report = imported
        .to_dataset()
        .run_repeated(&agent, None, NonZeroUsize::MIN)
        .await;
    println!("Passed: {:?}", report.pass_rate());
    Ok(())
}
