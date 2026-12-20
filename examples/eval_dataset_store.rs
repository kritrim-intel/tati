//! Save a dataset and a named evaluation set, reload, and run offline.
use std::{num::NonZeroUsize, sync::Arc};

use tati::{
    agent::Agent,
    eval::{
        datasets::{DatasetBundle, EvalDatasetStore, EvalSet, JsonDatasetStore},
        import::{FieldMapping, Records, Source, import_dataset},
    },
    testing::{MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::args_os()
        .nth(1)
        .ok_or("supply a dataset directory")?;
    let mapping = FieldMapping {
        id: "id".into(),
        task: "task".into(),
        checks: Some("checks".into()),
        rubric: None,
        metadata: Some("labels".into()),
    };
    let dataset = import_dataset(
        "geography",
        &[Source {
            name: "geography.json",
            records: Records::Json(
                r#"[{"id":"fr","task":"Capital of France?","checks":[{"AnswerEquals":"Paris"}],"labels":{"country":"FR"}}]"#,
            ),
            mapping: &mapping,
        }],
    )?;
    let bundle = DatasetBundle {
        dataset,
        sets: [(
            "held-out".into(),
            EvalSet {
                case_ids: vec!["fr".into()],
                selection: None,
            },
        )]
        .into(),
    };
    let store = JsonDatasetStore::new(directory);
    store.save("geography", &bundle).await?;

    let held_out = store.load("geography").await?.eval_set("held-out")?;
    let agent = Agent::builder("geography", Arc::new(MockModel::new([Turn::text("Paris")])))
        .instructions("Answer the geography question.")
        .build()?;
    let report = held_out.run_repeated(&agent, None, NonZeroUsize::MIN).await;
    println!("Held-out pass rate: {:?}", report.pass_rate());
    Ok(())
}
