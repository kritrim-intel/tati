//! Save a grouped holdout selection for later evaluation.
use serde_json::json;
use tati::eval::{
    datasets::{DatasetBundle, EvalDatasetStore, JsonDatasetStore},
    import::{FieldMapping, Records, Source, import_dataset},
    splits::{Partition, SplitConfig, holdout_split},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let directory = std::env::args_os()
        .nth(1)
        .ok_or("supply a dataset directory")?;
    let records = [
        json!({"id":"fr-capital","task":"Capital of France?","meta":{"country":"FR"}}),
        json!({"id":"fr-region","task":"What region contains Paris?","meta":{"country":"FR"}}),
        json!({"id":"jp-capital","task":"Capital of Japan?","meta":{"country":"JP"}}),
        json!({"id":"jp-region","task":"What region contains Tokyo?","meta":{"country":"JP"}}),
    ];
    let dataset = import_dataset(
        "geography",
        &[Source {
            name: "geography",
            records: Records::Memory(&records),
            mapping: &FieldMapping {
                id: "id".into(),
                task: "task".into(),
                checks: None,
                rubric: None,
                metadata: Some("meta".into()),
            },
        }],
    )?;
    let config = SplitConfig {
        group_by: Some("country".into()),
        strict_metadata: true,
        ..SplitConfig::train_test(7, 0.5)
    };
    let split = holdout_split(&dataset, &config)?;
    let bundle = DatasetBundle {
        dataset,
        sets: [
            ("train".into(), split.eval_set(Partition::Train)?),
            ("held-out".into(), split.eval_set(Partition::Test)?),
        ]
        .into(),
    };
    let store = JsonDatasetStore::new(directory);
    store.save("geography", &bundle).await?;
    let held_out = store.load("geography").await?.eval_set("held-out")?;
    println!(
        "Held out: {:?}",
        held_out
            .cases
            .iter()
            .map(|case| &case.name)
            .collect::<Vec<_>>()
    );
    Ok(())
}
