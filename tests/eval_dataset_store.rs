#![cfg(feature = "eval")]

use std::{num::NonZeroUsize, path::PathBuf, sync::Arc, time::SystemTime};

use serde_json::{Value, json};
use tati::{
    agent::Agent,
    eval::{
        EvalSnapshotStore, SnapshotStore,
        datasets::{DatasetBundle, DatasetStoreError, EvalDatasetStore, EvalSet, JsonDatasetStore},
        import::{FieldMapping, Records, Source, import_dataset},
    },
    testing::{MockModel, Turn},
};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("tati-dataset-{}-{nonce}", std::process::id()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn bundle() -> DatasetBundle {
    let mapping = FieldMapping {
        id: "id".into(),
        task: "task".into(),
        checks: Some("checks".into()),
        rubric: None,
        metadata: Some("meta".into()),
    };
    let mut dataset = import_dataset("fixture", &[Source {
        name: "records",
        records: Records::Json(r#"[
            {"id":"a","task":"A?","checks":[{"AnswerEquals":"A"}],"meta":{"nested":{"values":[true,7,"text",null]}}},
            {"id":"b","task":"B?","checks":[{"AnswerEquals":"B"}],"meta":null},
            {"id":"c","task":"C?","checks":[],"meta":"{\"looks\":\"like JSON\"}"},
            {"id":"d","task":"D?","checks":[],"meta":false}
        ]"#),
        mapping: &mapping,
    }]).unwrap();
    dataset.cases[3].metadata = None;
    DatasetBundle {
        dataset,
        sets: [(
            "held-out".into(),
            EvalSet {
                case_ids: vec!["b".into(), "a".into()],
                selection: Some(json!({"seed":7})),
            },
        )]
        .into(),
    }
}

async fn verify_store(store: &dyn EvalDatasetStore, bundle: &DatasetBundle) {
    assert!(matches!(
        store.load("missing").await,
        Err(DatasetStoreError::NotFound(_))
    ));
    assert!(matches!(
        store.load("../invalid").await,
        Err(DatasetStoreError::InvalidName(_))
    ));
    store.save("fixture", bundle).await.unwrap();
    let mut invalid = bundle.clone();
    invalid
        .sets
        .get_mut("held-out")
        .unwrap()
        .case_ids
        .push("missing".into());
    assert!(matches!(
        store.save("fixture", &invalid).await,
        Err(DatasetStoreError::UnknownCase { .. })
    ));
    invalid.sets.get_mut("held-out").unwrap().case_ids[2] = "b".into();
    assert!(matches!(
        store.save("fixture", &invalid).await,
        Err(DatasetStoreError::DuplicateSetCase { .. })
    ));
    invalid.dataset.cases.push(invalid.dataset.cases[0].clone());
    assert!(matches!(
        store.save("fixture", &invalid).await,
        Err(DatasetStoreError::DuplicateCaseId(_))
    ));
    let reloaded = store.load("fixture").await.unwrap();
    assert_eq!(&reloaded, bundle);
    let agent = Agent::builder(
        "offline",
        Arc::new(MockModel::new([Turn::text("B"), Turn::text("A")])),
    )
    .instructions("Answer the case.")
    .build()
    .unwrap();
    let report = reloaded
        .eval_set("held-out")
        .unwrap()
        .run_repeated(&agent, None, NonZeroUsize::MIN)
        .await;
    assert_eq!(report.pass_rate(), Some(1.0));
    let mut replacement = bundle.clone();
    replacement.dataset.cases[0].metadata = Some(json!({"changed": true}));
    replacement.sets.get_mut("held-out").unwrap().case_ids = vec!["a".into()];
    store.save("fixture", &replacement).await.unwrap();
    let mut deep = Value::Null;
    for _ in 0..140 {
        deep = Value::Array(vec![deep]);
    }
    let mut invalid = bundle.clone();
    invalid.dataset.cases[0].metadata = Some(deep);
    assert!(matches!(
        store.save("fixture", &invalid).await,
        Err(DatasetStoreError::Json(_))
    ));
    assert_eq!(store.load("fixture").await.unwrap(), replacement);
    store.save("fixture", bundle).await.unwrap();
}

async fn save_snapshot(store: &dyn EvalSnapshotStore, bundle: &DatasetBundle) {
    let agent = Agent::builder(
        "snapshot",
        Arc::new(MockModel::new([Turn::text("B"), Turn::text("A")])),
    )
    .instructions("Answer the case.")
    .build()
    .unwrap();
    let snapshot = bundle
        .eval_set("held-out")
        .unwrap()
        .run_snapshot(&agent, None, NonZeroUsize::MIN)
        .await;
    store.save("fixture", &snapshot).await.unwrap();
    assert_eq!(store.list().await.unwrap(), vec!["fixture"]);
    assert_eq!(store.load("fixture").await.unwrap(), snapshot);
}

#[tokio::test]
async fn json_store_round_trips_structured_metadata_and_named_sets() {
    let temp = TempDir::new();
    let bundle = bundle();
    verify_store(&JsonDatasetStore::new(&temp.0), &bundle).await;
    let snapshots = SnapshotStore::new(&temp.0);
    save_snapshot(&snapshots, &bundle).await;
    let bytes = std::fs::read(temp.0.join("fixture.dataset.json")).unwrap();
    let json: Value = serde_json::from_slice(&bytes).unwrap();
    let cases = json["dataset"]["cases"].as_array().unwrap();
    assert_eq!(cases[0]["metadata"]["nested"]["values"][1], 7);
    assert_eq!(cases[1].get("metadata"), Some(&Value::Null));
    assert_eq!(cases[2]["metadata"], r#"{"looks":"like JSON"}"#);
    assert!(cases[3].get("metadata").is_none());
    assert_eq!(
        JsonDatasetStore::new(&temp.0)
            .load("fixture")
            .await
            .unwrap(),
        bundle
    );
}

#[cfg(feature = "eval-sqlite")]
#[tokio::test]
async fn sqlite_store_persists_queryable_jsonb() {
    use tati::eval::{SqliteSnapshotStore, datasets::SqliteDatasetStore};
    let temp = TempDir::new();
    let path = temp.0.join("eval.sqlite");
    let bundle = bundle();
    verify_store(&SqliteDatasetStore::open(&path).await.unwrap(), &bundle).await;
    let snapshots = SqliteSnapshotStore::open(&path).await.unwrap();
    save_snapshot(&snapshots, &bundle).await;
    let reopened = SqliteDatasetStore::open(&path).await.unwrap();
    assert_eq!(reopened.load("fixture").await.unwrap(), bundle);
    let conn = rusqlite::Connection::open(path).unwrap();
    let row: (String, i64, String, Option<String>) = conn
        .query_row(
            "SELECT typeof(bundle),
            json_extract(bundle, '$.dataset.cases[0].metadata.nested.values[1]'),
            json_type(bundle, '$.dataset.cases[1].metadata'),
            json_type(bundle, '$.dataset.cases[3].metadata')
        FROM tati_eval_datasets WHERE name = ?1",
            ["fixture"],
            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
        )
        .unwrap();
    assert_eq!(row, ("blob".into(), 7, "null".into(), None));
}
