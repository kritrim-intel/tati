#![cfg(feature = "eval")]

use serde_json::json;
use std::{num::NonZeroUsize, sync::Arc};
use tati::{
    agent::Agent,
    eval::{
        Check, Dataset,
        import::{FieldMapping, ImportedDataset, Records, Source, import_dataset},
    },
    testing::{MockModel, Turn},
};

fn mapping() -> FieldMapping {
    FieldMapping {
        id: "id".into(),
        task: "prompt".into(),
        checks: Some("checks".into()),
        rubric: Some("rubric".into()),
        metadata: Some("meta".into()),
    }
}

#[tokio::test]
async fn imports_all_sources_and_runs_cases_in_order() {
    let mapping = mapping();
    let record = json!({"id":"stored", "prompt":"Stored?", "checks":[{"AnswerEquals":"four"}], "rubric":null, "meta":null});
    let source = |name, records| Source {
        name,
        records,
        mapping: &mapping,
    };
    let imported = import_dataset(
        "mixed",
        &[
            source(
                "json",
                Records::Json(include_str!("fixtures/eval_import/cases.json")),
            ),
            source(
                "jsonl",
                Records::JsonLines(include_str!("fixtures/eval_import/cases.jsonl")),
            ),
            source(
                "csv",
                Records::Csv(include_str!("fixtures/eval_import/cases.csv")),
            ),
            source("memory", Records::Memory(&[record])),
        ],
    )
    .unwrap();
    assert_eq!(imported.cases[0].case.rubric.as_deref(), Some("Be exact"));
    assert_eq!(imported.cases[0].metadata, Some(json!({"group":"a"})));
    assert_eq!(imported.cases[1].row, 2);
    assert_eq!(imported.cases[2].case.task, "Third, \"quoted\"\nline");
    assert_eq!(
        imported.cases[2].case.checks,
        vec![Check::AnswerEquals("three".into())]
    );
    assert_eq!(imported.cases[3].source, "memory");
    assert_eq!(imported.cases[3].metadata, Some(serde_json::Value::Null));
    let restored: ImportedDataset =
        serde_json::from_value(serde_json::to_value(&imported).unwrap()).unwrap();
    assert_eq!(restored, imported);

    let dataset = restored.to_dataset();
    let legacy: Dataset =
        serde_json::from_str(include_str!("fixtures/eval_import/legacy.json")).unwrap();
    assert_eq!(legacy, dataset);
    let agent = Agent::builder(
        "mock",
        Arc::new(MockModel::new([
            Turn::text("one"),
            Turn::text("two"),
            Turn::text("three"),
            Turn::text("four"),
        ])),
    )
    .instructions("Answer the question.")
    .build()
    .unwrap();
    let judge = Arc::new(MockModel::new([Turn::text(
        r#"{"pass":true,"reason":"Correct"}"#,
    )]));
    let report = dataset
        .run_repeated(&agent, Some(judge), NonZeroUsize::MIN)
        .await;
    assert_eq!(report.pass_rate(), Some(1.0));
}

#[test]
fn rejects_bad_rows_with_source_coordinates() {
    let mapping = mapping();
    for (records, row, detail) in [
        (Records::JsonLines("\n{"), 2, "EOF"),
        (
            Records::Json(r#"[{"id":"x"}]"#),
            1,
            "missing field \"prompt\"",
        ),
        (
            Records::Csv("id,prompt,checks,rubric,meta\nx,\"open"),
            2,
            "unterminated",
        ),
        (
            Records::Csv("id,prompt,checks,rubric,meta\nx,ok,[],\ny"),
            2,
            "expected 5",
        ),
    ] {
        let error = import_dataset(
            "bad",
            &[Source {
                name: "fixture",
                records,
                mapping: &mapping,
            }],
        )
        .unwrap_err();
        assert_eq!(error.source_name, "fixture");
        assert_eq!(error.row, row);
        assert!(error.message.contains(detail), "{error}");
    }
    let record = [json!({"id":"same", "prompt":"Hi", "checks":[], "rubric":null, "meta":{}})];
    let error = import_dataset(
        "dupe",
        &[
            Source {
                name: "first",
                records: Records::Memory(&record),
                mapping: &mapping,
            },
            Source {
                name: "second",
                records: Records::Memory(&record),
                mapping: &mapping,
            },
        ],
    )
    .unwrap_err();
    assert_eq!((error.source_name.as_str(), error.row), ("second", 1));
    assert!(error.message.contains("duplicate case ID"));
}

#[test]
fn csv_handles_blank_lines_bom_and_multiline_coordinates() {
    let mapping = mapping();
    let source = |records| Source {
        name: "fixture",
        records,
        mapping: &mapping,
    };
    let imported = import_dataset(
        "csv",
        &[source(Records::Csv(
            "\u{feff}id,prompt,checks,rubric,meta\r\n\r\nx,\"one\r\ntwo\",[],,null\r\n\r\n",
        ))],
    )
    .unwrap();
    assert_eq!(imported.cases[0].row, 3);
    assert_eq!(imported.cases[0].case.task, "one\r\ntwo");
    assert_eq!(imported.cases[0].metadata, Some(serde_json::Value::Null));
    for (input, line, detail) in [
        ("id,id\n", 1, "unique"),
        ("id,prompt\n", 1, "missing field"),
        (
            "id,prompt,checks,rubric,meta\nx,\"one\ntwo\"oops",
            3,
            "unexpected",
        ),
        ("id,prompt,checks,rubric,meta\nx,ok,,,{}", 2, "invalid JSON"),
        ("id,prompt,checks,rubric,meta\nx,ok,[],,", 2, "invalid JSON"),
        (
            "id,prompt,checks,rubric,meta\nx,ok,[],,{}\nx,ok,[],,{}",
            3,
            "duplicate case ID",
        ),
    ] {
        let error = import_dataset("bad", &[source(Records::Csv(input))]).unwrap_err();
        assert_eq!(error.row, line, "{error}");
        assert!(error.message.contains(detail), "{error}");
    }
    for records in [
        Records::Json("\u{feff}[]"),
        Records::JsonLines("\u{feff}\n"),
    ] {
        assert!(
            import_dataset("bom", &[source(records)])
                .unwrap()
                .cases
                .is_empty()
        );
    }
    assert!(import_dataset("broken array", &[source(Records::Json("["))]).is_err());
}
