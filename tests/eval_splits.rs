//! Dataset splitting: seeded holdout partitions and nested folds, grouping and
//! stratification over imported metadata, persistence as named eval sets, and a
//! held-out partition consumed by an evaluation run.

#![cfg(feature = "eval")]

use std::collections::{BTreeMap, HashSet};

use serde_json::{Value, json};
use tati::eval::{
    Check, Dataset,
    datasets::{DatasetBundle, EvalSet},
    import::{ImportedCase, ImportedDataset},
    splits::{Partition, SplitConfig, SplitError, SplitStrategy, holdout_split, kfold},
};

fn dataset_with_metadata(count: usize) -> ImportedDataset {
    let cases = (0..count)
        .map(|index| {
            let name = format!("case-{index:03}");
            let metadata = json!({
                "topic": if index % 2 == 0 { "math" } else { "code" },
                "group": format!("g{}", index % 4),
                "category": if index % 3 == 0 { "easy" } else { "hard" },
            });
            ImportedCase {
                case: tati::eval::Case {
                    name,
                    task: format!("task {index}"),
                    checks: vec![],
                    rubric: None,
                },
                metadata: Some(metadata),
                source: "test".into(),
                row: index + 1,
            }
        })
        .collect();
    ImportedDataset {
        name: "demo".into(),
        cases,
    }
}

fn ids(split: &tati::eval::splits::DatasetSplit, partition: Partition) -> HashSet<&str> {
    let ids = match partition {
        Partition::Train => &split.train,
        Partition::Validation => &split.validation,
        Partition::Test => &split.test,
    };
    ids.iter().map(String::as_str).collect()
}

#[test]
fn holdout_is_reproducible_independent_of_row_order() {
    let config = SplitConfig::train_test(7, 0.2);
    let dataset = dataset_with_metadata(40);
    let first = holdout_split(&dataset, &config).unwrap();
    let second = holdout_split(&dataset, &config).unwrap();
    assert_eq!(first, second);
    let mut reversed = dataset.clone();
    reversed.cases.reverse();
    let shuffled = holdout_split(&reversed, &config).unwrap();
    assert_eq!(
        ids(&first, Partition::Train),
        ids(&shuffled, Partition::Train)
    );
    assert_eq!(
        ids(&first, Partition::Test),
        ids(&shuffled, Partition::Test)
    );
    assert_eq!(first.train.len() + first.test.len(), 40);
    let train: HashSet<_> = first.train.iter().collect();
    assert!(first.test.iter().all(|id| !train.contains(id)));
    assert_eq!(first.actual_counts["Test"], first.test.len());
}

#[test]
fn three_way_holdout_covers_the_dataset() {
    let dataset = dataset_with_metadata(30);
    let config = SplitConfig {
        strategy: SplitStrategy::TrainValidationTest,
        ratios: Some(vec![0.6, 0.2, 0.2]),
        ..SplitConfig::default()
    };
    let split = holdout_split(&dataset, &config).unwrap();
    let mut seen = HashSet::new();
    for partition in [Partition::Train, Partition::Validation, Partition::Test] {
        let selection = split.eval_set(partition).unwrap();
        assert!(!selection.case_ids.is_empty());
        for id in selection.case_ids {
            assert!(seen.insert(id));
        }
    }
    assert_eq!(seen.len(), 30);
}

#[test]
fn stratified_holdout_balances_topics_and_grouping_never_leaks() {
    let mut config = SplitConfig::train_test(3, 0.3);
    config.stratify_by = vec!["topic".into()];
    let dataset = dataset_with_metadata(30);
    let split = holdout_split(&dataset, &config).unwrap();
    let test_topics: Vec<&str> = dataset
        .cases
        .iter()
        .filter(|record| split.test.contains(&record.case.name))
        .map(|record| {
            record
                .metadata
                .as_ref()
                .and_then(|m| m.get("topic"))
                .and_then(Value::as_str)
                .unwrap()
        })
        .collect();
    assert!(test_topics.contains(&"math") && test_topics.contains(&"code"));

    let mut grouped = SplitConfig::train_test(5, 0.3);
    grouped.group_by = Some("group".into());
    let split = holdout_split(&dataset, &grouped).unwrap();
    let train: HashSet<&str> = ids(&split, Partition::Train);
    let test: HashSet<&str> = ids(&split, Partition::Test);
    for group in ["g0", "g1", "g2", "g3"] {
        let group_cases: Vec<&str> = dataset
            .cases
            .iter()
            .filter(|record| {
                record
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get("group"))
                    .and_then(Value::as_str)
                    == Some(group)
            })
            .map(|record| record.case.name.as_str())
            .collect();
        assert!(
            group_cases.iter().all(|id| train.contains(id))
                || group_cases.iter().all(|id| test.contains(id)),
            "group {group} straddles the split"
        );
    }
}

#[test]
fn stratification_balances_joint_classes() {
    let mut dataset = dataset_with_metadata(120);
    for (index, record) in dataset.cases.iter_mut().enumerate() {
        record.metadata = Some(json!({"topic": index % 2, "difficulty": (index / 2) % 2}));
    }
    let baseline = SplitConfig::train_test(31, 0.2);
    let unstratified = holdout_split(&dataset, &baseline).unwrap();
    let config = SplitConfig {
        stratify_by: vec!["topic".into(), "difficulty".into()],
        ..baseline
    };
    let split = holdout_split(&dataset, &config).unwrap();
    let counts = |selection: &[String]| {
        let mut counts = [0; 4];
        for (index, record) in dataset.cases.iter().enumerate() {
            if selection.contains(&record.case.name) {
                counts[index % 4] += 1;
            }
        }
        counts
    };
    assert_eq!(counts(&split.test), [6; 4]);
    assert_ne!(counts(&unstratified.test), [6; 4]);
}

#[test]
fn folds_cover_every_case_once_and_keep_groups_intact() {
    let dataset = dataset_with_metadata(25);
    let config = SplitConfig {
        folds: 5,
        ..SplitConfig::default()
    };
    let folds = kfold(&dataset, &config).unwrap();
    assert_eq!(folds.len(), 5);
    let mut seen = HashSet::new();
    for fold in &folds {
        assert!(!fold.test.is_empty() && !fold.train.is_empty() && !fold.validation.is_empty());
        for id in &fold.test {
            assert!(
                seen.insert(id.as_str()),
                "case {id} appears in two test folds"
            );
        }
        let train: HashSet<&str> = fold.train.iter().map(String::as_str).collect();
        let validation: HashSet<&str> = fold.validation.iter().map(String::as_str).collect();
        let test: HashSet<&str> = fold.test.iter().map(String::as_str).collect();
        for id in dataset.cases.iter().map(|r| r.case.name.as_str()) {
            let count = usize::from(train.contains(id))
                + usize::from(validation.contains(id))
                + usize::from(test.contains(id));
            assert_eq!(
                count, 1,
                "case {id} appears in {count} partitions of fold {}",
                fold.index
            );
        }
    }
    assert_eq!(seen.len(), 25);

    let mut grouped = config.clone();
    grouped.group_by = Some("group".into());
    grouped.folds = 4; // four groups cannot fill five folds
    let folds = kfold(&dataset, &grouped).unwrap();
    let mut reversed = dataset.clone();
    reversed.cases.reverse();
    assert_eq!(folds, kfold(&reversed, &grouped).unwrap());
    for fold in folds {
        let partitions = [&fold.train, &fold.validation, &fold.test];
        let mut group_partition = BTreeMap::new();
        for record in &dataset.cases {
            let group = record.metadata.as_ref().unwrap()["group"].as_str().unwrap();
            let index = partitions
                .iter()
                .position(|ids| ids.contains(&record.case.name))
                .unwrap();
            if let Some(previous) = group_partition.insert(group, index) {
                assert_eq!(
                    previous, index,
                    "group {group} leaks across fold {}",
                    fold.index
                );
            }
        }
    }
}

#[test]
fn uneven_groups_leave_two_units_for_each_inner_split() {
    let mut dataset = dataset_with_metadata(103);
    for (index, record) in dataset.cases.iter_mut().enumerate() {
        record.metadata = Some(json!({"group": index.saturating_sub(99)}));
    }
    let config = SplitConfig {
        folds: 2,
        group_by: Some("group".into()),
        ..SplitConfig::default()
    };
    let folds = kfold(&dataset, &config).unwrap();
    assert_eq!(folds.len(), 2);
    assert_eq!(folds.iter().map(|fold| fold.test.len()).sum::<usize>(), 103);
    for fold in folds {
        assert!(!fold.train.is_empty() && !fold.validation.is_empty());
    }
    dataset.cases.pop();
    assert!(matches!(
        kfold(&dataset, &config),
        Err(SplitError::InsufficientUnits)
    ));
    assert_eq!(
        kfold(&dataset, &SplitConfig { folds: 3, ..config })
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn signed_zero_values_stay_in_one_group() {
    let mut dataset = dataset_with_metadata(2);
    dataset.cases[0].metadata = Some(json!({"group": {"value": -0.0}}));
    dataset.cases[1].metadata = Some(json!({"group": {"value": 0.0}}));
    let config = SplitConfig {
        group_by: Some("group".into()),
        ..SplitConfig::train_test(31, 0.5)
    };
    assert!(matches!(
        holdout_split(&dataset, &config),
        Err(SplitError::InsufficientUnits)
    ));
}

#[test]
fn impossible_requests_and_metadata_errors_are_rejected() {
    let dataset = dataset_with_metadata(4);
    assert!(matches!(
        holdout_split(&dataset, &SplitConfig::train_test(0, 0.0)),
        Err(SplitError::InvalidConfig(_))
    ));
    assert!(matches!(
        holdout_split(&dataset, &SplitConfig::train_test(0, 1.0)),
        Err(SplitError::InvalidConfig(_))
    ));
    let mut bad_ratios = SplitConfig::train_test(0, 0.5);
    bad_ratios.ratios = Some(vec![0.9, 0.4]);
    assert!(matches!(
        bad_ratios.resolved_ratios(),
        Err(SplitError::InvalidConfig(_))
    ));
    assert!(matches!(
        kfold(
            &dataset,
            &SplitConfig {
                folds: 1,
                ..SplitConfig::default()
            }
        ),
        Err(SplitError::InvalidConfig(_))
    ));
    let huge = SplitConfig {
        folds: usize::MAX,
        ..SplitConfig::default()
    };
    assert!(matches!(
        kfold(&dataset, &huge),
        Err(SplitError::InsufficientUnits)
    ));
    let one = dataset_with_metadata(1);
    assert!(matches!(
        kfold(&one, &SplitConfig::default()),
        Err(SplitError::InsufficientUnits)
    ));
    let mut strict = SplitConfig::train_test(0, 0.25);
    strict.strict_metadata = true;
    strict.stratify_by = vec!["absent".into()];
    assert!(matches!(
        holdout_split(&dataset, &strict),
        Err(SplitError::MissingMetadata(_))
    ));
    // Without strict mode, a missing key becomes its own stratum rather than an error.
    strict.strict_metadata = false;
    assert!(holdout_split(&dataset, &strict).is_ok());
    strict.fold_validation_ratio = f64::NAN;
    assert!(matches!(
        holdout_split(&dataset, &strict),
        Err(SplitError::InvalidConfig(_))
    ));
}

#[test]
fn eval_sets_persist_config_and_membership() {
    let config = SplitConfig::train_test(11, 0.25);
    let dataset = dataset_with_metadata(20);
    let split = holdout_split(&dataset, &config).unwrap();
    let test_set = split.eval_set(Partition::Test).unwrap();
    assert_eq!(test_set.case_ids, split.test);
    assert_eq!(test_set.selection.as_ref().unwrap()["config"]["seed"], 11);
    let mut bundle = DatasetBundle {
        dataset: dataset.clone(),
        sets: BTreeMap::new(),
    };
    bundle.sets.insert("held-out".into(), test_set);
    bundle.validate().unwrap();
    let saved = serde_json::to_vec(&bundle).unwrap();
    let bundle: DatasetBundle = serde_json::from_slice(&saved).unwrap();
    assert_eq!(bundle.sets["held-out"].case_ids, split.test);
    assert_eq!(
        bundle.sets["held-out"].selection.as_ref().unwrap()["config"]["seed"],
        11
    );
    let runnable: Dataset = bundle.eval_set("held-out").unwrap();
    assert_eq!(runnable.cases.len(), split.test.len());
    assert_eq!(runnable.name, "held-out");
    assert!(
        runnable
            .cases
            .iter()
            .all(|case| split.test.contains(&case.name))
    );

    let folds = kfold(&dataset, &config).unwrap();
    let fold_set: EvalSet = folds[0].eval_set(Partition::Test).unwrap();
    let mut bundle = bundle;
    bundle.sets.insert("fold-zero".into(), fold_set);
    let restored: DatasetBundle =
        serde_json::from_slice(&serde_json::to_vec(&bundle).unwrap()).unwrap();
    let restored = &restored.sets["fold-zero"];
    assert_eq!(restored.case_ids, folds[0].test);
    let selection = restored.selection.as_ref().unwrap();
    assert_eq!(selection["index"], 0);
    assert_eq!(selection["partition"], "Test");
    assert_eq!(
        serde_json::from_value::<SplitConfig>(selection["config"].clone()).unwrap(),
        config
    );
    let mut invalid = folds[0].clone();
    invalid.config.fold_validation_ratio = f64::NAN;
    assert!(matches!(
        invalid.eval_set(Partition::Test),
        Err(SplitError::InvalidConfig(_))
    ));
}

#[tokio::test]
async fn a_held_out_partition_runs_through_the_existing_runner() {
    use std::num::NonZeroUsize;
    use std::sync::Arc;
    use tati::agent::Agent;
    use tati::testing::{MockModel, Turn};

    let mut dataset = dataset_with_metadata(8);
    for record in &mut dataset.cases {
        record.case.checks = vec![Check::AnswerContains("answer".into())];
    }
    let config = SplitConfig::train_test(42, 0.25);
    let split = holdout_split(&dataset, &config).unwrap();
    let mut bundle = DatasetBundle {
        dataset,
        sets: BTreeMap::new(),
    };
    bundle
        .sets
        .insert("held-out".into(), split.eval_set(Partition::Test).unwrap());
    let held_out = bundle.eval_set("held-out").unwrap();
    let model = Arc::new(MockModel::new(
        (0..held_out.cases.len() * 2)
            .map(|_| Turn::text("answer"))
            .collect::<Vec<_>>(),
    ));
    let agent = Agent::builder("held-out", model)
        .instructions("Answer.")
        .build()
        .unwrap();
    let report = held_out
        .run_repeated(&agent, None, NonZeroUsize::new(2).unwrap())
        .await;
    assert_eq!(report.runs.len(), 2);
    assert_eq!(report.runs[0].cases.len(), held_out.cases.len());
    assert_eq!(report.pass_rate(), Some(1.0));
}
