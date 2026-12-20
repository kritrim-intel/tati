//! Reproducible dataset splits and folds over stable case IDs.
//!
//! Hand-written port of AgentByte's `eval/splitting.py` allocation approach to
//! tati's imported datasets: each case (or, with grouping, each metadata group)
//! is one allocation unit; a seeded priority fixes a deterministic
//! ranking, and a size-plus-stratum deficit score assigns units to partitions.
//! Identical IDs, metadata, and settings produce identical membership even when
//! source row order changes. Grouping keeps every case sharing a group value in
//! one partition, so groups never leak across a holdout or a fold boundary.

use std::collections::{BTreeMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    datasets::EvalSet,
    import::{ImportedCase, ImportedDataset},
};

/// Which partitions a holdout split produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SplitStrategy {
    /// Train and test only.
    TrainTest,
    /// Train, validation, and test (nested development/held-out/validation use).
    TrainValidationTest,
}

/// A named partition of a holdout split or nested fold.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub enum Partition {
    /// Development side.
    Train,
    /// Model-selection side (nested validation).
    Validation,
    /// Held-out side.
    Test,
}

/// Holdout and nested-fold settings. Fields mirror AgentByte's `EvalSplitConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SplitConfig {
    /// Partition layout.
    pub strategy: SplitStrategy,
    /// Explicit ratios, one per partition (2 or 3 values summing to 1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ratios: Option<Vec<f64>>,
    /// Seed for the deterministic allocation priorities.
    pub seed: u64,
    /// Metadata keys whose joint classes are balanced across partitions.
    #[serde(default)]
    pub stratify_by: Vec<String>,
    /// Optional metadata key whose values never split across partitions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub group_by: Option<String>,
    /// Reject cases missing any required stratify/group metadata key.
    #[serde(default)]
    pub strict_metadata: bool,
    /// Number of nested folds.
    pub folds: usize,
    /// Validation share inside each nested training set.
    pub fold_validation_ratio: f64,
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self {
            strategy: SplitStrategy::TrainValidationTest,
            ratios: None,
            seed: 42,
            stratify_by: Vec::new(),
            group_by: None,
            strict_metadata: false,
            folds: 5,
            fold_validation_ratio: 0.15,
        }
    }
}

impl SplitConfig {
    /// A train/test holdout at one ratio, no stratification or grouping.
    pub fn train_test(seed: u64, test_ratio: f64) -> Self {
        Self {
            strategy: SplitStrategy::TrainTest,
            ratios: Some(vec![1.0 - test_ratio, test_ratio]),
            seed,
            ..Self::default()
        }
    }

    /// Ratios for the selected strategy, applying AgentByte's defaults.
    pub fn resolved_ratios(&self) -> Result<Vec<f64>, SplitError> {
        match (&self.strategy, &self.ratios) {
            (SplitStrategy::TrainTest, None) => Ok(vec![0.8, 0.2]),
            (SplitStrategy::TrainValidationTest, None) => Ok(vec![0.7, 0.15, 0.15]),
            (SplitStrategy::TrainTest, Some(ratios)) => {
                validate_ratios(ratios, 2)?;
                Ok(ratios.clone())
            }
            (SplitStrategy::TrainValidationTest, Some(ratios)) => {
                validate_ratios(ratios, 3)?;
                Ok(ratios.clone())
            }
        }
    }

    fn validate(&self) -> Result<(), SplitError> {
        let mut seen = HashSet::new();
        for field in &self.stratify_by {
            if field.trim().is_empty() {
                return Err(SplitError::InvalidConfig(
                    "stratify_by fields must not be blank".into(),
                ));
            }
            if !seen.insert(field) {
                return Err(SplitError::InvalidConfig(
                    "stratify_by fields must be unique".into(),
                ));
            }
        }
        if self
            .group_by
            .as_ref()
            .is_some_and(|field| field.trim().is_empty())
        {
            return Err(SplitError::InvalidConfig(
                "group_by must not be blank".into(),
            ));
        }
        self.resolved_ratios()?;
        if self.folds < 2 {
            return Err(SplitError::InvalidConfig(
                "fold count must be at least 2".into(),
            ));
        }
        if !self.fold_validation_ratio.is_finite()
            || self.fold_validation_ratio <= 0.0
            || self.fold_validation_ratio >= 1.0
        {
            return Err(SplitError::InvalidConfig(
                "fold_validation_ratio must be between 0 and 1 exclusive".into(),
            ));
        }
        Ok(())
    }
}

/// One holdout split: partition memberships and the configuration that made them.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetSplit {
    /// Train case IDs.
    pub train: Vec<String>,
    /// Validation case IDs (empty under `TrainTest`).
    pub validation: Vec<String>,
    /// Held-out case IDs.
    pub test: Vec<String>,
    /// Settings used.
    pub config: SplitConfig,
    /// Ratio requested per partition, by name.
    pub requested_ratios: BTreeMap<String, f64>,
    /// Actual case count per partition, by name.
    pub actual_counts: BTreeMap<String, usize>,
}

impl DatasetSplit {
    /// The IDs of one partition as a persistable evaluation set.
    pub fn eval_set(&self, partition: Partition) -> Result<EvalSet, SplitError> {
        self.config.validate()?;
        let ids = match partition {
            Partition::Train => self.train.clone(),
            Partition::Validation => self.validation.clone(),
            Partition::Test => self.test.clone(),
        };
        if ids.is_empty()
            && self.config.strategy == SplitStrategy::TrainTest
            && partition == Partition::Validation
        {
            return Err(SplitError::UnknownPartition(partition));
        }
        Ok(EvalSet {
            case_ids: ids,
            selection: Some(json!({
                "kind": "holdout",
                "partition": partition,
                "config": self.config,
            })),
        })
    }
}

/// One nested cross-validation fold: train/validation/test memberships.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetFold {
    /// Fold index.
    pub index: usize,
    /// Settings used to generate this fold.
    pub config: SplitConfig,
    /// Train case IDs.
    pub train: Vec<String>,
    /// Validation case IDs.
    pub validation: Vec<String>,
    /// Held-out case IDs.
    pub test: Vec<String>,
}

impl DatasetFold {
    /// The IDs of one partition of this fold as a persistable evaluation set.
    pub fn eval_set(&self, partition: Partition) -> Result<EvalSet, SplitError> {
        self.config.validate()?;
        let ids = match partition {
            Partition::Train => self.train.clone(),
            Partition::Validation => self.validation.clone(),
            Partition::Test => self.test.clone(),
        };
        Ok(EvalSet {
            case_ids: ids,
            selection: Some(json!({
                "kind": "fold",
                "index": self.index,
                "partition": partition,
                "config": self.config,
            })),
        })
    }
}

/// A split or fold request that cannot be satisfied.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum SplitError {
    /// Settings are inconsistent or out of range.
    #[error("invalid split configuration: {0}")]
    InvalidConfig(String),
    /// There is no data to split.
    #[error("dataset has no cases")]
    EmptyDataset,
    /// A case has a blank ID.
    #[error("case IDs must be nonempty")]
    EmptyCaseId,
    /// A case ID repeats.
    #[error("duplicate case ID: {0}")]
    DuplicateCaseId(String),
    /// Strict metadata validation failed.
    #[error("strict metadata validation failed: {0}")]
    MissingMetadata(String),
    /// Not enough independent records or groups for all partitions.
    #[error("not enough independent records or groups for all non-empty partitions")]
    InsufficientUnits,
    /// A partition name is not part of the selected layout.
    #[error("partition {0:?} is not part of the selected layout")]
    UnknownPartition(Partition),
}

/// One allocation unit: a case, or every case sharing a group value.
#[derive(Clone)]
struct Unit {
    identity: String,
    cases: Vec<String>,
    strata: BTreeMap<String, usize>,
}

// FNV-1a followed by an integer finalizer for stable non-security ordering.
fn priority(seed: u64, namespace: &str, identity: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in seed
        .to_le_bytes()
        .into_iter()
        .chain((namespace.len() as u64).to_le_bytes())
        .chain(namespace.bytes())
        .chain(identity.bytes())
    {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
    }
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(0x94d0_49bb_1331_11eb);
    hash ^ (hash >> 31)
}

fn validate_ratios(ratios: &[f64], expected: usize) -> Result<(), SplitError> {
    if ratios.len() != expected {
        return Err(SplitError::InvalidConfig(format!(
            "expected exactly {expected} ratios, got {}",
            ratios.len()
        )));
    }
    if ratios.iter().any(|r| !r.is_finite() || *r <= 0.0) {
        return Err(SplitError::InvalidConfig(
            "ratios must contain finite values greater than zero".into(),
        ));
    }
    if (ratios.iter().sum::<f64>() - 1.0).abs() > 1e-9 {
        return Err(SplitError::InvalidConfig("ratios must sum to 1.0".into()));
    }
    Ok(())
}

/// Canonical string for a stratum value: JSON, so joint keys never collide.
fn canonical(mut value: Value) -> String {
    normalize_signed_zero(&mut value);
    value.sort_all_objects();
    value.to_string()
}

fn normalize_signed_zero(value: &mut Value) {
    match value {
        Value::Number(number) if number.is_f64() && number.as_f64() == Some(0.0) => {
            *value = json!(0.0);
        }
        Value::Array(values) => values.iter_mut().for_each(normalize_signed_zero),
        Value::Object(values) => values.values_mut().for_each(normalize_signed_zero),
        _ => {}
    }
}

fn stratum_of(case: &ImportedCase, fields: &[String]) -> String {
    if fields.is_empty() {
        return "__all__".into();
    }
    let values: Vec<Value> = fields
        .iter()
        .map(|field| {
            case.metadata
                .as_ref()
                .and_then(|m| m.get(field))
                .map_or_else(|| json!([]), |value| json!([value]))
        })
        .collect();
    canonical(Value::Array(values))
}

fn group_identity(case: &ImportedCase, group_by: Option<&str>) -> String {
    match group_by.and_then(|field| case.metadata.as_ref().and_then(|m| m.get(field))) {
        Some(value) => format!("group:{}", canonical(value.clone())),
        None => format!("record:{}", case.case.name),
    }
}

fn validate_cases(dataset: &ImportedDataset, config: &SplitConfig) -> Result<(), SplitError> {
    if dataset.cases.is_empty() {
        return Err(SplitError::EmptyDataset);
    }
    let mut ids = HashSet::new();
    for record in &dataset.cases {
        let id = record.case.name.as_str();
        if id.trim().is_empty() {
            return Err(SplitError::EmptyCaseId);
        }
        if !ids.insert(id) {
            return Err(SplitError::DuplicateCaseId(id.into()));
        }
    }
    if config.strict_metadata {
        let mut missing = Vec::new();
        for field in config.stratify_by.iter().chain(config.group_by.iter()) {
            for record in &dataset.cases {
                let present = record
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get(field))
                    .is_some();
                if !present {
                    missing.push(format!("{field:?} missing from {:?}", record.case.name));
                }
            }
        }
        if !missing.is_empty() {
            return Err(SplitError::MissingMetadata(missing.join("; ")));
        }
    }
    Ok(())
}

/// Build allocation units, sorting each unit's cases by ID (AgentByte behavior).
fn build_units(dataset: &ImportedDataset, config: &SplitConfig) -> Vec<Unit> {
    let mut grouped: BTreeMap<String, Vec<&ImportedCase>> = BTreeMap::new();
    for record in &dataset.cases {
        grouped
            .entry(group_identity(record, config.group_by.as_deref()))
            .or_default()
            .push(record);
    }
    grouped
        .into_iter()
        .map(|(identity, mut members)| {
            members.sort_by(|a, b| a.case.name.cmp(&b.case.name));
            let mut strata: BTreeMap<String, usize> = BTreeMap::new();
            for member in &members {
                *strata
                    .entry(stratum_of(member, &config.stratify_by))
                    .or_default() += 1;
            }
            Unit {
                identity,
                cases: members.iter().map(|m| m.case.name.clone()).collect(),
                strata,
            }
        })
        .collect()
}

/// One partition allocation: units largest first, deficit (size + stratum)
/// scored, seeded tie-breakers. Port of AgentByte's `_allocate`.
fn allocate(
    units: Vec<Unit>,
    ratios: &[f64],
    seed: u64,
    namespace: &str,
    max_units_per_partition: usize,
) -> Result<Vec<Vec<Unit>>, SplitError> {
    if units.len() < ratios.len()
        || units.len() > ratios.len().saturating_mul(max_units_per_partition)
    {
        return Err(SplitError::InsufficientUnits);
    }
    let total_tasks: usize = units.iter().map(|u| u.cases.len()).sum();
    let mut total_strata: BTreeMap<String, usize> = BTreeMap::new();
    for unit in &units {
        for (key, count) in &unit.strata {
            *total_strata.entry(key.clone()).or_default() += count;
        }
    }
    let target_sizes: Vec<f64> = ratios.iter().map(|r| r * total_tasks as f64).collect();
    let mut ordered = units;
    ordered.sort_by_cached_key(|unit| {
        (
            std::cmp::Reverse(unit.cases.len()),
            priority(seed, namespace, &unit.identity),
        )
    });

    let mut partitions: Vec<Vec<Unit>> = vec![Vec::new(); ratios.len()];
    let mut sizes = vec![0usize; ratios.len()];
    let mut strata: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); ratios.len()];
    let total_units = ordered.len();
    for (position, unit) in ordered.into_iter().enumerate() {
        let empty: Vec<usize> = (0..partitions.len())
            .filter(|p| partitions[*p].is_empty())
            .collect();
        let remaining = total_units - position;
        let mut best: Option<(usize, f64, u64)> = None;
        for (candidate, partition) in partitions.iter().enumerate() {
            if partition.len() == max_units_per_partition
                || (empty.len() == remaining && !partition.is_empty())
            {
                continue;
            }
            let size_deficit = (target_sizes[candidate] - sizes[candidate] as f64)
                / target_sizes[candidate].max(1.0);
            let stratum_deficit = unit
                .strata
                .keys()
                .map(|key| {
                    let target = ratios[candidate] * total_strata[key] as f64;
                    let actual = strata[candidate].get(key).copied().unwrap_or(0) as f64;
                    (target - actual) / target.max(1.0)
                })
                .sum::<f64>()
                / unit.strata.len() as f64;
            let score = size_deficit + stratum_deficit;
            let tie = priority(
                seed,
                &format!("{namespace}:partition:{candidate}"),
                &unit.identity,
            );
            let better = match &best {
                None => true,
                Some((_, best_score, best_tie)) => {
                    score > *best_score || (score == *best_score && tie > *best_tie)
                }
            };
            if better {
                best = Some((candidate, score, tie));
            }
        }
        let selected = best.ok_or(SplitError::InsufficientUnits)?.0;
        sizes[selected] += unit.cases.len();
        for (key, count) in &unit.strata {
            *strata[selected].entry(key.clone()).or_default() += count;
        }
        partitions[selected].push(unit);
    }
    Ok(partitions)
}

/// Flatten units into IDs ordered by a seeded priority over the case name.
fn flatten(units: &[Unit], seed: u64, namespace: &str) -> Vec<String> {
    let mut scored: Vec<(String, u64)> = Vec::new();
    for unit in units {
        for id in &unit.cases {
            scored.push((id.clone(), priority(seed, namespace, id)));
        }
    }
    scored.sort_by_key(|entry| entry.1);
    scored.into_iter().map(|(id, _)| id).collect()
}

/// Split into holdout partitions per `config`.
pub fn holdout_split(
    dataset: &ImportedDataset,
    config: &SplitConfig,
) -> Result<DatasetSplit, SplitError> {
    config.validate()?;
    validate_cases(dataset, config)?;
    let ratios = config.resolved_ratios()?;
    let units = build_units(dataset, config);
    let allocated = allocate(units, &ratios, config.seed, "holdout", usize::MAX)?;
    let layouts: &[Partition] = match config.strategy {
        SplitStrategy::TrainTest => &[Partition::Train, Partition::Test],
        SplitStrategy::TrainValidationTest => {
            &[Partition::Train, Partition::Validation, Partition::Test]
        }
    };
    let mut per_partition: BTreeMap<Partition, Vec<String>> = BTreeMap::new();
    for (partition, group) in layouts.iter().zip(allocated.iter()) {
        let ids = flatten(group, config.seed, &format!("holdout:{partition:?}"));
        per_partition.insert(*partition, ids);
    }
    let mut requested_ratios = BTreeMap::new();
    for (partition, ratio) in layouts.iter().zip(ratios.iter()) {
        requested_ratios.insert(format!("{partition:?}"), *ratio);
    }
    let mut actual_counts = BTreeMap::new();
    for (partition, ids) in &per_partition {
        actual_counts.insert(format!("{partition:?}"), ids.len());
    }
    Ok(DatasetSplit {
        train: per_partition.remove(&Partition::Train).unwrap_or_default(),
        validation: per_partition
            .remove(&Partition::Validation)
            .unwrap_or_default(),
        test: per_partition.remove(&Partition::Test).unwrap_or_default(),
        config: config.clone(),
        requested_ratios,
        actual_counts,
    })
}

/// Nested cross-validation: outer folds are held-out test sets; each fold's
/// training units are re-allocated into train and validation.
pub fn kfold(
    dataset: &ImportedDataset,
    config: &SplitConfig,
) -> Result<Vec<DatasetFold>, SplitError> {
    config.validate()?;
    validate_cases(dataset, config)?;
    let units = build_units(dataset, config);
    if units.len() < 3 || config.folds > units.len() {
        return Err(SplitError::InsufficientUnits);
    }
    // Every held-out fold must leave at least two units for the inner split.
    let max_test_units = units.len() - 2;
    let outer = allocate(
        units,
        &vec![1.0 / config.folds as f64; config.folds],
        config.seed,
        "outer-folds",
        max_test_units,
    )?;
    let mut folds = Vec::with_capacity(config.folds);
    for (index, test_units) in outer.iter().enumerate() {
        let training: Vec<Unit> = outer
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .flat_map(|(_, units)| units.iter().cloned())
            .collect();
        let inner = allocate(
            training,
            &[
                1.0 - config.fold_validation_ratio,
                config.fold_validation_ratio,
            ],
            config.seed,
            &format!("inner-fold:{index}"),
            usize::MAX,
        )?;
        folds.push(DatasetFold {
            index,
            config: config.clone(),
            train: flatten(&inner[0], config.seed, &format!("fold:{index}:train")),
            validation: flatten(&inner[1], config.seed, &format!("fold:{index}:validation")),
            test: flatten(test_units, config.seed, &format!("fold:{index}:test")),
        });
    }
    Ok(folds)
}
