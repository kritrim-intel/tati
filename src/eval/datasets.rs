//! Persistence for imported datasets and named selections of their cases.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    path::{Path, PathBuf},
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    Dataset, SnapshotStoreError,
    history::{read_file, valid_name, write_file},
    import::{ImportedCase, ImportedDataset, present_metadata},
};

#[cfg(feature = "eval-sqlite")]
mod sqlite;
#[cfg(feature = "eval-sqlite")]
pub use sqlite::SqliteDatasetStore;

/// An ordered set of case IDs from one dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvalSet {
    /// Case IDs in evaluation order.
    pub case_ids: Vec<String>,
    /// Optional JSON configuration used to select the cases.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present_metadata"
    )]
    pub selection: Option<Value>,
}

/// One dataset and its named evaluation sets, persisted together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DatasetBundle {
    /// Complete imported dataset, including case metadata and provenance.
    pub dataset: ImportedDataset,
    /// Evaluations of named subsets of the dataset.
    #[serde(default)]
    pub sets: BTreeMap<String, EvalSet>,
}

impl DatasetBundle {
    /// Check that all IDs and set names are valid before saving or running the bundle.
    pub fn validate(&self) -> Result<(), DatasetStoreError> {
        self.validated_case_index().map(|_| ())
    }

    fn validated_case_index(&self) -> Result<HashMap<&str, &ImportedCase>, DatasetStoreError> {
        let cases = self.case_index()?;
        for (name, selection) in &self.sets {
            if name.trim().is_empty() {
                return Err(DatasetStoreError::EmptySetName);
            }
            let mut ids = HashSet::new();
            for id in &selection.case_ids {
                if !cases.contains_key(id.as_str()) {
                    return Err(DatasetStoreError::UnknownCase {
                        set: name.clone(),
                        case: id.clone(),
                    });
                }
                if !ids.insert(id.as_str()) {
                    return Err(DatasetStoreError::DuplicateSetCase {
                        set: name.clone(),
                        case: id.clone(),
                    });
                }
            }
        }
        Ok(cases)
    }

    /// Build a runnable dataset in the order of the specified evaluation set.
    pub fn eval_set(&self, name: &str) -> Result<Dataset, DatasetStoreError> {
        let cases = self.validated_case_index()?;
        let selection = self
            .sets
            .get(name)
            .ok_or_else(|| DatasetStoreError::UnknownSet(name.into()))?;
        let selected = selection
            .case_ids
            .iter()
            .map(|id| {
                cases
                    .get(id.as_str())
                    .map(|record| record.case.clone())
                    .ok_or_else(|| DatasetStoreError::UnknownCase {
                        set: name.into(),
                        case: id.clone(),
                    })
            })
            .collect::<Result<_, _>>()?;
        Ok(Dataset {
            name: name.into(),
            cases: selected,
        })
    }

    fn case_index(&self) -> Result<HashMap<&str, &ImportedCase>, DatasetStoreError> {
        let mut cases = HashMap::with_capacity(self.dataset.cases.len());
        for record in &self.dataset.cases {
            let id = record.case.name.as_str();
            if id.trim().is_empty() {
                return Err(DatasetStoreError::EmptyCaseId);
            }
            if cases.insert(id, record).is_some() {
                return Err(DatasetStoreError::DuplicateCaseId(id.into()));
            }
        }
        Ok(cases)
    }
}

/// A dataset definition, selection, or storage operation failed.
#[derive(Debug, thiserror::Error)]
pub enum DatasetStoreError {
    /// A bundle storage name uses invalid characters or length.
    #[error("invalid dataset bundle name: {0}")]
    InvalidName(String),
    /// The bundle does not exist in this store.
    #[error("dataset bundle not found: {0}")]
    NotFound(String),
    /// A case has an empty ID.
    #[error("dataset case IDs must be nonempty")]
    EmptyCaseId,
    /// Multiple cases use the same ID.
    #[error("duplicate dataset case ID: {0}")]
    DuplicateCaseId(String),
    /// An evaluation set has an empty name.
    #[error("evaluation set names must be nonempty")]
    EmptySetName,
    /// An evaluation set contains a case ID absent from its dataset.
    #[error("evaluation set {set:?} refers to unknown case ID {case:?}")]
    UnknownCase { set: String, case: String },
    /// A case ID appears more than once in an evaluation set.
    #[error("evaluation set {set:?} repeats case ID {case:?}")]
    DuplicateSetCase { set: String, case: String },
    /// The requested evaluation set does not exist.
    #[error("unknown evaluation set: {0}")]
    UnknownSet(String),
    /// The bundle cannot be encoded or decoded.
    #[error("invalid dataset bundle JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// A storage or backend operation failed.
    #[error("dataset storage I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// The storage worker failed.
    #[error("dataset storage worker failed: {0}")]
    Worker(#[from] tokio::task::JoinError),
}

/// Pluggable storage for named bundles. Saving replaces a bundle atomically.
/// Storage names contain 1–128 ASCII letters, digits, underscores or hyphens.
#[async_trait::async_trait]
pub trait EvalDatasetStore: Send + Sync {
    /// Validate and save the complete bundle under a storage name.
    async fn save(&self, name: &str, bundle: &DatasetBundle) -> Result<(), DatasetStoreError>;
    /// Load and validate a complete bundle by storage name.
    async fn load(&self, name: &str) -> Result<DatasetBundle, DatasetStoreError>;
}

/// Stores one portable JSON file per bundle in a caller-owned directory.
/// File replacement uses atomic rename without syncing to disk.
#[derive(Debug, Clone)]
pub struct JsonDatasetStore {
    directory: PathBuf,
}

impl JsonDatasetStore {
    /// Construct a store. The directory is created on save.
    pub fn new(directory: impl AsRef<Path>) -> Self {
        Self {
            directory: directory.as_ref().to_owned(),
        }
    }

    fn path(&self, name: &str) -> Result<PathBuf, DatasetStoreError> {
        check_name(name)?;
        Ok(self.directory.join(format!("{name}.dataset.json")))
    }
}

#[async_trait::async_trait]
impl EvalDatasetStore for JsonDatasetStore {
    async fn save(&self, name: &str, bundle: &DatasetBundle) -> Result<(), DatasetStoreError> {
        let path = self.path(name)?;
        let name = name.to_owned();
        let bundle = bundle.clone();
        tokio::task::spawn_blocking(move || {
            let data = encode(&bundle)?;
            write_file(&path, name, data.as_bytes()).map_err(file_error)
        })
        .await?
    }

    async fn load(&self, name: &str) -> Result<DatasetBundle, DatasetStoreError> {
        let path = self.path(name)?;
        let name = name.to_owned();
        tokio::task::spawn_blocking(move || {
            let data = read_file(&path, name).map_err(file_error)?;
            decode(&data)
        })
        .await?
    }
}

fn file_error(error: SnapshotStoreError) -> DatasetStoreError {
    match error {
        SnapshotStoreError::NotFound(name) => DatasetStoreError::NotFound(name),
        SnapshotStoreError::Io(error) => DatasetStoreError::Io(error),
        SnapshotStoreError::NotRegular(name) => std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!("dataset bundle is not a regular file: {name}"),
        )
        .into(),
        error => std::io::Error::other(error).into(),
    }
}

fn check_name(name: &str) -> Result<(), DatasetStoreError> {
    if valid_name(name) {
        Ok(())
    } else {
        Err(DatasetStoreError::InvalidName(name.into()))
    }
}

fn encode(bundle: &DatasetBundle) -> Result<String, DatasetStoreError> {
    bundle.validate()?;
    let encoded = serde_json::to_string(bundle)?;
    // Reject data the same backend could not decode before replacing an entry.
    decode(encoded.as_bytes())?;
    Ok(encoded)
}

fn decode(data: &[u8]) -> Result<DatasetBundle, DatasetStoreError> {
    let bundle: DatasetBundle = serde_json::from_slice(data)?;
    bundle.validate()?;
    Ok(bundle)
}
