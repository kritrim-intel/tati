//! Map labeled local records into evaluation cases with stable IDs and provenance.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::{Case, Dataset};

/// Top-level source fields used to construct each case.
#[derive(Debug, Clone)]
pub struct FieldMapping {
    /// Field containing the unique string ID.
    pub id: String,
    /// Field containing the task string.
    pub task: String,
    /// Optional field containing a serialized list of TaTi checks.
    pub checks: Option<String>,
    /// Optional field containing a rubric string or null.
    pub rubric: Option<String>,
    /// Optional field containing metadata.
    pub metadata: Option<String>,
}

/// A named input using one mapping for all its records.
pub struct Source<'a> {
    /// Name retained as provenance and used in errors. Compared verbatim.
    pub name: &'a str,
    /// Input records.
    pub records: Records<'a>,
    /// Field mapping for this source.
    pub mapping: &'a FieldMapping,
}

/// Supported local input representations.
pub enum Records<'a> {
    /// JSON array of records.
    Json(&'a str),
    /// One JSON record per nonblank line.
    JsonLines(&'a str),
    /// Header-based CSV with JSON cells for checks and metadata.
    Csv(&'a str),
    /// Records supplied by the application.
    Memory(&'a [Value]),
}

/// An imported case with its original label and source coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportedCase {
    /// Case whose name is the stable input ID.
    pub case: Case,
    /// Metadata retained from the record when mapped.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "present_metadata"
    )]
    pub metadata: Option<Value>,
    /// Named input source.
    pub source: String,
    /// One-based record position, or physical line for JSON Lines and CSV.
    pub row: usize,
}

// A present null value is metadata too; only an omitted field means no mapping.
pub(super) fn present_metadata<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Value>, D::Error> {
    Value::deserialize(deserializer).map(Some)
}

/// Serializable imported data, including metadata and provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImportedDataset {
    /// Name of the evaluation dataset.
    pub name: String,
    /// Imported cases in source and record order.
    pub cases: Vec<ImportedCase>,
}

impl ImportedDataset {
    /// Project the imported cases into the existing evaluation runner.
    pub fn to_dataset(&self) -> Dataset {
        Dataset {
            name: self.name.clone(),
            cases: self
                .cases
                .iter()
                .map(|record| record.case.clone())
                .collect(),
        }
    }
}

/// A source or record that could not be imported.
#[derive(Debug, thiserror::Error)]
#[error("{source_name}, row {row}: {message}")]
pub struct ImportError {
    /// Name of the failing source.
    pub source_name: String,
    /// One-based record position or physical line, as appropriate to the source.
    pub row: usize,
    /// Reason the source or record was rejected.
    pub message: String,
}

/// Import all sources in order. An invalid record rejects the entire import.
pub fn import_dataset(
    name: impl Into<String>,
    sources: &[Source<'_>],
) -> Result<ImportedDataset, ImportError> {
    let mut cases = Vec::new();
    let mut ids = HashSet::new();
    let mut names = HashSet::new();
    for source in sources {
        let error = |row, message| ImportError {
            source_name: source.name.to_owned(),
            row,
            message,
        };
        if source.name.trim().is_empty() || !names.insert(source.name) {
            return Err(error(1, "source names must be nonempty and unique".into()));
        }
        let csv = matches!(source.records, Records::Csv(_));
        for (row, value) in read_records(source).map_err(|(row, message)| error(row, message))? {
            let record = value
                .as_object()
                .ok_or_else(|| error(row, "expected a record object".into()))?;
            let mapping = source.mapping;
            let field = |key: &str| {
                record
                    .get(key)
                    .ok_or_else(|| error(row, format!("missing field {key:?}")))
            };
            let string = |key: &str| {
                field(key)?
                    .as_str()
                    .filter(|value| !value.trim().is_empty())
                    .map(str::to_owned)
                    .ok_or_else(|| error(row, format!("field {key:?} must be a nonempty string")))
            };
            let structured = |key: &str| {
                let value = field(key)?;
                if csv {
                    let cell = value.as_str().unwrap_or_default();
                    serde_json::from_str(cell)
                        .map_err(|err| error(row, format!("invalid JSON in field {key:?}: {err}")))
                } else {
                    Ok(value.clone())
                }
            };
            let id = string(&mapping.id)?;
            if !ids.insert(id.clone()) {
                return Err(error(row, format!("duplicate case ID {id:?}")));
            }
            let task = string(&mapping.task)?;
            let checks = mapping
                .checks
                .as_deref()
                .map(|key| {
                    serde_json::from_value(structured(key)?).map_err(|err| {
                        error(row, format!("invalid checks in field {key:?}: {err}"))
                    })
                })
                .transpose()?
                .unwrap_or_default();
            let rubric = mapping
                .rubric
                .as_deref()
                .map(|key| match field(key)? {
                    Value::Null => Ok(None),
                    Value::String(value) if csv && value.is_empty() => Ok(None),
                    Value::String(value) => Ok(Some(value.clone())),
                    _ => Err(error(
                        row,
                        format!("field {key:?} must be a string or null"),
                    )),
                })
                .transpose()?
                .flatten();
            let metadata = mapping.metadata.as_deref().map(structured).transpose()?;
            cases.push(ImportedCase {
                case: Case {
                    name: id,
                    task,
                    checks,
                    rubric,
                },
                metadata,
                source: source.name.to_owned(),
                row,
            });
        }
    }
    Ok(ImportedDataset {
        name: name.into(),
        cases,
    })
}

fn read_records(source: &Source<'_>) -> Result<Vec<(usize, Value)>, (usize, String)> {
    match source.records {
        Records::Json(input) => {
            let values: Vec<Value> = serde_json::from_str(without_bom(input))
                .map_err(|err| (err.line().max(1), err.to_string()))?;
            Ok(values
                .into_iter()
                .zip(1..)
                .map(|(value, row)| (row, value))
                .collect())
        }
        Records::JsonLines(input) => without_bom(input)
            .lines()
            .zip(1..)
            .filter(|(line, _)| !line.trim().is_empty())
            .map(|(line, row)| {
                serde_json::from_str(line)
                    .map(|value| (row, value))
                    .map_err(|err| (row, err.to_string()))
            })
            .collect(),
        Records::Csv(input) => csv_records(input, source.mapping),
        Records::Memory(records) => Ok((1..).zip(records.iter().cloned()).collect()),
    }
}

fn without_bom(input: &str) -> &str {
    input.strip_prefix('\u{feff}').unwrap_or(input)
}

fn csv_records(
    input: &str,
    mapping: &FieldMapping,
) -> Result<Vec<(usize, Value)>, (usize, String)> {
    let mut rows = parse_csv(without_bom(input))?.into_iter();
    let (header_line, headers) = rows.next().ok_or((1, "missing CSV header".into()))?;
    let mut columns = HashMap::new();
    for (index, header) in headers.iter().enumerate() {
        if header.is_empty() || columns.insert(header.as_str(), index).is_some() {
            return Err((
                header_line,
                "CSV headers must be nonempty and unique".into(),
            ));
        }
    }
    for key in [
        Some(&mapping.id),
        Some(&mapping.task),
        mapping.checks.as_ref(),
        mapping.rubric.as_ref(),
        mapping.metadata.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        if !columns.contains_key(key.as_str()) {
            return Err((header_line, format!("missing field {key:?}")));
        }
    }
    rows.map(|(line, cells)| {
        if cells.len() != headers.len() {
            return Err((
                line,
                format!(
                    "expected {} CSV columns, got {}",
                    headers.len(),
                    cells.len()
                ),
            ));
        }
        let record: Map<String, Value> = headers
            .iter()
            .cloned()
            .zip(cells.into_iter().map(Value::String))
            .collect();
        Ok((line, Value::Object(record)))
    })
    .collect()
}

#[derive(Clone, Copy)]
enum CellState {
    Start,
    Plain,
    Quoted,
    Closed,
}

type CsvRow = (usize, Vec<String>);

fn parse_csv(input: &str) -> Result<Vec<CsvRow>, (usize, String)> {
    use CellState::{Closed, Plain, Quoted, Start};

    let mut rows = Vec::new();
    let mut cells = Vec::new();
    let mut cell = String::new();
    let mut state = Start;
    let mut line = 1;
    let mut row = 1;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match (state, ch) {
            (Start, '"') => state = Quoted,
            (Quoted, '"') if chars.next_if_eq(&'"').is_some() => cell.push('"'),
            (Quoted, '"') => state = Closed,
            (Quoted, '\r') => {
                cell.push(ch);
                if chars.next_if_eq(&'\n').is_some() {
                    cell.push('\n');
                }
                line += 1;
            }
            (Quoted, '\n') => {
                cell.push(ch);
                line += 1;
            }
            (Quoted, _) => cell.push(ch),
            (_, ',') => {
                cells.push(std::mem::take(&mut cell));
                state = Start;
            }
            (_, '\n' | '\r') => {
                if ch == '\r' {
                    chars.next_if_eq(&'\n');
                }
                if !matches!(state, Start) || !cells.is_empty() {
                    cells.push(std::mem::take(&mut cell));
                    rows.push((row, std::mem::take(&mut cells)));
                }
                line += 1;
                row = line;
                state = Start;
            }
            (Closed, _) | (Plain, '"') => {
                return Err((line, "unexpected text or quote in CSV cell".into()));
            }
            (Start | Plain, _) => {
                cell.push(ch);
                state = Plain;
            }
        }
    }
    if matches!(state, Quoted) {
        return Err((line, "unterminated quoted CSV cell".into()));
    }
    if !matches!(state, Start) || !cells.is_empty() {
        cells.push(cell);
        rows.push((row, cells));
    }
    Ok(rows)
}
