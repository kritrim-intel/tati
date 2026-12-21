//! Requests raised by workflow steps and validated under the run's checkpoint claim.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::tool::validate_answer;

use super::schema::check_enforceable;
use super::{CheckpointError, CheckpointStatus};

/// A named, versioned human question from a workflow step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Request {
    /// Stable identifier to use when submitting an answer.
    pub id: String,
    /// Application-defined name within the step.
    pub name: String,
    /// Application-defined version of the question.
    pub version: String,
    /// Context to show the person answering.
    pub reason: Value,
    /// Derived JSON schema the answer must satisfy.
    pub schema: Value,
}

/// Answers for the current workflow pause. Entries preserve duplicates so the runner can reject
/// ambiguous submissions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Answers(Vec<(String, Value)>);

impl FromIterator<(String, Value)> for Answers {
    fn from_iter<T: IntoIterator<Item = (String, Value)>>(iter: T) -> Self {
        Self(iter.into_iter().collect())
    }
}

/// Persisted workflow questions and accepted answers for the current node.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnswerState {
    pub(super) pending: Vec<Request>,
    pub(super) accepted: BTreeMap<String, AcceptedAnswer>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct AcceptedAnswer {
    pub(super) schema: Value,
    pub(super) value: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub(super) reason: Value,
}

impl AnswerState {
    pub(super) fn is_empty(&self) -> bool {
        self.pending.is_empty() && self.accepted.is_empty()
    }

    pub(super) fn validate(&self, status: CheckpointStatus) -> Result<(), CheckpointError> {
        if (!self.pending.is_empty() && status != CheckpointStatus::Paused)
            || (!self.accepted.is_empty()
                && matches!(
                    status,
                    CheckpointStatus::Ready | CheckpointStatus::Completed
                ))
        {
            return Err(CheckpointError::Corrupt(
                "invalid workflow answer state".into(),
            ));
        }
        let mut ids = BTreeSet::new();
        for request in &self.pending {
            if !ids.insert(&request.id) || self.accepted.contains_key(&request.id) {
                return Err(CheckpointError::Corrupt(
                    "duplicate workflow request ID".into(),
                ));
            }
            check_enforceable(&request.schema).map_err(CheckpointError::Corrupt)?;
        }
        for answer in self.accepted.values() {
            check_enforceable(&answer.schema).map_err(CheckpointError::Corrupt)?;
            validate_answer(&answer.schema, &answer.value)
                .map_err(|error| CheckpointError::Corrupt(error.to_string()))?;
        }
        Ok(())
    }

    pub(super) fn accept(&mut self, answers: Answers) -> Result<(), CheckpointError> {
        let invalid = CheckpointError::InvalidAnswers;
        if self.pending.is_empty() {
            return Err(invalid("the run has no pending workflow requests".into()));
        }
        let mut accepted = BTreeMap::new();
        for (id, value) in answers.0 {
            let request = self
                .pending
                .iter()
                .find(|request| request.id == id)
                .ok_or_else(|| invalid(format!("unknown or already answered request `{id}`")))?;
            if accepted.contains_key(&id) {
                return Err(invalid(format!("duplicate answer for `{id}`")));
            }
            validate_answer(&request.schema, &value)
                .map_err(|error| invalid(format!("answer for `{id}`: {error}")))?;
            accepted.insert(
                id,
                AcceptedAnswer {
                    schema: request.schema.clone(),
                    value,
                    reason: request.reason.clone(),
                },
            );
        }
        if accepted.len() != self.pending.len() {
            return Err(invalid("every pending request must have an answer".into()));
        }
        self.accepted.extend(accepted);
        self.pending.clear();
        Ok(())
    }
}
