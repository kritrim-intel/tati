//! Persistence for the executor's durable operation boundaries.

use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use super::journal::{Journal, Operation, RecoveryAction};
use super::{SessionError, SessionId, SessionRunClaim, SessionStore};
use crate::{message::ToolCall, model::ChatResponse, runtime::Context, tool::ToolOutput};

/// How to proceed when a tool's external effect is uncertain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolRecovery {
    /// Dispatch the same operation again with its original operation ID.
    Retry,
    /// Supply an error result without dispatching the tool.
    Fail(String),
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Paused {
    pub context: Context,
    pub model: Option<usize>,
    pub answers: Option<Vec<(String, serde_json::Value)>>,
    #[serde(default)]
    pub usage: crate::message::Usage,
    #[serde(default)]
    pub iterations: usize,
    #[serde(default)]
    pub summary: crate::runtime::RunSummary,
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Completed {
    pub context: Option<Context>,
    pub commit_revision: Option<u64>,
    pub message: Option<crate::message::Message>,
    pub usage: crate::message::Usage,
    pub iterations: usize,
    #[serde(default)]
    pub summary: crate::runtime::RunSummary,
}

impl From<&crate::runtime::AgentResponse> for Completed {
    fn from(response: &crate::runtime::AgentResponse) -> Self {
        Self {
            context: Some(response.context.clone()),
            commit_revision: None,
            message: response.message.clone(),
            usage: response.usage,
            iterations: response.iterations,
            summary: response.summary.clone(),
        }
    }
}

impl Completed {
    pub fn response(&self, current: &Context) -> crate::runtime::AgentResponse {
        crate::runtime::AgentResponse {
            context: self.context.clone().unwrap_or_else(|| current.clone()),
            message: self.message.clone(),
            usage: self.usage,
            iterations: self.iterations,
            finish_reason: crate::model::FinishReason::EndTurn,
            error: None,
            summary: self.summary.clone(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub(crate) struct Record {
    pub task: String,
    pub agent: String,
    pub base: u64,
    pub initial: Context,
    pub journal: Journal,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub accounting_id: Option<String>,
    pub paused: Option<Paused>,
    pub completed: Option<Completed>,
    #[serde(default)]
    pub cancelled: bool,
    #[serde(default)]
    pub tool_state: BTreeMap<usize, serde_json::Map<String, serde_json::Value>>,
}

pub(crate) type Handle = Arc<Mutex<Durable>>;

pub(crate) struct Durable {
    pub record: Record,
    pub revision: u64,
    store: Arc<dyn SessionStore>,
    session: SessionId,
    run: SessionId,
    decisions: BTreeMap<String, ToolRecovery>,
    pub model: Option<usize>,
    pub failure: Option<SessionError>,
    _claim: Box<dyn SessionRunClaim>,
}

pub(crate) enum ToolRecord {
    Fresh,
    Retry(usize),
    Complete {
        output: ToolOutput,
        stop: bool,
        submitted: bool,
    },
}

impl Durable {
    pub async fn open(
        store: Arc<dyn SessionStore>,
        session: SessionId,
        run: SessionId,
        initial: Record,
        decisions: BTreeMap<String, ToolRecovery>,
    ) -> Result<Handle, SessionError> {
        let claim = store.claim_run(&session, &run).await?;
        let actual = match store.load(&session).await {
            Ok(saved) => saved.revision,
            Err(SessionError::NotFound(_)) => 0,
            Err(error) => return Err(error),
        };
        if actual != initial.base {
            return Err(SessionError::StaleRevision {
                id: session.to_string(),
                expected: initial.base,
                actual,
            });
        }

        let (record, revision) = match store.load_run(&session, &run).await {
            Ok(saved) => {
                let record: Record =
                    serde_json::from_value(saved.data).map_err(|error| SessionError::Corrupt {
                        id: run.to_string(),
                        reason: error.to_string(),
                    })?;
                if record.task != initial.task
                    || record.agent != initial.agent
                    || (record.base != initial.base
                        && !record.completed.as_ref().is_some_and(|completed| {
                            completed.commit_revision == Some(initial.base)
                                || (record.base.checked_add(1) == Some(initial.base)
                                    && completed.context.as_ref() == Some(&initial.initial))
                        }))
                {
                    return Err(SessionError::Refused {
                        id: run.to_string(),
                        reason: "task, agent, or session revision changed",
                    });
                }
                (record, saved.revision)
            }
            Err(SessionError::NotFound(_)) => {
                if initial.initial.pause.is_some() {
                    return Err(SessionError::Refused {
                        id: session.to_string(),
                        reason: "answer the existing session pause before starting a durable run",
                    });
                }
                (initial, 0)
            }

            Err(error) => return Err(error),
        };
        if record.cancelled {
            return Err(SessionError::Refused {
                id: run.to_string(),
                reason: "the durable run was cancelled",
            });
        }
        record
            .journal
            .validate(&session, &run)
            .map_err(|error| SessionError::Corrupt {
                id: run.to_string(),
                reason: format!("{error:?}"),
            })?;
        let mut this = Self {
            record,
            revision,
            store,
            session,
            run,
            decisions,
            model: None,
            failure: None,
            _claim: claim,
        };
        if revision == 0 {
            this.save().await?;
        }
        Ok(Arc::new(Mutex::new(this)))
    }

    pub async fn save(&mut self) -> Result<(), SessionError> {
        let value = serde_json::to_value(&self.record).map_err(|error| self.corrupt(error))?;
        self.revision = self
            .store
            .save_run(&self.session, &self.run, &value, self.revision)
            .await?;
        Ok(())
    }

    pub async fn finalize(
        &mut self,
        revision: u64,
        keep_journal: bool,
    ) -> Result<(), SessionError> {
        if let Some(completed) = &mut self.record.completed {
            if completed.commit_revision == Some(revision)
                && (keep_journal || completed.context.is_none())
            {
                return Ok(());
            }
            completed.commit_revision = Some(revision);
            if !keep_journal {
                completed.context = None;
                self.record.initial = Context::new();
                self.record.journal = Journal::new(&self.session, &self.run);
                self.record.tool_state.clear();
            }
            self.save().await?;
        }
        Ok(())
    }

    fn corrupt(&self, error: impl std::fmt::Debug) -> SessionError {
        SessionError::Corrupt {
            id: self.run.to_string(),
            reason: format!("{error:?}"),
        }
    }

    pub fn replay_model(&mut self) -> Option<(ChatResponse, Option<Context>)> {
        let (index, reply, context) = self.record.journal.next_model(self.model)?;
        self.model = Some(index);
        Some((reply.clone(), context.cloned()))
    }

    pub async fn model_completed(
        &mut self,
        reply: ChatResponse,
        calls: Vec<ToolCall>,
        context: Context,
    ) -> Result<(), SessionError> {
        let sequence = self.record.journal.next_sequence();
        self.record
            .journal
            .save_model(sequence, reply, Some(calls), Some(context))
            .map_err(|error| self.corrupt(error))?;
        self.model = Some(sequence);
        self.save().await
    }

    pub async fn tool(&mut self, call: &ToolCall) -> Result<ToolRecord, SessionError> {
        let model = self
            .model
            .ok_or_else(|| self.corrupt("missing model operation"))?;
        match self.record.journal.tool(model, call) {
            None => Ok(ToolRecord::Fresh),
            Some((
                _,
                Operation::ToolCompleted {
                    output,
                    stop,
                    submitted,
                    ..
                },
            )) => Ok(ToolRecord::Complete {
                output: output.clone(),
                stop: *stop,
                submitted: *submitted,
            }),
            Some((sequence, Operation::ToolStarted { waiting: true, .. })) => {
                Ok(ToolRecord::Retry(sequence))
            }
            Some((sequence, Operation::ToolStarted { .. })) => {
                let operation = self.record.journal.operation_id(sequence);
                match self.decisions.remove(&operation) {
                    Some(ToolRecovery::Retry) => {
                        self.record
                            .journal
                            .recover_tool(sequence, RecoveryAction::Retry)
                            .map_err(|error| self.corrupt(error))?;
                        Ok(ToolRecord::Retry(sequence))
                    }
                    Some(ToolRecovery::Fail(message)) => {
                        self.record
                            .journal
                            .recover_tool(sequence, RecoveryAction::Fail(message.clone()))
                            .map_err(|error| self.corrupt(error))?;
                        self.save().await?;
                        Ok(ToolRecord::Complete {
                            output: ToolOutput::error(message),
                            stop: false,
                            submitted: false,
                        })
                    }
                    None => Err(SessionError::RecoveryRequired { operation }),
                }
            }
            Some(_) => Err(self.corrupt("invalid tool operation")),
        }
    }

    pub fn mark_waiting(&mut self, context: &Context) -> Result<(), SessionError> {
        let Some((pause, model)) = context.pause.as_ref().zip(self.model) else {
            return Ok(());
        };
        for (call, state) in pause.message.tool_calls().iter().zip(&pause.calls) {
            if state.waiting.is_empty() || state.result.is_some() {
                continue;
            }
            if let Some((sequence, Operation::ToolStarted { .. })) =
                self.record.journal.tool(model, call)
            {
                self.record
                    .journal
                    .set_waiting(sequence, true)
                    .map_err(|error| self.corrupt(error))?;
            }
        }
        Ok(())
    }

    pub async fn restart_tool(&mut self, sequence: usize) -> Result<(), SessionError> {
        self.record
            .journal
            .set_waiting(sequence, false)
            .map_err(|error| self.corrupt(error))?;
        self.save().await
    }

    pub async fn record_unstarted_result(
        &mut self,
        call: &ToolCall,
        output: ToolOutput,
        stop: bool,
    ) -> Result<(), SessionError> {
        let sequence = self.record.journal.next_sequence();
        self.record
            .journal
            .tool_started(sequence, call.clone())
            .map_err(|error| self.corrupt(error))?;
        self.complete_tool(sequence, output, stop, false).await
    }

    pub async fn start_tool(&mut self, call: &ToolCall) -> Result<usize, SessionError> {
        let sequence = self.record.journal.next_sequence();
        self.record
            .journal
            .tool_started(sequence, call.clone())
            .map_err(|error| self.corrupt(error))?;
        self.save().await?;
        Ok(sequence)
    }

    pub fn state(&self) -> Option<&serde_json::Map<String, serde_json::Value>> {
        self.model
            .and_then(|model| self.record.tool_state.get(&model))
    }

    pub fn record_state(&mut self, state: serde_json::Map<String, serde_json::Value>) {
        if let Some(model) = self.model {
            self.record.tool_state.insert(model, state);
        }
    }

    pub async fn complete_tool(
        &mut self,
        sequence: usize,
        output: ToolOutput,
        stop: bool,
        submitted: bool,
    ) -> Result<(), SessionError> {
        self.record
            .journal
            .tool_completed(sequence, output, stop, submitted)
            .map_err(|error| self.corrupt(error))?;
        self.save().await
    }

    pub fn operation_id(&self, sequence: usize) -> String {
        self.record.journal.operation_id(sequence)
    }
}
