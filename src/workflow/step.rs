//! The [`Step`] trait and function steps.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;
use schemars::{JsonSchema, generate::SchemaSettings};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::agent::{AgentEvent, HookError};
use crate::error::ModelError;
use crate::model::FinishReason;
use crate::output::OutputError;
use crate::tool::{UsageSink, ValidationError};

use super::schema::check_enforceable;

/// Durable node identity and checkpoint answers for this attempt.
#[derive(Clone)]
pub(crate) struct DurableStep {
    pub(super) run: super::RunId,
    pub(super) attempt: u64,
    pub(super) key: String,
    pub(super) workflow_version: Arc<str>,
    pub(super) answers: Arc<super::answer::AnswerState>,
}

/// Receives [`WorkflowEvent`]s. Set with `WorkflowBuilder::observer`.
pub(crate) type Observer = Arc<dyn Fn(&WorkflowEvent) + Send + Sync>;

/// What a workflow reports while it runs, tagged with where it happened.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct WorkflowEvent {
    /// Name of the workflow.
    pub workflow: String,
    /// Name of the step the event belongs to.
    pub step: String,
    /// Run ID for resumable execution. Use an opaque application ID for correlation.
    pub run_id: Option<super::RunId>,
    /// Current attempt in a resumable execution.
    pub attempt: Option<u64>,
    /// What happened.
    pub kind: WorkflowEventKind,
}

/// What a [`WorkflowEvent`] says. Non-exhaustive: match with a wildcard arm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum WorkflowEventKind {
    /// The step is about to run (its input already passed validation).
    StepStarted,
    /// An event from the agent an [`AgentStep`](super::AgentStep) is running.
    Agent(AgentEvent),
    /// Sanitized metadata for a cross-agent history transfer.
    #[cfg(feature = "orchestration")]
    HistoryTransfer(crate::agent::transfer::HistoryTransferEvent),
    /// Content-free fan-out lifecycle event.
    #[cfg(feature = "orchestration")]
    FanOut(crate::orchestration::FanOutEvent),
    /// A durable operation needs a recovery decision. The error carries its ID.
    #[cfg(feature = "orchestration")]
    RecoveryRequired,
    /// The projected synthesis request exceeded its token budget.
    #[cfg(feature = "orchestration")]
    SynthesisOverflow {
        /// Estimated request tokens.
        required: usize,
        /// Available request tokens.
        available: usize,
    },
    /// The step is over.
    StepFinished(StepStatus),
}

/// How a step ended, without its value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum StepStatus {
    /// It produced a valid value.
    Completed,
    /// It needs human input.
    Paused,
    /// It failed.
    Failed,
    /// It was cancelled.
    Cancelled,
}

#[cfg(feature = "orchestration")]
type RecoveryEvents = Arc<std::sync::Mutex<std::collections::HashSet<String>>>;

/// What a step is told about the run it is part of.
#[derive(Clone)]
pub struct StepContext {
    workflow: String,
    step: String,
    cancel: CancellationToken,
    observer: Option<Observer>,
    durable: Option<DurableStep>,
    pub(crate) meter: UsageSink,
    #[cfg(feature = "orchestration")]
    pub(crate) fan_out: bool,
    #[cfg(feature = "orchestration")]
    recovery_events: Option<RecoveryEvents>,
}

impl std::fmt::Debug for StepContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StepContext")
            .field("workflow", &self.workflow)
            .field("step", &self.step)
            .finish_non_exhaustive()
    }
}

impl StepContext {
    pub(crate) fn new(
        workflow: &str,
        step: &str,
        cancel: CancellationToken,
        observer: Option<Observer>,
        meter: UsageSink,
    ) -> Self {
        Self {
            workflow: workflow.to_owned(),
            step: step.to_owned(),
            cancel,
            #[cfg(feature = "orchestration")]
            recovery_events: observer.as_ref().map(|_| Arc::default()),
            observer,
            durable: None,
            meter,
            #[cfg(feature = "orchestration")]
            fan_out: false,
        }
    }

    pub(crate) fn with_durable(mut self, durable: Option<DurableStep>) -> Self {
        self.durable = durable;
        self
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn fan_out_item(
        &self,
        id: &super::RunId,
        index: usize,
        attempt: u64,
        cancel: CancellationToken,
    ) -> Self {
        let mut child = self.clone();
        child.step = format!("{}/item-{index}", self.step);
        child.cancel = cancel;
        child.fan_out = true;
        if let Some(durable) = &mut child.durable {
            durable.key = format!("{id}/item");
            durable.attempt = attempt;
        }
        child
    }

    /// Durable run identity, if this is a resumable run.
    pub fn run_id(&self) -> Option<&super::RunId> {
        self.durable.as_ref().map(|d| &d.run)
    }
    /// Current node attempt, starting at one.
    pub fn attempt(&self) -> Option<u64> {
        self.durable.as_ref().map(|d| d.attempt)
    }
    /// Stable key shared by attempts of the same node.
    pub fn idempotency_key(&self) -> Option<&str> {
        self.durable.as_ref().map(|d| d.key.as_str())
    }

    /// Ask for a typed answer in a resumable workflow step. Propagate the error with `?`
    /// to checkpoint the question. On re-entry this returns the accepted answer.
    ///
    /// Use a distinct name for each question in a step and change the version when its
    /// answer contract changes. The step restarts from the beginning when an answer arrives.
    pub fn request<R: JsonSchema + DeserializeOwned>(
        &self,
        name: &str,
        version: &str,
        reason: impl Serialize,
    ) -> Result<R, StepError> {
        let durable = self.durable.as_ref().ok_or_else(|| {
            StepError::Failed("workflow questions require a resumable run".into())
        })?;
        if name.is_empty() || version.is_empty() {
            return Err(StepError::Failed(
                "a workflow question needs a name and version".into(),
            ));
        }
        let schema = SchemaSettings::draft2020_12()
            .with(|settings| settings.inline_subschemas = true)
            .into_generator()
            .into_root_schema_for::<R>();
        let schema =
            serde_json::to_value(schema).map_err(|error| StepError::Encode(error.to_string()))?;
        check_enforceable(&schema)
            .map_err(|error| StepError::Failed(format!("unsupported answer schema: {error}")))?;
        // Length prefixes preserve identity even when application names contain separators.
        let id = [
            self.workflow(),
            &durable.workflow_version,
            self.step(),
            name,
            version,
        ]
        .into_iter()
        .fold(durable.key.clone(), |mut id, part| {
            use std::fmt::Write as _;
            let _ = write!(id, "/{}:{part}", part.len());
            id
        });
        let request = |reason| super::Request {
            id: id.clone(),
            name: name.into(),
            version: version.into(),
            reason,
            schema: schema.clone(),
        };
        if let Some(answer) = durable.answers.accepted.get(&id) {
            if answer.schema != schema {
                return Err(StepError::Failed("accepted answer schema changed".into()));
            }
            return serde_json::from_value(answer.value.clone()).map_err(|error| {
                StepError::AnswerDecode {
                    request: Box::new(request(answer.reason.clone())),
                    reason: error.to_string(),
                }
            });
        }
        let reason =
            serde_json::to_value(reason).map_err(|error| StepError::Encode(error.to_string()))?;
        Err(StepError::AwaitingAnswers(vec![request(reason)]))
    }

    pub(crate) fn emit(&self, kind: WorkflowEventKind) {
        if let Some(observer) = &self.observer {
            let event = WorkflowEvent {
                workflow: self.workflow.clone(),
                step: self.step.clone(),
                run_id: self.run_id().cloned(),
                attempt: self.attempt(),
                kind,
            };
            // An observer is not allowed to break a run: its panic is caught and ignored.
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| observer(&event)));
        }
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn emit_recovery_required(&self, operation: &str) {
        let Some(events) = &self.recovery_events else {
            return;
        };
        let first = events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(operation.to_owned());
        if first {
            self.emit(WorkflowEventKind::RecoveryRequired);
        }
    }

    /// Report an agent event to the workflow's observer, tagged with this workflow and step.
    pub fn emit_agent(&self, event: AgentEvent) {
        self.emit(WorkflowEventKind::Agent(event));
    }

    /// Name of the workflow running this step.
    pub fn workflow(&self) -> &str {
        &self.workflow
    }

    /// Name of this step.
    pub fn step(&self) -> &str {
        &self.step
    }

    /// The run's cancellation token. Steps stop cooperatively: watch it and return
    /// [`StepError::Cancelled`].
    pub fn cancel(&self) -> &CancellationToken {
        &self.cancel
    }
}

/// Why a step did not produce a value.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum StepError {
    /// The full synthesis request exceeds its context budget.
    #[cfg(feature = "orchestration")]
    #[error("synthesis needs {required} estimated tokens but only {available} are available")]
    SynthesisTooLarge {
        /// Estimated tokens in the request.
        required: usize,
        /// Available request tokens.
        available: usize,
    },
    /// A sequential worker requests a replacement plan for its remaining work.
    #[cfg(feature = "orchestration")]
    #[error("worker requested a replacement plan: {reason}")]
    RequestReplan {
        /// Feedback for the planner.
        reason: String,
    },
    /// A reviewer explicitly rejected a candidate.
    #[cfg(feature = "orchestration")]
    #[error("review rejected the candidate: {reason}")]
    ReviewRejected {
        /// The reviewer's reason for rejection.
        reason: String,
    },
    /// A reviewer returned an error while checking a candidate.
    #[cfg(feature = "orchestration")]
    #[error("reviewer failed: {0}")]
    ReviewerFailed(String),
    /// The reviewer asked for more revisions than configured.
    #[cfg(feature = "orchestration")]
    #[error("review round limit reached")]
    ReviewRoundLimit,
    /// Repeating the candidate or feedback stopped a review.
    #[cfg(feature = "orchestration")]
    #[error("review stalled")]
    ReviewStalled,
    /// Generation reached the review or workflow token limit before acceptance.
    #[cfg(feature = "orchestration")]
    #[error("review token budget exhausted")]
    ReviewBudgetExhausted,
    /// A specialist requested a transfer after the configured hop limit.
    #[cfg(feature = "orchestration")]
    #[error("handoff hop limit reached")]
    HandoffLimit,
    /// The step's own logic failed.
    #[error("{0}")]
    Failed(String),
    /// The step's input does not match its input schema; the step did not run.
    #[error("input does not match the schema: {0}")]
    InvalidInput(ValidationError),
    /// The step's output does not match its output schema.
    #[error("output does not match the schema: {0}")]
    InvalidOutput(ValidationError),
    /// JSON data does not decode as the typed step input or final workflow output.
    #[error("workflow data could not be decoded: {0}")]
    Decode(String),
    /// A schema-valid human answer could not decode as the requested Rust type.
    #[error("workflow answer could not be decoded: {reason}")]
    AnswerDecode {
        /// The question to reopen for a replacement answer.
        request: Box<super::Request>,
        /// The reason the deserializer rejected the answer.
        reason: String,
    },
    /// A typed workflow input or step output could not be serialized as JSON.
    #[error("workflow data could not be encoded: {0}")]
    Encode(String),
    /// The agent's model call failed.
    #[error("model call failed: {0}")]
    Model(ModelError),
    /// A durable tool may have run before its result was saved.
    #[error("tool operation `{operation}` requires an explicit recovery decision")]
    RecoveryRequired {
        /// Stable operation ID for `AgentStep::with_recovery`.
        operation: String,
    },
    /// A workflow step is waiting for typed answers.
    #[error("the workflow step is waiting for answers")]
    AwaitingAnswers(Vec<super::Request>),
    /// A durable agent step is waiting for answers.
    #[error("the agent is waiting for answers")]
    Paused(Vec<crate::runtime::Interrupt>),
    /// The agent stopped before it finished (token limit, iteration limit, context window).
    #[error("the agent did not finish: {0}")]
    Incomplete(FinishReason),
    /// A hook failed and stopped the agent run.
    #[error("{0}")]
    Hook(HookError),
    /// The agent's answer did not decode under the step's output constraint.
    #[error("agent output rejected: {0}")]
    Output(OutputError),
    /// The step's code panicked; the message is the panic payload when it was text.
    #[error("step panicked: {0}")]
    Panicked(String),
    /// The step exceeded its configured timeout or the workflow deadline.
    #[error("step timed out")]
    TimedOut,
    /// The step stopped because the run was cancelled.
    #[error("cancelled")]
    Cancelled,
}

/// One unit of a [`Workflow`](super::Workflow). Object-safe: workflows hold
/// `Box<dyn Step>`.
#[async_trait]
pub trait Step: Send + Sync {
    /// The step's name, unique within its workflow.
    fn name(&self) -> &str;

    /// Turn `input` into this step's output.
    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError>;

    /// Whether a resumable node must finish cancellation cleanup before the parent settles.
    /// This step must heed its cancellation token and return promptly when it is set.
    #[cfg(feature = "orchestration")]
    fn drains_on_cancel(&self, _input: &Value) -> bool {
        false
    }

    /// Settle durable effects when a fan-out item was interrupted by a timeout or sibling.
    /// A step that journals effects must surface unresolved operations here.
    #[cfg(feature = "orchestration")]
    async fn settle_interrupted(&self, _ctx: &StepContext) -> Result<(), StepError> {
        Ok(())
    }
}

type BoxFuture = Pin<Box<dyn Future<Output = Result<Value, StepError>> + Send>>;

#[cfg(feature = "orchestration")]
type CancellationPredicate = Box<dyn Fn(&Value) -> bool + Send + Sync>;

/// A step made from an async closure. Create it with [`function_step`].
pub struct FnStep {
    name: String,
    f: Box<dyn Fn(Value, StepContext) -> BoxFuture + Send + Sync>,
    #[cfg(feature = "orchestration")]
    drains_on_cancel: Option<CancellationPredicate>,
}

/// Build a step from an async closure taking the input and a [`StepContext`].
pub fn function_step<F, Fut>(name: impl Into<String>, f: F) -> FnStep
where
    F: Fn(Value, StepContext) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = Result<Value, StepError>> + Send + 'static,
{
    FnStep {
        name: name.into(),
        f: Box::new(move |input, ctx| Box::pin(f(input, ctx))),
        #[cfg(feature = "orchestration")]
        drains_on_cancel: None,
    }
}

#[cfg(feature = "orchestration")]
impl FnStep {
    pub(crate) fn drain_on_cancel_when(
        mut self,
        predicate: impl Fn(&Value) -> bool + Send + Sync + 'static,
    ) -> Self {
        self.drains_on_cancel = Some(Box::new(predicate));
        self
    }
}

#[async_trait]
impl Step for FnStep {
    fn name(&self) -> &str {
        &self.name
    }

    #[cfg(feature = "orchestration")]
    fn drains_on_cancel(&self, input: &Value) -> bool {
        self.drains_on_cancel
            .as_ref()
            .is_some_and(|predicate| predicate(input))
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        (self.f)(input, ctx.clone()).await
    }
}
