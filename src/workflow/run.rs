//! [`Workflow`]: ordered steps and their outcomes.

use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use serde_json::Value;
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::tool::validate_args;

use super::schema::check_enforceable;
use super::step::{
    Observer, Step, StepContext, StepError, StepStatus, WorkflowEvent, WorkflowEventKind,
};

/// A workflow could not be built.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum WorkflowBuildError {
    /// No steps were added.
    #[error("a workflow needs at least one step")]
    NoSteps,
    /// Two steps share a name.
    #[error("duplicate step name `{0}`")]
    DuplicateStep(String),
    /// A step's input or output schema uses something the validator cannot enforce.
    #[error("step `{step}`: the {which} schema cannot be enforced: {reason}")]
    UnsupportedSchema {
        /// The step the schema belongs to.
        step: String,
        /// `"input"` or `"output"`.
        which: &'static str,
        /// What is wrong.
        reason: String,
    },
    /// A step or the workflow has an empty name.
    #[error("names must not be empty")]
    EmptyName,
}

/// How one step ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum StepOutcome {
    /// The step produced this value.
    Completed(Value),
    /// The step failed.
    Failed(StepError),
    /// The step was cancelled.
    Cancelled,
    /// An earlier step failed or was cancelled, so this one never started.
    NotRun,
}

/// A step's name and outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRecord {
    /// Step name.
    pub name: String,
    /// How it ended.
    pub outcome: StepOutcome,
}

/// The result of a workflow run: one record per step, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowOutcome {
    /// Workflow name.
    pub workflow: String,
    /// Every step, in order, including those that did not run.
    pub steps: Vec<StepRecord>,
}

impl WorkflowOutcome {
    /// The final value: the last step's output, only when every step completed.
    pub fn value(&self) -> Option<&Value> {
        if !self.is_completed() {
            return None;
        }
        match self.steps.last().map(|r| &r.outcome) {
            Some(StepOutcome::Completed(v)) => Some(v),
            _ => None,
        }
    }

    /// Whether every step completed.
    pub fn is_completed(&self) -> bool {
        self.steps
            .iter()
            .all(|r| matches!(r.outcome, StepOutcome::Completed(_)))
    }

    /// The outcome of the step called `name`.
    pub fn step(&self, name: &str) -> Option<&StepOutcome> {
        self.steps
            .iter()
            .find(|r| r.name == name)
            .map(|r| &r.outcome)
    }
}

/// Optional JSON schemas a step's input and output must match. Schemas are used as written:
/// an object accepts extra properties unless it says `additionalProperties: false`, and a
/// boolean schema is honored (`false` rejects everything). Schemas that use keywords the
/// validator cannot enforce (`$ref`, `pattern`, `format`, `minItems`, ...) make
/// [`WorkflowBuilder::build`] fail with [`WorkflowBuildError::UnsupportedSchema`].
#[derive(Debug, Clone, Default)]
pub struct StepSchemas {
    input: Option<Value>,
    output: Option<Value>,
}

impl StepSchemas {
    /// No schemas.
    pub fn new() -> Self {
        Self::default()
    }

    /// Check the step's input before it runs.
    #[must_use]
    pub fn input(mut self, schema: Value) -> Self {
        self.input = Some(schema);
        self
    }

    /// Check the step's output before the next step starts.
    #[must_use]
    pub fn output(mut self, schema: Value) -> Self {
        self.output = Some(schema);
        self
    }
}

struct Slot {
    /// The name read once at build, so a step cannot rename itself after validation.
    name: String,
    step: Box<dyn Step>,
    schemas: StepSchemas,
}

/// Builds a [`Workflow`].
pub struct WorkflowBuilder {
    name: String,
    steps: Vec<Slot>,
    observer: Option<Observer>,
}

impl WorkflowBuilder {
    /// Append a step.
    #[must_use]
    pub fn step(self, step: impl Step + 'static) -> Self {
        self.step_checked(step, StepSchemas::new())
    }

    /// Append a step whose input and/or output is validated against JSON schemas.
    #[must_use]
    pub fn step_checked(mut self, step: impl Step + 'static, schemas: StepSchemas) -> Self {
        self.steps.push(Slot {
            name: step.name().to_owned(),
            step: Box::new(step),
            schemas,
        });
        self
    }

    /// Receive a [`WorkflowEvent`] when a step starts, for every event of an agent step's
    /// run, and when a step finishes. Called inline from the workflow's task: keep it fast.
    #[must_use]
    pub fn observer(mut self, observer: impl Fn(&WorkflowEvent) + Send + Sync + 'static) -> Self {
        self.observer = Some(Arc::new(observer));
        self
    }

    /// Validate and build.
    pub fn build(self) -> Result<Workflow, WorkflowBuildError> {
        if self.name.is_empty() || self.steps.iter().any(|s| s.name.is_empty()) {
            return Err(WorkflowBuildError::EmptyName);
        }
        if self.steps.is_empty() {
            return Err(WorkflowBuildError::NoSteps);
        }
        let mut seen = std::collections::HashSet::new();
        for step in &self.steps {
            if !seen.insert(step.name.as_str()) {
                return Err(WorkflowBuildError::DuplicateStep(step.name.clone()));
            }
            for (which, schema) in [
                ("input", &step.schemas.input),
                ("output", &step.schemas.output),
            ] {
                if let Some(schema) = schema {
                    check_enforceable(schema).map_err(|reason| {
                        WorkflowBuildError::UnsupportedSchema {
                            step: step.name.clone(),
                            which,
                            reason,
                        }
                    })?;
                }
            }
        }
        Ok(Workflow {
            name: self.name,
            steps: self.steps,
            observer: self.observer,
        })
    }
}

/// Ordered steps run one after another.
pub struct Workflow {
    name: String,
    steps: Vec<Slot>,
    observer: Option<Observer>,
}

impl Workflow {
    /// Start building a workflow.
    pub fn builder(name: impl Into<String>) -> WorkflowBuilder {
        WorkflowBuilder {
            name: name.into(),
            steps: Vec::new(),
            observer: None,
        }
    }

    /// The workflow's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Run every step in order, feeding each output to the next step.
    ///
    /// A step's input schema is checked before it runs and its output schema before the
    /// next step starts. A failed, invalid or cancelled step ends the run: later steps are
    /// [`StepOutcome::NotRun`] and earlier outcomes are kept. `cancel` is passed to every
    /// step; once it fires, the next step is not started and is reported as cancelled.
    pub async fn run(&self, input: Value, cancel: CancellationToken) -> WorkflowOutcome {
        let mut records = Vec::with_capacity(self.steps.len());
        let mut current = Some(input);
        for slot in &self.steps {
            let outcome = match current.take() {
                None => StepOutcome::NotRun,
                Some(_) if cancel.is_cancelled() => StepOutcome::Cancelled,
                Some(input) => match self.run_slot(slot, input, &cancel).await {
                    Ok(value) => {
                        current = Some(value.clone());
                        StepOutcome::Completed(value)
                    }
                    Err(StepError::Cancelled) => StepOutcome::Cancelled,
                    Err(error) => StepOutcome::Failed(error),
                },
            };
            records.push(StepRecord {
                name: slot.name.clone(),
                outcome,
            });
        }
        WorkflowOutcome {
            workflow: self.name.clone(),
            steps: records,
        }
    }

    async fn run_slot(
        &self,
        slot: &Slot,
        input: Value,
        cancel: &CancellationToken,
    ) -> Result<Value, StepError> {
        let ctx = StepContext::new(
            &self.name,
            &slot.name,
            cancel.clone(),
            self.observer.clone(),
        );
        let result = self.checked_run(slot, input, &ctx).await;
        ctx.emit(WorkflowEventKind::StepFinished(match &result {
            Ok(_) => StepStatus::Completed,
            Err(StepError::Cancelled) => StepStatus::Cancelled,
            Err(_) => StepStatus::Failed,
        }));
        result
    }

    async fn checked_run(
        &self,
        slot: &Slot,
        input: Value,
        ctx: &StepContext,
    ) -> Result<Value, StepError> {
        if let Some(schema) = &slot.schemas.input {
            validate_args(schema, &input).map_err(StepError::InvalidInput)?;
        }
        ctx.emit(WorkflowEventKind::StepStarted);
        // An observer may have cancelled: do not start the step then.
        if ctx.cancel().is_cancelled() {
            return Err(StepError::Cancelled);
        }
        let value = CatchUnwind(slot.step.run(input, ctx)).await?;
        if let Some(schema) = &slot.schemas.output {
            validate_args(schema, &value).map_err(StepError::InvalidOutput)?;
        }
        Ok(value)
    }
}

/// Turns a panic while polling a step into [`StepError::Panicked`].
struct CatchUnwind<F>(F);

impl<F: Future<Output = Result<Value, StepError>> + Unpin> Future for CatchUnwind<F> {
    type Output = Result<Value, StepError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = &mut self.get_mut().0;
        match catch_unwind(AssertUnwindSafe(|| Pin::new(inner).poll(cx))) {
            Ok(poll) => poll,
            Err(payload) => Poll::Ready(Err(StepError::Panicked(panic_text(payload.as_ref())))),
        }
    }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-text panic payload".to_owned())
}
