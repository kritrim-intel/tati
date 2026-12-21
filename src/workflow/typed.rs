//! Typed entry points for the JSON workflow engine.

use std::marker::PhantomData;
use std::time::{Duration, SystemTime};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::error::ModelError;
use crate::model::FinishReason;
use crate::output::OutputError;
use crate::runtime::{Interrupt, RunLimits};
use crate::tool::schema_for;

use super::schema::validate_edge;
use super::{
    Answers, CheckpointError, CheckpointStore, Request, RunId, Step, StepContext, StepError,
    StepOutcome, StepSchemas, Workflow, WorkflowBuildError, WorkflowBuilder, WorkflowEvent,
    WorkflowOutcome,
};

/// Run a typed operation using the caller's checkpoint store.
#[async_trait]
pub trait Runnable<I, O>: Send + Sync {
    /// Start a run or continue it from its checkpoint using the same input.
    async fn run(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError>;

    /// Submit typed workflow answers and resume using the original input.
    async fn resume(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        answers: Answers,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError>;
}

/// How a typed run ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum TypedOutcome<O> {
    /// The run completed with a domain value.
    Completed(O),
    /// A workflow step is waiting for typed answers.
    AwaitingAnswers(Vec<Request>),
    /// An agent step is waiting for tool or hook answers.
    Paused(Vec<Interrupt>),
    /// A node failed.
    Failed {
        /// The node in the workflow outcome.
        step: String,
        /// How the failure should be interpreted.
        kind: FailureKind,
        /// The original error.
        error: StepError,
    },
    /// The run was cancelled, or had already recorded cancellation.
    Cancelled,
}

/// The kind of failure a harness received.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FailureKind {
    /// The model's output did not decode or validate.
    InvalidModelOutput {
        /// The last reply, when the underlying error carries it.
        reply: Option<String>,
    },
    /// A workflow schema check or typed data conversion failed.
    InvalidInput,
    /// The model call failed.
    Model,
    /// The agent did not finish its task.
    Incomplete(FinishReason),
    /// A possibly executed operation needs a recovery decision.
    RecoveryRequired {
        /// The operation's stable ID.
        operation: String,
    },
    /// A step failed for another reason.
    Other,
}

/// A workflow step with a Rust type and a derived JSON schema at each edge.
#[async_trait]
pub trait TypedStep: Send + Sync {
    /// The input this step consumes.
    type Input: DeserializeOwned + Serialize + JsonSchema + Send + Sync;
    /// The output this step produces.
    type Output: DeserializeOwned + Serialize + JsonSchema + Send + Sync;

    /// The step's unique name within its workflow.
    fn name(&self) -> &str;

    /// Turn `input` into the step's output.
    async fn run(&self, input: Self::Input, ctx: &StepContext) -> Result<Self::Output, StepError>;
}

struct JsonStep<I, O>(Box<dyn TypedStep<Input = I, Output = O>>);

#[async_trait]
impl<I, O> Step for JsonStep<I, O>
where
    I: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
    O: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
{
    fn name(&self) -> &str {
        self.0.name()
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        let input = decode(input)?;
        let output = self.0.run(input, ctx).await?;
        encode(output)
    }
}

/// A workflow whose initial input and final output are Rust values.
pub struct TypedWorkflow<I, O> {
    inner: Workflow,
    types: PhantomData<fn(I) -> O>,
}

/// Build a typed workflow from its initial input and its most recent output type.
pub struct TypedWorkflowBuilder<I, O> {
    inner: WorkflowBuilder,
    types: PhantomData<fn(I) -> O>,
}

impl<I> TypedWorkflow<I, I> {
    /// Begin building a workflow with input type `I`.
    pub fn builder(name: impl Into<String>) -> TypedWorkflowBuilder<I, I> {
        TypedWorkflowBuilder {
            inner: Workflow::builder(name),
            types: PhantomData,
        }
    }
}

impl<I, O> TypedWorkflowBuilder<I, O> {
    /// Set the application-defined version checked when the run resumes.
    #[must_use]
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.inner = self.inner.version(version);
        self
    }

    /// Bound each step or selected branch arm by a timeout.
    #[must_use]
    pub fn step_timeout(mut self, timeout: Duration) -> Self {
        self.inner = self.inner.step_timeout(timeout);
        self
    }

    /// Set the same absolute deadline used by the JSON workflow executor.
    #[must_use]
    pub fn deadline(mut self, deadline: SystemTime) -> Self {
        self.inner = self.inner.deadline(deadline);
        self
    }

    /// Set invocation-level limits for token usage reported by steps and their agents.
    #[must_use]
    pub fn token_limits(mut self, limits: RunLimits) -> Self {
        self.inner = self.inner.token_limits(limits);
        self
    }

    /// Receive workflow events inline from the executor.
    #[must_use]
    pub fn observer(mut self, observer: impl Fn(&WorkflowEvent) + Send + Sync + 'static) -> Self {
        self.inner = self.inner.observer(observer);
        self
    }

    /// Append a step whose input matches the builder's current output.
    ///
    /// ```compile_fail,E0271
    /// use tati::workflow::{TypedStep, TypedWorkflow};
    ///
    /// fn incompatible_steps(
    ///     first: impl TypedStep<Input = u64, Output = String> + 'static,
    ///     second: impl TypedStep<Input = u64, Output = bool> + 'static,
    /// ) {
    ///     let _ = TypedWorkflow::builder("example").then(first).then(second);
    /// }
    /// ```
    #[must_use]
    pub fn then<S: TypedStep<Input = O> + 'static>(
        self,
        step: S,
    ) -> TypedWorkflowBuilder<I, S::Output>
    where
        O: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
    {
        let schemas = StepSchemas::new()
            .input(schema_for::<S::Input>())
            .output(schema_for::<S::Output>());
        TypedWorkflowBuilder {
            inner: self.inner.step_checked(JsonStep(Box::new(step)), schemas),
            types: PhantomData,
        }
    }

    /// Append a branch whose selector and every arm accept the current output.
    /// All arms must produce the same next type.
    #[must_use]
    pub fn branch<P>(
        self,
        name: impl Into<String>,
        select: impl Fn(&O) -> Option<String> + Send + Sync + 'static,
        arms: Vec<Box<dyn TypedStep<Input = O, Output = P>>>,
    ) -> TypedWorkflowBuilder<I, P>
    where
        O: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
        P: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
    {
        let input = schema_for::<O>();
        let schemas = StepSchemas::new()
            .input(input.clone())
            .output(schema_for::<P>());
        let arms = arms.into_iter().map(|arm| {
            let step: Box<dyn Step> = Box::new(JsonStep(arm));
            (step, schemas.clone())
        });
        let select = move |value: &Value| {
            validate_edge(&input, value).map_err(StepError::InvalidInput)?;
            Ok(select(&decode(value.clone())?))
        };
        TypedWorkflowBuilder {
            inner: self.inner.branch_checked(name, select, arms),
            types: PhantomData,
        }
    }

    /// Validate the step names and edge schemas, and build the workflow.
    pub fn build(self) -> Result<TypedWorkflow<I, O>, WorkflowBuildError> {
        Ok(TypedWorkflow {
            inner: self.inner.build()?,
            types: PhantomData,
        })
    }
}

impl<I, O> TypedWorkflow<I, O> {
    #[cfg(feature = "orchestration")]
    pub(crate) fn from_workflow(inner: Workflow) -> Self {
        Self {
            inner,
            types: PhantomData,
        }
    }

    /// Borrow the underlying JSON workflow for use with existing workflow APIs.
    pub fn as_workflow(&self) -> &Workflow {
        &self.inner
    }
}

impl<I, O> TypedWorkflow<I, O>
where
    I: Serialize + Sync,
    O: DeserializeOwned,
{
    /// Start a run or continue it from its checkpoint using the same input.
    pub async fn run(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError> {
        let input = match encode(input) {
            Ok(input) => input,
            Err(error) => return Ok(failure(self.inner.name().to_owned(), error)),
        };
        typed_result(self.inner.run_resumable(run, store, input, cancel).await)
    }

    /// Validate answers against the saved workflow requests and continue the step.
    pub async fn resume(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        answers: Answers,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError> {
        let input = match encode(input) {
            Ok(input) => input,
            Err(error) => return Ok(failure(self.inner.name().to_owned(), error)),
        };
        typed_result(self.inner.resume(run, store, input, answers, cancel).await)
    }
}

#[async_trait]
impl<I, O> Runnable<I, O> for TypedWorkflow<I, O>
where
    I: Serialize + Sync,
    O: DeserializeOwned,
{
    async fn run(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError> {
        self.run(run, store, input, cancel).await
    }

    async fn resume(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        answers: Answers,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError> {
        self.resume(run, store, input, answers, cancel).await
    }
}

fn typed_result<O: DeserializeOwned>(
    result: Result<WorkflowOutcome, CheckpointError>,
) -> Result<TypedOutcome<O>, CheckpointError> {
    match result {
        Ok(outcome) => Ok(typed_outcome(outcome)),
        Err(CheckpointError::Cancelled) => Ok(TypedOutcome::Cancelled),
        Err(error) => Err(error),
    }
}

fn encode(value: impl Serialize) -> Result<Value, StepError> {
    serde_json::to_value(value).map_err(|error| StepError::Encode(error.to_string()))
}

fn decode<T: DeserializeOwned>(value: Value) -> Result<T, StepError> {
    serde_json::from_value(value).map_err(|error| StepError::Decode(error.to_string()))
}

fn typed_outcome<O: DeserializeOwned>(outcome: WorkflowOutcome) -> TypedOutcome<O> {
    let count = outcome.steps.len();
    for (index, record) in outcome.steps.into_iter().enumerate() {
        match record.outcome {
            StepOutcome::Completed(value) if index + 1 == count => {
                return match decode(value) {
                    Ok(value) => TypedOutcome::Completed(value),
                    Err(error) => failure(record.name, error),
                };
            }
            StepOutcome::Failed(error) => return failure(record.name, error),
            StepOutcome::Paused(requests) => return TypedOutcome::Paused(requests),
            StepOutcome::AwaitingAnswers(requests) => {
                return TypedOutcome::AwaitingAnswers(requests);
            }
            StepOutcome::Cancelled => return TypedOutcome::Cancelled,
            StepOutcome::Completed(_) | StepOutcome::NotRun => {}
        }
    }
    failure(
        outcome.workflow,
        StepError::Failed("workflow ended without a final node outcome".into()),
    )
}

fn failure<O>(step: String, error: StepError) -> TypedOutcome<O> {
    let kind = match &error {
        StepError::Model(ModelError::InvalidOutput { reply, .. })
        | StepError::Output(OutputError::Model(ModelError::InvalidOutput { reply, .. })) => {
            FailureKind::InvalidModelOutput {
                reply: Some(reply.clone()),
            }
        }
        StepError::Model(_) | StepError::Output(OutputError::Model(_)) => FailureKind::Model,
        StepError::Output(_) => FailureKind::InvalidModelOutput { reply: None },
        StepError::InvalidInput(_)
        | StepError::InvalidOutput(_)
        | StepError::Decode(_)
        | StepError::Encode(_) => FailureKind::InvalidInput,
        StepError::Incomplete(reason) => FailureKind::Incomplete(reason.clone()),
        StepError::RecoveryRequired { operation } => FailureKind::RecoveryRequired {
            operation: operation.clone(),
        },
        _ => FailureKind::Other,
    };
    TypedOutcome::Failed { step, kind, error }
}
