//! Typed model-backed steps and their standalone runner.

use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Serialize, de::DeserializeOwned};
use tokio_util::sync::CancellationToken;

use crate::agent::{Agent, AgentResponse};
use crate::error::ModelError;
use crate::message::Message;
use crate::model::FinishReason;
use crate::output::{OutputConstraint, OutputError};

use super::agent_step::ensure_finished;
use super::{
    AgentStep, Answers, CheckpointError, CheckpointStore, RunId, Runnable, Step, StepContext,
    StepError, TypedOutcome, TypedStep, TypedWorkflow, WorkflowBuildError,
};

type Task<I> = Box<dyn Fn(&I) -> String + Send + Sync>;
type Merge<I, M, O> = Box<dyn Fn(I, M) -> O + Send + Sync>;

/// A step that builds a task from `I`, then merges the model result `M` with that input into `O`.
pub struct TypedAgentStep<I, M, O> {
    inner: AgentStep,
    task: Task<I>,
    merge: Merge<I, M, O>,
    checked_output: Option<OutputConstraint>,
}

impl<I, M, O> TypedAgentStep<I, M, O> {
    /// Build a step that decodes the terminal submission of an agent configured with
    /// [`AgentBuilder::submit`](crate::agent::AgentBuilder::submit).
    pub fn new(
        name: impl Into<String>,
        agent: Arc<Agent>,
        task: impl Fn(&I) -> String + Send + Sync + 'static,
        merge: impl Fn(I, M) -> O + Send + Sync + 'static,
    ) -> Self {
        Self {
            inner: AgentStep::new(name, agent),
            task: Box::new(task),
            merge: Box::new(merge),
            checked_output: None,
        }
    }

    /// Decode checked JSON text instead of a terminal submission. Configure the agent
    /// with [`AgentBuilder::output_checked`](crate::agent::AgentBuilder::output_checked)
    /// and the same constraint to enable corrective turns.
    #[must_use]
    pub fn output_checked(mut self, constraint: OutputConstraint) -> Self {
        self.checked_output = Some(constraint);
        self
    }
}

#[async_trait]
impl<I, M, O> TypedStep for TypedAgentStep<I, M, O>
where
    I: DeserializeOwned + Serialize + JsonSchema + Send + Sync,
    M: DeserializeOwned,
    O: DeserializeOwned + Serialize + JsonSchema + Send + Sync,
{
    type Input = I;
    type Output = O;

    fn name(&self) -> &str {
        self.inner.name()
    }

    async fn run(&self, input: I, ctx: &StepContext) -> Result<O, StepError> {
        let response = self.inner.run_response((self.task)(&input), ctx).await?;
        let output = match &self.checked_output {
            Some(constraint) => {
                ensure_finished(&response)?;
                response
                    .decode_output(constraint)
                    .map_err(StepError::Output)?
            }
            None => decode_submission(&response)?,
        };
        Ok((self.merge)(input, output))
    }
}

pub(crate) fn decode_submission<M: DeserializeOwned>(
    response: &AgentResponse,
) -> Result<M, StepError> {
    if let Some(ModelError::InvalidToolCall { message, reply }) = &response.error {
        return Err(StepError::Model(ModelError::InvalidOutput {
            message: message.clone(),
            reply: reply.clone(),
        }));
    }
    if response.finish_reason == FinishReason::IterationLimit
        && let Some(index) = response.summary.rejected_submission_at
    {
        let reply = rejected_submission_reply(response, index);
        return Err(match reply {
            Some(reply) => StepError::Model(ModelError::InvalidOutput {
                message: "no submission passed validation within the iteration limit".into(),
                reply,
            }),
            None => StepError::Output(OutputError::Incomplete(FinishReason::IterationLimit)),
        });
    }
    ensure_finished(response)?;
    match response.submitted() {
        Err(OutputError::MissingSubmission)
            if matches!(response.message, Some(Message::Assistant { .. })) =>
        {
            Err(StepError::Model(ModelError::InvalidOutput {
                message: OutputError::MissingSubmission.to_string(),
                reply: response.text().to_owned(),
            }))
        }
        result => result.map_err(StepError::Output),
    }
}

fn rejected_submission_reply(response: &AgentResponse, index: usize) -> Option<String> {
    let (previous, result) = response.context.messages.split_at_checked(index)?;
    let Message::Tool { call_id, .. } = result.first()? else {
        return None;
    };
    previous
        .iter()
        .rev()
        .flat_map(|message| message.tool_calls())
        .find(|call| &call.id == call_id)
        .map(|call| call.arguments.to_string())
}

/// Run one typed agent step through the same checkpointed interface as a typed workflow.
pub struct TypedAgent<I, O> {
    inner: TypedWorkflow<I, O>,
}

impl<I, O> TypedAgent<I, O> {
    /// Build a single-step workflow named after the step.
    pub fn new<M>(step: TypedAgentStep<I, M, O>) -> Result<Self, WorkflowBuildError>
    where
        I: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
        M: DeserializeOwned + 'static,
        O: DeserializeOwned + Serialize + JsonSchema + Send + Sync + 'static,
    {
        Ok(Self {
            inner: TypedWorkflow::builder(TypedStep::name(&step))
                .then(step)
                .build()?,
        })
    }
}

#[async_trait]
impl<I, O> Runnable<I, O> for TypedAgent<I, O>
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
        self.inner.run(run, store, input, cancel).await
    }

    async fn resume(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: &I,
        answers: Answers,
        cancel: CancellationToken,
    ) -> Result<TypedOutcome<O>, CheckpointError> {
        self.inner.resume(run, store, input, answers, cancel).await
    }
}
