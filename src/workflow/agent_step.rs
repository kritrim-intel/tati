//! [`AgentStep`]: run an [`Agent`] as a workflow step.

use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use serde_json::Value;

use crate::agent::{Agent, AgentEvent, AgentResponse};
use crate::model::FinishReason;
use crate::output::OutputConstraint;
use crate::runtime::Context;
use crate::session::{Session, SessionId, SessionStore, ToolRecovery};

use super::step::{Step, StepContext, StepError};

type TaskFn = Box<dyn Fn(&Value) -> String + Send + Sync>;

/// Adapts an [`Agent`] into a [`Step`].
///
/// Each run starts the agent on a **fresh** [`Context`] with a task derived from the
/// step's input: a JSON string is used as is, any other value as compact JSON, or whatever
/// [`task_with`](Self::task_with) returns. The step's output is the agent's final text as a
/// JSON string, or, with [`output`](Self::output), that text parsed and validated under the
/// constraint. Build the agent with the same constraint
/// ([`AgentBuilder::output`](crate::agent::AgentBuilder::output)) so the server enforces
/// the shape too; the step still validates locally.
///
/// An agent that fails, is cancelled, or stops before finishing fails the step. Every
/// agent event goes to the workflow's observer tagged with the workflow and step name. An
/// agent with delegation tools (see [`Agent::as_tool`]) works unchanged.
pub struct AgentStep {
    name: String,
    agent: Arc<Agent>,
    task: Option<TaskFn>,
    output: Option<OutputConstraint>,
    store: Option<Arc<dyn SessionStore>>,
    answers: Option<Vec<(String, Value)>>,
    decisions: BTreeMap<String, ToolRecovery>,
}

impl AgentStep {
    /// A step called `name` that runs `agent`.
    pub fn new(name: impl Into<String>, agent: Arc<Agent>) -> Self {
        Self {
            name: name.into(),
            agent,
            task: None,
            output: None,
            store: None,
            answers: None,
            decisions: BTreeMap::new(),
        }
    }

    /// Build the agent's task from the step input yourself.
    #[must_use]
    pub fn task_with(mut self, f: impl Fn(&Value) -> String + Send + Sync + 'static) -> Self {
        self.task = Some(Box::new(f));
        self
    }

    /// Decode the agent's answer as JSON under `constraint` and use that value as the
    /// step's output.
    #[must_use]
    pub fn output(mut self, constraint: OutputConstraint) -> Self {
        self.output = Some(constraint);
        self
    }

    /// Use a session store for this step's durable agent runs.
    ///
    /// The store should be dedicated to this workflow's agent steps. The durable run
    /// identity comes from the workflow run and step key. Combined keys must fit a
    /// session ID after ASCII escaping.
    #[must_use]
    pub fn durable(mut self, store: Arc<dyn SessionStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Supply answers when rebuilding a paused workflow for its next invocation.
    #[must_use]
    pub fn with_answers(mut self, answers: Vec<(String, Value)>) -> Self {
        self.answers = Some(answers);
        self
    }

    /// Supply decisions for interrupted tool calls when rebuilding the workflow.
    #[must_use]
    pub fn with_recovery(mut self, decisions: BTreeMap<String, ToolRecovery>) -> Self {
        self.decisions = decisions;
        self
    }

    async fn run_durable_step(
        &self,
        store: &Arc<dyn SessionStore>,
        task: String,
        ctx: &StepContext,
        key: &str,
    ) -> Result<AgentResponse, StepError> {
        use std::fmt::Write as _;
        let mut id = String::from("wf-");
        for byte in key.bytes() {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.') {
                id.push(char::from(byte));
            } else {
                write!(&mut id, "_{byte:02x}")
                    .map_err(|error| StepError::Failed(error.to_string()))?;
            }
        }
        let session_id =
            SessionId::new(id).map_err(|error| StepError::Failed(error.to_string()))?;
        let run = SessionId::new("step").map_err(|error| StepError::Failed(error.to_string()))?;
        let mut session = Session::open(store.clone(), session_id)
            .await
            .map_err(|error| StepError::Failed(error.to_string()))?;
        let response = session
            .run_durable_inner(
                &self.agent,
                &run,
                task,
                self.decisions.clone(),
                false,
                self.answers.clone(),
                ctx.cancel().clone(),
                Some(ctx.meter.clone()),
                |event| ctx.emit_agent(event),
            )
            .await
            .map_err(|error| match error {
                crate::Error::Session(crate::session::SessionError::RecoveryRequired {
                    operation,
                }) => StepError::RecoveryRequired { operation },
                other => StepError::Failed(other.to_string()),
            })?;
        if response.finish_reason == FinishReason::Interrupt {
            return Err(StepError::Paused(response.interrupts().cloned().collect()));
        }
        Ok(response)
    }

    fn task_for(&self, input: &Value) -> String {
        match (&self.task, input) {
            (Some(f), _) => f(input),
            (None, Value::String(text)) => text.clone(),
            (None, other) => other.to_string(),
        }
    }

    pub(super) async fn run_response(
        &self,
        task: String,
        ctx: &StepContext,
    ) -> Result<AgentResponse, StepError> {
        if let Some((store, key)) = self.store.as_ref().zip(ctx.idempotency_key()) {
            return self.run_durable_step(store, task, ctx, key).await;
        }
        let mut stream = self.agent.run_stream_metered(
            task,
            Context::new(),
            ctx.cancel().clone(),
            ctx.meter.clone(),
        );
        let mut response = None;
        loop {
            // Cancellation wins over a run that cannot notice it (a hook that never
            // returns); dropping the stream aborts the run.
            let event = tokio::select! {
                biased;
                () = ctx.cancel().cancelled() => return Err(StepError::Cancelled),
                event = stream.next() => event,
            };
            let Some(event) = event else { break };
            match event {
                AgentEvent::HookFailed(error) => {
                    ctx.emit_agent(AgentEvent::HookFailed(error.clone()));
                    return Err(StepError::Hook(error));
                }
                AgentEvent::Done(done) => {
                    ctx.emit_agent(AgentEvent::Done(done.clone()));
                    response = Some(*done);
                }
                other => ctx.emit_agent(other),
            }
        }
        response
            .ok_or_else(|| StepError::Failed("the agent run ended without a final response".into()))
    }
}

#[async_trait]
impl Step for AgentStep {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        let response = self.run_response(self.task_for(&input), ctx).await?;
        finish(response, self.output.as_ref())
    }
}

pub(super) fn ensure_finished(response: &AgentResponse) -> Result<(), StepError> {
    match &response.finish_reason {
        FinishReason::EndTurn => Ok(()),
        FinishReason::Cancelled => Err(StepError::Cancelled),
        // Only a failed model call is a model error; other endings that carry an error
        // (the context window) stay "did not finish".
        FinishReason::Error => Err(match &response.error {
            Some(error) => StepError::Model(error.clone()),
            None => StepError::Failed("the model call failed".into()),
        }),
        other => Err(StepError::Incomplete(other.clone())),
    }
}

/// Turn a finished run into the step's result.
fn finish(response: AgentResponse, output: Option<&OutputConstraint>) -> Result<Value, StepError> {
    ensure_finished(&response)?;
    match output {
        Some(constraint) => constraint
            .decode::<Value>(&response.output_text())
            .map_err(StepError::Output),
        None => Ok(Value::String(response.output_text().into_owned())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::AgentResponse;
    use crate::error::ModelError;
    use crate::message::Usage;

    fn response(finish_reason: FinishReason, error: Option<ModelError>) -> AgentResponse {
        AgentResponse {
            summary: crate::runtime::RunSummary::default(),
            context: crate::runtime::Context::new(),
            message: None,
            finish_reason,
            usage: Usage::default(),
            iterations: 1,
            error,
        }
    }

    #[test]
    fn a_context_window_ending_is_incomplete_not_a_model_failure() {
        let r = response(
            FinishReason::ContextWindowExceeded,
            Some(ModelError::ContextOverflow("full".into())),
        );
        assert_eq!(
            finish(r, None),
            Err(StepError::Incomplete(FinishReason::ContextWindowExceeded))
        );
    }

    #[test]
    fn a_failed_model_call_is_a_model_error() {
        let r = response(FinishReason::Error, Some(ModelError::Auth("no".into())));
        assert_eq!(
            finish(r, None),
            Err(StepError::Model(ModelError::Auth("no".into())))
        );
    }
}
