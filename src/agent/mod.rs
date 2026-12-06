//! Agent layer: a model, instructions and tools, run in a loop.
//!
//! An [`Agent`] is stateless and cheap to share. Build one with [`Agent::builder`]; run it
//! with a [`Context`] that carries the conversation. [`Agent::run`] returns the final
//! [`AgentResponse`]; [`Agent::run_stream`] yields [`AgentEvent`]s as they happen.

mod as_tool;
mod builder;
mod delegate;

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

pub use as_tool::{AgentTool, DEFAULT_MAX_RESULT_CHARS};
pub use builder::{AgentBuildError, AgentBuilder};
pub use delegate::{DelegateBudget, DelegateBuildError, DelegateTool, DelegateToolBuilder};

pub use crate::runtime::{
    AgentEvent, AgentResponse, AgentStream, CancelPolicy, CharTokenEstimator, Context,
    ContextBudget, ContextPolicy, DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome,
    ParentRef, SlidingWindow, TokenEstimator, ToolDenial, ToolRepairPolicy,
};

use crate::error::{Error, Result};
use crate::model::ChatModel;
use crate::runtime::{self, LoopConfig};

/// A model plus instructions and tools. Create it with [`Agent::builder`].
pub struct Agent {
    name: String,
    config: Arc<LoopConfig>,
}

impl Agent {
    /// Start building an agent.
    pub fn builder(name: impl Into<String>, model: Arc<dyn ChatModel>) -> AgentBuilder {
        AgentBuilder::new(name, model)
    }

    /// The agent's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Expose this agent as a tool a parent agent can call. See [`AgentTool`].
    ///
    /// The tool takes one `task` string argument. Each call runs this agent on a fresh
    /// [`Context`] and returns its final text, capped at
    /// [`DEFAULT_MAX_RESULT_CHARS`] characters unless changed with
    /// [`AgentTool::max_result_chars`].
    pub fn as_tool(&self, name: impl Into<String>, description: impl Into<String>) -> AgentTool {
        AgentTool::new(self.config.clone(), name.into(), description.into())
    }

    /// Run the agent on `task` and wait for the final response.
    ///
    /// The task is appended to `context` as a user message. The returned response holds the
    /// updated context. A failed model call is reported in the response, not as `Err`;
    /// `Err` means the run itself died (for example the model implementation panicked).
    pub async fn run(&self, task: impl Into<String>, context: Context) -> Result<AgentResponse> {
        self.run_with_cancel(task, context, CancellationToken::new())
            .await
    }

    /// Like [`run`](Agent::run), ending early with `FinishReason::Cancelled` when `cancel`
    /// fires.
    pub async fn run_with_cancel(
        &self,
        task: impl Into<String>,
        context: Context,
        cancel: CancellationToken,
    ) -> Result<AgentResponse> {
        let mut stream = self.run_stream_with_cancel(task, context, cancel);
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::Done(response) => return Ok(*response),
                AgentEvent::HookFailed(error) => return Err(Error::Hook(error)),
                _ => {}
            }
        }
        Err(Error::Agent(
            "the run ended without a final response".into(),
        ))
    }

    /// Run the agent and stream its events. Must be called inside a tokio runtime. The
    /// stream ends after [`AgentEvent::Done`]; dropping it aborts the run.
    pub fn run_stream(&self, task: impl Into<String>, context: Context) -> AgentStream {
        self.run_stream_with_cancel(task, context, CancellationToken::new())
    }

    /// Like [`run_stream`](Agent::run_stream) with a cancellation token.
    pub fn run_stream_with_cancel(
        &self,
        task: impl Into<String>,
        context: Context,
        cancel: CancellationToken,
    ) -> AgentStream {
        runtime::spawn(self.config.clone(), context, task.into(), cancel)
    }
}
