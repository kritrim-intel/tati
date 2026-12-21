//! Agent layer: a model, instructions and tools, run in a loop.
//!
//! An [`Agent`] is stateless and cheap to share. Build one with [`Agent::builder`]; run it
//! with a [`Context`] that carries the conversation. [`Agent::run`] returns the final
//! [`AgentResponse`]; [`Agent::run_stream`] yields [`AgentEvent`]s as they happen.

mod as_tool;
mod builder;
mod delegate;
mod history;
mod plugin;
#[cfg(feature = "tools")]
mod subagent;
#[cfg(feature = "orchestration")]
pub(crate) mod transfer;

use std::sync::Arc;

use tokio_util::sync::CancellationToken;

pub use as_tool::{AgentTool, DEFAULT_MAX_RESULT_CHARS};
#[cfg(feature = "orchestration")]
pub(crate) use builder::submission_tool;
pub use builder::{AgentBuildError, AgentBuilder};
pub use delegate::{DelegateBudget, DelegateBuildError, DelegateTool, DelegateToolBuilder};
pub use history::{HistoryInheritance, HistorySelector};
pub use plugin::Plugin;
#[cfg(feature = "tools")]
pub use subagent::{SubagentBuildError, SubagentTool, SubagentToolBuilder};

pub use crate::runtime::{
    AgentEvent, AgentResponse, AgentStream, CancelPolicy, CharTokenEstimator, Context,
    ContextBudget, ContextPolicy, DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome,
    Interrupt, ParentRef, Pause, ReplacementTool, ResumeError, RunLimits, SlidingWindow,
    TokenEstimator, ToolDenial, ToolExecution, ToolRepairPolicy,
};

use crate::error::{Error, Result};
use crate::message::ToolCall;
use crate::model::ChatModel;
use crate::runtime::{self, LoopConfig};
use crate::tool::LiveTools;
use serde_json::Value;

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

    /// The agent's tools. Add or remove tools at any time; runs pick the change up at their
    /// next model call. Clones of the agent, and tools made from it with
    /// [`as_tool`](Agent::as_tool), share the list.
    pub fn tools(&self) -> &LiveTools {
        &self.config.tools
    }

    /// Run the agent on `task` and wait for the final response.
    ///
    /// Fails with `Error::Resume` when `context` is paused (see [`resume`](Agent::resume)).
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
        if context.pause.is_some() {
            return Err(ResumeError::Paused.into());
        }
        finish(self.run_stream_with_cancel(task, context, cancel)).await
    }

    /// Call one of the agent's tools yourself, with no model call.
    ///
    /// The call goes the way a model's call goes: the name is resolved, the arguments are
    /// checked, hooks run and a tool that needs approval pauses (answer with
    /// [`resume`](Agent::resume), which then also ends without a model call). The call and its
    /// result are appended to `context`, so the model sees them in later runs.
    /// `response.message` is the result; a failed call is a result with `is_error`.
    ///
    /// Fails with `Error::Resume` when `context` is paused.
    pub async fn call_tool(
        &self,
        name: impl Into<String>,
        args: Value,
        context: Context,
    ) -> Result<AgentResponse> {
        self.call_tool_with_cancel(name, args, context, CancellationToken::new())
            .await
    }

    /// Like [`call_tool`](Agent::call_tool) with a cancellation token.
    pub async fn call_tool_with_cancel(
        &self,
        name: impl Into<String>,
        args: Value,
        context: Context,
        cancel: CancellationToken,
    ) -> Result<AgentResponse> {
        if context.pause.is_some() {
            return Err(ResumeError::Paused.into());
        }
        finish(self.call_tool_stream(name, args, context, cancel)).await
    }

    /// Like [`call_tool`](Agent::call_tool), streaming events such as the tool's progress. A
    /// paused `context` ends at once with `FinishReason::Interrupt` and runs nothing.
    pub fn call_tool_stream(
        &self,
        name: impl Into<String>,
        args: Value,
        context: Context,
        cancel: CancellationToken,
    ) -> AgentStream {
        let call = ToolCall::new("", name, args);
        runtime::spawn_call(self.config.clone(), context, call, cancel)
    }

    /// Carry on a paused run (`FinishReason::Interrupt`). `answers` pairs every waiting
    /// [`Interrupt::id`] with its answer; a built-in approval takes `true`, or
    /// `{"approved": false, "reason": ".."}`. Calls that finished before the pause are not run
    /// again; the waiting ones run **from the start**.
    ///
    /// `response.usage` covers the resumed part only; `response.iterations` counts the whole
    /// run. The pause is data in the context, so a crash while resuming leaves the saved copy
    /// as it was, and resuming that copy runs the waiting calls again.
    pub async fn resume(
        &self,
        context: Context,
        answers: impl IntoIterator<Item = (String, Value)>,
    ) -> Result<AgentResponse> {
        self.resume_with_cancel(context, answers, CancellationToken::new())
            .await
    }

    /// Like [`resume`](Agent::resume) with a cancellation token.
    pub async fn resume_with_cancel(
        &self,
        context: Context,
        answers: impl IntoIterator<Item = (String, Value)>,
        cancel: CancellationToken,
    ) -> Result<AgentResponse> {
        finish(self.resume_stream_with_cancel(context, answers, cancel)?).await
    }

    /// Like [`resume`](Agent::resume), streaming events. Answers that do not fit are reported
    /// before anything starts.
    pub fn resume_stream(
        &self,
        context: Context,
        answers: impl IntoIterator<Item = (String, Value)>,
    ) -> std::result::Result<AgentStream, ResumeError> {
        self.resume_stream_with_cancel(context, answers, CancellationToken::new())
    }

    /// Like [`resume_stream`](Agent::resume_stream) with a cancellation token.
    pub fn resume_stream_with_cancel(
        &self,
        context: Context,
        answers: impl IntoIterator<Item = (String, Value)>,
        cancel: CancellationToken,
    ) -> std::result::Result<AgentStream, ResumeError> {
        runtime::spawn_resume(self.config.clone(), context, answers, cancel)
    }

    pub(crate) fn supports_durable_run(&self) -> bool {
        self.config.background.is_none()
    }

    pub(crate) fn durable_stream(
        &self,
        context: Context,
        start: runtime::Start,
        cancel: CancellationToken,
        journal: crate::session::durable::Handle,
        meter: Option<crate::tool::UsageSink>,
    ) -> AgentStream {
        runtime::spawn_durable(self.config.clone(), context, start, cancel, journal, meter)
    }

    pub(crate) fn run_stream_metered(
        &self,
        task: String,
        context: Context,
        cancel: CancellationToken,
        meter: crate::tool::UsageSink,
    ) -> AgentStream {
        runtime::spawn_child(
            self.config.clone(),
            context,
            runtime::Start::Task(task),
            cancel,
            None,
            Some(meter),
            None,
        )
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn has_submission(&self) -> bool {
        self.config.submit_tool.is_some()
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn backgrounds_tool(&self, name: &str) -> bool {
        self.config
            .background
            .as_ref()
            .is_some_and(|policy| policy.contains(name))
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn scoped_tools(
        &self,
        tools: crate::tool::ToolSet,
        preferred_stop_tool: &str,
        submission: Option<Arc<dyn crate::tool::Tool>>,
    ) -> Self {
        let mut config = (*self.config).clone();
        config.tools = LiveTools::new(tools);
        config.preferred_stop_tool = Some(preferred_stop_tool.to_owned());
        if let Some(submission) = submission {
            config.submit_tool = Some(submission);
        }
        Self {
            name: self.name.clone(),
            config: Arc::new(config),
        }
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

/// Wait for the response of a run.
async fn finish(mut stream: AgentStream) -> Result<AgentResponse> {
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
