//! Runtime hooks: ordered, async observers of a run that can also deny a tool call and add a
//! bounded piece of text to a model request.

use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use thiserror::Error;

use crate::error::ModelError;
use crate::message::{Message, ToolCall, Usage};
use crate::model::{ChatRequest, FinishReason, RetryEvent};
use crate::tool::ToolOutput;

/// Most characters of request text hooks may add to one model call, summed over all hooks.
/// Longer contributions are cut at a character boundary.
pub const MAX_CONTRIBUTION_CHARS: usize = 4_000;

static NEXT_RUN_ID: AtomicU64 = AtomicU64::new(1);

/// A process-unique id for one run.
pub(crate) fn next_run_id() -> u64 {
    NEXT_RUN_ID.fetch_add(1, Ordering::Relaxed)
}

/// A hook failed. It is a framework error: the run stops and `Agent::run` returns
/// `Err(Error::Hook(..))`; a stream ends with `AgentEvent::HookFailed`. The run-end hooks do
/// not run after a hook fault.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("hook failed: {message}")]
pub struct HookError {
    message: String,
}

impl HookError {
    /// A hook fault with a human-readable message.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// The message the hook gave.
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Why a hook denied a tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DenialReason {
    /// A rule of the application forbids this call.
    Policy,
    /// The caller is not allowed to use this tool or these arguments.
    Permission,
    /// Any other reason.
    Other,
}

impl DenialReason {
    fn label(self) -> &'static str {
        match self {
            DenialReason::Policy => "policy",
            DenialReason::Permission => "permission",
            DenialReason::Other => "other",
        }
    }
}

/// A hook's refusal of one tool call. The tool does not run; the model sees an error result
/// built from this.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDenial {
    /// Why the call was denied.
    pub reason: DenialReason,
    /// What the model is told.
    pub message: String,
}

impl ToolDenial {
    /// A denial with a reason and a message for the model.
    pub fn new(reason: DenialReason, message: impl Into<String>) -> Self {
        Self {
            reason,
            message: message.into(),
        }
    }

    /// The error result the model sees.
    pub(crate) fn output(&self) -> ToolOutput {
        ToolOutput::error(format!(
            "Error: tool call denied ({}): {}",
            self.reason.label(),
            self.message
        ))
    }
}

/// What a hook answers. Only the answers that fit the event count: `DenyTool` for
/// `BeforeToolCall`, `AddToRequest` for `PrepareRequest`; any other pairing is ignored.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum HookOutcome {
    /// Carry on (the usual answer).
    #[default]
    Continue,
    /// Do not run this tool call; later hooks do not see it before dispatch.
    DenyTool(ToolDenial),
    /// Add this text to the end of the system prompt of the next model request. It counts
    /// against the context budget like the rest of the system prompt, and the text hooks add
    /// to one call is capped at [`MAX_CONTRIBUTION_CHARS`].
    AddToRequest(String),
}

/// One thing that happened in a run, with where it happened.
///
/// `turn` is the model-call iteration (1-based; zero before the first). `attempt` is the
/// request attempt within the turn (1-based; more than one only when a context overflow was
/// recovered; zero outside a model call). `position` is the tool call's index in the model's
/// batch; it is set for tool call events only. A provider call id can repeat, so use these
/// rather than the id to tell calls apart.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct HookEvent {
    /// Process-unique id of the run.
    pub run_id: u64,
    /// Name of the agent running.
    pub agent: String,
    /// Model-call iteration.
    pub turn: usize,
    /// Request attempt within the turn.
    pub attempt: usize,
    /// Index of the tool call in its batch.
    pub position: Option<usize>,
    /// What happened.
    pub kind: HookKind,
    /// The tool call of another run that started this one, when the run is a delegated
    /// child (see `Agent::as_tool`). `None` for a top-level run.
    pub parent: Option<ParentRef>,
}

/// Where a delegated child run came from: the parent run's tool call that started it.
///
/// A provider call id can repeat, so `(run_id, turn, position)` (the parent run, its
/// model-call iteration and the call's index in that batch) identifies the call.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ParentRef {
    /// Process-unique id of the parent run.
    pub run_id: u64,
    /// Name of the parent agent.
    pub agent: String,
    /// Model-call iteration of the parent whose reply made the call.
    pub turn: usize,
    /// Id of the parent's tool call, as the model gave it.
    pub call_id: String,
    /// Index of that call in the parent's tool batch.
    pub position: usize,
}

impl ParentRef {
    pub(crate) fn new(
        run_id: u64,
        agent: impl Into<String>,
        turn: usize,
        call_id: impl Into<String>,
        position: usize,
    ) -> Self {
        Self {
            run_id,
            agent: agent.into(),
            turn,
            call_id: call_id.into(),
            position,
        }
    }
}

/// What a [`HookEvent`] reports. Non-exhaustive: match with a wildcard arm.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum HookKind {
    /// The run began.
    RunStart {
        /// The task text.
        task: String,
    },
    /// A model call is about to be prepared; a hook may answer with
    /// [`HookOutcome::AddToRequest`]. Once per turn.
    PrepareRequest,
    /// A request is about to be sent, exactly as the model will receive it (after context
    /// projection and any hook contribution).
    BeforeModelCall {
        /// The request.
        request: ChatRequest,
    },
    /// A request finished (or failed, or was cancelled).
    AfterModelCall {
        /// Why the model stopped; `None` when the call failed.
        finish_reason: Option<FinishReason>,
        /// Usage of this attempt (zero when it failed).
        usage: Usage,
        /// The reply, when there was one.
        message: Option<Message>,
        /// The failure, when there was one.
        error: Option<ModelError>,
    },
    /// The `Retry` wrapper is about to wait before trying the same request again.
    Retry(RetryEvent),
    /// The server refused a request as too large for the context window.
    ContextOverflow {
        /// The server's message.
        message: String,
        /// The context policy will try a smaller request next (it can still fail if the
        /// request cannot shrink).
        recovering: bool,
    },
    /// A malformed tool call was rejected; the next turn is the corrective one.
    ToolRepair {
        /// What was wrong, as told to the model.
        problem: String,
    },
    /// A tool call is about to be dispatched; a hook may deny it with
    /// [`HookOutcome::DenyTool`].
    BeforeToolCall {
        /// The call.
        call: ToolCall,
    },
    /// A tool call has a result (it ran, was denied, was cancelled or needs approval).
    AfterToolCall {
        /// The call.
        call: ToolCall,
        /// What the model will see.
        output: ToolOutput,
        /// Set when a hook denied the call.
        denial: Option<ToolDenial>,
    },
    /// The run finished. It also fires for a cancelled run, last of all.
    RunEnd {
        /// Why the run ended.
        finish_reason: FinishReason,
        /// Usage of this run.
        usage: Usage,
        /// Model-call iterations started.
        iterations: usize,
        /// The model failure that ended the run, if any.
        error: Option<ModelError>,
    },
}

/// An ordered observer of a run, registered with `AgentBuilder::hook`.
///
/// Hooks run in registration order, one at a time, inside the run: a slow hook slows the
/// run, and cancellation does not interrupt it. Dropping an `AgentStream` aborts the run at
/// once and runs no further hooks. A returned `Err` is a framework error (see
/// [`HookError`]); a denied tool call is not an error, answer [`HookOutcome::DenyTool`].
#[async_trait]
pub trait Hook: Send + Sync {
    /// Called for every event of a run.
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError>;
}
