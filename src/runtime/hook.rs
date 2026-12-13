//! Runtime hooks: ordered, async observers of a run that can also deny, change or retry a tool
//! call, replace its result and add a bounded piece of text to a model request.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde_json::{Map, Value};
use thiserror::Error;

use crate::error::ModelError;
use crate::message::{Message, ToolCall, Usage};
use crate::model::{ChatRequest, FinishReason, RetryEvent, Timing};
use crate::tool::{Tool, ToolOutput};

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

/// A tool a hook puts in place of the one the model asked for, with
/// [`HookOutcome::RunTool`]. It need not be registered with the agent.
#[derive(Clone)]
pub struct ReplacementTool(pub(crate) Arc<dyn Tool>);

impl ReplacementTool {
    /// Wrap a tool.
    pub fn new(tool: impl Tool + 'static) -> Self {
        Self(Arc::new(tool))
    }

    /// Wrap an already shared tool.
    pub fn shared(tool: Arc<dyn Tool>) -> Self {
        Self(tool)
    }
}

impl fmt::Debug for ReplacementTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("ReplacementTool")
            .field(&self.0.name())
            .finish()
    }
}

/// Equal when they are the same tool object.
impl PartialEq for ReplacementTool {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ReplacementTool {}

/// What a hook answers. Only the answers that fit the event count: `DenyTool`, `ReplaceCall`
/// and `RunTool` for `BeforeToolCall`, `ReplaceResult` and `RetryTool` for `AfterToolCall`,
/// `AddToRequest` for `PrepareRequest`; any other pairing is ignored. `Interrupt` also belongs
/// to `BeforeToolCall`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum HookOutcome {
    /// Carry on (the usual answer).
    #[default]
    Continue,
    /// Do not run this tool call; later hooks do not see it before dispatch.
    DenyTool(ToolDenial),
    /// Run this call instead: its name and arguments replace the model's, its id is ignored.
    /// The arguments are validated against the tool again, and its approval rule applies.
    /// Later hooks see the changed call.
    ReplaceCall(ToolCall),
    /// Run this tool instead, with the call's arguments (validated against its schema). It
    /// stays selected even if a later hook changes the call's name.
    RunTool(ReplacementTool),
    /// Give the model this result instead. Later hooks see it.
    ReplaceResult(ToolOutput),
    /// Run the call again, starting over from the before-call hooks with the model's call.
    /// Only a call that ran can be retried, and a run has a bounded number of retries (see
    /// `AgentBuilder::max_tool_retries`); past it the result stands.
    RetryTool,
    /// Pause the run and ask the caller about this call. On resume the hooks run again and
    /// read the answer with [`HookEvent::answer`]; a hook that asks again pauses again, so
    /// check for the answer first. A denial from any hook wins over a pause.
    Interrupt {
        /// Tells questions about one call apart; `approval` is reserved.
        name: String,
        /// Shown to whoever answers.
        reason: Value,
    },
    /// Add this text to the end of the system prompt of the next model request. It counts
    /// against the context budget like the rest of the system prompt, and the text hooks add
    /// to one call is capped at [`MAX_CONTRIBUTION_CHARS`].
    AddToRequest(String),
}

/// One thing that happened in a run, with where it happened.
///
/// `turn` is the model-call iteration (1-based; zero before the first). `attempt` is the
/// request attempt within the turn (1-based; more than one only when a context overflow was
/// recovered; zero outside a model call). For tool call events it is instead the number of
/// retries before this one: zero the first time. `position` is the tool call's index in the model's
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
    /// Answers given so far for this tool call (see [`HookOutcome::Interrupt`]). Empty unless
    /// the run was resumed.
    pub answers: Map<String, Value>,
}

impl HookEvent {
    /// The answer to the question `name` about this tool call, if one was given.
    pub fn answer(&self, name: &str) -> Option<&Value> {
        self.answers.get(name)
    }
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
        /// How long the call took, when it succeeded and the model measures it.
        timing: Option<Timing>,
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
    /// Old turns were summarised before this model call.
    ContextSummarized {
        /// Messages the summary newly covers.
        summarised_messages: usize,
        /// Estimated tokens of the summary.
        summary_tokens: usize,
    },
    /// A malformed tool call was rejected; the next turn is the corrective one.
    ToolRepair {
        /// What was wrong, as told to the model.
        problem: String,
    },
    /// A final answer did not have the checked shape; the next turn is the corrective one.
    OutputRepair {
        /// What was wrong, as told to the model.
        problem: String,
    },
    /// A tool call is about to be dispatched; a hook may deny it with
    /// [`HookOutcome::DenyTool`] or change it with [`HookOutcome::ReplaceCall`] or
    /// [`HookOutcome::RunTool`].
    BeforeToolCall {
        /// The call.
        call: ToolCall,
    },
    /// A tool call has a result (it ran, was denied, was cancelled or needs approval). A hook
    /// may answer with [`HookOutcome::ReplaceResult`] or [`HookOutcome::RetryTool`].
    AfterToolCall {
        /// The call as it ran, with any change hooks made.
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
