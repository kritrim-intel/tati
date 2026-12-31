//! Runtime: what an agent run is made of. The run [`Context`], the [`AgentEvent`]s the loop
//! emits, the [`AgentResponse`] it ends with, and the loop itself (private; reach it through
//! [`Agent`](crate::agent::Agent)).

mod background;
mod budget;
mod context;
mod event;
mod executor;
mod hook;
mod limits;
mod pause;
mod projection;
mod repair;
mod summary;

#[cfg(feature = "orchestration")]
pub(crate) use crate::model::request_tokens;
pub use background::BackgroundPolicy;
pub use budget::{CharTokenEstimator, ContextBudget, ContextPolicy, SlidingWindow, TokenEstimator};
pub use context::Context;
pub use event::{AgentEvent, AgentResponse, RunSummary, ToolStats};
pub use executor::{AgentStream, CancelPolicy, ToolExecution};
pub(crate) use executor::{
    LoopConfig, Start, answered, spawn, spawn_call, spawn_child, spawn_durable, spawn_resume,
};
#[cfg(feature = "orchestration")]
pub(crate) use hook::next_run_id;
pub use hook::{
    DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, MAX_CONTRIBUTION_CHARS,
    ParentRef, ReplacementTool, ToolDenial,
};
pub use limits::RunLimits;
pub(crate) use pause::INTERRUPTED;
pub(crate) use pause::PausedCall;
pub use pause::{Interrupt, PAUSE_VERSION, Pause, ResumeError};
pub use repair::ToolRepairPolicy;
pub use summary::{Summary, SummaryPolicy};
