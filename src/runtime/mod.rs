//! Runtime: what an agent run is made of. The run [`Context`], the [`AgentEvent`]s the loop
//! emits, the [`AgentResponse`] it ends with, and the loop itself (private; reach it through
//! [`Agent`](crate::agent::Agent)).

mod budget;
mod context;
mod event;
mod executor;
mod hook;
mod projection;
mod repair;

pub use budget::{CharTokenEstimator, ContextBudget, ContextPolicy, SlidingWindow, TokenEstimator};
pub use context::Context;
pub use event::{AgentEvent, AgentResponse};
pub use executor::{AgentStream, CancelPolicy};
pub(crate) use executor::{LoopConfig, spawn, spawn_child};
pub use hook::{
    DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, MAX_CONTRIBUTION_CHARS,
    ParentRef, ToolDenial,
};
pub use repair::ToolRepairPolicy;
