//! Optional orchestration policies for agent teams.

pub use crate::agent::transfer::{HistoryTransfer, HistoryTransferEvent, ToolExchangeNote};

mod handoff;
mod review;

pub use handoff::{FinalResponder, HandoffError, HandoffTeam};

pub use review::{
    Exhaustion, GenerationInput, OnExhausted, Review, ReviewResult, Revision, Verdict,
};

mod plan;

pub use plan::{
    PlanFailure, PlanReport, PlanResult, PlanStage, PlanSynthesis, PlanWorkerInput, PlannerInput,
    SequentialPlan, SequentialPlanner,
};

mod fan_out;
mod synthesis;

pub use fan_out::{
    FanOut, FanOutEvent, FanOutItem, FanOutReport, ItemEvidence, ItemFailure, ItemOutcome,
    JoinPolicy,
};
pub use synthesis::{SynthesisConfigError, Synthesize};
