//! Optional orchestration policies for agent teams.

pub use crate::agent::transfer::{HistoryTransfer, HistoryTransferEvent, ToolExchangeNote};

mod handoff;
mod review;

pub use handoff::{FinalResponder, HandoffError, HandoffTeam};

pub use review::{
    Exhaustion, GenerationInput, OnExhausted, Review, ReviewResult, Revision, Verdict,
};
