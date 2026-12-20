//! Optional orchestration policies for agent teams.

pub use crate::agent::transfer::{HistoryTransfer, HistoryTransferEvent, ToolExchangeNote};

mod handoff;

pub use handoff::{FinalResponder, HandoffError, HandoffTeam};
