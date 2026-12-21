//! Workflow layer: ordered steps that pass JSON from one to the next.
//!
//! A [`Step`] takes a JSON value and returns a JSON value. A [`Workflow`] runs its nodes in
//! order and reports a named [`StepOutcome`] for each: a step, a parallel group of steps, or a
//! branch that runs one of its arms. A run can save a checkpoint after each node and resume from
//! it. There are no cycles.

mod agent_step;
mod answer;
mod checkpoint;
mod conformance;
mod run;
mod schema;
mod step;
mod typed;

pub use agent_step::AgentStep;
pub use answer::{Answers, Request};
pub use checkpoint::{
    CHECKPOINT_VERSION, Checkpoint, CheckpointClaim, CheckpointEntry, CheckpointError,
    CheckpointInspection, CheckpointStatus, CheckpointStore, FileCheckpointStore, NodeSchemas,
    RunId,
};
pub use conformance::{CheckpointConformanceError, check_checkpoint_store};
#[cfg(feature = "orchestration")]
pub(crate) use run::CatchUnwind;
pub use run::{
    MeasuredWorkflowOutcome, StepOutcome, StepRecord, StepSchemas, Workflow, WorkflowBuildError,
    WorkflowBuilder, WorkflowOutcome,
};
#[cfg(feature = "orchestration")]
pub(crate) use step::Observer;
pub use step::{
    FnStep, Step, StepContext, StepError, StepStatus, WorkflowEvent, WorkflowEventKind,
    function_step,
};

pub use typed::{
    FailureKind, Runnable, TypedOutcome, TypedStep, TypedWorkflow, TypedWorkflowBuilder,
};

mod typed_agent;

#[cfg(feature = "orchestration")]
pub(crate) use typed_agent::decode_submission;
pub use typed_agent::{TypedAgent, TypedAgentStep};
