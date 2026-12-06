//! Workflow layer: ordered steps that pass JSON from one to the next.
//!
//! A [`Step`] takes a JSON value and returns a JSON value. A [`Workflow`] runs steps in
//! order and reports a named [`StepOutcome`] for each. Sequential only: there are no graphs,
//! branches or checkpoints.

mod agent_step;
mod run;
mod schema;
mod step;

pub use agent_step::AgentStep;
pub use run::{
    StepOutcome, StepRecord, StepSchemas, Workflow, WorkflowBuildError, WorkflowBuilder,
    WorkflowOutcome,
};
pub use step::{
    FnStep, Step, StepContext, StepError, StepStatus, WorkflowEvent, WorkflowEventKind,
    function_step,
};
