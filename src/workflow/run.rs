//! [`Workflow`]: nodes run in order, with parallel groups and branches, and their outcomes.

use std::collections::HashSet;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};

use serde_json::{Map, Value};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::tool::validate_args;

use super::checkpoint::{Checkpoint, CheckpointEntry, CheckpointError, CheckpointStore, RunId};
use super::schema::check_enforceable;
use super::step::{
    Observer, Step, StepContext, StepError, StepStatus, WorkflowEvent, WorkflowEventKind,
};

/// A workflow could not be built.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum WorkflowBuildError {
    /// No steps were added.
    #[error("a workflow needs at least one step")]
    NoSteps,
    /// Two steps, groups or arms share a name.
    #[error("duplicate step name `{0}`")]
    DuplicateStep(String),
    /// A step's input or output schema uses something the validator cannot enforce.
    #[error("step `{step}`: the {which} schema cannot be enforced: {reason}")]
    UnsupportedSchema {
        /// The step the schema belongs to.
        step: String,
        /// `"input"` or `"output"`.
        which: &'static str,
        /// What is wrong.
        reason: String,
    },
    /// A parallel group or a branch has no steps or arms.
    #[error("`{0}` needs at least one step or arm")]
    EmptyGroup(String),
    /// A step or the workflow has an empty name.
    #[error("names must not be empty")]
    EmptyName,
}

/// How one step ended.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum StepOutcome {
    /// The step produced this value.
    Completed(Value),
    /// The step failed.
    Failed(StepError),
    /// The step was cancelled.
    Cancelled,
    /// An earlier step failed or was cancelled, so this one never started.
    NotRun,
}

/// A node's name and outcome.
#[derive(Debug, Clone, PartialEq)]
pub struct StepRecord {
    /// Node name: a step's name, a parallel group's name or a branch's name.
    pub name: String,
    /// How it ended.
    pub outcome: StepOutcome,
}

/// The result of a workflow run: one record per node, in order.
#[derive(Debug, Clone, PartialEq)]
pub struct WorkflowOutcome {
    /// Workflow name.
    pub workflow: String,
    /// Every node, in order, including those that did not run. A parallel group's value maps
    /// each child's name to its output; a branch's value is the chosen arm's output.
    pub steps: Vec<StepRecord>,
}

impl WorkflowOutcome {
    /// The final value: the last node's output, only when every node completed.
    pub fn value(&self) -> Option<&Value> {
        if !self.is_completed() {
            return None;
        }
        match self.steps.last().map(|r| &r.outcome) {
            Some(StepOutcome::Completed(v)) => Some(v),
            _ => None,
        }
    }

    /// Whether every node completed.
    pub fn is_completed(&self) -> bool {
        self.steps
            .iter()
            .all(|r| matches!(r.outcome, StepOutcome::Completed(_)))
    }

    /// The outcome of the node called `name`.
    pub fn step(&self, name: &str) -> Option<&StepOutcome> {
        self.steps
            .iter()
            .find(|r| r.name == name)
            .map(|r| &r.outcome)
    }
}

/// Optional JSON schemas a step's input and output must match. Schemas are used as written:
/// an object accepts extra properties unless it says `additionalProperties: false`, and a
/// boolean schema is honored (`false` rejects everything). Schemas that use keywords the
/// validator cannot enforce (`$ref`, `pattern`, `format`, `minItems`, ...) make
/// [`WorkflowBuilder::build`] fail with [`WorkflowBuildError::UnsupportedSchema`].
#[derive(Debug, Clone, Default)]
pub struct StepSchemas {
    input: Option<Value>,
    output: Option<Value>,
}

impl StepSchemas {
    /// No schemas.
    pub fn new() -> Self {
        Self::default()
    }

    /// Check the step's input before it runs.
    #[must_use]
    pub fn input(mut self, schema: Value) -> Self {
        self.input = Some(schema);
        self
    }

    /// Check the step's output before the next node starts.
    #[must_use]
    pub fn output(mut self, schema: Value) -> Self {
        self.output = Some(schema);
        self
    }
}

struct Slot {
    /// The name read once at build, so a step cannot rename itself after validation.
    name: String,
    step: Box<dyn Step>,
    schemas: StepSchemas,
}

impl Slot {
    fn new(step: Box<dyn Step>, schemas: StepSchemas) -> Self {
        Self {
            name: step.name().to_owned(),
            step,
            schemas,
        }
    }
}

/// A child of a parallel group, boxed so the group can poll them together.
type ChildFuture<'a> = Pin<Box<dyn Future<Output = Result<Value, StepError>> + Send + 'a>>;

/// Chooses the arm a branch runs from its input: the arm's name, or `None` for no arm.
type Selector = Box<dyn Fn(&Value) -> Option<String> + Send + Sync>;

/// One node of a workflow.
enum Node {
    /// A single step.
    Step(Slot),
    /// Children run concurrently on the same input.
    Parallel { name: String, steps: Vec<Slot> },
    /// One arm runs, chosen from the input.
    Branch {
        name: String,
        select: Selector,
        arms: Vec<Slot>,
    },
}

impl Node {
    fn name(&self) -> &str {
        match self {
            Node::Step(slot) => &slot.name,
            Node::Parallel { name, .. } | Node::Branch { name, .. } => name,
        }
    }

    /// The steps that run as part of this node (the node itself for a single step).
    fn children(&self) -> Vec<&Slot> {
        match self {
            Node::Step(slot) => vec![slot],
            Node::Parallel { steps, .. } => steps.iter().collect(),
            Node::Branch { arms, .. } => arms.iter().collect(),
        }
    }
}

/// Builds a [`Workflow`].
pub struct WorkflowBuilder {
    name: String,
    nodes: Vec<Node>,
    observer: Option<Observer>,
}

impl WorkflowBuilder {
    /// Append a step.
    #[must_use]
    pub fn step(self, step: impl Step + 'static) -> Self {
        self.step_checked(step, StepSchemas::new())
    }

    /// Append a step whose input and/or output is validated against JSON schemas.
    #[must_use]
    pub fn step_checked(mut self, step: impl Step + 'static, schemas: StepSchemas) -> Self {
        self.nodes
            .push(Node::Step(Slot::new(Box::new(step), schemas)));
        self
    }

    /// Append a parallel group. Every step gets the same input and they run concurrently; the
    /// group's output maps each step's name to its output. Fail-fast: the first step to fail
    /// cancels the others, which end as cancelled, and the group fails with that error. The
    /// steps are not schema-checked.
    #[must_use]
    pub fn parallel(mut self, name: impl Into<String>, steps: Vec<Box<dyn Step>>) -> Self {
        let steps = steps
            .into_iter()
            .map(|step| Slot::new(step, StepSchemas::new()))
            .collect();
        self.nodes.push(Node::Parallel {
            name: name.into(),
            steps,
        });
        self
    }

    /// Append a branch. `select` reads the input and returns the name of one arm, which then
    /// runs with the same input; the branch's output is that arm's output. No arm chosen, or
    /// an unknown name, fails the branch. The arms are not schema-checked.
    #[must_use]
    pub fn branch(
        mut self,
        name: impl Into<String>,
        select: impl Fn(&Value) -> Option<String> + Send + Sync + 'static,
        arms: Vec<Box<dyn Step>>,
    ) -> Self {
        let arms = arms
            .into_iter()
            .map(|arm| Slot::new(arm, StepSchemas::new()))
            .collect();
        self.nodes.push(Node::Branch {
            name: name.into(),
            select: Box::new(select),
            arms,
        });
        self
    }

    /// Receive a [`WorkflowEvent`] when a step starts, for every event of an agent step's
    /// run, and when a step finishes. Called inline from the workflow's task: keep it fast.
    #[must_use]
    pub fn observer(mut self, observer: impl Fn(&WorkflowEvent) + Send + Sync + 'static) -> Self {
        self.observer = Some(Arc::new(observer));
        self
    }

    /// Validate and build.
    pub fn build(self) -> Result<Workflow, WorkflowBuildError> {
        if self.name.is_empty() {
            return Err(WorkflowBuildError::EmptyName);
        }
        if self.nodes.is_empty() {
            return Err(WorkflowBuildError::NoSteps);
        }
        let mut seen = HashSet::new();
        for node in &self.nodes {
            if node.name().is_empty() {
                return Err(WorkflowBuildError::EmptyName);
            }
            // Group and branch names share the namespace with the steps inside them, so
            // every outcome name is unique.
            let is_group = !matches!(node, Node::Step(_));
            if is_group && !seen.insert(node.name()) {
                return Err(WorkflowBuildError::DuplicateStep(node.name().to_owned()));
            }
            if is_group && node.children().is_empty() {
                return Err(WorkflowBuildError::EmptyGroup(node.name().to_owned()));
            }
            for slot in node.children() {
                if slot.name.is_empty() {
                    return Err(WorkflowBuildError::EmptyName);
                }
                if !seen.insert(slot.name.as_str()) {
                    return Err(WorkflowBuildError::DuplicateStep(slot.name.clone()));
                }
                for (which, schema) in [
                    ("input", &slot.schemas.input),
                    ("output", &slot.schemas.output),
                ] {
                    if let Some(schema) = schema {
                        check_enforceable(schema).map_err(|reason| {
                            WorkflowBuildError::UnsupportedSchema {
                                step: slot.name.clone(),
                                which,
                                reason,
                            }
                        })?;
                    }
                }
            }
        }
        Ok(Workflow {
            name: self.name,
            nodes: self.nodes,
            observer: self.observer,
        })
    }
}

/// Nodes that run in order: steps, parallel groups and branches. There are no cycles, so a
/// run is bounded by the number of nodes.
pub struct Workflow {
    name: String,
    nodes: Vec<Node>,
    observer: Option<Observer>,
}

impl Workflow {
    /// Start building a workflow.
    pub fn builder(name: impl Into<String>) -> WorkflowBuilder {
        WorkflowBuilder {
            name: name.into(),
            nodes: Vec::new(),
            observer: None,
        }
    }

    /// The workflow's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Run every node in order, feeding each output to the next node.
    ///
    /// A step's input schema is checked before it runs and its output schema before the next
    /// node starts. A failed, invalid or cancelled node ends the run: later nodes are
    /// [`StepOutcome::NotRun`] and earlier outcomes are kept. `cancel` reaches every step; once
    /// it fires, the next node is not started and is reported as cancelled. Nothing is
    /// persisted: use [`run_resumable`](Self::run_resumable) to keep progress.
    pub async fn run(&self, input: Value, cancel: CancellationToken) -> WorkflowOutcome {
        let mut records = Vec::with_capacity(self.nodes.len());
        let mut current = Some(input);
        for node in &self.nodes {
            let outcome = match current.take() {
                None => StepOutcome::NotRun,
                Some(_) if cancel.is_cancelled() => StepOutcome::Cancelled,
                Some(input) => match self.run_node(node, input, &cancel).await {
                    StepOutcome::Completed(value) => {
                        current = Some(value.clone());
                        StepOutcome::Completed(value)
                    }
                    other => other,
                },
            };
            records.push(StepRecord {
                name: node.name().to_owned(),
                outcome,
            });
        }
        WorkflowOutcome {
            workflow: self.name.clone(),
            steps: records,
        }
    }

    /// Like [`run`](Self::run), but saves a checkpoint to `store` after each node completes
    /// and, when `run` already has a checkpoint, resumes from it.
    ///
    /// A resumed run does not run the nodes its checkpoint records as completed: they are
    /// reported as `Completed` with the stored value, and the next node gets the last stored
    /// value as input. A node that failed or was cancelled is not recorded, so resuming a
    /// failed run runs that node again. A checkpoint for another workflow, another input or
    /// another node list is a [`CheckpointError::Mismatch`]: the run is not restarted silently.
    ///
    /// Delivery is at least once. A node that was running when the process died runs again on
    /// resume, so steps with side effects must be idempotent. A parallel group is one unit: a
    /// crash inside it reruns the whole group.
    pub async fn run_resumable(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: Value,
        cancel: CancellationToken,
    ) -> Result<WorkflowOutcome, CheckpointError> {
        let names: Vec<&str> = self.nodes.iter().map(Node::name).collect();
        let mut checkpoint = match store.load(run).await? {
            Some(saved) => {
                saved.verify(&self.name, &input, &names)?;
                saved
            }
            None => {
                // Record the input and the node list before anything runs, so a resume can
                // check them.
                let fresh = Checkpoint::new(
                    &self.name,
                    input.clone(),
                    names.iter().map(|name| (*name).to_owned()).collect(),
                );
                store.save(run, &fresh).await?;
                fresh
            }
        };

        let mut records = Vec::with_capacity(self.nodes.len());
        for entry in &checkpoint.completed {
            records.push(StepRecord {
                name: entry.name.clone(),
                outcome: StepOutcome::Completed(entry.output.clone()),
            });
        }
        let done = checkpoint.completed.len();
        let mut current = Some(match checkpoint.completed.last() {
            Some(entry) => entry.output.clone(),
            None => input,
        });

        for node in &self.nodes[done..] {
            let outcome = match current.take() {
                None => StepOutcome::NotRun,
                Some(_) if cancel.is_cancelled() => StepOutcome::Cancelled,
                Some(input) => match self.run_node(node, input, &cancel).await {
                    StepOutcome::Completed(value) => {
                        checkpoint.completed.push(CheckpointEntry {
                            name: node.name().to_owned(),
                            output: value.clone(),
                        });
                        store.save(run, &checkpoint).await?;
                        current = Some(value.clone());
                        StepOutcome::Completed(value)
                    }
                    other => other,
                },
            };
            records.push(StepRecord {
                name: node.name().to_owned(),
                outcome,
            });
        }
        Ok(WorkflowOutcome {
            workflow: self.name.clone(),
            steps: records,
        })
    }

    async fn run_node(&self, node: &Node, input: Value, cancel: &CancellationToken) -> StepOutcome {
        match node {
            Node::Step(slot) => to_outcome(self.run_slot(slot, input, cancel).await),
            Node::Parallel { steps, .. } => self.run_parallel(steps, input, cancel).await,
            Node::Branch { name, select, arms } => {
                let Some(arm_name) = select(&input) else {
                    return StepOutcome::Failed(StepError::Failed(format!(
                        "branch `{name}` chose no arm"
                    )));
                };
                match arms.iter().find(|arm| arm.name == arm_name) {
                    Some(arm) => to_outcome(self.run_slot(arm, input, cancel).await),
                    None => StepOutcome::Failed(StepError::Failed(format!(
                        "branch `{name}` has no arm `{arm_name}`"
                    ))),
                }
            }
        }
    }

    async fn run_parallel(
        &self,
        steps: &[Slot],
        input: Value,
        cancel: &CancellationToken,
    ) -> StepOutcome {
        // Cancelling the group stops the siblings; the run's own token is left alone. Steps in a
        // group stop cooperatively, like any step: a sibling that ignores the token delays the
        // group's result until it returns.
        let group = cancel.child_token();
        let first_failure: Mutex<Option<StepError>> = Mutex::new(None);
        let futures: Vec<ChildFuture<'_>> = steps
            .iter()
            .map(|slot| {
                let input = input.clone();
                let group = group.clone();
                let first_failure = &first_failure;
                Box::pin(async move {
                    let result = self.run_slot(slot, input, &group).await;
                    if let Err(error) = &result {
                        // Any child ending its group's run stops the siblings. Only a real
                        // failure is recorded, and only if the run itself was still live.
                        if !matches!(error, StepError::Cancelled) && !cancel.is_cancelled() {
                            first_failure
                                .lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .get_or_insert_with(|| error.clone());
                        }
                        group.cancel();
                    }
                    result
                })
                    as Pin<Box<dyn Future<Output = Result<Value, StepError>> + Send + '_>>
            })
            .collect();
        let results = JoinAll::new(futures).await;

        let failure = first_failure
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(error) = failure {
            return StepOutcome::Failed(error);
        }
        let mut values = Map::new();
        for (slot, result) in steps.iter().zip(results) {
            match result {
                Ok(value) => {
                    values.insert(slot.name.clone(), value);
                }
                // With no recorded failure, the only other ending is cancellation.
                Err(_) => return StepOutcome::Cancelled,
            }
        }
        StepOutcome::Completed(Value::Object(values))
    }

    async fn run_slot(
        &self,
        slot: &Slot,
        input: Value,
        cancel: &CancellationToken,
    ) -> Result<Value, StepError> {
        let ctx = StepContext::new(
            &self.name,
            &slot.name,
            cancel.clone(),
            self.observer.clone(),
        );
        let result = self.checked_run(slot, input, &ctx).await;
        ctx.emit(WorkflowEventKind::StepFinished(match &result {
            Ok(_) => StepStatus::Completed,
            Err(StepError::Cancelled) => StepStatus::Cancelled,
            Err(_) => StepStatus::Failed,
        }));
        result
    }

    async fn checked_run(
        &self,
        slot: &Slot,
        input: Value,
        ctx: &StepContext,
    ) -> Result<Value, StepError> {
        if let Some(schema) = &slot.schemas.input {
            validate_args(schema, &input).map_err(StepError::InvalidInput)?;
        }
        ctx.emit(WorkflowEventKind::StepStarted);
        // An observer may have cancelled: do not start the step then.
        if ctx.cancel().is_cancelled() {
            return Err(StepError::Cancelled);
        }
        let value = CatchUnwind(slot.step.run(input, ctx)).await?;
        if let Some(schema) = &slot.schemas.output {
            validate_args(schema, &value).map_err(StepError::InvalidOutput)?;
        }
        Ok(value)
    }
}

fn to_outcome(result: Result<Value, StepError>) -> StepOutcome {
    match result {
        Ok(value) => StepOutcome::Completed(value),
        Err(StepError::Cancelled) => StepOutcome::Cancelled,
        Err(error) => StepOutcome::Failed(error),
    }
}

/// Polls all futures until each has finished and returns their outputs in order. Used for
/// parallel groups, where every child is driven on the same task.
struct JoinAll<'a, T> {
    futures: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>,
    outputs: Vec<Option<T>>,
}

impl<'a, T> JoinAll<'a, T> {
    fn new(futures: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>) -> Self {
        let outputs = std::iter::repeat_with(|| None)
            .take(futures.len())
            .collect();
        Self { futures, outputs }
    }
}

impl<T: Unpin> Future for JoinAll<'_, T> {
    type Output = Vec<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut pending = false;
        for (future, output) in this.futures.iter_mut().zip(this.outputs.iter_mut()) {
            if output.is_none() {
                match future.as_mut().poll(cx) {
                    Poll::Ready(value) => *output = Some(value),
                    Poll::Pending => pending = true,
                }
            }
        }
        if pending {
            return Poll::Pending;
        }
        Poll::Ready(this.outputs.drain(..).flatten().collect())
    }
}

/// Turns a panic while polling a step into [`StepError::Panicked`].
struct CatchUnwind<F>(F);

impl<F: Future<Output = Result<Value, StepError>> + Unpin> Future for CatchUnwind<F> {
    type Output = Result<Value, StepError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let inner = &mut self.get_mut().0;
        match catch_unwind(AssertUnwindSafe(|| Pin::new(inner).poll(cx))) {
            Ok(poll) => poll,
            Err(payload) => Poll::Ready(Err(StepError::Panicked(panic_text(payload.as_ref())))),
        }
    }
}

fn panic_text(payload: &(dyn std::any::Any + Send)) -> String {
    payload
        .downcast_ref::<&str>()
        .map(|s| (*s).to_owned())
        .or_else(|| payload.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-text panic payload".to_owned())
}
