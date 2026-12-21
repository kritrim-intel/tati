//! [`Workflow`]: nodes run in order, with parallel groups and branches, and their outcomes.

use std::collections::HashSet;
use std::future::Future;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};
use std::time::{Duration, SystemTime};
use tokio::time::Instant;

use serde_json::{Map, Value};
use thiserror::Error;
use tokio_util::sync::CancellationToken;

use crate::message::Usage;
use crate::runtime::RunLimits;
use crate::tool::UsageSink;

use super::answer::{Answers, Request};
use super::checkpoint::{
    Checkpoint, CheckpointEntry, CheckpointError, CheckpointStatus, CheckpointStore, NodeSchemas,
    RunId,
};
use super::schema::{check_enforceable, validate_edge};
use super::step::{
    DurableStep, Observer, Step, StepContext, StepError, StepStatus, WorkflowEvent,
    WorkflowEventKind,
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
    /// A workflow step is waiting for typed answers.
    AwaitingAnswers(Vec<Request>),
    /// A durable agent step is waiting for answers.
    Paused(Vec<crate::runtime::Interrupt>),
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

/// A workflow outcome and accounting for this invocation.
#[derive(Debug, Clone, PartialEq)]
pub struct MeasuredWorkflowOutcome {
    /// The ordinary workflow result, including each node outcome.
    pub outcome: WorkflowOutcome,
    /// Tokens accounted for by the steps and their delegated agents.
    pub usage: Usage,
    /// Wall time of this invocation, including checkpoint I/O.
    pub elapsed: Duration,
    /// Some usage may be missing, for example after cancellation or checkpoint recovery.
    pub usage_incomplete: bool,
}

#[derive(Default)]
struct ExecutionLimits {
    step_timeout: Option<Duration>,
    deadline: Option<SystemTime>,
    parallel: Option<NonZeroUsize>,
    tokens: RunLimits,
}

impl ExecutionLimits {
    fn until_deadline(&self) -> Option<Duration> {
        self.deadline.map(|deadline| {
            deadline
                .duration_since(SystemTime::now())
                .unwrap_or_default()
        })
    }

    fn remaining(&self) -> Option<Duration> {
        self.step_timeout
            .into_iter()
            .chain(self.until_deadline())
            .min()
    }
}

struct Accounting {
    started: Instant,
    meter: UsageSink,
}

impl Accounting {
    fn new(limits: RunLimits) -> Self {
        Self {
            started: Instant::now(),
            meter: UsageSink::run(None, limits, Usage::default()),
        }
    }

    fn finish(self, outcome: WorkflowOutcome) -> MeasuredWorkflowOutcome {
        MeasuredWorkflowOutcome {
            outcome,
            usage: self.meter.close(),
            elapsed: self.started.elapsed(),
            usage_incomplete: self.meter.incomplete(),
        }
    }
}

/// A dropped step may have used tokens that never reached the meter.
struct StepAccounting(UsageSink);

impl Drop for StepAccounting {
    fn drop(&mut self) {
        self.0.mark_incomplete();
        self.0.close();
    }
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
/// validator cannot enforce (`$ref`, `pattern`, `minItems`, ...) make
/// [`WorkflowBuilder::build`] fail with [`WorkflowBuildError::UnsupportedSchema`].
/// The `format` keyword is accepted as an annotation.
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

// Escape delimiters so distinct node paths cannot produce the same key.
fn key_component(name: &str) -> String {
    name.replace('%', "%25").replace('/', "%2F")
}

// A dropped resumable node still closes the observer's started event.
struct FinishOnDrop(Option<StepContext>);

impl Drop for FinishOnDrop {
    fn drop(&mut self) {
        if let Some(ctx) = self.0.take() {
            ctx.emit(WorkflowEventKind::StepFinished(StepStatus::Cancelled));
        }
    }
}

/// A child of a parallel group, boxed so the group can poll them together.
type ChildFuture<'a> = Pin<Box<dyn Future<Output = Result<Value, StepError>> + Send + 'a>>;

/// Chooses the arm a branch runs from its input: the arm's name, or `None` for no arm.
type Selector = Box<dyn Fn(&Value) -> Result<Option<String>, StepError> + Send + Sync>;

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

    fn structure(&self) -> Vec<String> {
        let kind = match self {
            Node::Step(_) => "step",
            Node::Parallel { .. } => "parallel",
            Node::Branch { .. } => "branch",
        };
        std::iter::once(kind.to_owned())
            .chain(self.children().iter().map(|slot| slot.name.clone()))
            .collect()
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
    version: String,
    nodes: Vec<Node>,
    observer: Option<Observer>,
    limits: ExecutionLimits,
}

impl WorkflowBuilder {
    /// Set an application-defined version checked when resuming.
    #[must_use]
    pub fn version(mut self, version: impl Into<String>) -> Self {
        self.version = version.into();
        self
    }

    /// Bound each step or selected branch arm. Parallel children each get their own timer.
    #[must_use]
    pub fn step_timeout(mut self, timeout: Duration) -> Self {
        self.limits.step_timeout = Some(timeout);
        self
    }

    /// Stop dispatching steps at this absolute deadline and time out in-flight steps.
    #[must_use]
    pub fn deadline(mut self, deadline: SystemTime) -> Self {
        self.limits.deadline = Some(deadline);
        self
    }

    /// Limit concurrently active children in each parallel group. The default is unbounded.
    #[must_use]
    pub fn parallel_limit(mut self, limit: NonZeroUsize) -> Self {
        self.limits.parallel = Some(limit);
        self
    }

    /// Share a token budget among agent steps and their delegated agents for each invocation.
    /// In-flight calls can overshoot. Calls without usage metadata cannot be fully budgeted.
    #[must_use]
    pub fn token_limits(mut self, limits: RunLimits) -> Self {
        self.limits.tokens = limits;
        self
    }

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
        self,
        name: impl Into<String>,
        select: impl Fn(&Value) -> Option<String> + Send + Sync + 'static,
        arms: Vec<Box<dyn Step>>,
    ) -> Self {
        self.branch_checked(
            name,
            move |value| Ok(select(value)),
            arms.into_iter().map(|arm| (arm, StepSchemas::new())),
        )
    }

    pub(super) fn branch_checked(
        mut self,
        name: impl Into<String>,
        select: impl Fn(&Value) -> Result<Option<String>, StepError> + Send + Sync + 'static,
        arms: impl IntoIterator<Item = (Box<dyn Step>, StepSchemas)>,
    ) -> Self {
        let arms = arms
            .into_iter()
            .map(|(arm, schemas)| Slot::new(arm, schemas))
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
            version: self.version,
            nodes: self.nodes,
            observer: self.observer,
            limits: self.limits,
        })
    }
}

/// Nodes that run in order: steps, parallel groups and branches. There are no cycles, so a
/// run is bounded by the number of nodes.
pub struct Workflow {
    name: String,
    version: String,
    nodes: Vec<Node>,
    observer: Option<Observer>,
    limits: ExecutionLimits,
}

impl Workflow {
    /// Start building a workflow.
    pub fn builder(name: impl Into<String>) -> WorkflowBuilder {
        WorkflowBuilder {
            name: name.into(),
            version: String::new(),
            nodes: Vec::new(),
            observer: None,
            limits: ExecutionLimits::default(),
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
        self.run_measured(input, cancel).await.outcome
    }

    /// Run with token usage, completeness, and elapsed time in the result.
    pub async fn run_measured(
        &self,
        input: Value,
        cancel: CancellationToken,
    ) -> MeasuredWorkflowOutcome {
        let accounting = Accounting::new(self.limits.tokens);
        let mut records = Vec::with_capacity(self.nodes.len());
        let mut current = Some(input);
        for node in &self.nodes {
            let outcome = match current.take() {
                None => StepOutcome::NotRun,
                Some(_) if cancel.is_cancelled() => StepOutcome::Cancelled,
                Some(input) => match self
                    .run_node(node, input, &cancel, None, &accounting.meter)
                    .await
                {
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
        accounting.finish(WorkflowOutcome {
            workflow: self.name.clone(),
            steps: records,
        })
    }

    /// Build the initial record for this workflow and input without running it.
    pub fn new_checkpoint(&self, input: Value) -> Checkpoint {
        let mut checkpoint = Checkpoint::new(
            &self.name,
            input,
            self.nodes
                .iter()
                .map(|node| node.name().to_owned())
                .collect(),
        );
        checkpoint.workflow_version = self.version.clone();
        checkpoint.structure = Some(self.nodes.iter().map(Node::structure).collect());
        checkpoint.schemas = Some(self.schema_identity());
        checkpoint
    }

    fn schema_identity(&self) -> Vec<NodeSchemas> {
        self.nodes
            .iter()
            .flat_map(Node::children)
            .map(|slot| NodeSchemas {
                name: slot.name.clone(),
                input: slot.schemas.input.clone(),
                output: slot.schemas.output.clone(),
            })
            .collect()
    }

    /// Like [`run`](Self::run), but saves a checkpoint to `store` after each node completes
    /// and, when `run` already has a checkpoint, resumes from it.
    ///
    /// A resumed run does not run the nodes its checkpoint records as completed: they are
    /// reported as `Completed` with the stored value, and the next node gets the last stored
    /// value as input. A failed or interrupted node runs again with a higher attempt.
    /// Pending workflow requests are returned until answers are supplied through [`resume`](Self::resume).
    /// A recorded cancellation returns [`CheckpointError::Cancelled`] on resume. Workflow name, version,
    /// input, node structure and recorded step schemas must match. A change yields
    /// [`CheckpointError::Mismatch`]. Legacy checkpoints may omit schema identity.
    /// Cancellation drops the in-flight node future; external effects may already have occurred.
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
        Ok(self
            .run_resumable_measured(run, store, input, cancel)
            .await?
            .outcome)
    }

    /// Resume with accounting for this invocation. Usage from earlier workflow attempts is not
    /// restored. Agent replies replayed from an interrupted journal still count toward the
    /// configured budget. When earlier workflow work exists, usage is marked incomplete.
    pub async fn run_resumable_measured(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: Value,
        cancel: CancellationToken,
    ) -> Result<MeasuredWorkflowOutcome, CheckpointError> {
        self.drive_resumable(run, store, input, None, cancel).await
    }

    /// Submit the complete pending workflow answer batch and resume from the checkpoint.
    /// The batch is validated and committed under the run claim before the step runs again.
    /// Retry an interrupted attempt with [`run_resumable`](Self::run_resumable).
    pub async fn resume(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: Value,
        answers: Answers,
        cancel: CancellationToken,
    ) -> Result<WorkflowOutcome, CheckpointError> {
        Ok(self
            .resume_measured(run, store, input, answers, cancel)
            .await?
            .outcome)
    }

    /// Submit workflow answers and resume with accounting for this invocation.
    pub async fn resume_measured(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: Value,
        answers: Answers,
        cancel: CancellationToken,
    ) -> Result<MeasuredWorkflowOutcome, CheckpointError> {
        self.drive_resumable(run, store, input, Some(answers), cancel)
            .await
    }

    async fn drive_resumable(
        &self,
        run: &RunId,
        store: &dyn CheckpointStore,
        input: Value,
        answers: Option<Answers>,
        cancel: CancellationToken,
    ) -> Result<MeasuredWorkflowOutcome, CheckpointError> {
        let accounting = Accounting::new(self.limits.tokens);
        let _claim = store.claim(run).await?;
        let names: Vec<&str> = self.nodes.iter().map(Node::name).collect();
        let structure: Vec<Vec<String>> = self.nodes.iter().map(Node::structure).collect();
        let mut checkpoint = match store.load(run).await? {
            Some(mut saved) => {
                let schemas = self.schema_identity();
                saved.verify(
                    &self.name,
                    &self.version,
                    &input,
                    &names,
                    &structure,
                    &schemas,
                )?;
                if !saved.completed.is_empty() || saved.attempts.iter().any(|&count| count != 0) {
                    accounting.meter.mark_incomplete();
                }
                if saved.status == CheckpointStatus::Cancelled {
                    return Err(CheckpointError::Cancelled);
                }
                let accepting = answers.is_some();
                if let Some(answers) = answers {
                    saved.answers.accept(answers)?;
                }
                if saved.structure.is_none() || saved.schemas.is_none() {
                    if saved.structure.is_none() {
                        saved.structure = Some(structure);
                        saved.legacy_structure = false;
                        if saved.status == CheckpointStatus::Ready
                            && saved.completed.len() == saved.nodes.len()
                        {
                            saved.status = CheckpointStatus::Completed;
                        }
                    }
                    saved.schemas.get_or_insert(schemas);
                    if !accepting {
                        store.save(run, &saved).await?;
                        saved.revision += 1;
                    }
                }
                saved
            }
            None if answers.is_some() => {
                return Err(CheckpointError::InvalidAnswers(
                    "the run has no pending workflow requests".into(),
                ));
            }
            None => {
                // Record the input and the node list before anything runs, so a resume can
                // check them.
                let mut fresh = self.new_checkpoint(input.clone());
                store.save(run, &fresh).await?;
                fresh.revision += 1;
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
                Some(_) if cancel.is_cancelled() => {
                    checkpoint.status = CheckpointStatus::Cancelled;
                    checkpoint.answers.pending.clear();
                    store.save(run, &checkpoint).await?;
                    checkpoint.revision += 1;
                    StepOutcome::Cancelled
                }
                Some(_) if !checkpoint.answers.pending.is_empty() => {
                    StepOutcome::AwaitingAnswers(checkpoint.answers.pending.clone())
                }
                Some(input) => {
                    checkpoint.attempts.resize(self.nodes.len(), 0);
                    let index = records.len();
                    checkpoint.attempts[index] = checkpoint.attempts[index]
                        .checked_add(1)
                        .ok_or_else(|| CheckpointError::Corrupt("attempt overflow".into()))?;
                    checkpoint.status = CheckpointStatus::Running;
                    store.save(run, &checkpoint).await?;
                    checkpoint.revision += 1;
                    let durable = Some(DurableStep {
                        run: run.clone(),
                        attempt: checkpoint.attempts[index],
                        key: format!("{run}/{}", key_component(node.name())),
                        workflow_version: Arc::from(self.version.as_str()),
                        answers: Arc::new(checkpoint.answers.clone()),
                    });
                    #[cfg(feature = "orchestration")]
                    let drains =
                        matches!(node, Node::Step(slot) if slot.step.drains_on_cancel(&input));
                    #[cfg(not(feature = "orchestration"))]
                    let drains = false;
                    let result = self.run_node(node, input, &cancel, durable, &accounting.meter);
                    let result = if drains {
                        result.await
                    } else {
                        tokio::select! {
                            biased;
                            _ = cancel.cancelled() => StepOutcome::Cancelled,
                            result = result => result,
                        }
                    };
                    match result {
                        StepOutcome::Completed(value) => {
                            checkpoint.answers = Default::default();
                            checkpoint.completed.push(CheckpointEntry {
                                name: node.name().to_owned(),
                                output: value.clone(),
                            });
                            checkpoint.status = if checkpoint.completed.len() == self.nodes.len() {
                                CheckpointStatus::Completed
                            } else {
                                CheckpointStatus::Ready
                            };
                            store.save(run, &checkpoint).await?;
                            checkpoint.revision += 1;
                            current = Some(value.clone());
                            StepOutcome::Completed(value)
                        }
                        StepOutcome::Failed(StepError::AnswerDecode { request, reason })
                            if !cancel.is_cancelled()
                                && checkpoint.answers.accepted.remove(&request.id).is_some() =>
                        {
                            let error = CheckpointError::InvalidAnswers(format!(
                                "answer for `{}`: {reason}",
                                request.id
                            ));
                            checkpoint.answers.pending.push(*request);
                            checkpoint.status = CheckpointStatus::Paused;
                            store.save(run, &checkpoint).await?;
                            return Err(error);
                        }
                        mut other => {
                            if cancel.is_cancelled() {
                                other = StepOutcome::Cancelled;
                            }
                            checkpoint.status = if cancel.is_cancelled()
                                || matches!(other, StepOutcome::Cancelled)
                            {
                                CheckpointStatus::Cancelled
                            } else if let StepOutcome::AwaitingAnswers(requests) = &other {
                                checkpoint.answers.pending.clone_from(requests);
                                CheckpointStatus::Paused
                            } else if matches!(other, StepOutcome::Paused(_)) {
                                CheckpointStatus::Paused
                            } else {
                                CheckpointStatus::Failed
                            };
                            store.save(run, &checkpoint).await?;
                            checkpoint.revision += 1;
                            other
                        }
                    }
                }
            };
            records.push(StepRecord {
                name: node.name().to_owned(),
                outcome,
            });
        }
        Ok(accounting.finish(WorkflowOutcome {
            workflow: self.name.clone(),
            steps: records,
        }))
    }

    async fn run_node(
        &self,
        node: &Node,
        input: Value,
        cancel: &CancellationToken,
        durable: Option<DurableStep>,
        meter: &UsageSink,
    ) -> StepOutcome {
        match node {
            Node::Step(slot) => to_outcome(
                self.run_slot(slot, input, cancel, cancel, durable, meter)
                    .await,
            ),
            Node::Parallel { steps, .. } => {
                self.run_parallel(steps, input, cancel, durable, meter)
                    .await
            }
            Node::Branch { name, select, arms } => {
                if self
                    .limits
                    .until_deadline()
                    .is_some_and(|remaining| remaining.is_zero())
                {
                    meter.mark_incomplete();
                    return StepOutcome::Failed(StepError::TimedOut);
                }
                let arm_name = match select(&input) {
                    Ok(Some(arm_name)) => arm_name,
                    Ok(None) => {
                        return StepOutcome::Failed(StepError::Failed(format!(
                            "branch `{name}` chose no arm"
                        )));
                    }
                    Err(error) => return StepOutcome::Failed(error),
                };
                match arms.iter().find(|arm| arm.name == arm_name) {
                    Some(arm) => to_outcome(
                        self.run_slot(arm, input, cancel, cancel, durable, meter)
                            .await,
                    ),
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
        durable: Option<DurableStep>,
        meter: &UsageSink,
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
                let durable = durable.clone().map(|mut durable| {
                    durable.key = format!("{}/{}", durable.key, key_component(&slot.name));
                    durable
                });
                let first_failure = &first_failure;
                Box::pin(async move {
                    if self.limits.parallel.is_some() && group.is_cancelled() {
                        return Err(StepError::Cancelled);
                    }
                    let result = self
                        .run_slot(slot, input, &group, cancel, durable, meter)
                        .await;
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
        let results = JoinAll::new(futures, self.limits.parallel).await;

        let failure = first_failure
            .into_inner()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(error) = failure {
            return to_outcome(Err(error));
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
        run_cancel: &CancellationToken,
        durable: Option<DurableStep>,
        meter: &UsageSink,
    ) -> Result<Value, StepError> {
        let timeout = self.limits.remaining();
        let scoped_cancel = if timeout.is_some() {
            cancel.child_token()
        } else {
            cancel.clone()
        };
        let meter = StepAccounting(UsageSink::new(Some(meter.clone())));
        let ctx = StepContext::new(
            &self.name,
            &slot.name,
            scoped_cancel.clone(),
            self.observer.clone(),
            meter.0.clone(),
        )
        .with_durable(durable);
        let mut finish = FinishOnDrop(Some(ctx.clone()));
        let mut result = match timeout {
            Some(timeout) if timeout.is_zero() => Err(StepError::TimedOut),
            Some(timeout) => {
                let started = Instant::now();
                match started.checked_add(timeout) {
                    Some(expires) => {
                        let step = self.checked_run(slot, input, &ctx);
                        tokio::pin!(step);
                        let before_deadline = std::future::poll_fn(|cx| {
                            // A woken step can reach the executor before its timer is driven.
                            if Instant::now() >= expires {
                                return Poll::Ready(Err(StepError::TimedOut));
                            }
                            match step.as_mut().poll(cx) {
                                Poll::Ready(_) if Instant::now() >= expires => {
                                    Poll::Ready(Err(StepError::TimedOut))
                                }
                                result => result,
                            }
                        });
                        let outcome = tokio::select! {
                            biased;
                            _ = tokio::time::sleep_until(expires) => Err(StepError::TimedOut),
                            result = before_deadline => result,
                        };
                        if matches!(outcome, Err(StepError::TimedOut)) {
                            scoped_cancel.cancel();
                        }
                        outcome
                    }
                    None => self.checked_run(slot, input, &ctx).await,
                }
            }
            None => self.checked_run(slot, input, &ctx).await,
        };
        if ctx.run_id().is_some()
            && (run_cancel.is_cancelled() || (cancel.is_cancelled() && result.is_ok()))
        {
            result = Err(StepError::Cancelled);
        }
        if matches!(
            result,
            Err(StepError::Cancelled
                | StepError::TimedOut
                | StepError::Paused(_)
                | StepError::AwaitingAnswers(_)
                | StepError::AnswerDecode { .. }
                | StepError::Panicked(_)
                | StepError::Hook(_))
        ) {
            meter.0.mark_incomplete();
        }
        meter.0.close();
        finish.0 = None;
        #[cfg(feature = "orchestration")]
        if let Err(StepError::RecoveryRequired { operation }) = &result {
            ctx.emit_recovery_required(operation);
        }
        ctx.emit(WorkflowEventKind::StepFinished(match &result {
            Ok(_) => StepStatus::Completed,
            Err(StepError::Cancelled) => StepStatus::Cancelled,
            Err(
                StepError::Paused(_)
                | StepError::AwaitingAnswers(_)
                | StepError::AnswerDecode { .. },
            ) => StepStatus::Paused,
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
            validate_edge(schema, &input).map_err(StepError::InvalidInput)?;
        }
        ctx.emit(WorkflowEventKind::StepStarted);
        // An observer may have cancelled: do not start the step then.
        if ctx.cancel().is_cancelled() {
            return Err(StepError::Cancelled);
        }
        let value = CatchUnwind(slot.step.run(input, ctx)).await?;
        if let Some(schema) = &slot.schemas.output {
            validate_edge(schema, &value).map_err(StepError::InvalidOutput)?;
        }
        Ok(value)
    }
}

fn to_outcome(result: Result<Value, StepError>) -> StepOutcome {
    match result {
        Ok(value) => StepOutcome::Completed(value),
        Err(StepError::Cancelled) => StepOutcome::Cancelled,
        Err(StepError::Paused(questions)) => StepOutcome::Paused(questions),
        Err(StepError::AwaitingAnswers(requests)) => StepOutcome::AwaitingAnswers(requests),
        Err(error) => StepOutcome::Failed(error),
    }
}

/// Polls all futures until each has finished and returns their outputs in order. Used for
/// parallel groups, where every child is driven on the same task.
struct JoinAll<'a, T> {
    futures: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>,
    outputs: Vec<Option<T>>,
    limit: usize,
}

impl<'a, T> JoinAll<'a, T> {
    fn new(
        futures: Vec<Pin<Box<dyn Future<Output = T> + Send + 'a>>>,
        limit: Option<NonZeroUsize>,
    ) -> Self {
        let outputs = std::iter::repeat_with(|| None)
            .take(futures.len())
            .collect();
        Self {
            futures,
            outputs,
            limit: limit.map_or(usize::MAX, NonZeroUsize::get),
        }
    }
}

impl<T: Unpin> Future for JoinAll<'_, T> {
    type Output = Vec<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let mut pending = 0;
        for (future, output) in this.futures.iter_mut().zip(this.outputs.iter_mut()) {
            if output.is_none() {
                match future.as_mut().poll(cx) {
                    Poll::Ready(value) => *output = Some(value),
                    Poll::Pending => pending += 1,
                }
            }
            if pending == this.limit {
                break;
            }
        }
        if pending != 0 {
            return Poll::Pending;
        }
        Poll::Ready(this.outputs.drain(..).flatten().collect())
    }
}

/// Turns a panic while polling a step into [`StepError::Panicked`].
pub(crate) struct CatchUnwind<F>(pub(crate) F);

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
