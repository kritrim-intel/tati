//! Sequential planning on workflow checkpoints.

use std::{collections::BTreeMap, num::NonZeroU8, sync::Arc};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::{FanOut, FanOutReport, ItemFailure, ItemOutcome};

use crate::{
    message::Usage,
    model::FinishReason,
    runtime::RunLimits,
    tool::UsageSink,
    workflow::{
        Step, StepContext, StepError, TypedWorkflow, Workflow, WorkflowBuildError, function_step,
    },
};

/// Ordered work proposed by the planner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SequentialPlan {
    /// Stages to execute in order.
    pub stages: Vec<PlanStage>,
    /// Optional host-registered synthesizer.
    pub synthesize: Option<String>,
}

/// A unit of work for a registered worker.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PlanStage {
    /// Host-registered worker name.
    pub worker: String,
    /// Worker-specific JSON input.
    pub input: Value,
}

/// Successfully completed work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanResult {
    /// The work performed.
    pub stage: PlanStage,
    /// Output from the worker.
    pub output: Value,
}

/// Result of a sequential planning run, including partial work.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanReport {
    /// Settled stages in execution order, including fan-out evidence on a failed join.
    pub completed: Vec<PlanResult>,
    /// Optional synthesizer output.
    pub synthesis: Option<PlanSynthesis>,
    /// Terminal policy failure, if any.
    pub failure: Option<PlanFailure>,
}

/// Output from a synthesizer, including a deliberate JSON null.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlanSynthesis {
    /// Output returned by the registered synthesizer.
    pub output: Value,
}

/// Typed policy failure from the planner.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum PlanFailure {
    /// The repair allowance was exhausted.
    InvalidPlan(String),
    /// A replacement repeated a previous stage sequence or already completed work.
    NoProgress,
    /// A worker requested a replacement after the cap was reached.
    ReplanLimit(String),
    /// A fan-out stage did not reach its required number of successes.
    FanOutJoin,
    /// Synthesis evidence exceeds the configured request budget.
    SynthesisTooLarge {
        /// Estimated request tokens.
        required: usize,
        /// Available request tokens.
        available: usize,
    },
    /// The token budget ran out.
    BudgetExhausted,
}

/// JSON input supplied to the planner.
#[derive(Debug, Serialize, Deserialize)]
pub struct PlannerInput {
    /// Original workflow input.
    pub input: Value,
    /// Completed work from previous proposals.
    pub completed: Vec<PlanResult>,
    /// Last repair or replacement request.
    pub feedback: Option<String>,
}

/// JSON input supplied to workers and the synthesizer.
#[derive(Debug, Serialize, Deserialize)]
pub struct PlanWorkerInput {
    /// Original workflow input.
    pub input: Value,
    /// Stage input, or null for synthesis.
    pub item: Value,
    /// Completed work in execution order.
    pub completed: Vec<PlanResult>,
}

/// Versioned host registry and bounded sequential planning policy.
pub struct SequentialPlanner {
    planner: Arc<dyn Step>,
    version: String,
    workers: BTreeMap<String, Arc<dyn Step>>,
    maps: BTreeMap<String, Arc<FanOut>>,
    synthesis: BTreeMap<String, Arc<dyn Step>>,
    stages: NonZeroU8,
    repairs: u8,
    replans: u8,
    limits: RunLimits,
    observer: Option<crate::workflow::Observer>,
}

impl SequentialPlanner {
    /// Supply a step returning the JSON form of SequentialPlan.
    /// Change the registry version when a binding changes implementation or configuration.
    pub fn new(planner: impl Step + 'static, registry_version: impl Into<String>) -> Self {
        Self {
            planner: Arc::new(planner),
            version: registry_version.into(),
            workers: BTreeMap::new(),
            maps: BTreeMap::new(),
            synthesis: BTreeMap::new(),
            stages: NonZeroU8::new(8).unwrap_or(NonZeroU8::MIN),
            repairs: 1,
            replans: 1,
            limits: RunLimits::default(),
            observer: None,
        }
    }

    /// Register a worker under its step name, replacing any existing binding.
    #[must_use]
    pub fn worker(mut self, worker: impl Step + 'static) -> Self {
        self.maps.remove(worker.name());
        self.workers
            .insert(worker.name().to_owned(), Arc::new(worker));
        self
    }

    /// Register a bounded fan-out stage. Its plan item must be an array of fan-out items.
    #[must_use]
    pub fn fan_out(mut self, fan_out: FanOut) -> Self {
        let map = Arc::new(fan_out);
        self.workers.insert(map.name().to_owned(), map.clone());
        self.maps.insert(map.name().to_owned(), map);
        self
    }

    /// Observe workflow and fan-out item events.
    #[must_use]
    pub fn observer(
        mut self,
        observer: impl Fn(&crate::workflow::WorkflowEvent) + Send + Sync + 'static,
    ) -> Self {
        self.observer = Some(Arc::new(observer));
        self
    }

    /// Register a synthesizer under its step name, replacing any existing binding.
    #[must_use]
    pub fn synthesizer(mut self, step: impl Step + 'static) -> Self {
        self.synthesis
            .insert(step.name().to_owned(), Arc::new(step));
        self
    }

    /// Set maximum stages per plan, repairs per proposal, and replacement plans.
    #[must_use]
    pub fn bounds(mut self, stages: NonZeroU8, repairs: u8, replans: u8) -> Self {
        self.stages = stages;
        self.repairs = repairs;
        self.replans = replans;
        self
    }

    /// Apply a shared token budget, including metered usage from checkpointed stages.
    #[must_use]
    pub fn token_limits(mut self, limits: RunLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Compile the planner and bounded work slots into a resumable typed workflow.
    pub fn build(
        self,
        name: impl Into<String>,
    ) -> Result<TypedWorkflow<Value, PlanReport>, WorkflowBuildError> {
        let mut version = json!([
            "sequential-plan-v1",
            self.version,
            self.planner.name(),
            self.workers.keys().collect::<Vec<_>>(),
            self.synthesis.keys().collect::<Vec<_>>(),
            self.stages,
            self.repairs,
            self.replans,
            self.limits.total_tokens,
            self.limits.output_tokens,
        ]);
        if !self.maps.is_empty() {
            version = json!([
                version,
                self.maps
                    .iter()
                    .map(|(name, map)| (name, map.identity()))
                    .collect::<BTreeMap<_, _>>()
            ]);
        }
        let policy = Arc::new(self);
        let mut builder = Workflow::builder(name).version(version.to_string());
        if let Some(observer) = policy.observer.clone() {
            builder = builder.observer(move |event| observer(event));
        }
        builder = builder.step(function_step("plan.begin", |input, _| async move {
            encode(State {
                input,
                accepted: Vec::new(),
                completed: Vec::new(),
                spent: Usage::default(),
                phase: Phase::Propose(None),
            })
        }));
        for round in 0..=policy.replans {
            for repair in 0..=policy.repairs {
                let policy = Arc::clone(&policy);
                builder = builder.step(function_step(
                    format!("plan.{round}.proposal.{repair}"),
                    move |state, ctx| {
                        let policy = Arc::clone(&policy);
                        async move {
                            let mut state: State = decode(state)?;
                            policy.propose(&mut state, ctx, repair).await?;
                            encode(state)
                        }
                    },
                ));
            }
            for index in 0..usize::from(policy.stages.get()) {
                let dispatch = Arc::clone(&policy);
                let maps = Arc::clone(&policy);
                let stage =
                    function_step(format!("plan.{round}.stage.{index}"), move |state, ctx| {
                        let dispatch = Arc::clone(&dispatch);
                        async move {
                            let mut state: State = decode(state)?;
                            dispatch.dispatch(&mut state, ctx, round, index).await?;
                            encode(state)
                        }
                    })
                    .drain_on_cancel_when(move |state| {
                        state["phase"] == "Execute"
                            && state["accepted"]
                                .as_array()
                                .and_then(|plans| plans.last())
                                .and_then(|plan| plan["stages"][index]["worker"].as_str())
                                .is_some_and(|worker| maps.maps.contains_key(worker))
                    });
                builder = builder.step(stage);
            }
            builder = builder.step(function_step(
                format!("plan.{round}.advance"),
                |state, _| async move {
                    let mut state: State = decode(state)?;
                    state.phase = match state.phase {
                        Phase::Replan(reason) => Phase::Propose(Some(reason)),
                        Phase::Execute => Phase::Synthesize,
                        phase => phase,
                    };
                    encode(state)
                },
            ));
        }
        builder = builder.step(function_step("plan.result", move |state, ctx| {
            let policy = Arc::clone(&policy);
            async move {
                let mut state: State = decode(state)?;
                let synthesis = policy.finish(&mut state, ctx).await?;
                encode(PlanReport {
                    completed: state.completed,
                    synthesis: synthesis.map(|output| PlanSynthesis { output }),
                    failure: match state.phase {
                        Phase::Failed(failure) => Some(failure),
                        _ => None,
                    },
                })
            }
        }));
        builder.build().map(TypedWorkflow::from_workflow)
    }

    async fn propose(
        &self,
        state: &mut State,
        ctx: StepContext,
        repair: u8,
    ) -> Result<(), StepError> {
        let Phase::Propose(feedback) = &state.phase else {
            return Ok(());
        };
        let input = encode(PlannerInput {
            input: state.input.clone(),
            completed: state.completed.clone(),
            feedback: feedback.clone(),
        })?;
        let Some(proposal) = state.call(&*self.planner, input, ctx, self.limits).await else {
            return Ok(());
        };
        let plan = match proposal {
            Ok(raw) => {
                serde_json::from_value::<SequentialPlan>(raw).map_err(|error| error.to_string())
            }
            Err(StepError::Output(
                error @ (crate::output::OutputError::Truncated
                | crate::output::OutputError::MissingSubmission
                | crate::output::OutputError::Empty
                | crate::output::OutputError::NotJson(_)
                | crate::output::OutputError::Schema(_)
                | crate::output::OutputError::Decode(_)),
            )) => Err(error.to_string()),
            Err(StepError::Model(error @ crate::error::ModelError::InvalidOutput { .. }))
            | Err(StepError::Output(crate::output::OutputError::Model(
                error @ crate::error::ModelError::InvalidOutput { .. },
            ))) => Err(error.to_string()),
            Err(error @ StepError::Incomplete(FinishReason::MaxTokens)) => Err(error.to_string()),
            Err(error) => return Err(error),
        };
        match plan.and_then(|plan| self.validate(&plan).map(|()| plan)) {
            Ok(plan)
                if state
                    .accepted
                    .iter()
                    .any(|previous| previous.stages == plan.stages)
                    || plan
                        .stages
                        .iter()
                        .any(|stage| state.completed.iter().any(|done| done.stage == *stage)) =>
            {
                state.phase = Phase::Failed(PlanFailure::NoProgress);
            }
            Ok(plan) => {
                state.accepted.push(plan);
                state.phase = Phase::Execute;
            }
            Err(reason) if repair < self.repairs => state.phase = Phase::Propose(Some(reason)),
            Err(reason) => state.phase = Phase::Failed(PlanFailure::InvalidPlan(reason)),
        }
        Ok(())
    }

    fn validate(&self, plan: &SequentialPlan) -> Result<(), String> {
        if plan.stages.is_empty() || plan.stages.len() > usize::from(self.stages.get()) {
            return Err(format!("expected 1 to {} stages", self.stages));
        }
        for (index, stage) in plan.stages.iter().enumerate() {
            if !self.workers.contains_key(&stage.worker) {
                return Err(format!("stage {index} names an unknown worker"));
            }
            if let Some(map) = self.maps.get(&stage.worker) {
                map.items(&stage.input)
                    .map_err(|error| format!("stage {index}: {error}"))?;
            }
            if plan.stages[..index].contains(stage) {
                return Err(format!("stage {index} repeats earlier work"));
            }
        }
        if let Some(name) = &plan.synthesize
            && !self.synthesis.contains_key(name)
        {
            return Err("unknown synthesizer".into());
        }
        Ok(())
    }

    async fn dispatch(
        &self,
        state: &mut State,
        ctx: StepContext,
        round: u8,
        index: usize,
    ) -> Result<(), StepError> {
        if !matches!(state.phase, Phase::Execute) {
            return Ok(());
        }
        let Some(stage) = state
            .accepted
            .last()
            .and_then(|plan| plan.stages.get(index))
            .cloned()
        else {
            return Ok(());
        };
        let worker = self
            .workers
            .get(&stage.worker)
            .ok_or_else(|| StepError::Failed("worker registry mismatch".into()))?;
        let input = state.worker_input(stage.input.clone())?;
        match state.call(&**worker, input, ctx, self.limits).await {
            Some(Ok(output)) => {
                if self.maps.contains_key(&stage.worker) {
                    let report: FanOutReport = decode(output.clone())?;
                    if report.items.iter().any(|item| {
                        matches!(
                            item.outcome,
                            ItemOutcome::Failed {
                                kind: ItemFailure::BudgetExhausted
                            }
                        )
                    }) {
                        state.phase = Phase::Failed(PlanFailure::BudgetExhausted);
                    } else if !report.joined() {
                        state.phase = Phase::Failed(PlanFailure::FanOutJoin);
                    }
                }
                state.completed.push(PlanResult { stage, output });
            }
            Some(Err(StepError::RequestReplan { reason })) => {
                state.phase = if round < self.replans {
                    Phase::Replan(reason)
                } else {
                    Phase::Failed(PlanFailure::ReplanLimit(reason))
                };
            }
            Some(Err(error)) => return Err(error),
            None => {}
        }
        Ok(())
    }

    async fn finish(
        &self,
        state: &mut State,
        ctx: StepContext,
    ) -> Result<Option<Value>, StepError> {
        if !matches!(state.phase, Phase::Synthesize) {
            return Ok(None);
        }
        let Some(name) = state
            .accepted
            .last()
            .and_then(|plan| plan.synthesize.as_ref())
        else {
            return Ok(None);
        };
        let synthesis = self
            .synthesis
            .get(name)
            .ok_or_else(|| StepError::Failed("synthesizer registry mismatch".into()))?;
        let input = state.worker_input(Value::Null)?;
        match state.call(&**synthesis, input, ctx, self.limits).await {
            Some(Err(StepError::SynthesisTooLarge {
                required,
                available,
            })) => {
                state.phase = Phase::Failed(PlanFailure::SynthesisTooLarge {
                    required,
                    available,
                });
                Ok(None)
            }
            result => result.transpose(),
        }
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    input: Value,
    accepted: Vec<SequentialPlan>,
    completed: Vec<PlanResult>,
    spent: Usage,
    phase: Phase,
}

#[derive(Serialize, Deserialize)]
enum Phase {
    Propose(Option<String>),
    Execute,
    Replan(String),
    Synthesize,
    Failed(PlanFailure),
}

impl State {
    fn worker_input(&self, item: Value) -> Result<Value, StepError> {
        encode(PlanWorkerInput {
            input: self.input.clone(),
            item,
            completed: self.completed.clone(),
        })
    }

    async fn call(
        &mut self,
        step: &dyn Step,
        input: Value,
        mut ctx: StepContext,
        limits: RunLimits,
    ) -> Option<Result<Value, StepError>> {
        let meter = UsageSink::checkpointed(ctx.meter.clone(), limits, self.spent);
        if meter.exhausted() {
            self.phase = Phase::Failed(PlanFailure::BudgetExhausted);
            return None;
        }
        ctx.meter = meter.clone();
        let result = step.run(input, &ctx).await;
        self.spent = meter.close();
        if matches!(
            result,
            Err(StepError::Incomplete(FinishReason::TokenLimit)
                | StepError::Output(crate::output::OutputError::Incomplete(
                    FinishReason::TokenLimit
                )))
        ) {
            self.phase = Phase::Failed(PlanFailure::BudgetExhausted);
            return None;
        }
        Some(result)
    }
}

pub(super) fn encode(value: impl Serialize) -> Result<Value, StepError> {
    serde_json::to_value(value).map_err(|error| StepError::Encode(error.to_string()))
}

pub(super) fn decode<T: DeserializeOwned>(value: Value) -> Result<T, StepError> {
    serde_json::from_value(value).map_err(|error| StepError::Decode(error.to_string()))
}
