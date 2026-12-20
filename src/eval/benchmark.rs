//! Run locally registered variants against one frozen evaluation plan.

use std::{
    collections::{BTreeMap, HashMap, HashSet, hash_map::Entry},
    num::NonZeroUsize,
    sync::Arc,
};

use serde::{Deserialize, Serialize};
use tokio::task::JoinSet;

use super::{
    Case, Comparison, ComparisonError, Dataset, DetailedReport, EvaluationSnapshot, RepeatedReport,
    Suite,
    conversation::{self, ConversationCase, ConversationReport},
    datasets::{DatasetBundle, DatasetStoreError},
    pairwise::{PairwiseComparison, PairwisePlan, SavedVariant},
};
use crate::{agent::Agent, model::ChatModel};

/// One frozen single-turn or scripted conversation case.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum BenchmarkCase {
    /// An ordinary evaluation case.
    Single(Case),
    /// A multi-turn script.
    Conversation(ConversationCase),
}

impl BenchmarkCase {
    /// Stable case ID.
    pub fn id(&self) -> &str {
        match self {
            Self::Single(case) => &case.name,
            Self::Conversation(case) => &case.name,
        }
    }
}

/// Ordered case definitions and their optional eval-set provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkSelection {
    /// Source dataset or application-provided collection name.
    pub dataset: String,
    /// Source eval-set name when frozen from a bundle.
    #[serde(default)]
    pub eval_set: Option<String>,
    /// Exact cases executed by every variant in this order.
    pub cases: Vec<BenchmarkCase>,
}

impl BenchmarkSelection {
    /// Freeze a named set, substituting matching conversation scripts by case ID.
    pub fn from_eval_set(
        bundle: &DatasetBundle,
        name: &str,
        conversations: Vec<ConversationCase>,
    ) -> Result<Self, BenchmarkError> {
        let dataset = bundle.eval_set(name)?;
        let mut scripts = HashMap::new();
        for script in conversations {
            let id = script.name.clone();
            if scripts.insert(id.clone(), script).is_some() {
                return Err(BenchmarkError::InvalidPlan(format!(
                    "duplicate conversation override {id:?}"
                )));
            }
        }
        let cases = dataset
            .cases
            .into_iter()
            .map(|case| match scripts.remove(&case.name) {
                Some(script) => BenchmarkCase::Conversation(script),
                None => BenchmarkCase::Single(case),
            })
            .collect();
        if !scripts.is_empty() {
            return Err(BenchmarkError::InvalidPlan(
                "a conversation override is outside the selected eval set".into(),
            ));
        }
        Ok(Self {
            dataset: bundle.dataset.name.clone(),
            eval_set: Some(name.into()),
            cases,
        })
    }
}

/// One named variant and the local factory that supplies it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkVariant {
    /// Stable ID used in reports and comparisons.
    pub id: String,
    /// Application registration used to build the agent.
    pub factory: String,
}

/// Optional pairwise judging settings for saved single-turn answers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkPairwise {
    /// Registered judge.
    pub judge: String,
    /// Rubric used when the case does not supply one.
    pub fallback_rubric: String,
}

/// A reusable plan. Factory names are references to runtime code and settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkPlan {
    /// Benchmark name.
    pub name: String,
    /// Shared case definitions in their frozen execution order.
    pub selection: BenchmarkSelection,
    /// Variants in report order. The first is the pairwise baseline.
    pub variants: Vec<BenchmarkVariant>,
    /// Number of repeat indices to run for every variant.
    pub repeats: NonZeroUsize,
    /// Number of variants that may run concurrently. Cases within a variant are sequential.
    #[serde(default = "sequential")]
    pub max_concurrent: NonZeroUsize,
    /// Optional registered rubric judge, built separately for each variant.
    #[serde(default)]
    pub judge: Option<String>,
    /// Optional pairwise judgment of each candidate against the first variant.
    #[serde(default)]
    pub pairwise: Option<BenchmarkPairwise>,
}

fn sequential() -> NonZeroUsize {
    NonZeroUsize::MIN
}

type AgentFactory = Arc<dyn Fn() -> Result<Agent, String> + Send + Sync>;
type JudgeFactory = Arc<dyn Fn() -> Result<Arc<dyn ChatModel>, String> + Send + Sync>;

#[derive(Clone)]
struct AgentRegistration {
    configuration_id: String,
    factory: AgentFactory,
}

/// Local factories injected by the benchmark application.
#[derive(Default)]
pub struct BenchmarkRegistry {
    agents: HashMap<String, AgentRegistration>,
    judges: HashMap<String, JudgeFactory>,
}

impl BenchmarkRegistry {
    /// Register an agent factory and its caller-defined configuration identity.
    /// Use a fresh model and tools per call when their state must be isolated.
    pub fn register_variant(
        &mut self,
        name: impl Into<String>,
        configuration_id: impl Into<String>,
        factory: impl Fn() -> Result<Agent, String> + Send + Sync + 'static,
    ) -> Result<(), BenchmarkError> {
        let configuration_id = configuration_id.into();
        if configuration_id.trim().is_empty() {
            return Err(BenchmarkError::InvalidRegistration(
                "empty variant configuration ID".into(),
            ));
        }
        register(
            &mut self.agents,
            name.into(),
            AgentRegistration {
                configuration_id,
                factory: Arc::new(factory),
            },
        )
    }

    /// Register a judge factory under a name identifying its configuration.
    pub fn register_judge(
        &mut self,
        name: impl Into<String>,
        factory: impl Fn() -> Result<Arc<dyn ChatModel>, String> + Send + Sync + 'static,
    ) -> Result<(), BenchmarkError> {
        register(&mut self.judges, name.into(), Arc::new(factory))
    }

    /// Validate the complete plan before invoking factories, then execute it.
    /// Variant factory errors and task failures are retained in the result.
    pub async fn run(&self, plan: &BenchmarkPlan) -> Result<BenchmarkResult, BenchmarkError> {
        validate(plan)?;
        let registrations: Vec<_> = plan
            .variants
            .iter()
            .map(|variant| {
                self.agents
                    .get(&variant.factory)
                    .cloned()
                    .ok_or_else(|| BenchmarkError::UnknownVariant(variant.factory.clone()))
            })
            .collect::<Result<_, _>>()?;
        let judge = plan
            .judge
            .as_deref()
            .map(|name| self.judge(name))
            .transpose()?;
        let pairwise = plan
            .pairwise
            .as_ref()
            .map(|settings| self.judge(&settings.judge))
            .transpose()?;

        let plan = Arc::new(plan.clone());
        let mut queue = registrations.iter().cloned().enumerate();
        let mut tasks = JoinSet::new();
        let mut active = HashMap::new();
        let mut results = BTreeMap::new();
        loop {
            while tasks.len() < plan.max_concurrent.get() {
                let Some((index, registration)) = queue.next() else {
                    break;
                };
                let plan = plan.clone();
                let judge = judge.clone();
                let task =
                    tasks.spawn(async move { execute_variant(&plan, registration, judge).await });
                active.insert(task.id(), index);
            }
            let Some(result) = tasks.join_next_with_id().await else {
                break;
            };
            let (id, outcome) = match result {
                Ok((id, outcome)) => (id, outcome),
                Err(error) => (
                    error.id(),
                    VariantOutcome::Failed(worker_failure(&error, "variant")),
                ),
            };
            let index = active.remove(&id).ok_or(BenchmarkError::WorkerAccounting)?;
            results.insert(
                index,
                VariantResult {
                    id: plan.variants[index].id.clone(),
                    configuration_id: registrations[index].configuration_id.clone(),
                    outcome,
                },
            );
        }
        let variants: Vec<_> = results.into_values().collect();
        let pairwise = match (plan.pairwise.as_ref(), pairwise) {
            (Some(settings), Some(factory)) => judge_variants(settings, factory, &variants).await,
            _ => Vec::new(),
        };
        Ok(BenchmarkResult {
            plan: Arc::unwrap_or_clone(plan),
            variants,
            pairwise,
        })
    }

    fn judge(&self, name: &str) -> Result<JudgeFactory, BenchmarkError> {
        self.judges
            .get(name)
            .cloned()
            .ok_or_else(|| BenchmarkError::UnknownJudge(name.into()))
    }
}

fn register<T>(
    registrations: &mut HashMap<String, T>,
    name: String,
    factory: T,
) -> Result<(), BenchmarkError> {
    if name.trim().is_empty() {
        return Err(BenchmarkError::InvalidRegistration(
            "empty registration name".into(),
        ));
    }
    match registrations.entry(name) {
        Entry::Vacant(slot) => {
            slot.insert(factory);
            Ok(())
        }
        Entry::Occupied(slot) => Err(BenchmarkError::InvalidRegistration(format!(
            "duplicate registration {:?}",
            slot.key()
        ))),
    }
}

/// A plan, registration or stored report could not be used.
#[derive(Debug, thiserror::Error)]
pub enum BenchmarkError {
    /// Invalid plan settings or case IDs.
    #[error("invalid benchmark plan: {0}")]
    InvalidPlan(String),
    /// Invalid or duplicate registration.
    #[error("invalid benchmark registration: {0}")]
    InvalidRegistration(String),
    /// No agent factory was registered under the requested name.
    #[error("unknown variant registration: {0}")]
    UnknownVariant(String),
    /// No judge factory was registered under the requested name.
    #[error("unknown judge registration: {0}")]
    UnknownJudge(String),
    /// Dataset selection could not be resolved.
    #[error(transparent)]
    Selection(#[from] DatasetStoreError),
    /// Internal worker bookkeeping failed.
    #[error("benchmark worker was not registered")]
    WorkerAccounting,
    /// No completed single-turn report is available for this variant.
    #[error("no completed single-turn report for variant: {0}")]
    MissingSnapshot(String),
    /// The stored single-turn reports cannot be compared.
    #[error(transparent)]
    Comparison(#[from] ComparisonError),
}

fn validate(plan: &BenchmarkPlan) -> Result<(), BenchmarkError> {
    if plan.name.trim().is_empty() || plan.variants.len() < 2 || plan.selection.cases.is_empty() {
        return Err(BenchmarkError::InvalidPlan(
            "provide a name, at least two variants and at least one case".into(),
        ));
    }
    let mut ids = HashSet::new();
    for variant in &plan.variants {
        if variant.id.trim().is_empty() || !ids.insert(&variant.id) {
            return Err(BenchmarkError::InvalidPlan(format!(
                "invalid or duplicate variant ID {:?}",
                variant.id
            )));
        }
    }
    let mut cases = HashSet::new();
    let mut has_single = false;
    for case in &plan.selection.cases {
        if case.id().trim().is_empty() || !cases.insert(case.id()) {
            return Err(BenchmarkError::InvalidPlan(format!(
                "invalid or duplicate case ID {:?}",
                case.id()
            )));
        }
        match case {
            BenchmarkCase::Single(_) => has_single = true,
            BenchmarkCase::Conversation(case) if case.turns.is_empty() => {
                return Err(BenchmarkError::InvalidPlan(format!(
                    "conversation {:?} has no turns",
                    case.name
                )));
            }
            BenchmarkCase::Conversation(_) => {}
        }
    }
    if plan
        .pairwise
        .as_ref()
        .is_some_and(|settings| !has_single || settings.fallback_rubric.trim().is_empty())
    {
        return Err(BenchmarkError::InvalidPlan(
            "pairwise judging requires single-turn cases and a fallback rubric".into(),
        ));
    }
    Ok(())
}

/// Reports built with existing TaTi evidence formats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkReport {
    /// Single-turn snapshot for all repeats, if the selection contained single-turn cases.
    pub single: Option<EvaluationSnapshot>,
    /// Multi-turn evidence for all repeats, if the selection contained conversation cases.
    pub conversations: Option<ConversationReport>,
}

/// A variant's saved result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum VariantOutcome {
    /// The variant ran. Individual case errors are retained inside the reports.
    Completed(Box<BenchmarkReport>),
    /// The variant or its judge could not be built, or its worker failed.
    Failed(String),
}

/// Named variant result and effective configuration identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VariantResult {
    /// Stable variant ID from the plan.
    pub id: String,
    /// Effective identity from the application registration.
    pub configuration_id: String,
    /// Outcome of execution.
    pub outcome: VariantOutcome,
}

/// Saved judgment of one variant against the baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkPairwiseResult {
    /// Baseline variant ID.
    pub baseline: String,
    /// Candidate variant ID.
    pub candidate: String,
    /// Pairwise result or explanation of why the comparison could not be prepared.
    pub outcome: Result<PairwiseComparison, String>,
}

/// Completed benchmark artifact. Serialize with Serde to reload it without a registry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BenchmarkResult {
    /// Exact input plan, including frozen case order and judge settings.
    pub plan: BenchmarkPlan,
    /// Variant results in plan order.
    pub variants: Vec<VariantResult>,
    /// Saved pairwise comparisons and preparation failures.
    pub pairwise: Vec<BenchmarkPairwiseResult>,
}

/// Passed and attempted counts across repeats.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BenchmarkCounts {
    /// Attempts that passed.
    pub passed: usize,
    /// Total recorded attempts, including execution and judge errors.
    pub attempted: usize,
}

impl BenchmarkResult {
    /// Inspect each case's counts for a completed variant.
    pub fn case_counts(&self, variant: &str) -> Option<BTreeMap<&str, BenchmarkCounts>> {
        let report = self.report(variant)?;
        let mut counts = BTreeMap::new();
        let single = report
            .single
            .iter()
            .flat_map(|snapshot| &snapshot.report.runs)
            .flat_map(|run| &run.cases)
            .map(|case| (case.name.as_str(), case.passed()));
        let conversations = report
            .conversations
            .iter()
            .flat_map(|report| &report.runs)
            .flatten()
            .map(|case| (case.name.as_str(), case.passed()));
        for (id, passed) in single.chain(conversations) {
            let entry: &mut BenchmarkCounts = counts.entry(id).or_default();
            entry.attempted += 1;
            entry.passed += usize::from(passed);
        }
        Some(counts)
    }

    /// Inspect a completed variant's aggregate across both kinds of cases.
    pub fn counts(&self, variant: &str) -> Option<BenchmarkCounts> {
        let mut total = BenchmarkCounts::default();
        for counts in self.case_counts(variant)?.into_values() {
            total.passed += counts.passed;
            total.attempted += counts.attempted;
        }
        Some(total)
    }

    /// Compare saved single-turn reports without rebuilding agents or judges.
    pub fn compare(&self, baseline: &str, candidate: &str) -> Result<Comparison, BenchmarkError> {
        let snapshot = |id| {
            self.report(id)
                .and_then(|report| report.single.as_ref())
                .ok_or_else(|| BenchmarkError::MissingSnapshot(id.into()))
        };
        Ok(snapshot(baseline)?.compare(snapshot(candidate)?)?)
    }

    fn report(&self, id: &str) -> Option<&BenchmarkReport> {
        self.variants
            .iter()
            .find(|variant| variant.id == id)
            .and_then(|variant| match &variant.outcome {
                VariantOutcome::Completed(report) => Some(report.as_ref()),
                VariantOutcome::Failed(_) => None,
            })
    }
}

async fn execute_variant(
    plan: &BenchmarkPlan,
    registration: AgentRegistration,
    judge: Option<JudgeFactory>,
) -> VariantOutcome {
    let agent = match (registration.factory)() {
        Ok(agent) => agent,
        Err(error) => return VariantOutcome::Failed(format!("agent factory: {error}")),
    };
    let judge = match judge.map(|factory| factory()).transpose() {
        Ok(judge) => judge,
        Err(error) => return VariantOutcome::Failed(format!("judge factory: {error}")),
    };
    let mut single_runs = Vec::new();
    let mut conversations = Vec::new();
    for _ in 0..plan.repeats.get() {
        let mut single = DetailedReport { cases: Vec::new() };
        let mut multi = Vec::new();
        for case in &plan.selection.cases {
            match case {
                BenchmarkCase::Single(case) => {
                    let suite = Suite {
                        cases: vec![case.clone()],
                        judge: judge.clone(),
                    };
                    single.cases.extend(suite.run_detailed(&agent).await.cases);
                }
                BenchmarkCase::Conversation(case) => {
                    multi.push(conversation::run_case(&agent, case, judge.as_deref()).await);
                }
            }
        }
        if !single.cases.is_empty() {
            single_runs.push(single);
        }
        if !multi.is_empty() {
            conversations.push(multi);
        }
    }
    let single = (!single_runs.is_empty()).then(|| {
        let dataset = Dataset {
            name: plan
                .selection
                .eval_set
                .clone()
                .unwrap_or_else(|| plan.selection.dataset.clone()),
            cases: plan
                .selection
                .cases
                .iter()
                .filter_map(|case| match case {
                    BenchmarkCase::Single(case) => Some(case.clone()),
                    BenchmarkCase::Conversation(_) => None,
                })
                .collect(),
        };
        EvaluationSnapshot {
            report: RepeatedReport {
                dataset: dataset.name.clone(),
                runs: single_runs,
            },
            dataset,
        }
    });
    let conversations = (!conversations.is_empty()).then_some(ConversationReport {
        runs: conversations,
    });
    VariantOutcome::Completed(Box::new(BenchmarkReport {
        single,
        conversations,
    }))
}

fn worker_failure(error: &tokio::task::JoinError, worker: &str) -> String {
    if error.is_panic() {
        format!("{worker} worker panicked")
    } else {
        format!("{worker} worker was cancelled")
    }
}

async fn judge_variants(
    settings: &BenchmarkPairwise,
    factory: JudgeFactory,
    variants: &[VariantResult],
) -> Vec<BenchmarkPairwiseResult> {
    let Some((baseline, candidates)) = variants.split_first() else {
        return Vec::new();
    };
    // One scoped worker per candidate keeps comparisons sequential and isolates panics.
    let mut tasks = JoinSet::new();
    let mut results = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        let outcome = match pairwise_plan(settings, baseline, candidate) {
            Err(error) => Err(error),
            Ok(plan) => {
                let factory = factory.clone();
                let judge_id = settings.judge.clone();
                tasks.spawn(async move {
                    let judge =
                        factory().map_err(|error| format!("pairwise judge factory: {error}"))?;
                    Ok(plan.judge(&judge_id, judge.as_ref()).await)
                });
                match tasks.join_next().await {
                    Some(Ok(outcome)) => outcome,
                    Some(Err(error)) => Err(worker_failure(&error, "pairwise")),
                    None => Err("pairwise worker did not return results".into()),
                }
            }
        };
        results.push(BenchmarkPairwiseResult {
            baseline: baseline.id.clone(),
            candidate: candidate.id.clone(),
            outcome,
        });
    }
    results
}

fn pairwise_plan(
    settings: &BenchmarkPairwise,
    baseline: &VariantResult,
    candidate: &VariantResult,
) -> Result<PairwisePlan, String> {
    let (VariantOutcome::Completed(first), VariantOutcome::Completed(second)) =
        (&baseline.outcome, &candidate.outcome)
    else {
        return Err("baseline or candidate failed to run".into());
    };
    let (Some(first), Some(second)) = (first.single.as_ref(), second.single.as_ref()) else {
        return Err("single-turn evidence unavailable".into());
    };
    PairwisePlan::from_snapshots(
        SavedVariant::new(&baseline.id, first),
        SavedVariant::new(&candidate.id, second),
        &settings.fallback_rubric,
        true,
    )
    .map_err(|error| error.to_string())
}
