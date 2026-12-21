//! Checkpointed plan fan-out with ordered, typed evidence.

use std::{
    collections::{BTreeMap, HashSet},
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::task::JoinSet;

use super::plan::{PlanWorkerInput, decode, encode};
use crate::{
    error::ModelError,
    message::Usage,
    model::FinishReason,
    output::OutputError,
    tool::UsageSink,
    workflow::{
        CatchUnwind, Checkpoint, CheckpointEntry, CheckpointStatus, CheckpointStore, RunId, Step,
        StepContext, StepError, StepStatus, WorkflowEventKind,
    },
};

/// One item in a fan-out stage. The stage input is an array of these items.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct FanOutItem {
    /// Stable identifier in the evidence envelope. Must be unique within the stage.
    pub id: String,
    /// Worker-specific JSON input.
    pub input: Value,
}

/// The hosting application's policy for combining item results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
#[serde(rename_all = "snake_case")]
pub enum JoinPolicy {
    /// On failure, cancel active siblings and skip queued items.
    #[default]
    AllOrFail,
    /// Run all items and require at least this many successes.
    Quorum(NonZeroUsize),
    /// Run all items and keep their evidence, even if every item failed.
    BestEffort,
}

/// Typed outcome of one item, attached to its original position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ItemOutcome {
    /// Worker completed, including an explicit JSON null.
    Completed {
        /// Output from the worker.
        output: Value,
    },
    /// Worker returned a failure.
    Failed {
        /// Classification without provider or item content.
        kind: ItemFailure,
    },
    /// Item remained queued after a sibling failed.
    Skipped,
}

/// Why an item failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum ItemFailure {
    /// The item timed out.
    TimedOut,
    /// An active item was stopped.
    Cancelled,
    /// The worker's output did not match its contract.
    InvalidOutput,
    /// A model or transport request failed.
    Model,
    /// The worker reached a token limit.
    BudgetExhausted,
    /// Another worker failure occurred.
    Worker,
}

/// Evidence for one stable item.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ItemEvidence {
    /// ID from the accepted plan.
    pub id: String,
    /// Result, in the same position as the original item.
    pub outcome: ItemOutcome,
}

/// Ordered fan-out output. An unmet join retains all available evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FanOutReport {
    /// Every item in proposal order.
    pub items: Vec<ItemEvidence>,
    /// Required number of successes, or zero for best effort.
    pub minimum_successes: usize,
}

impl FanOutReport {
    /// Whether this report satisfies the configured join.
    pub fn joined(&self) -> bool {
        self.items
            .iter()
            .filter(|item| matches!(item.outcome, ItemOutcome::Completed { .. }))
            .count()
            >= self.minimum_successes
    }
}

/// Content-free lifecycle record, scoped by the workflow event's step and item position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FanOutEvent {
    /// Worker was dispatched.
    Started {
        /// Original item position.
        index: usize,
    },
    /// The dispatched attempt settled or was interrupted.
    Finished {
        /// Original item position.
        index: usize,
        /// How the attempt ended.
        status: StepStatus,
        /// Failure classification, when available.
        failure: Option<ItemFailure>,
    },
}

/// A plan stage that dispatches the same worker over a bounded list of items.
pub struct FanOut {
    worker: Arc<dyn Step>,
    store: Arc<dyn CheckpointStore>,
    max_items: NonZeroUsize,
    concurrency: NonZeroUsize,
    join: JoinPolicy,
    timeout: Option<Duration>,
}

impl FanOut {
    /// Use a dedicated store for fan-out manifests and items that survives restart.
    /// The worker name is the name the proposed plan uses for this stage.
    pub fn new(worker: impl Step + 'static, store: Arc<dyn CheckpointStore>) -> Self {
        Self {
            worker: Arc::new(worker),
            store,
            max_items: NonZeroUsize::new(8).unwrap_or(NonZeroUsize::MIN),
            concurrency: NonZeroUsize::MIN,
            join: JoinPolicy::AllOrFail,
            timeout: None,
        }
    }

    /// Reject plans that exceed this number of items.
    #[must_use]
    pub fn max_items(mut self, count: NonZeroUsize) -> Self {
        self.max_items = count;
        self
    }

    /// Maximum number of active workers. Use higher values for independent work.
    #[must_use]
    pub fn concurrency(mut self, count: NonZeroUsize) -> Self {
        self.concurrency = count;
        self
    }

    /// Set how worker results are combined.
    #[must_use]
    pub fn join(mut self, policy: JoinPolicy) -> Self {
        self.join = policy;
        self
    }

    /// Maximum time an individual attempt can run.
    #[must_use]
    pub fn item_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }

    pub(super) fn identity(&self) -> Value {
        json!([self.max_items, self.concurrency, self.join, self.timeout])
    }

    pub(super) fn items(&self, value: &Value) -> Result<Vec<FanOutItem>, String> {
        let list = value
            .as_array()
            .ok_or("fan-out input must be an item array")?;
        if list.is_empty() || list.len() > self.max_items.get() {
            return Err(format!("expected 1 to {} fan-out items", self.max_items));
        }
        if matches!(self.join, JoinPolicy::Quorum(minimum) if minimum.get() > list.len()) {
            return Err("quorum exceeds the item count".into());
        }
        let items: Vec<FanOutItem> =
            serde_json::from_value(value.clone()).map_err(|error| error.to_string())?;
        let mut ids = HashSet::new();
        for item in &items {
            if item.id.is_empty() || !ids.insert(&item.id) {
                return Err("item ids must be nonempty and unique".into());
            }
        }
        Ok(items)
    }

    async fn execute(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        let payload: PlanWorkerInput = decode(input.clone())?;
        let items = self.items(&payload.item).map_err(StepError::Failed)?;
        let key = ctx
            .idempotency_key()
            .ok_or_else(|| StepError::Failed("fan-out requires a resumable workflow".into()))?;
        let scope = json!([ctx.workflow(), key]);
        // The compact lookup key fits RunId for any parent key. The manifest
        // also stores and compares the full scope before an item can be reused.
        let digest = scope
            .to_string()
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        let prefix = format!("map-{digest:016x}");
        let manifest_id = RunId::new(format!("{prefix}-manifest")).map_err(checkpoint_error)?;
        let ids = (0..items.len())
            .map(|index| RunId::new(format!("{prefix}-{index}")).map_err(checkpoint_error))
            .collect::<Result<Vec<_>, _>>()?;
        let manifest_input = json!([scope, self.name(), self.identity(), input]);
        let _manifest = self
            .store
            .claim(&manifest_id)
            .await
            .map_err(checkpoint_error)?;
        let manifest = self
            .record(&manifest_id, "fan-out-manifest-v1", &manifest_input)
            .await?;
        if manifest.revision == 0 {
            self.store
                .save(&manifest_id, &manifest)
                .await
                .map_err(checkpoint_error)?;
        }

        let mut outcomes = vec![None; items.len()];
        let mut queued = Vec::new();
        for (index, id) in ids.into_iter().enumerate() {
            let item_input = encode(PlanWorkerInput {
                input: payload.input.clone(),
                item: items[index].input.clone(),
                completed: payload.completed.clone(),
            })?;
            let mut saved = self
                .store
                .load(&id)
                .await
                .map_err(checkpoint_error)?
                .unwrap_or_else(|| {
                    Checkpoint::new("fan-out-item-v1", Value::Null, vec!["item".into()])
                });
            let ledger = if saved.revision == 0 {
                ItemLedger {
                    input: item_input.clone(),
                    spent: Usage::default(),
                    journal_spend: BTreeMap::new(),
                    interrupted: None,
                }
            } else {
                decode(saved.input.clone())?
            };
            check_identity(&saved, "fan-out-item-v1", &ledger.input, &item_input)?;
            if let Some(entry) = saved.completed.first() {
                let result: SavedItem = decode(entry.output.clone())?;
                ctx.meter.recover_cached(result.usage);
                ctx.meter.mark_incomplete();
                outcomes[index] = Some(result.outcome);
            } else {
                ctx.meter.recover_cached(ledger.spent);
                if saved.attempts[0] != 0 {
                    ctx.meter.mark_incomplete();
                }
                if ledger.interrupted.is_some() {
                    let child =
                        ctx.fan_out_item(&id, index, saved.attempts[0], ctx.cancel().child_token());
                    let _claim = self.store.claim(&id).await.map_err(checkpoint_error)?;
                    let outcome = settle(
                        &*self.store,
                        &id,
                        &mut saved,
                        &ledger,
                        &*self.worker,
                        &child,
                    )
                    .await?;
                    outcomes[index] = Some(outcome);
                } else {
                    queued.push((index, id, saved, ledger));
                }
            }
        }

        let cancel = ctx.cancel().child_token();
        let mut active = JoinSet::new();
        let _cancel_on_drop = cancel.clone().drop_guard();
        let mut queued = queued.into_iter();
        let mut stopped = self.join == JoinPolicy::AllOrFail
            && outcomes
                .iter()
                .flatten()
                .any(|outcome| matches!(outcome, ItemOutcome::Failed { .. }));
        let terminal = Arc::new(AtomicBool::new(stopped));
        let fail_fast = self.join == JoinPolicy::AllOrFail;
        let mut failure = None;
        while !stopped || !active.is_empty() {
            while !stopped && active.len() < self.concurrency.get() {
                let Some((index, id, saved, ledger)) = queued.next() else {
                    break;
                };
                let store = self.store.clone();
                let worker = self.worker.clone();
                let attempt = saved.attempts[0]
                    .checked_add(1)
                    .ok_or_else(|| StepError::Failed("fan-out attempt overflow".into()))?;
                let child = ctx.fan_out_item(&id, index, attempt, cancel.child_token());
                let dispatch = Dispatch {
                    ctx: child,
                    index,
                    timeout: self.timeout,
                    fail_fast,
                    terminal: terminal.clone(),
                };
                active.spawn(async move {
                    let outcome =
                        run_item(&*store, &id, (saved, ledger), &*worker, dispatch).await?;
                    Ok::<_, StepError>((index, outcome))
                });
            }
            let Some(result) = active.join_next().await else {
                break;
            };
            match result
                .map_err(|error| StepError::Failed(error.to_string()))
                .and_then(|result| result)
            {
                Ok((index, outcome)) => {
                    if fail_fast && matches!(outcome, ItemOutcome::Failed { .. }) {
                        terminal.store(true, Ordering::SeqCst);
                        stopped = true;
                        cancel.cancel();
                    }
                    outcomes[index] = Some(outcome);
                }
                Err(error) => {
                    if !matches!(error, StepError::Cancelled) {
                        failure.get_or_insert(error);
                    }
                    stopped = true;
                    cancel.cancel();
                }
            }
        }
        if ctx.cancel().is_cancelled() {
            return Err(StepError::Cancelled);
        }
        if terminal.load(Ordering::SeqCst) {
            for (index, id, mut saved, mut ledger) in queued {
                if saved.attempts[0] != 0 {
                    let child =
                        ctx.fan_out_item(&id, index, saved.attempts[0], cancel.child_token());
                    let _claim = self.store.claim(&id).await.map_err(checkpoint_error)?;
                    ledger.interrupted = Some(ItemFailure::Cancelled);
                    save_ledger(&*self.store, &id, &mut saved, &ledger).await?;
                    outcomes[index] = Some(
                        settle(
                            &*self.store,
                            &id,
                            &mut saved,
                            &ledger,
                            &*self.worker,
                            &child,
                        )
                        .await?,
                    );
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        encode(FanOutReport {
            minimum_successes: match self.join {
                JoinPolicy::AllOrFail => items.len(),
                JoinPolicy::Quorum(count) => count.get(),
                JoinPolicy::BestEffort => 0,
            },
            items: items
                .into_iter()
                .zip(outcomes)
                .map(|(item, outcome)| ItemEvidence {
                    id: item.id,
                    outcome: outcome.unwrap_or(ItemOutcome::Skipped),
                })
                .collect(),
        })
    }

    async fn record(
        &self,
        id: &RunId,
        domain: &str,
        input: &Value,
    ) -> Result<Checkpoint, StepError> {
        let Some(saved) = self.store.load(id).await.map_err(checkpoint_error)? else {
            return Ok(Checkpoint::new(domain, input.clone(), vec!["item".into()]));
        };
        check_identity(&saved, domain, &saved.input, input)?;
        Ok(saved)
    }
}

#[async_trait]
impl Step for FanOut {
    fn name(&self) -> &str {
        self.worker.name()
    }

    fn drains_on_cancel(&self, _input: &Value) -> bool {
        true
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        self.execute(input, ctx).await
    }
}

fn check_identity(
    saved: &Checkpoint,
    domain: &str,
    actual: &Value,
    expected: &Value,
) -> Result<(), StepError> {
    if saved.workflow != domain
        || actual != expected
        || saved.nodes != ["item"]
        || saved.attempts.len() != 1
    {
        return Err(StepError::Failed(
            "fan-out checkpoint identity mismatch".into(),
        ));
    }
    Ok(())
}

#[derive(Serialize, Deserialize)]
struct ItemLedger {
    input: Value,
    spent: Usage,
    journal_spend: BTreeMap<String, Usage>,
    interrupted: Option<ItemFailure>,
}

#[derive(Serialize, Deserialize)]
struct SavedItem {
    outcome: ItemOutcome,
    usage: Usage,
}

struct Dispatch {
    ctx: StepContext,
    index: usize,
    timeout: Option<Duration>,
    fail_fast: bool,
    terminal: Arc<AtomicBool>,
}

async fn run_item(
    store: &dyn CheckpointStore,
    id: &RunId,
    (mut saved, mut ledger): (Checkpoint, ItemLedger),
    worker: &dyn Step,
    dispatch: Dispatch,
) -> Result<ItemOutcome, StepError> {
    let Dispatch {
        mut ctx,
        index,
        timeout,
        fail_fast,
        terminal,
    } = dispatch;
    let _claim = store.claim(id).await.map_err(checkpoint_error)?;
    let unavailable = if ctx.cancel().is_cancelled() {
        Some(ItemFailure::Cancelled)
    } else if ctx.meter.exhausted() {
        Some(ItemFailure::BudgetExhausted)
    } else {
        None
    };
    if let Some(kind) = unavailable {
        if kind == ItemFailure::Cancelled {
            if !terminal.load(Ordering::SeqCst) {
                return Err(StepError::Cancelled);
            }
            if saved.attempts[0] == 0 {
                return Ok(ItemOutcome::Skipped);
            }
        }
        ledger.interrupted = Some(kind);
        save_ledger(store, id, &mut saved, &ledger).await?;
        return settle(store, id, &mut saved, &ledger, worker, &ctx).await;
    }
    saved.attempts[0] += 1;
    saved.status = CheckpointStatus::Running;
    save_ledger(store, id, &mut saved, &ledger).await?;
    let meter = UsageSink::checkpointed_attempt(
        ctx.meter.clone(),
        ledger.spent,
        ledger.journal_spend.clone(),
    );
    ctx.meter = meter.clone();
    ctx.emit(WorkflowEventKind::FanOut(FanOutEvent::Started { index }));
    let mut event = FinishItem {
        ctx: Some(&ctx),
        index,
    };
    let work = CatchUnwind(worker.run(ledger.input.clone(), &ctx));
    let deadline = timeout.and_then(|duration| tokio::time::Instant::now().checked_add(duration));
    let timing = async {
        match deadline {
            Some(deadline) => tokio::time::sleep_until(deadline).await,
            None => std::future::pending::<()>().await,
        }
    };
    let result = tokio::select! {
        biased;
        () = timing => {
            ctx.cancel().cancel();
            Err(StepError::TimedOut)
        }
        () = ctx.cancel().cancelled() => Err(StepError::Cancelled),
        result = work => {
            if deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline) {
                ctx.cancel().cancel();
                Err(StepError::TimedOut)
            } else {
                result
            }
        }
    };
    if result.is_err() {
        meter.mark_incomplete();
    }
    (ledger.spent, ledger.journal_spend) = meter.close_attempt();
    match result {
        Err(
            error @ (StepError::Paused(_)
            | StepError::AwaitingAnswers(_)
            | StepError::AnswerDecode { .. }),
        ) => {
            save_ledger(store, id, &mut saved, &ledger).await?;
            event.emit(StepStatus::Paused, None);
            Err(error)
        }
        Err(StepError::RecoveryRequired { operation }) => {
            save_ledger(store, id, &mut saved, &ledger).await?;
            ctx.emit_recovery_required(&operation);
            event.emit(StepStatus::Failed, None);
            Err(StepError::RecoveryRequired { operation })
        }
        Err(StepError::Cancelled)
            if ctx.cancel().is_cancelled() && !terminal.load(Ordering::SeqCst) =>
        {
            save_ledger(store, id, &mut saved, &ledger).await?;
            event.emit(StepStatus::Cancelled, Some(ItemFailure::Cancelled));
            Err(StepError::Cancelled)
        }
        Err(error @ (StepError::Cancelled | StepError::TimedOut)) => {
            if fail_fast && error == StepError::TimedOut {
                terminal.store(true, Ordering::SeqCst);
            }
            let kind = classify(error);
            ledger.interrupted = Some(kind);
            save_ledger(store, id, &mut saved, &ledger).await?;
            let settled = settle(store, id, &mut saved, &ledger, worker, &ctx).await;
            let status = match (&settled, kind) {
                (Ok(_), ItemFailure::Cancelled) => StepStatus::Cancelled,
                _ => StepStatus::Failed,
            };
            event.emit(status, Some(kind));
            settled
        }
        result => {
            let outcome = match result {
                Ok(output) => ItemOutcome::Completed { output },
                Err(error) => ItemOutcome::Failed {
                    kind: classify(error),
                },
            };
            save_outcome(store, id, &mut saved, ledger.spent, &outcome).await?;
            match outcome {
                ItemOutcome::Failed { kind } => event.emit(StepStatus::Failed, Some(kind)),
                _ => event.emit(StepStatus::Completed, None),
            }
            Ok(outcome)
        }
    }
}

async fn save_ledger(
    store: &dyn CheckpointStore,
    id: &RunId,
    saved: &mut Checkpoint,
    ledger: &ItemLedger,
) -> Result<(), StepError> {
    saved.input = encode(ledger)?;
    store.save(id, saved).await.map_err(checkpoint_error)?;
    saved.revision += 1;
    Ok(())
}

async fn save_outcome(
    store: &dyn CheckpointStore,
    id: &RunId,
    saved: &mut Checkpoint,
    usage: Usage,
    outcome: &ItemOutcome,
) -> Result<(), StepError> {
    saved.status = CheckpointStatus::Completed;
    saved.completed.push(CheckpointEntry {
        name: "item".into(),
        output: encode(SavedItem {
            outcome: outcome.clone(),
            usage,
        })?,
    });
    store.save(id, saved).await.map_err(checkpoint_error)
}

async fn settle(
    store: &dyn CheckpointStore,
    id: &RunId,
    saved: &mut Checkpoint,
    ledger: &ItemLedger,
    worker: &dyn Step,
    ctx: &StepContext,
) -> Result<ItemOutcome, StepError> {
    let settlement = worker.settle_interrupted(ctx).await;
    if let Err(StepError::RecoveryRequired { operation }) = &settlement {
        ctx.emit_recovery_required(operation);
    }
    settlement?;
    let kind = ledger
        .interrupted
        .ok_or_else(|| StepError::Failed("missing interrupted item status".into()))?;
    let outcome = ItemOutcome::Failed { kind };
    save_outcome(store, id, saved, ledger.spent, &outcome).await?;
    Ok(outcome)
}

struct FinishItem<'a> {
    ctx: Option<&'a StepContext>,
    index: usize,
}

impl FinishItem<'_> {
    fn emit(&mut self, status: StepStatus, failure: Option<ItemFailure>) {
        if let Some(ctx) = self.ctx.take() {
            ctx.emit(WorkflowEventKind::FanOut(FanOutEvent::Finished {
                index: self.index,
                status,
                failure,
            }));
        }
    }
}

impl Drop for FinishItem<'_> {
    fn drop(&mut self) {
        self.emit(StepStatus::Cancelled, Some(ItemFailure::Cancelled));
    }
}

fn classify(error: StepError) -> ItemFailure {
    match error {
        StepError::TimedOut => ItemFailure::TimedOut,
        StepError::Cancelled
        | StepError::Incomplete(FinishReason::Cancelled)
        | StepError::Output(OutputError::Incomplete(FinishReason::Cancelled)) => {
            ItemFailure::Cancelled
        }
        StepError::Incomplete(FinishReason::TokenLimit)
        | StepError::Output(OutputError::Incomplete(FinishReason::TokenLimit)) => {
            ItemFailure::BudgetExhausted
        }
        StepError::Model(ModelError::InvalidOutput { .. })
        | StepError::Output(OutputError::Model(ModelError::InvalidOutput { .. }))
        | StepError::Incomplete(FinishReason::MaxTokens)
        | StepError::InvalidOutput(_) => ItemFailure::InvalidOutput,
        StepError::Model(_) | StepError::Output(OutputError::Model(_)) => ItemFailure::Model,
        StepError::Output(_) => ItemFailure::InvalidOutput,
        _ => ItemFailure::Worker,
    }
}

fn checkpoint_error(error: crate::workflow::CheckpointError) -> StepError {
    StepError::Failed(format!("fan-out checkpoint: {error}"))
}
