//! The agent loop. It is written once: it emits [`AgentEvent`]s into a channel, and
//! `Agent::run` drains that channel while `Agent::run_stream` hands it to the caller.

use super::event::RunSummary;
use crate::telemetry::{self, RecallOutcome, Span};
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};
use std::time::Duration;
use std::time::Instant;

use async_trait::async_trait;
use futures_core::Stream;
use serde_json::{Map, Value, json};
use tokio::sync::{Notify, mpsc};
use tokio::task::{Id, JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

use super::hook::{MAX_CONTRIBUTION_CHARS, ParentRef, next_run_id};
use super::projection::{Preflight, fixed_tokens, project};
use super::summary;
use super::{
    AgentEvent, AgentResponse, BackgroundPolicy, CharTokenEstimator, Context, ContextPolicy,
    DenialReason, Hook, HookError, HookEvent, HookKind, HookOutcome, Interrupt, PAUSE_VERSION,
    Pause, PausedCall, ReplacementTool, ResumeError, RunLimits, Summary, TokenEstimator,
    ToolDenial, ToolRepairPolicy,
};
use crate::error::ModelError;
use crate::memory::{MemoryEntry, Recall, render};
use crate::message::{Message, ToolCall, Usage, call_note, reply_text};
use crate::model::WindowShrink;
use crate::model::refuses_thinking_off;
use crate::model::request_tokens;
use crate::model::{
    ChatModel, ChatRequest, ChatResponse, FinishReason, Gate as LimitGate, ResponseFormat,
    RetryControl, RetryEvent, RetryObserver, StreamAccumulator, StreamEvent, Thinking, TokenCount,
    ToolSpec,
};
use crate::output::OutputConstraint;
use crate::tool::LiveTools;
use crate::tool::{
    Approval, CallLink, Claim, Limits, ParentHistory, Raised, Reservation, Tool, ToolContext,
    ToolMiddleware, ToolOutput, ToolSet, ToolState, TreeLink, UsageSink, deferred_listing,
    loaded_tools, run_chain,
};

/// Events buffered between the loop and its consumer. A slow consumer slows the loop.
const EVENT_BUFFER: usize = 64;

/// How long an immediate cancel waits for aborted tools to stop, so that one which was just
/// returning keeps its result. A tool that yields stops at once; one stuck in blocking code is
/// given up on after this.
const SETTLE: Duration = Duration::from_millis(100);

/// The result of a call that a cancel kept from finishing.
/// Name of the built-in question of a tool that always needs approval.
const APPROVAL: &str = "approval";
/// The name of the call that shows a finished background task to the model.
const TASK_RESULT: &str = "task_result";

const CANCELLED: &str = "Error: cancelled before the tool finished";

/// How the tool calls of one model reply are run. Results are stored in call order either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ToolExecution {
    /// All calls at once, each on its own task.
    #[default]
    Concurrent,
    /// One call at a time, in the order the model made them. A call starts only after the
    /// previous result and its hooks are done. A failed call does not stop the later ones.
    /// Before-call hooks still run for the whole batch first, and calls they deny (or that
    /// need approval) get their result before the first tool starts.
    Sequential,
}

/// What cancellation does to a tool batch that is already running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CancelPolicy {
    /// Abort running tools at once. Tools that already finished keep their results; the
    /// rest get an error result so the history stays valid.
    #[default]
    Immediate,
    /// Let the current tool batch finish (tools see no cancellation), then end the run. With
    /// [`ToolExecution::Sequential`] this includes the calls that have not started yet.
    AfterToolBatch,
}

/// Everything the loop needs from an agent, shared by every run.
#[derive(Clone)]
pub(crate) struct LoopConfig {
    pub agent_name: String,
    pub instructions: String,
    pub model: Arc<dyn ChatModel>,
    pub tools: LiveTools,
    pub max_iterations: usize,
    pub finalize_on_exhaustion: bool,
    pub stop_at_tools: HashSet<String>,
    pub submit_tool: Option<Arc<dyn Tool>>,
    pub output_correction: String,
    #[cfg(feature = "orchestration")]
    pub preferred_stop_tool: Option<String>,
    pub response_format: Option<ResponseFormat>,
    pub cancel_policy: CancelPolicy,
    pub tool_execution: ToolExecution,
    pub cancel_message: Option<String>,
    pub tool_repair: ToolRepairPolicy,
    pub context_policy: Option<ContextPolicy>,
    pub hooks: Vec<Arc<dyn Hook>>,
    pub tool_middleware: Vec<Arc<dyn ToolMiddleware>>,
    pub checkpoints: bool,
    pub background: Option<super::BackgroundPolicy>,
    pub max_tool_retries: usize,
    pub empty_reply_retries: usize,
    pub recall: Option<Recall>,
    pub limits: RunLimits,
    /// The shape a final answer must have, and the most corrective turns for it.
    pub checked_output: Option<(OutputConstraint, usize)>,
}

/// The event stream of one run. It ends after [`AgentEvent::Done`]. Dropping it aborts the
/// run: the loop stops and tool calls in flight are cancelled.
pub struct AgentStream {
    rx: mpsc::Receiver<AgentEvent>,
    task: JoinHandle<()>,
}

impl Stream for AgentStream {
    type Item = AgentEvent;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut TaskContext<'_>) -> Poll<Option<AgentEvent>> {
        self.rx.poll_recv(cx)
    }
}

impl Drop for AgentStream {
    fn drop(&mut self) {
        self.task.abort();
    }
}

impl AgentStream {
    /// Next event, or `None` once the run is over.
    pub async fn next(&mut self) -> Option<AgentEvent> {
        poll_fn(|cx| Pin::new(&mut *self).poll_next(cx)).await
    }
}

/// Start a run on the current tokio runtime.
pub(crate) fn spawn(
    config: Arc<LoopConfig>,
    ctx: Context,
    task: String,
    cancel: CancellationToken,
) -> AgentStream {
    spawn_child(config, ctx, Start::Task(task), cancel, None, None, None)
}

/// Resume the pause of `ctx` with one answer per waiting question.
pub(crate) fn spawn_resume(
    config: Arc<LoopConfig>,
    mut ctx: Context,
    answers: impl IntoIterator<Item = (String, Value)>,
    cancel: CancellationToken,
) -> Result<AgentStream, ResumeError> {
    let start = answered(&mut ctx, answers)?;
    Ok(spawn_child(config, ctx, start, cancel, None, None, None))
}

/// What a run begins with.
pub(crate) enum Start {
    /// A new task.
    Task(String),
    /// The pause of `ctx`, already holding its answers.
    Resume(Box<Pause>),
    /// One tool call the application asks for, with no model turn.
    Direct(ToolCall),
}

/// Start a run that makes one tool call and no model call.
pub(crate) fn spawn_call(
    config: Arc<LoopConfig>,
    ctx: Context,
    call: ToolCall,
    cancel: CancellationToken,
) -> AgentStream {
    spawn_child(config, ctx, Start::Direct(call), cancel, None, None, None)
}

/// Take the pause out of `ctx` with `answers` recorded in it, leaving `ctx` as it was on an
/// error.
pub(crate) fn answered(
    ctx: &mut Context,
    answers: impl IntoIterator<Item = (String, Value)>,
) -> Result<Start, ResumeError> {
    let mut pause = ctx.pause.clone().ok_or(ResumeError::NotPaused)?;
    pause.answer(answers)?;
    ctx.pause = None;
    Ok(Start::Resume(Box::new(pause)))
}

/// Start a run that was delegated by a tool call of another run (`parent`), or a top-level
/// run when `parent` is `None`. A delegated run owns its `reservation`: the turns it was
/// granted settle only when the run's task has really ended, not when the caller gives up.
pub(crate) fn spawn_child(
    config: Arc<LoopConfig>,
    ctx: Context,
    start: Start,
    cancel: CancellationToken,
    parent: Option<ParentRef>,
    ancestor: Option<UsageSink>,
    reservation: Option<Reservation>,
) -> AgentStream {
    spawn_run(
        config,
        ctx,
        start,
        cancel,
        parent,
        ancestor,
        reservation,
        None,
    )
}

pub(crate) fn spawn_durable(
    config: Arc<LoopConfig>,
    ctx: Context,
    start: Start,
    cancel: CancellationToken,
    durable: crate::session::durable::Handle,
    ancestor: Option<UsageSink>,
) -> AgentStream {
    spawn_run(
        config,
        ctx,
        start,
        cancel,
        None,
        ancestor,
        None,
        Some(durable),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "existing run inputs plus optional durability"
)]
fn spawn_run(
    config: Arc<LoopConfig>,
    ctx: Context,
    start: Start,
    cancel: CancellationToken,
    parent: Option<ParentRef>,
    ancestor: Option<UsageSink>,
    reservation: Option<Reservation>,
    durable: Option<crate::session::durable::Handle>,
) -> AgentStream {
    let (tx, rx) = mpsc::channel(EVENT_BUFFER);
    // Made here, so that a delegated run is a child of the tool call that started it.
    let span = Span::agent(&config.agent_name);
    let run_span = span.clone();
    let handle = tokio::spawn(span.instrument(async move {
        // Declared first, so it is dropped last: after the run and everything it started.
        let reservation = reservation;
        let link = match &reservation {
            Some(reservation) => reservation.link(),
            None => TreeLink::root(),
        };
        // A resumed root run keeps the limits it started with, whatever its tools are now.
        let saved = match &start {
            Start::Resume(pause) => pause.tree_limits,
            Start::Task(_) | Start::Direct(_) => None,
        };
        if reservation.is_none()
            && let Some((max_depth, max_turns)) =
                saved.or_else(|| config.tools.snapshot().delegation_limits())
        {
            // The root run binds the tree's limits up front, so every run below it is
            // charged from its first turn.
            link.bind(Limits {
                max_depth,
                max_turns,
            });
        }
        // A resumed root run keeps what its tree had spent; a resumed child's turns are
        // already counted by its parent.
        if reservation.is_none()
            && let Start::Resume(pause) = &start
        {
            link.charge(pause.tree_turns);
        }
        // What a resumed run spent before its pause still counts against its limits.
        let spent = match &start {
            Start::Resume(pause) => pause.spent,
            Start::Task(_) | Start::Direct(_) => Usage::default(),
        };
        let config_limits = config.limits;
        let mut run = Run {
            durable,
            run_id: next_run_id(),
            ctx,
            cancel,
            tx,
            usage: Usage::default(),
            summary: RunSummary::default(),
            iterations: 0,
            repairs: 0,
            output_repairs: 0,
            summary_failed: Vec::new(),
            shrunk: None,
            tool_retries: 0,
            tools: config.tools.snapshot(),
            config,
            empty_replies: 0,
            without_thinking: false,
            unasked: None,
            task_index: 0,
            direct: false,
            parent,
            meter: UsageSink::run(ancestor, config_limits, spent),
            link,
            recalled: Vec::new(),
            recall_span: Mutex::new(PendingRecall(None)),
            tasks: JoinSet::new(),
            task_calls: HashMap::new(),
            started: 0,
            carried: Vec::new(),
        };
        let driven = run.drive(start).await;
        // A run that never built a request leaves the recall span open: close it with none
        // inserted, before the end hooks run.
        run.recall_inserted(0);
        let finish = match driven {
            Ok(finish) => finish,
            Err(stop) => return run.abandon(stop).await,
        };
        // Tasks that are still out are over with the run, before its end hooks look at it.
        run.tasks.abort_all();
        if !run.task_calls.is_empty() {
            // A cancelled background task may have spent tokens that it could not report.
            run.meter.mark_incomplete();
        }
        // What they spent before that counts, though no result was shown.
        let mut spent = Usage::default();
        for task in run.task_calls.values() {
            spent += task.usage.close();
        }
        run.record(spent);
        let ended = run
            .fire(0, None, || HookKind::RunEnd {
                finish_reason: finish.reason.clone(),
                usage: run.usage,
                iterations: run.iterations,
                error: finish.error.clone(),
            })
            .await;
        if let Err(stop) = ended {
            return run.abandon(stop).await;
        }
        run.summary.usage_incomplete = run.meter.incomplete();
        if finish.reason == FinishReason::IterationLimit
            && let Some(submit) = &run.config.submit_tool
        {
            run.summary.rejected_submission_at = run
                .ctx
                .messages
                .iter()
                .enumerate()
                .skip(run.task_index)
                .rev()
                .find_map(|(index, message)| {
                    matches!(message, Message::Tool { tool_name, is_error: true, .. }
                        if tool_name == submit.name())
                    .then_some(index)
                });
        }
        let response = AgentResponse {
            context: run.ctx,
            message: finish.message,
            finish_reason: finish.reason,
            usage: run.usage,
            iterations: run.iterations,
            error: finish.error,
            summary: run.summary,
        };
        run_span.run_ended(&response);
        let _ = run.tx.send(AgentEvent::Done(Box::new(response))).await;
    }));
    AgentStream { rx, task: handle }
}

/// One call of a batch as it will run, after the before-call hooks.
struct Planned {
    /// The model's call with the hooks' changes; the id never changes.
    call: ToolCall,
    /// The agent's tools, or just the one a hook selected.
    tools: Arc<ToolSet>,
}

/// Why the run stopped without a [`Finish`].
enum Stop {
    /// The event receiver is gone: stop working.
    Closed,
    /// A hook failed.
    Hook(HookError),
    Durable(crate::session::SessionError),
}

/// Run `hooks` on one event, in registration order, and collect their answers. Tool call
/// events go through `before_tool` and `after_tool` instead, where each hook sees the changes
/// of the ones before it.
async fn dispatch(
    hooks: &[Arc<dyn Hook>],
    event: &HookEvent,
) -> Result<Vec<HookOutcome>, HookError> {
    let mut outcomes = Vec::new();
    for hook in hooks {
        outcomes.push(hook.on_event(event).await?);
    }
    Ok(outcomes)
}

/// Carried by one request: turns `Retry` backoffs into hook events and tells `Retry` to
/// give up when a hook fails, so the fault stops the call before another attempt is sent.
struct HookObserver {
    hooks: Vec<Arc<dyn Hook>>,
    run_id: u64,
    agent: String,
    turn: usize,
    attempt: usize,
    parent: Option<ParentRef>,
    fault: Mutex<Option<HookError>>,
}

#[async_trait]
impl RetryObserver for HookObserver {
    async fn on_retry(&self, event: &RetryEvent) -> RetryControl {
        let hook_event = HookEvent {
            run_id: self.run_id,
            agent: self.agent.clone(),
            turn: self.turn,
            attempt: self.attempt,
            position: None,
            kind: HookKind::Retry(event.clone()),
            answers: Map::new(),
            parent: self.parent.clone(),
        };
        match dispatch(&self.hooks, &hook_event).await {
            Ok(_) => RetryControl::Continue,
            Err(error) => {
                if let Ok(mut fault) = self.fault.lock() {
                    fault.get_or_insert(error);
                }
                RetryControl::GiveUp
            }
        }
    }
}

/// A background task: what it serves and the state and usage it was given.
struct Task {
    id: String,
    call: ToolCall,
    /// Its place in the batch that started it, for the hooks that see its result.
    position: usize,
    state: ToolState,
    base: Map<String, Value>,
    usage: UsageSink,
}

struct Finish {
    reason: FinishReason,
    message: Option<Message>,
    error: Option<ModelError>,
}

impl Finish {
    fn new(reason: FinishReason, message: Option<Message>) -> Self {
        Self {
            reason,
            message,
            error: None,
        }
    }
}

/// A request ready to send, with what projecting it cost.
/// A recall span waiting for the first request to say how many entries fit. If the run is
/// dropped before that, the span closes with none inserted.
struct PendingRecall(Option<Span>);

impl Drop for PendingRecall {
    fn drop(&mut self) {
        if let Some(span) = self.0.take() {
            span.recall_inserted(0);
        }
    }
}

/// A recall that has not finished: if it is dropped, the span ends as cancelled.
struct CancelledRecall(Option<(Span, Instant)>);

impl Drop for CancelledRecall {
    fn drop(&mut self) {
        if let Some((span, started)) = self.0.take() {
            span.recall_ended(RecallOutcome::Cancelled, 0, started.elapsed());
        }
    }
}

struct Prepared {
    request: ChatRequest,
    /// Estimated tokens of the whole request (zero without a context policy).
    tokens: usize,
    /// `(dropped messages, shortened results)` when the view was trimmed.
    trimmed: Option<(usize, usize)>,
    /// Tokens the request may use (`usize::MAX` without a context policy).
    limit: usize,
    /// Whether a recall block is part of the request.
    recalled: bool,
    /// How many recalled entries are in the request's recall block.
    inserted: usize,
}

/// What a count said about a fitted request.
enum Refit {
    Fits,
    Smaller(Box<(Prepared, Option<ChatRequest>)>),
    Cancelled,
}

/// The outcome of a call that may have been a second try: a failure reports the first one.
fn first_failure(call: Call, first: Option<ModelError>) -> Call {
    match (call, first) {
        (Call::Failed(_), Some(first)) => Call::Failed(first),
        (call, _) => call,
    }
}

enum Call {
    Cancelled,
    Failed(ModelError),
    Done(Box<ChatResponse>),
    /// A token limit was reached after the turn started. `sent` is whether an earlier
    /// attempt of the turn reached the model.
    Limit {
        sent: bool,
    },
}

/// The smaller window of a run that ran out of memory.
struct Shrunk {
    window: u32,
    /// The agent's context policy, fitted to the window.
    policy: Option<ContextPolicy>,
}

struct Run {
    durable: Option<crate::session::durable::Handle>,
    summary: RunSummary,
    run_id: u64,
    config: Arc<LoopConfig>,
    ctx: Context,
    cancel: CancellationToken,
    tx: mpsc::Sender<AgentEvent>,
    usage: Usage,
    iterations: usize,
    /// Corrective turns spent so far.
    repairs: usize,
    /// Corrective turns used for a checked output.
    output_repairs: usize,
    /// The coverage of a summary that failed in this run, so it is not tried again.
    summary_failed: Vec<usize>,
    /// Set once this run has shrunk the window after running out of memory.
    shrunk: Option<Shrunk>,
    /// The tools offered to the current model call and used for its batch.
    tools: Arc<ToolSet>,
    /// Tool calls hooks have had run again so far.
    tool_retries: usize,
    /// Empty final replies asked again so far.
    empty_replies: usize,
    /// Ask the next reply without thinking, after one that held no answer.
    without_thinking: bool,
    /// The reply being asked again without thinking, and whether it was cut: what the run
    /// keeps if the client refuses to switch thinking off.
    unasked: Option<(Message, bool)>,
    /// Index in the history of the message that started this run.
    task_index: usize,
    /// The run is one call the application asked for, and ends with its result.
    direct: bool,
    /// The tool call of another run that started this one.
    parent: Option<ParentRef>,
    /// This run's usage against its limits. Every increment is forwarded to the tool call
    /// that started the run, whose limits apply here too.
    meter: UsageSink,
    /// This run's place in its root run's tree.
    link: TreeLink,
    /// Entries recalled for this run's task, best first (empty without recall).
    recalled: Vec<MemoryEntry>,
    /// The recall span, kept open until the first request shows how many entries fit.
    recall_span: Mutex<PendingRecall>,
    /// Background tasks: running, or finished and not yet delivered. Dropping the run
    /// aborts them.
    tasks: JoinSet<ToolOutput>,
    /// The call each task serves, by task id.
    task_calls: HashMap<Id, Task>,
    /// Tasks started so far, for unique task ids.
    started: usize,
    /// Background results from before a pause, to join the history after the resumed
    /// batch's results.
    carried: Vec<Message>,
}

impl Run {
    async fn emit(&self, event: AgentEvent) -> Result<(), Stop> {
        telemetry::run_event(&event);
        self.tx.send(event).await.map_err(|_| Stop::Closed)
    }

    /// Count model usage in the run and its context, once. The limit meter, which also
    /// covers the ancestor runs, was fed as the usage events arrived.
    fn record(&mut self, usage: Usage) {
        self.usage += usage;
        self.ctx.usage += usage;
    }

    /// End a run that stopped without a finish: tell the consumer about a hook fault.
    async fn abandon(&self, stop: Stop) {
        if let Stop::Durable(error) = stop {
            if let Some(durable) = &self.durable {
                durable.lock().await.failure = Some(error);
            }
        } else if let Stop::Hook(error) = stop {
            let event = AgentEvent::HookFailed(error);
            telemetry::run_event(&event);
            let _ = self.tx.send(event).await;
        }
    }

    /// Run every hook on one event, in registration order, and collect their answers. The
    /// event is only built when a hook is registered.
    async fn fire(
        &self,
        attempt: usize,
        position: Option<usize>,
        kind: impl FnOnce() -> HookKind,
    ) -> Result<Vec<HookOutcome>, Stop> {
        if self.config.hooks.is_empty() {
            return Ok(Vec::new());
        }
        let event = self.event(attempt, position, kind());
        dispatch(&self.config.hooks, &event)
            .await
            .map_err(Stop::Hook)
    }

    fn event(&self, attempt: usize, position: Option<usize>, kind: HookKind) -> HookEvent {
        HookEvent {
            run_id: self.run_id,
            agent: self.config.agent_name.clone(),
            turn: self.iterations,
            attempt,
            position,
            kind,
            answers: Map::new(),
            parent: self.parent.clone(),
        }
    }

    /// Text hooks want added to the system prompt for the coming model call, capped.
    async fn contribution(&self) -> Result<String, Stop> {
        let outcomes = self.fire(0, None, || HookKind::PrepareRequest).await?;
        let texts: Vec<String> = outcomes
            .into_iter()
            .filter_map(|outcome| match outcome {
                HookOutcome::AddToRequest(text) if !text.trim().is_empty() => Some(text),
                _ => None,
            })
            .collect();
        Ok(texts
            .join("\n\n")
            .chars()
            .take(MAX_CONTRIBUTION_CHARS)
            .collect())
    }

    /// Fetch the entries relevant to `task`, once per run. A failing memory is reported and
    /// the run goes on without recall.
    async fn recall(&mut self, task: &str) -> Result<(), Stop> {
        let Some(recall) = &self.config.recall else {
            return Ok(());
        };
        let span = Span::recall();
        let started = Instant::now();
        // Whatever ends this function early, or drops it while it waits for the store, the
        // span says the recall was cancelled.
        let mut open = CancelledRecall(Some((span.clone(), started)));
        let policy = &recall.policy;
        if self.cancel.is_cancelled() {
            return Ok(());
        }
        let lookup = recall
            .memory
            .recall(policy.scope(), task, policy.max_entries());
        let result = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Ok(()),
            () = self.tx.closed() => return Err(Stop::Closed),
            result = span.instrument(lookup) => result,
        };
        open.0 = None;
        match result {
            Ok(mut entries) => {
                entries.truncate(policy.max_entries());
                let outcome = if entries.is_empty() {
                    RecallOutcome::Empty
                } else {
                    RecallOutcome::Found
                };
                span.recall_ended(outcome, entries.len(), started.elapsed());
                if entries.is_empty() {
                    span.recall_inserted(0);
                } else {
                    // Closed by the first request, which knows how many entries fit.
                    self.recall_span.lock().unwrap_or_else(|e| e.into_inner()).0 = Some(span);
                }
                self.recalled = entries;
            }
            Err(error) => {
                span.recall_ended(RecallOutcome::Failed, 0, started.elapsed());
                span.recall_failed(&error);
                span.end();
                self.emit(AgentEvent::MemoryFailed(error)).await?;
            }
        }
        Ok(())
    }

    async fn drive(&mut self, start: Start) -> Result<Finish, Stop> {
        let mut direct = None;
        let (task, paused) = match start {
            Start::Task(task) => (task, None),
            Start::Direct(call) => {
                direct = Some(call);
                self.direct = true;
                (String::new(), None)
            }
            Start::Resume(pause) => {
                let task = self.ctx.messages.get(pause.task_index);
                let task = task.map_or("", Message::content).to_owned();
                (task, Some(*pause))
            }
        };
        self.fire(0, None, || HookKind::RunStart { task: task.clone() })
            .await?;
        // A new task on a paused conversation changes nothing: it still waits.
        if paused.is_none() && self.ctx.pause.is_some() {
            return Ok(Finish::new(FinishReason::Interrupt, None));
        }
        let max = self.config.max_iterations;
        let mut last_assistant = None;
        if let Some(pause) = paused {
            self.task_index = pause.task_index;
            self.iterations = pause.iterations;
            self.repairs = pause.repairs;
            self.output_repairs = pause.output_repairs;
            self.tool_retries = pause.tool_retries;
            self.direct = pause.direct;
            if !self.direct {
                self.recall(&task).await?;
            }
            last_assistant = Some(pause.message.clone());
            self.carried = pause.late;
            if let Some(finish) = self.batch(pause.message, pause.calls).await? {
                return Ok(finish);
            }
            let carried = std::mem::take(&mut self.carried);
            self.ctx.messages.extend(carried);
            if self.direct {
                return Ok(self.answered_directly());
            }
            if self.iterations < max {
                self.checkpoint().await?;
            }
        } else if let Some(mut call) = direct {
            self.task_index = self.ctx.messages.len();
            if call.arguments.is_null() {
                call.arguments = Value::Object(Map::new());
            }
            // A name nothing answers to, or arguments that are not an object, would put a
            // call in the history that a server may refuse every time. Nothing is recorded.
            let name = self.tools.resolve(&call.name);
            let problem = match name {
                None => Some(format!("Error: unknown tool `{}`", call.name)),
                Some(_) if !call.arguments.is_object() => {
                    Some("Error: arguments must be a JSON object".to_owned())
                }
                Some(_) => None,
            };
            if let Some(problem) = problem {
                let output = ToolOutput::error(problem);
                let result = Message::tool_error(call.id, call.name, output.content);
                return Ok(Finish::new(FinishReason::EndTurn, Some(result)));
            }
            if let Some(name) = name {
                name.clone_into(&mut call.name);
            }
            // Unique in the history, as results are matched to calls by id.
            call.id = format!("direct-{}", self.task_index);
            let message = Message::assistant_with_tools("", vec![call]);
            if let Some(finish) = self.batch(message, Vec::new()).await? {
                return Ok(finish);
            }
            return Ok(self.answered_directly());
        } else {
            self.task_index = self.ctx.messages.len();
            self.recall(&task).await?;
            self.ctx.messages.push(Message::user(task));
        }

        for iteration in self.iterations + 1..=max {
            // Before the last turn the run can take, tasks that are out finish and are shown:
            // there is no later turn for the model to see them in.
            if !self.tasks.is_empty()
                && !self.meter.exhausted()
                && (iteration == max || self.link.remaining() <= 1 || self.is_finalizing(iteration))
            {
                while !self.tasks.is_empty() {
                    if !self.deliver(true).await? {
                        break;
                    }
                }
            }
            if self.cancel.is_cancelled() {
                return Ok(self.cancelled());
            }
            // Checked before the turn is claimed: a stopped run takes none from the tree.
            if self.meter.exhausted() {
                return Ok(Finish::new(FinishReason::TokenLimit, last_assistant));
            }
            let configured = self.is_finalizing(iteration);
            // The turn is claimed against the live tree balance before it is used. The
            // last turn the tree can give this run is a tool-free answer.
            let mut waited = false;
            let last = loop {
                match self.link.claim_turn() {
                    Claim::Denied => {
                        return Ok(Finish::new(FinishReason::IterationLimit, last_assistant));
                    }
                    // The loop-top check can miss a last turn that the tree only gave on the
                    // claim (a child returned or a sibling took turns in between): the claim
                    // is the authority. The turn is given back, the tasks that are out finish
                    // and are shown, and the turn is claimed again against the new balance.
                    Claim::Last
                        if !waited
                            && !configured
                            && iteration != max
                            && !self.tasks.is_empty()
                            && !self.meter.exhausted() =>
                    {
                        self.link.refund_turn();
                        while !self.tasks.is_empty() {
                            if !self.deliver(true).await? {
                                return Ok(self.cancelled());
                            }
                        }
                        waited = true;
                    }
                    Claim::Last => break true,
                    Claim::Open => break false,
                }
            };
            let finalizing = configured || last;
            self.iterations = iteration;
            // Changes to the agent's tools take effect here, between batches.
            self.tools = self.config.tools.snapshot();
            // Background tasks that finished are shown to the model on this turn.
            self.deliver(false).await?;
            self.emit(AgentEvent::ModelCall { iteration }).await?;
            let replayed = match &self.durable {
                Some(durable) => durable.lock().await.replay_model(),
                None => None,
            };
            let extra = if replayed.is_some() {
                String::new()
            } else {
                let extra = self.contribution().await?;
                self.compact(iteration, finalizing, &extra).await?;
                extra
            };
            if self.cancel.is_cancelled() || self.meter.exhausted() {
                self.iterations = iteration - 1;
                self.link.refund_turn();
                return if self.cancel.is_cancelled() {
                    Ok(self.cancelled())
                } else {
                    Ok(Finish::new(FinishReason::TokenLimit, last_assistant))
                };
            }

            let live = replayed.is_none();
            let call = match replayed {
                Some((response, context)) => {
                    self.summary.model_calls += 1;
                    self.meter.add_replayed(response.usage);
                    self.record(response.usage);
                    if let Some(context) = context {
                        self.ctx = context;
                    }
                    Call::Done(Box::new(response))
                }
                None => self.call_model(finalizing, &extra).await?,
            };
            let response = match call {
                Call::Cancelled => return Ok(self.cancelled()),
                Call::Limit { sent } => {
                    // A turn that made no model call is given back.
                    if !sent {
                        self.iterations = iteration - 1;
                        self.link.refund_turn();
                    }
                    return Ok(Finish::new(FinishReason::TokenLimit, last_assistant));
                }
                Call::Failed(ModelError::InvalidToolCall { message, reply })
                    if self.can_repair(iteration) =>
                {
                    self.repair(iteration, Message::assistant(reply), &message)
                        .await?;
                    continue;
                }
                // The retry without thinking was refused. A cut reply is worth keeping over
                // any such refusal, since a client may word its own. Only the default
                // wording is known to be that refusal: after any other, the run has failed.
                Call::Failed(error)
                    if self.without_thinking
                        && matches!(error, ModelError::InvalidRequest(_))
                        && self
                            .unasked
                            .as_ref()
                            .is_some_and(|(_, cut)| *cut || refuses_thinking_off(&error)) =>
                {
                    let Some((kept, cut)) = self.unasked.take() else {
                        unreachable!("checked by the guard");
                    };
                    if cut {
                        self.ctx.messages.push(kept.clone());
                        if refuses_thinking_off(&error) {
                            return Ok(Finish::new(FinishReason::MaxTokens, Some(kept)));
                        }
                        self.emit(AgentEvent::Error(error.clone())).await?;
                        return Ok(Finish {
                            reason: FinishReason::Error,
                            message: Some(kept),
                            error: Some(error),
                        });
                    }
                    let error = ModelError::EmptyReply { reasoned: true };
                    self.emit(AgentEvent::Error(error.clone())).await?;
                    return Ok(Finish {
                        reason: FinishReason::Error,
                        message: None,
                        error: Some(error),
                    });
                }
                Call::Failed(error) => {
                    self.emit(AgentEvent::Error(error.clone())).await?;
                    let reason = match error {
                        ModelError::ContextBudgetExceeded { .. } => {
                            FinishReason::ContextWindowExceeded
                        }
                        ModelError::ContextOverflow(_) if self.config.context_policy.is_some() => {
                            FinishReason::ContextWindowExceeded
                        }
                        _ => FinishReason::Error,
                    };
                    return Ok(Finish {
                        reason,
                        message: None,
                        error: Some(error),
                    });
                }
                Call::Done(response) => *response,
            };
            self.without_thinking = false;
            self.unasked = None;
            let saved = (live && self.durable.is_some()).then(|| response.clone());
            let mut message = response.message;
            if let Message::Assistant {
                tool_calls,
                opaque_reasoning,
                ..
            } = &mut message
            {
                let original_calls = tool_calls.clone();
                unique_ids(tool_calls);
                // From here on every name is the registered one, so hooks, approval,
                // `stop_at_tools` and the history agree on which tool was meant.
                for call in tool_calls.iter_mut() {
                    if let Some(name) = self.tools.resolve(&call.name) {
                        name.clone_into(&mut call.name);
                    }
                }
                if *tool_calls != original_calls {
                    *opaque_reasoning = None;
                }
            }
            if let Some((saved, durable)) = saved.zip(self.durable.as_ref()) {
                let calls = if finalizing {
                    Vec::new()
                } else {
                    message.tool_calls().to_vec()
                };
                durable
                    .lock()
                    .await
                    .model_completed(saved, calls, self.ctx.clone())
                    .await
                    .map_err(Stop::Durable)?;
            }
            self.emit(AgentEvent::ModelResponse {
                iteration,
                message: message.clone(),
                usage: response.usage,
                finish_reason: response.finish_reason.clone(),
            })
            .await?;

            let calls: Vec<ToolCall> = message.tool_calls().to_vec();
            if calls.is_empty()
                && !finalizing
                && !self.tasks.is_empty()
                && iteration < max
                && self.link.remaining() > 0
                && !self.meter.exhausted()
                && matches!(
                    response.finish_reason,
                    FinishReason::EndTurn | FinishReason::ToolUse
                )
            {
                // The model would end while background work is still out: wait for it, show
                // it, and ask again. A reply with no text is not kept.
                if !message.content().trim().is_empty() {
                    self.ctx.messages.push(message.clone());
                    last_assistant = Some(message);
                }
                if self.deliver(true).await? {
                    continue;
                }
                return Ok(self.cancelled());
            }
            if calls.is_empty() || finalizing {
                if let Message::Assistant {
                    tool_calls,
                    opaque_reasoning,
                    ..
                } = &mut message
                {
                    if !tool_calls.is_empty() {
                        *opaque_reasoning = None;
                    }
                    // Calls the model made without being offered tools are dropped: the
                    // history must not hold a call that has no result.
                    tool_calls.clear();
                }
                // A tool-free tree turn only counts as cut short if the model still wanted
                // tools; a plain answer on it is an ordinary answer.
                let cut_short = configured || (last && !calls.is_empty());
                let ended = matches!(
                    response.finish_reason,
                    FinishReason::EndTurn | FinishReason::ToolUse
                );
                let empty = !cut_short && message.content().trim().is_empty();
                let reasoned = matches!(
                    &message,
                    Message::Assistant { reasoning: Some(r), .. } if !r.trim().is_empty()
                );
                // Thinking that used the whole reply limit leaves no answer either.
                let thought_out = reasoned && response.finish_reason == FinishReason::MaxTokens;
                if empty && (ended || thought_out) {
                    let retry = self.empty_replies < self.config.empty_reply_retries
                        && iteration < max
                        && self.link.remaining() > 0
                        // A cut reply is kept when no tokens are left to ask again.
                        && !(thought_out && self.meter.exhausted());
                    if retry {
                        // The empty reply stays out of the history: the same request is made
                        // again, without thinking when that is where the answer went.
                        self.empty_replies += 1;
                        self.without_thinking = reasoned;
                        self.unasked = reasoned.then(|| (message.clone(), thought_out));
                        self.emit(AgentEvent::EmptyReply { iteration }).await?;
                        continue;
                    }
                }
                // A cut reply that cannot be asked again stays `MaxTokens`, the more useful fact.
                if empty && ended {
                    let error = ModelError::EmptyReply { reasoned };
                    self.emit(AgentEvent::Error(error.clone())).await?;
                    return Ok(Finish {
                        reason: FinishReason::Error,
                        message: None,
                        error: Some(error),
                    });
                }
                if !cut_short
                    && ended
                    && let Some((problem, retries)) = self.rejected_output(message.content())
                {
                    let reply = message.content().to_owned();
                    self.ctx.messages.push(message.clone());
                    if self.output_repairs < retries && self.has_corrective_turn(iteration) {
                        // Shown if the run stops before the model answers again.
                        last_assistant = Some(message);
                        self.repair_output(iteration, problem).await?;
                        continue;
                    }
                    let error = ModelError::InvalidOutput {
                        message: problem,
                        reply,
                    };
                    self.emit(AgentEvent::Error(error.clone())).await?;
                    return Ok(Finish {
                        reason: FinishReason::Error,
                        message: None,
                        error: Some(error),
                    });
                }
                self.ctx.messages.push(message.clone());
                let reason = if cut_short && response.finish_reason != FinishReason::MaxTokens {
                    // A truncated finalizing turn keeps `MaxTokens`: it is the more
                    // useful fact, and truncated output must never look complete.
                    FinishReason::IterationLimit
                } else if response.finish_reason == FinishReason::ToolUse {
                    FinishReason::EndTurn
                } else {
                    response.finish_reason
                };
                return Ok(Finish::new(reason, Some(message)));
            }

            // A reply cut off by the token limit never reaches dispatch, even when its
            // calls parse: the batch may be incomplete. The partial reply is kept as text
            // (a note per call, no tool calls) so the history holds no call without a
            // result, and the run ends with `MaxTokens`. It is never repaired.
            if response.finish_reason == FinishReason::MaxTokens {
                let partial = rejected_reply(message, &calls);
                self.ctx.push_internal_history(partial.clone());
                return Ok(Finish::new(FinishReason::MaxTokens, Some(partial)));
            }

            if self.config.tool_repair.max_attempts() > 0
                && let Err(problem) = self
                    .tools
                    .check_batch(&calls, &loaded_tools(&self.ctx.state))
            {
                if let Some(durable) = &self.durable {
                    let mut durable = durable.lock().await;
                    for call in &calls {
                        if matches!(
                            durable.tool(call).await.map_err(Stop::Durable)?,
                            crate::session::durable::ToolRecord::Fresh
                        ) {
                            durable
                                .record_unstarted_result(
                                    call,
                                    ToolOutput::error(problem.to_string()),
                                    false,
                                )
                                .await
                                .map_err(Stop::Durable)?;
                        }
                    }
                }
                let rejected = rejected_reply(message, &calls);
                if self.can_repair(iteration) {
                    self.repair(iteration, rejected, &problem).await?;
                    continue;
                }
                let error = ModelError::InvalidToolCall {
                    message: problem,
                    reply: rejected.content().to_owned(),
                };
                self.ctx.push_internal_history(rejected);
                self.emit(AgentEvent::Error(error.clone())).await?;
                return Ok(Finish {
                    reason: FinishReason::Error,
                    message: None,
                    error: Some(error),
                });
            }

            last_assistant = Some(message.clone());
            let states = vec![PausedCall::default(); calls.len()];
            if let Some(finish) = self.batch(message, states).await? {
                return Ok(finish);
            }
            // Only a run that goes on is checkpointed: how a run ends is reported by `Done`.
            if iteration < max {
                self.checkpoint().await?;
            }
        }
        Ok(Finish::new(FinishReason::IterationLimit, last_assistant))
    }

    /// Start `call` on the run's background tasks. Returns what the batch answers at once:
    /// an acknowledgement, or an error when the cap is reached.
    fn start_background(
        &mut self,
        call: &ToolCall,
        tools: &Arc<ToolSet>,
        metadata: &Arc<Map<String, Value>>,
        position: usize,
        span: Span,
    ) -> ToolOutput {
        let max = self
            .config
            .background
            .as_ref()
            .map_or(1, BackgroundPolicy::max_concurrent);
        if self.tasks.len() >= max {
            return ToolOutput::error(format!(
                "Error: `{}` was not started: {max} background tasks are already running or \
                 waiting to be delivered. Wait for one to finish.",
                call.name
            ));
        }
        if self.cancel.is_cancelled() {
            return ToolOutput::error(CANCELLED);
        }
        self.started += 1;
        let task = format!("t{}", self.started);
        // Its own state and usage, which live until the task is delivered: the batch's close
        // when the batch ends.
        let state = ToolState::new(self.ctx.state.clone());
        let usage = UsageSink::new(Some(self.meter.clone()));
        let ctx = ToolContext::new(call.id.clone(), self.cancel.clone())
            .with_agent_name(self.config.agent_name.clone())
            .with_shared_metadata(metadata.clone())
            .with_run(
                self.run_id,
                self.iterations,
                0,
                usage.clone(),
                self.link.clone(),
            )
            .with_state(state.clone());
        let base = self.ctx.state.clone();
        let middleware = self.config.tool_middleware.clone();
        let (tools, owned) = (tools.clone(), call.clone());
        let handle = self.tasks.spawn(span.clone().instrument(async move {
            if ctx.cancellation.is_cancelled() {
                return ToolOutput::error(CANCELLED);
            }
            let output = run_chain(&middleware, &tools, &owned, &ctx).await;
            span.tool_ended(output.is_error);
            output
        }));
        self.task_calls.insert(
            handle.id(),
            Task {
                id: task.clone(),
                call: call.clone(),
                position,
                state,
                base,
                usage,
            },
        );
        ToolOutput::new(format!(
            "Started `{}` in the background (task {task}). Its result will arrive later as a \
             `task_result` call. Do not wait for it or guess it; carry on, or answer if \
             nothing else is left.",
            call.name
        ))
    }

    /// Take the background tasks that have finished, in completion order. With `wait`, first
    /// waits for one when none has. Empty with `wait` means the run was cancelled. What a
    /// task spent and wrote to the state is folded into the run, and its result goes through
    /// the after-call hooks, as a foreground result does.
    async fn collect(&mut self, wait: bool) -> Result<Vec<(String, ToolCall, ToolOutput)>, Stop> {
        let mut finished = Vec::new();
        loop {
            let next = if finished.is_empty() && wait && !self.tasks.is_empty() {
                tokio::select! {
                    () = self.tx.closed() => return Err(Stop::Closed),
                    () = self.cancel.cancelled() => break,
                    joined = self.tasks.join_next_with_id() => joined,
                }
            } else {
                self.tasks.try_join_next_with_id()
            };
            let Some(joined) = next else { break };
            let (id, output) = match joined {
                Ok((id, output)) => (id, Some(output)),
                Err(error) => (error.id(), None),
            };
            if let Some(task) = self.task_calls.remove(&id) {
                if output.is_none() {
                    task.usage.mark_incomplete();
                }
                let output = output.unwrap_or_else(|| {
                    ToolOutput::error(format!("Error: tool `{}` panicked", task.call.name))
                });
                finished.push((task, output));
            }
        }
        let mut done = Vec::with_capacity(finished.len());
        for (task, output) in finished {
            let spent = task.usage.close();
            self.record(spent);
            let end = task.state.close();
            for (key, value) in &end {
                if task.base.get(key) != Some(value) {
                    self.ctx.state.insert(key.clone(), value.clone());
                }
            }
            for key in task.base.keys().filter(|k| !end.contains_key(*k)) {
                self.ctx.state.remove(key);
            }
            let (output, _) = self
                .after_tool(task.position, 0, &task.call, output, None)
                .await?;
            done.push((task.id, task.call, output));
        }
        Ok(done)
    }

    /// The history messages that show `done` to the model: one assistant message with a
    /// `task_result` call each, then the results.
    fn render(&self, done: Vec<(String, ToolCall, ToolOutput)>) -> Vec<Message> {
        // One call and result per task, so a tight context budget can keep each separately.
        let mut messages = Vec::with_capacity(done.len() * 2);
        for (task, origin, output) in done {
            let call = ToolCall {
                id: format!("task-{task}"),
                name: TASK_RESULT.to_owned(),
                arguments: json!({"task": task, "call_id": origin.id, "tool": origin.name}),
            };
            messages.push(Message::assistant_with_tools("", vec![call.clone()]));
            messages.push(Message::Tool {
                call_id: call.id,
                tool_name: call.name,
                content: output.content,
                is_error: output.is_error,
                blocks: output.blocks,
            });
        }
        messages
    }

    /// Add finished background tasks to the history. With `wait`, first waits for one when
    /// none has finished. Returns whether anything was added; `false` with `wait` means the
    /// run was cancelled.
    async fn deliver(&mut self, wait: bool) -> Result<bool, Stop> {
        let done = self.collect(wait).await?;
        let messages = self.render(done.clone());
        if messages.is_empty() {
            return Ok(false);
        }
        for (pair, (_, _, output)) in messages.chunks(2).zip(&done) {
            let call = pair[0].tool_calls()[0].clone();
            self.emit(AgentEvent::ToolCall(call.clone())).await?;
            self.emit_result(&call, output).await?;
        }
        self.ctx.messages.extend(messages);
        Ok(true)
    }

    /// Tell the caller the history is whole after a batch, when the agent was asked to.
    async fn checkpoint(&self) -> Result<(), Stop> {
        if self.config.checkpoints {
            self.emit(AgentEvent::Checkpoint(Box::new(self.ctx.clone())))
                .await?;
        }
        Ok(())
    }

    /// Run the tool calls of `message` and add it and their results to the history. Returns
    /// how the run ends, when this batch ends it.
    async fn batch(
        &mut self,
        message: Message,
        states: Vec<PausedCall>,
    ) -> Result<Option<Finish>, Stop> {
        let calls: Vec<ToolCall> = message.tool_calls().to_vec();
        self.ctx.messages.push(message);
        let batch = match self.run_tools(&calls, states).await? {
            Batch::Done(batch) => batch,
            Batch::Paused(states) => {
                // The reply waits with its calls, so the history never holds a call without
                // a result.
                if let Some(message) = self.ctx.messages.pop() {
                    // A pause never leaves tasks running: they finish and are shown first.
                    let mut done = Vec::new();
                    while !self.tasks.is_empty() {
                        let finished = self.collect(true).await?;
                        if finished.is_empty() {
                            break;
                        }
                        done.extend(finished);
                    }
                    if self.cancel.is_cancelled() {
                        return Ok(Some(self.cancelled()));
                    }
                    let mut late = std::mem::take(&mut self.carried);
                    late.extend(self.render(done));
                    self.ctx.pause = Some(Pause {
                        version: PAUSE_VERSION,
                        message,
                        calls: states,
                        task_index: self.task_index,
                        iterations: self.iterations,
                        limit: Some(self.config.max_iterations),
                        repairs: self.repairs,
                        tool_retries: self.tool_retries,
                        tree_turns: self.link.used(),
                        tree_limits: self.link.limits(),
                        direct: self.direct,
                        spent: self.meter.total(),
                        output_repairs: self.output_repairs,
                        late,
                    });
                }
                return Ok(Some(Finish::new(FinishReason::Interrupt, None)));
            }
        };
        let mut stop = None;
        let mut submitted = None;
        #[cfg(not(feature = "orchestration"))]
        let _ = batch.backgrounded;
        for (i, (call, output)) in calls.iter().zip(&batch.outputs).enumerate() {
            let result = Message::Tool {
                call_id: call.id.clone(),
                tool_name: call.name.clone(),
                content: output.content.clone(),
                is_error: output.is_error,
                blocks: output.blocks.clone(),
            };
            #[cfg(feature = "orchestration")]
            let preferred = self.config.preferred_stop_tool.as_deref() == Some(call.name.as_str())
                && !matches!(&stop, Some(Message::Tool { tool_name, .. }) if tool_name == &call.name);
            #[cfg(not(feature = "orchestration"))]
            let preferred = false;
            if batch.submission == Some(i) {
                self.summary.submission_call_id = Some(call.id.clone());
                submitted = Some(result.clone());
            } else if (stop.is_none() || preferred) && !output.is_error && batch.stops[i] {
                stop = Some(result.clone());
            }
            self.ctx.messages.push(result);
            #[cfg(feature = "orchestration")]
            if batch.backgrounded.contains(&i) {
                self.ctx.mark_transfer_private(self.ctx.messages.len() - 1);
            }
        }
        // A stop tool that already succeeded wins over a cancel that landed after it.
        if let Some(result) = submitted.or(stop) {
            return Ok(Some(Finish::new(FinishReason::EndTurn, Some(result))));
        }
        Ok(self.cancel.is_cancelled().then(|| self.cancelled()))
    }

    /// The end of a direct call: its result is the run's message.
    fn answered_directly(&self) -> Finish {
        Finish::new(FinishReason::EndTurn, self.ctx.messages.last().cloned())
    }

    /// Whether `iteration` is the reserved tool-free answer turn.
    fn is_finalizing(&self, iteration: usize) -> bool {
        self.config.finalize_on_exhaustion
            && iteration == self.config.max_iterations
            && self.config.max_iterations >= 2
            && !self.config.tools.snapshot().is_empty()
    }

    /// Whether a malformed call at `iteration` may still get a corrective turn: the policy
    /// has budget left and the next iteration exists and offers tools. A tool-free
    /// finalization turn cannot carry a corrected call, so it is never a repair turn.
    fn can_repair(&self, iteration: usize) -> bool {
        self.repairs < self.config.tool_repair.max_attempts()
            && self.has_corrective_turn(iteration)
            // The next turn must still offer tools, not be the tree's last.
            && self.link.remaining() >= 2
    }

    /// Whether a turn after `iteration` exists to correct a reply in. A finalization turn
    /// does not count: its answer would not be checked.
    fn has_corrective_turn(&self, iteration: usize) -> bool {
        iteration < self.config.max_iterations
            && !self.is_finalizing(iteration + 1)
            && self.link.remaining() > 0
    }

    /// Why `text` is not the checked output, with the retries allowed for it. `None` when it
    /// is, or when the output is not checked.
    fn rejected_output(&self, text: &str) -> Option<(String, usize)> {
        let (constraint, retries) = self.config.checked_output.as_ref()?;
        let problem = constraint.decode::<Value>(text).err()?;
        Some((problem.to_string(), *retries))
    }

    /// Tell the model what was wrong with its answer, which is already in the history; the
    /// next loop turn is the corrective model call.
    async fn repair_output(&mut self, iteration: usize, problem: String) -> Result<(), Stop> {
        self.output_repairs += 1;
        self.ctx.messages.push(Message::user(
            self.config.output_correction.replace("{problem}", &problem),
        ));
        self.emit(AgentEvent::OutputRepair {
            iteration,
            problem: problem.clone(),
        })
        .await?;
        self.fire(0, None, || HookKind::OutputRepair {
            problem: problem.clone(),
        })
        .await
        .map(drop)
    }

    /// Keep the rejected reply (as text, so no call is left without a result) and tell the
    /// model what was wrong; the next loop turn is the corrective model call.
    async fn repair(
        &mut self,
        iteration: usize,
        rejected: Message,
        problem: &str,
    ) -> Result<(), Stop> {
        self.repairs += 1;
        self.ctx.push_internal_history(rejected);
        self.ctx.push_internal_history(Message::user(format!(
            "Your tool call was rejected and nothing was run: {problem}. \
             Reply again with a corrected tool call, or answer in plain text."
        )));
        self.emit(AgentEvent::ToolRepair {
            iteration,
            problem: problem.to_owned(),
        })
        .await?;
        self.fire(0, None, || HookKind::ToolRepair {
            problem: problem.to_owned(),
        })
        .await
        .map(drop)
    }

    /// End the run as cancelled, optionally leaving a closing assistant message.
    fn cancelled(&mut self) -> Finish {
        let message = self.config.cancel_message.as_ref().map(|text| {
            let message = Message::assistant(text.clone());
            self.ctx.messages.push(message.clone());
            message
        });
        Finish::new(FinishReason::Cancelled, message)
    }

    /// The rendered recall block within `room` tokens (and the policy's cap), if any entry
    /// fits.
    fn recall_block(&self, estimator: &dyn TokenEstimator, room: usize) -> Option<(String, usize)> {
        let recall = self.config.recall.as_ref()?;
        let cap = recall.policy.max_tokens().min(room);
        render(&self.recalled, estimator, cap)
    }

    /// Summarise the turns before this run's task when the request has grown past the
    /// policy's threshold. A summary that cannot be made leaves the old turns to be dropped.
    async fn compact(
        &mut self,
        iteration: usize,
        finalizing: bool,
        extra: &str,
    ) -> Result<(), Stop> {
        // After running out of memory no more is asked of the server than the retry needs.
        if self.shrunk.is_some() {
            return Ok(());
        }
        let Some(policy) = self.config.context_policy.clone() else {
            return Ok(());
        };
        let Some(summarizer) = policy.summarizer().cloned() else {
            return Ok(());
        };
        if self.direct || self.meter.exhausted() || self.cancel.is_cancelled() {
            return Ok(());
        }
        let estimator = policy.estimator();
        let (instructions, tools) = self.fixed_parts(finalizing, extra);
        let sizing = summary::Sizing {
            estimator,
            fixed: fixed_tokens(
                estimator,
                &instructions,
                &tools,
                self.config.response_format.as_ref(),
            ),
            reasoning: self.config.model.sends_reasoning(),
            default_input: policy.budget().available(),
        };
        let Some(covers) = summary::plan(
            &summarizer.policy,
            &sizing,
            &self.ctx.messages,
            self.ctx.summary.as_ref(),
            self.task_index,
        ) else {
            return Ok(());
        };
        // The same prefix failed before in this run: it would fail the same way.
        if self.summary_failed.contains(&covers) {
            return Ok(());
        }
        let applicable = summary::applicable(
            self.ctx.summary.as_ref(),
            &self.ctx.messages,
            self.task_index,
        );
        let start = applicable.map_or(0, |s| s.covers);
        let mut prompt = String::new();
        if let Some(previous) = applicable {
            prompt.push_str("Summary so far:\n");
            prompt.push_str(&previous.text);
            prompt.push_str("\n\n");
        }
        prompt.push_str("New part of the conversation to add to the summary:\n");
        prompt.push_str(&summary::transcript(
            &self.ctx.messages[start..covers],
            estimator,
            summarizer.policy.item_tokens(),
        ));
        let mut request = ChatRequest::new(vec![
            Message::system(summary::SUMMARY_SYSTEM),
            Message::user(prompt),
        ]);
        request.options.max_tokens =
            Some(u32::try_from(summarizer.policy.max_summary_tokens()).unwrap_or(u32::MAX));
        // A `Retry` waiting for an endpoint admits the call only while the limit allows it.
        let gate = Arc::new(LimitGate::new(self.meter.clone()));
        request.observer.set_gate(gate.clone());
        let reply = tokio::select! {
            biased;
            () = self.cancel.cancelled() => {
                self.meter.mark_incomplete();
                return Ok(());
            },
            reply = summarizer.model.chat(request) => reply,
        };
        if gate.blocked() {
            // The limit was reached while the call waited: nothing was sent.
            return Ok(());
        }
        let outcome = match reply {
            Ok(response) => {
                if !matches!(&response.message, Message::Assistant { usage: Some(usage), .. } if *usage == response.usage)
                {
                    self.meter.mark_incomplete();
                }
                // The server spent these tokens whatever the reply is worth.
                self.record(response.usage);
                self.meter.add(response.usage);
                let text = response.message.content().trim().to_owned();
                let cap = summarizer.policy.max_summary_tokens_allowed();
                if response.finish_reason != FinishReason::EndTurn
                    || text.is_empty()
                    || !response.message.tool_calls().is_empty()
                {
                    Err(ModelError::Decode(
                        "the summary was empty or cut off".into(),
                    ))
                } else if estimator.count(&text) > cap {
                    // It would take up more of the request than it was allowed to.
                    Err(ModelError::Decode(
                        "the summary was longer than allowed".into(),
                    ))
                } else {
                    Ok(text)
                }
            }
            Err(error) => {
                self.meter.mark_incomplete();
                Err(error)
            }
        };
        match outcome {
            Ok(text) => {
                let summary_tokens = estimator.count(&text);
                let fingerprint = summary::fingerprint(&self.ctx.messages[..covers]);
                self.ctx.summary = Some(Summary {
                    text,
                    covers,
                    fingerprint,
                });
                self.emit(AgentEvent::ContextSummarized {
                    iteration,
                    summarised_messages: covers - start,
                    summary_tokens,
                })
                .await?;
                self.fire(0, None, || HookKind::ContextSummarized {
                    summarised_messages: covers - start,
                    summary_tokens,
                })
                .await?;
            }
            Err(error) => {
                self.summary_failed.push(covers);
                self.emit(AgentEvent::ContextSummaryFailed { iteration, error })
                    .await?;
            }
        }
        Ok(())
    }

    /// The system prompt and the tools a request carries.
    fn fixed_parts(&self, finalizing: bool, extra: &str) -> (String, Vec<ToolSpec>) {
        // Hook text is part of the protected system prompt, so the budget check sees it.
        let mut instructions = if extra.is_empty() {
            self.config.instructions.clone()
        } else {
            format!("{}\n\n{extra}", self.config.instructions)
        };
        // Deferred tools the model has not loaded are named in the instructions, not offered.
        let loaded = loaded_tools(&self.ctx.state);
        let unloaded = self.tools.unloaded(&loaded);
        if !finalizing && !unloaded.is_empty() {
            instructions = join_block(instructions, Some(deferred_listing(&unloaded)));
        }
        let tools = if finalizing {
            Vec::new()
        } else {
            self.tools.specs_loaded(&loaded)
        };
        (instructions, tools)
    }

    /// The context policy in force: the agent's, or its fit to a shrunk window.
    fn policy(&self) -> Option<&ContextPolicy> {
        match &self.shrunk {
            Some(shrunk) => shrunk.policy.as_ref(),
            None => self.config.context_policy.as_ref(),
        }
    }

    /// The request for one model call. With a context policy the history is projected
    /// (trimmed) to the budget at overflow-recovery `level`; the canonical history is not
    /// touched. `Err` means the protected payload alone exceeds the budget.
    fn request(
        &self,
        finalizing: bool,
        extra: &str,
        level: u32,
        cap: Option<usize>,
        adapter: usize,
        with_recall: bool,
    ) -> Result<Prepared, Preflight> {
        let (mut instructions, tools) = self.fixed_parts(finalizing, extra);
        let mut trimmed = None;
        let mut tokens = 0;
        let mut limit = usize::MAX;
        let mut recalled = false;
        let mut inserted = 0;
        let history = match self.policy() {
            None => {
                let block = with_recall
                    .then(|| self.recall_block(&CharTokenEstimator::default(), usize::MAX))
                    .flatten();
                recalled = block.is_some();
                let (block, count) = block.unzip();
                inserted = count.unwrap_or(0);
                instructions = join_block(instructions, block);
                self.ctx.messages.clone()
            }
            Some(policy) => {
                // `adapter` is what the model adds on the wire (prompt-protocol text).
                // A summary stands in for the turns it covers.
                let (view, task_index) = summary::view(
                    &self.ctx.messages,
                    // A summary is used only by an agent set up to make them.
                    self.ctx
                        .summary
                        .as_ref()
                        .filter(|_| policy.summarizer().is_some()),
                    self.task_index,
                );
                let fit = |instructions: &str| {
                    let fixed = adapter
                        + fixed_tokens(
                            policy.estimator(),
                            instructions,
                            &tools,
                            self.config.response_format.as_ref(),
                        );
                    project(
                        policy,
                        self.config.model.sends_reasoning(),
                        fixed,
                        &view,
                        task_index,
                        level,
                        cap,
                    )
                };
                let mut projection = fit(&instructions)?;
                // Recall has the lowest priority: it only gets what is left after the
                // protected payload and the history that fits without it, so it never
                // evicts history (also not when overflow recovery shrinks the budget).
                let room = projection.available.saturating_sub(projection.tokens);
                let block = with_recall
                    .then(|| self.recall_block(policy.estimator(), room))
                    .flatten();
                if let Some((block, count)) = block {
                    let with_recall = join_block(instructions.clone(), Some(block));
                    if let Ok(fitted) = fit(&with_recall)
                        && fitted.dropped_messages <= projection.dropped_messages
                        && fitted.shortened_results <= projection.shortened_results
                    {
                        recalled = true;
                        inserted = count;
                        instructions = with_recall;
                        projection = fitted;
                    }
                }
                tokens = projection.tokens;
                if projection.dropped_messages > 0 || projection.shortened_results > 0 {
                    trimmed = Some((projection.dropped_messages, projection.shortened_results));
                }
                limit = projection.available;
                projection.messages
            }
        };
        let mut messages = Vec::with_capacity(history.len() + 1);
        if !instructions.is_empty() {
            messages.push(Message::system(instructions));
        }
        messages.extend(history);
        let mut request = ChatRequest::new(messages);
        if !finalizing {
            request = request.with_tools(tools);
        }
        request.response_format = self.config.response_format.clone();
        if self.without_thinking {
            request.options.thinking = Some(Thinking::Off);
        }
        if let Some(shrunk) = &self.shrunk {
            request.context_window = Some(shrunk.window);
            // A reply limit, the client's default included, takes at most half the window.
            let half = shrunk.window / 2;
            let wire = self.config.model.wire_request(&request).ok();
            if wire.and_then(|wire| wire.options.max_tokens) > Some(half) {
                request.options.max_tokens = Some(half);
            }
        }
        Ok(Prepared {
            request,
            tokens,
            trimmed,
            limit,
            recalled,
            inserted,
        })
    }

    /// The request for one model call, plus the model's own view of it (what its adapter puts
    /// on the wire) when a hook or a budget needs to see it. With a context policy, whatever
    /// the adapter adds is counted as protected payload before the history is fitted.
    fn prepare(
        &self,
        finalizing: bool,
        extra: &str,
        level: u32,
        cap: Option<usize>,
        with_recall: bool,
    ) -> Result<(Prepared, Option<ChatRequest>), Preflight> {
        let (prepared, wire) = self.prepare_with(finalizing, extra, level, cap, with_recall)?;
        // The adapter's view of the final request is what the model receives. When recall
        // pushed it over the budget (dropping or refitting changed what the adapter adds),
        // send the request without recall instead.
        if prepared.recalled
            && let (Some(policy), Some(view)) = (self.policy(), &wire)
            && request_tokens(
                policy.estimator(),
                view,
                self.config.model.sends_reasoning(),
            ) > prepared.limit
        {
            return self.prepare_with(finalizing, extra, level, cap, false);
        }
        Ok((prepared, wire))
    }

    /// Input tokens the server reported for the agent's own last reply in the history.
    /// Summaries and tools spend tokens too, but say nothing about this request.
    fn last_input(&self) -> usize {
        let reported = self.ctx.messages.iter().rev().find_map(|m| match m {
            Message::Assistant { usage, .. } => *usage,
            _ => None,
        });
        reported.map_or(0, |u| usize::try_from(u.input_tokens).unwrap_or(usize::MAX))
    }

    /// Near the budget, ask the model what the request really costs. A smaller request comes
    /// back when an exact count says this one does not fit: first without recall, which has
    /// the lowest priority, then with a lower budget. A count never fails a run: on an error,
    /// or an estimate, the request stays, and overflow recovery is behind it.
    async fn refit(
        &self,
        fitted: &Prepared,
        finalizing: bool,
        extra: &str,
        level: u32,
        cap: Option<usize>,
        again: bool,
    ) -> Result<Refit, Stop> {
        let Some(policy) = self.policy() else {
            return Ok(Refit::Fits);
        };
        let budget = policy.budget();
        // The server's last figure catches an estimate that runs low.
        let near = budget.available() / 5 * 4;
        // A request that was just made smaller is counted again, however small it looks.
        if !again && fitted.tokens.max(self.last_input()) <= near {
            return Ok(Refit::Fits);
        }
        let count = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Ok(Refit::Cancelled),
            () = self.tx.closed() => return Err(Stop::Closed),
            count = self.config.model.count_tokens(&fitted.request) => count,
        };
        let room = budget
            .context_window()
            .saturating_sub(budget.generation_reserve());
        let Ok(TokenCount::Exact(exact)) = count else {
            return Ok(Refit::Fits);
        };
        if exact <= room {
            return Ok(Refit::Fits);
        }
        let next = if fitted.recalled {
            self.prepare(finalizing, extra, level, cap, false)
        } else {
            // Shrink by as much as the estimate was off. Recall stays out: it must not come
            // back into a request that was already too large with it.
            let smaller = fitted.tokens.saturating_mul(room) / exact;
            let smaller = cap.map_or(smaller, |cap| cap.min(smaller));
            self.prepare(finalizing, extra, level, Some(smaller), false)
        };
        Ok(match next {
            Ok(next) if next.0.tokens < fitted.tokens => Refit::Smaller(Box::new(next)),
            _ => Refit::Fits,
        })
    }

    /// Close the recall span with the number of entries the request carries. Later requests
    /// of the run find it closed.
    fn recall_inserted(&self, inserted: usize) {
        let span = self
            .recall_span
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .0
            .take();
        if let Some(span) = span {
            span.recall_inserted(inserted);
        }
    }

    fn prepare_with(
        &self,
        finalizing: bool,
        extra: &str,
        level: u32,
        cap: Option<usize>,
        with_recall: bool,
    ) -> Result<(Prepared, Option<ChatRequest>), Preflight> {
        let mut prepared = self.request(finalizing, extra, level, cap, 0, with_recall)?;
        if self.config.context_policy.is_none() && self.config.hooks.is_empty() {
            return Ok((prepared, None));
        }
        let mut wire = self.config.model.wire_request(&prepared.request).ok();
        if let (Some(policy), Some(view)) = (self.policy(), &wire) {
            let estimator = policy.estimator();
            let overhead = request_tokens(estimator, view, self.config.model.sends_reasoning())
                .saturating_sub(request_tokens(
                    estimator,
                    &prepared.request,
                    self.config.model.sends_reasoning(),
                ));
            if overhead > 0 {
                prepared = self.request(finalizing, extra, level, cap, overhead, with_recall)?;
                wire = self.config.model.wire_request(&prepared.request).ok();
            }
        }
        Ok((prepared, wire))
    }

    /// One model call, streamed and folded into a response. Cancellation wins over a
    /// pending call or the next stream item. A turn that does not complete is an error, so
    /// no tool is ever dispatched from a partial reply.
    /// Add one finished execution to the summary.
    fn count_tool(&mut self, plan: &Planned, started: Instant, failed: bool) {
        // A name nothing answers to ran nothing, and is whatever the model wrote.
        if !plan.tools.contains(&plan.call.name) {
            return;
        }
        let name = plan.call.name.clone();
        let stats = self.summary.tools.entry(name).or_default();
        stats.calls += 1;
        stats.errors += usize::from(failed);
        stats.time += started.elapsed();
    }

    async fn call_model(&mut self, finalizing: bool, extra: &str) -> Result<Call, Stop> {
        let mut level = 0;
        let mut cap = None;
        let mut overflow: Option<ModelError> = None;
        // The out-of-memory failure being retried: what the run ends with if that fails too.
        let mut out_of_memory: Option<ModelError> = None;
        let mut sent = usize::MAX;
        let mut attempt = 0;
        loop {
            attempt += 1;
            let mut fitted = match self.prepare(finalizing, extra, level, cap, true) {
                Ok(prepared) => prepared,
                Err(Preflight {
                    required,
                    available,
                }) => {
                    // After a refused attempt, a protected payload that no longer fits
                    // means the request cannot shrink: report the server's overflow.
                    return Ok(Call::Failed(out_of_memory.or(overflow).unwrap_or(
                        ModelError::ContextBudgetExceeded {
                            required,
                            available,
                        },
                    )));
                }
            };
            if let Some(error) = overflow.take_if(|_| fitted.0.tokens >= sent) {
                return Ok(Call::Failed(out_of_memory.unwrap_or(error)));
            }
            // Hooks see a request before anything of it leaves, also for counting, so one
            // that a count made smaller is sized and shown to them again.
            let mut refits = 0;
            let mut cancelled = false;
            let prepared = loop {
                let (prepared, wire) = fitted;
                if self.policy().is_some() {
                    self.emit(AgentEvent::RequestSized {
                        iteration: self.iterations,
                        estimated_tokens: prepared.tokens,
                        available: prepared.limit,
                    })
                    .await?;
                }
                if let Some((dropped_messages, shortened_results)) = prepared.trimmed {
                    self.emit(AgentEvent::ContextTrimmed {
                        iteration: self.iterations,
                        dropped_messages,
                        shortened_results,
                    })
                    .await?;
                }
                self.fire(attempt, None, || HookKind::BeforeModelCall {
                    request: wire.unwrap_or_else(|| prepared.request.clone()),
                })
                .await?;
                if refits == 2 {
                    break prepared;
                }
                match self
                    .refit(&prepared, finalizing, extra, level, cap, refits > 0)
                    .await?
                {
                    Refit::Smaller(next) => fitted = *next,
                    Refit::Fits => break prepared,
                    Refit::Cancelled => {
                        cancelled = true;
                        break prepared;
                    }
                }
                refits += 1;
            };
            self.recall_inserted(prepared.inserted);
            // Asked before the request is moved into the call.
            let shrink = match self.shrunk {
                None => self.config.model.smaller_window(&prepared.request),
                Some(_) => None,
            };
            let mut forwarded = false;
            // Usage of a reply that failed: the server still spent it.
            let mut wasted = Usage::default();
            // Checked again here: a sibling run may have spent while the hooks ran.
            let call = if cancelled {
                // Cancelled while counting: nothing was sent to the model.
                Call::Cancelled
            } else if self.meter.exhausted() {
                Call::Limit { sent: attempt > 1 }
            } else {
                self.summary.model_calls += 1;
                let started = Instant::now();
                let span = Span::chat();
                // `Retry` waits for permits and backs off inside the call, so the limit
                // travels with the request.
                let gate = Arc::new(LimitGate::new(self.meter.clone()));
                let mut request = prepared.request;
                request.observer.set_gate(gate.clone());
                let mut call = span
                    .instrument(self.call_once(request, attempt, &mut forwarded, &mut wasted))
                    .await?;
                if !matches!(call, Call::Done(_))
                    && gate
                        .middleware_metered
                        .load(std::sync::atomic::Ordering::Relaxed)
                {
                    wasted = *gate
                        .middleware_usage
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                if matches!(call, Call::Failed(_)) && gate.blocked() {
                    let sent = attempt > 1 || gate.sent();
                    if !sent {
                        self.summary.model_calls -= 1;
                    }
                    call = Call::Limit { sent };
                }
                match &call {
                    Call::Done(response) => span.reply(response),
                    Call::Failed(error) => span.failed(error),
                    Call::Cancelled | Call::Limit { .. } => {}
                }
                self.summary.model_time += started.elapsed();
                call
            };
            match &call {
                Call::Done(response) => self.record(response.usage),
                _ => self.record(wasted),
            }
            self.fire(attempt, None, || match &call {
                Call::Done(response) => HookKind::AfterModelCall {
                    finish_reason: Some(response.finish_reason.clone()),
                    usage: response.usage,
                    message: Some(response.message.clone()),
                    error: None,
                    timing: response.timing,
                },
                Call::Failed(error) => HookKind::AfterModelCall {
                    finish_reason: None,
                    usage: wasted,
                    message: None,
                    error: Some(error.clone()),
                    timing: None,
                },
                Call::Limit { .. } => HookKind::AfterModelCall {
                    finish_reason: Some(FinishReason::TokenLimit),
                    usage: wasted,
                    message: None,
                    error: None,
                    timing: None,
                },
                Call::Cancelled => HookKind::AfterModelCall {
                    finish_reason: Some(FinishReason::Cancelled),
                    usage: wasted,
                    message: None,
                    error: None,
                    timing: None,
                },
            })
            .await?;
            if let Call::Failed(ModelError::ContextOverflow(message)) = &call {
                let recovering = self.policy().is_some_and(|policy| {
                    out_of_memory.is_none()
                        && !forwarded
                        && (level as usize) < policy.max_overflow_retries()
                });
                self.fire(attempt, None, || HookKind::ContextOverflow {
                    message: message.clone(),
                    recovering,
                })
                .await?;
            }
            if let Call::Failed(error @ ModelError::OutOfMemory(_)) = &call
                && let Some(shrink) = shrink
                && !forwarded
                && !self.meter.exhausted()
                && self.shrink_window(shrink, finalizing, extra)
            {
                out_of_memory = Some(error.clone());
                self.emit(AgentEvent::WindowShrunk {
                    iteration: self.iterations,
                    from: shrink.from,
                    to: shrink.to,
                })
                .await?;
                continue;
            }
            let (Call::Failed(error @ ModelError::ContextOverflow(_)), Some(policy)) =
                (&call, self.policy())
            else {
                return Ok(first_failure(call, out_of_memory));
            };
            // Once any event reached the caller, a replacement answer would mix with the
            // partial one, so only a refusal before the first event is retried.
            // Out of memory is tried once more only, so no overflow recovery behind it.
            if out_of_memory.is_some()
                || forwarded
                || level as usize >= policy.max_overflow_retries()
            {
                return Ok(first_failure(call, out_of_memory));
            }
            // The estimate was too low. Retry only with a request that is smaller than the
            // one the server just refused.
            overflow = Some(error.clone());
            sent = prepared.tokens;
            level += 1;
            cap = Some(prepared.tokens * 3 / 4);
        }
    }

    /// Move this run to the smaller window, if a request can be made to fit it. With a
    /// context policy the history is trimmed to it; without one nothing is trimmed, so the
    /// whole history and any reply limit must fit by estimate.
    fn shrink_window(&mut self, shrink: WindowShrink, finalizing: bool, extra: &str) -> bool {
        let policy = self.config.context_policy.as_ref();
        self.shrunk = Some(Shrunk {
            window: shrink.to,
            policy: policy.map(|p| p.shrunk(shrink.to as usize)),
        });
        let fits = self
            .prepare(finalizing, extra, 0, None, true)
            .is_ok_and(|(prepared, _)| {
                if self.config.context_policy.is_some() {
                    return true;
                }
                self.config
                    .model
                    .wire_request(&prepared.request)
                    .is_ok_and(|wire| {
                        let reply = wire.options.max_tokens.unwrap_or(0) as usize;
                        let history = request_tokens(
                            &CharTokenEstimator::default(),
                            &wire,
                            self.config.model.sends_reasoning(),
                        );
                        history.saturating_add(reply) <= shrink.to as usize
                    })
            });
        if !fits {
            self.shrunk = None;
        }
        fits
    }

    /// Send one request, streamed and folded into a response. `forwarded` is set once a
    /// model event has been handed to the caller.
    async fn call_once(
        &self,
        request: ChatRequest,
        attempt: usize,
        forwarded: &mut bool,
        wasted: &mut Usage,
    ) -> Result<Call, Stop> {
        // Backoffs inside the open call reach the hooks through an observer that travels
        // with the request, so they follow this call wherever a wrapper polls it.
        let mut request = request;
        let observer = (!self.config.hooks.is_empty()).then(|| {
            Arc::new(HookObserver {
                hooks: self.config.hooks.clone(),
                run_id: self.run_id,
                agent: self.config.agent_name.clone(),
                turn: self.iterations,
                attempt,
                parent: self.parent.clone(),
                fault: Mutex::new(None),
            })
        });
        if let Some(observer) = &observer {
            request.observer.set_observer(observer.clone());
        }
        // The loop gives this call its span, so a `Logged` model adds none.
        #[cfg(feature = "tracing")]
        request.observer.mark_traced();
        let gate = request.observer.gate();
        let opened = tokio::select! {
            biased;
            () = self.cancel.cancelled() => {
                self.meter.mark_incomplete();
                // A wrapper may have read usage the caller never got.
                if let Some(gate) = &gate
                    && !gate.middleware_metered.load(std::sync::atomic::Ordering::Relaxed)
                {
                    let usage = gate.noted();
                    self.meter.add(usage);
                    *wasted = usage;
                }
                return Ok(Call::Cancelled);
            }
            () = self.tx.closed() => return Err(Stop::Closed),
            opened = self.config.model.chat_stream(request) => opened,
        };
        if let Some(observer) = &observer
            && let Some(fault) = observer.fault.lock().ok().and_then(|mut f| f.take())
        {
            return Err(Stop::Hook(fault));
        }
        let mut stream = match opened {
            Ok(stream) => stream,
            Err(error) => {
                // A client that refuses the setting has sent nothing.
                if !refuses_thinking_off(&error) {
                    self.meter.mark_incomplete();
                }
                return Ok(Call::Failed(error));
            }
        };
        let mut acc = StreamAccumulator::new();
        loop {
            let item = tokio::select! {
                biased;
                () = self.cancel.cancelled() => {
                    self.meter.mark_incomplete();
                    // Usage already reported was spent.
                    *wasted = acc.usage();
                    return Ok(Call::Cancelled);
                }
                () = self.tx.closed() => return Err(Stop::Closed),
                item = poll_fn(|cx| stream.as_mut().poll_next(cx)) => item,
            };
            match item {
                None => break,
                Some(Err(error)) => {
                    self.meter.mark_incomplete();
                    *wasted = acc.usage();
                    return Ok(Call::Failed(error));
                }
                Some(Ok(event)) => {
                    if let StreamEvent::Usage(usage) = &event
                        && !gate.as_ref().is_some_and(|gate| {
                            gate.middleware_metered
                                .load(std::sync::atomic::Ordering::Relaxed)
                        })
                    {
                        // At once: a call waiting for its turn at the server checks the limit
                        // against this total.
                        self.meter.add(*usage);
                    }
                    acc.push(&event);
                    *forwarded = true;
                    self.emit(AgentEvent::Model(event)).await?;
                }
            }
        }
        let usage = acc.usage();
        Ok(match acc.finish() {
            Ok(response) => {
                if matches!(&response.message, Message::Assistant { usage: None, .. }) {
                    self.meter.mark_incomplete();
                }
                Call::Done(Box::new(response))
            }
            Err(error) => {
                self.meter.mark_incomplete();
                *wasted = usage;
                Call::Failed(error)
            }
        })
    }

    /// Run one reply's tool calls, each on its own task, concurrently or one at a time as
    /// [`ToolExecution`] says. Returns exactly one output per call, in call order, and for
    /// each whether the run should stop: the tool asked to by the time it returned, or the tool
    /// that ran is one of `stop_at_tools`.
    async fn run_tools(
        &mut self,
        calls: &[ToolCall],
        mut states: Vec<PausedCall>,
    ) -> Result<Batch, Stop> {
        // Calls finished before a pause keep their result and are not touched again.
        states.resize(calls.len(), PausedCall::default());
        let mut durable_sequences = vec![None; calls.len()];
        if let Some(durable) = &self.durable {
            let mut durable = durable.lock().await;
            if let Some(state) = durable.state() {
                self.ctx.state = state.clone();
            }
            for (i, call) in calls.iter().enumerate() {
                if states[i].result.is_some() {
                    continue;
                }
                match durable.tool(call).await.map_err(Stop::Durable)? {
                    crate::session::durable::ToolRecord::Fresh => {}
                    crate::session::durable::ToolRecord::Retry(sequence) => {
                        durable_sequences[i] = Some(sequence)
                    }
                    crate::session::durable::ToolRecord::Complete {
                        output,
                        stop,
                        submitted,
                    } => {
                        states[i].submitted = submitted;
                        states[i].result = Some(output);
                        states[i].stop = stop;
                    }
                }
            }
        }
        let mut stop_requests: Vec<bool> = states.iter().map(|s| s.stop).collect();
        let stop_flags: Vec<Arc<AtomicBool>> = calls.iter().map(|_| Arc::default()).collect();
        let mut slots: Vec<Option<ToolOutput>> = states.iter().map(|s| s.result.clone()).collect();
        for (call, slot) in calls.iter().zip(&slots) {
            if slot.is_none() {
                self.emit(AgentEvent::ToolCall(call.clone())).await?;
            }
        }
        // What each unfinished call is waiting to have answered.
        let mut waiting: Vec<Vec<Raised>> = calls.iter().map(|_| Vec::new()).collect();
        let aborted = || ToolOutput::error(CANCELLED);

        let mut plans = Vec::with_capacity(calls.len());
        let mut gates = Vec::with_capacity(calls.len());
        for (i, call) in calls.iter().enumerate() {
            if slots[i].is_some() {
                plans.push(Planned {
                    call: states[i].ran.clone().unwrap_or_else(|| call.clone()),
                    tools: self.tools.clone(),
                });
                gates.push(Gate::Run);
                continue;
            }
            let resumed = states[i].ran.is_some();
            let (plan, denial, asks) = self
                .before_tool(i, states[i].attempt, call, &states[i].answers)
                .await?;
            if self.durable.is_some()
                && (plan.call != *call || !Arc::ptr_eq(&plan.tools, &self.tools))
            {
                return Err(Stop::Durable(crate::session::SessionError::Unsupported(
                    "dynamic tool replacement in a durable run",
                )));
            }
            // A call that was waiting names a tool exactly. If that tool is gone, a near
            // miss must not take the call, or the answer given for it.
            gates.push(if resumed && !plan.tools.contains(&plan.call.name) {
                let error = format!("Error: unknown tool `{}`", plan.call.name);
                Gate::Refused(ToolOutput::error(error), None)
            } else {
                gate(&plan, denial, asks, &mut states[i])
            });
            plans.push(plan);
        }
        // Calls that never run get their error result before anything is dispatched, so no
        // tool is live while those hooks run and a cancel they raise stops the whole batch.
        for (i, gate) in gates.into_iter().enumerate() {
            match gate {
                Gate::Run => {}
                Gate::Wait(asks) => waiting[i] = asks,
                Gate::Refused(output, denial) => {
                    let attempt = states[i].attempt;
                    let ran = &plans[i].call;
                    self.finish_slot(&mut slots, i, attempt, &calls[i], ran, output, denial)
                        .await?;
                    if let (Some(durable), Some(output)) = (&self.durable, &slots[i]) {
                        durable
                            .lock()
                            .await
                            .record_unstarted_result(&calls[i], output.clone(), false)
                            .await
                            .map_err(Stop::Durable)?;
                    }
                }
            }
        }

        let mut backgrounded: HashSet<usize> = states
            .iter()
            .enumerate()
            .filter_map(|(index, state)| state.background_started.then_some(index))
            .collect();
        if self.cancel.is_cancelled() {
            for (i, call) in calls.iter().enumerate() {
                if slots[i].is_none() {
                    let attempt = states[i].attempt;
                    let ran = &plans[i].call;
                    self.finish_slot(&mut slots, i, attempt, call, ran, aborted(), None)
                        .await?;
                }
            }
            for (stop, plan) in stop_requests.iter_mut().zip(&plans) {
                *stop |= self.config.stop_at_tools.contains(&plan.call.name);
            }
            let submission = Self::submission(&slots, &states);
            return Ok(Batch::Done(FinishedBatch {
                outputs: unwrap_slots(slots),
                stops: stop_requests,
                backgrounded,
                submission,
            }));
        }

        let immediate = self.config.cancel_policy == CancelPolicy::Immediate;
        let tool_token = if immediate {
            self.cancel.clone()
        } else {
            CancellationToken::new()
        };
        let metadata = Arc::new(self.ctx.tool_metadata());
        // Copied when the first call that delegates with history starts, and given only to
        // such calls.
        let mut history: Option<Arc<ParentHistory>> = None;
        let tool_usage = UsageSink::new(Some(self.meter.clone()));
        let (progress_tx, mut progress) = mpsc::channel(EVENT_BUFFER);
        let state = ToolState::new(self.ctx.state.clone());
        let mut set: JoinSet<ToolOutput> = JoinSet::new();
        // When each running call started, and every execution that ended or was aborted.
        let mut running: HashMap<usize, Instant> = HashMap::new();
        let mut slot_of: HashMap<Id, usize> = HashMap::new();
        let mut stop_flags = stop_flags;
        let mut retries: Vec<usize> = states.iter().map(|s| s.attempt).collect();
        // The result of a call waiting to run again, used if a cancel keeps it from starting.
        let mut superseded: HashMap<usize, (ToolOutput, bool)> = HashMap::new();
        let mut links: Vec<CallLink> = vec![CallLink::default(); calls.len()];
        // Finished calls have their result; paused ones wait. One at a time also means
        // nothing runs after a call that is waiting.
        let sequential = self.config.tool_execution == ToolExecution::Sequential;
        let first_waiting = waiting.iter().position(|w| !w.is_empty());
        let mut pending: VecDeque<usize> = (0..calls.len())
            .filter(|&i| slots[i].is_none() && waiting[i].is_empty())
            .filter(|&i| !sequential || first_waiting.is_none_or(|first| i < first))
            .collect();
        let limit = match self.config.tool_execution {
            ToolExecution::Concurrent => calls.len(),
            ToolExecution::Sequential => 1,
        };
        loop {
            // Under `Immediate` a cancel also keeps queued calls from starting.
            while set.len() < limit && !(immediate && self.cancel.is_cancelled()) {
                let Some(i) = pending.pop_front() else { break };
                superseded.remove(&i);
                let call = &calls[i];
                let tools = plans[i].tools.clone();
                let owned = plans[i].call.clone();
                let ctx = ToolContext::new(call.id.clone(), tool_token.clone())
                    .with_agent_name(self.config.agent_name.clone())
                    .with_shared_metadata(metadata.clone())
                    .with_run(
                        self.run_id,
                        self.iterations,
                        i,
                        tool_usage.clone(),
                        self.link.clone(),
                    )
                    .with_progress(progress_tx.clone())
                    .with_state(state.clone())
                    .with_stop_flag(stop_flags[i].clone());
                links[i] = CallLink::new(states[i].answers.clone(), states[i].saved.clone());
                let mut ctx = ctx.with_call_link(links[i].clone());
                if let Some(durable) = &self.durable {
                    let mut durable = durable.lock().await;
                    let sequence = match durable_sequences[i] {
                        Some(sequence) => {
                            durable
                                .restart_tool(sequence)
                                .await
                                .map_err(Stop::Durable)?;
                            sequence
                        }
                        None => durable.start_tool(call).await.map_err(Stop::Durable)?,
                    };
                    durable_sequences[i] = Some(sequence);
                    ctx = ctx.with_operation_id(durable.operation_id(sequence));
                }

                // Decided by the tool that runs now: a hook may have swapped it on a retry.
                if tools.get(&owned.name).is_some_and(|t| t.wants_history()) {
                    let parent = history.get_or_insert_with(|| {
                        // The reply that made the calls is last in the history and is left out.
                        let before = self.ctx.messages.len().saturating_sub(1);
                        Arc::new(ParentHistory {
                            messages: self.ctx.messages[..before].to_vec(),
                            #[cfg(feature = "orchestration")]
                            transfer_messages: self.ctx.transfer_messages(before),
                            task_index: (!self.direct).then_some(self.task_index),
                        })
                    });
                    ctx = ctx.with_parent_history(parent.clone());
                }
                let middleware = self.config.tool_middleware.clone();
                let known = tools.contains(&owned.name);
                let name = if known { &owned.name } else { "unknown" };
                let span = Span::tool(name, &call.id);
                let tool_span = span.clone();
                let background = known
                    && !self.direct
                    && self
                        .config
                        .background
                        .as_ref()
                        .is_some_and(|b| b.contains(&owned.name));
                self.emit(AgentEvent::ToolSelected {
                    call_id: calls[i].id.clone(),
                    tool_name: calls[i].name.clone(),
                    executed_tool: owned.name.clone(),
                })
                .await?;
                let handle = if background {
                    // The tool runs on the run's own tasks; the batch gets an answer now.
                    let answer = self.start_background(&owned, &tools, &metadata, i, span.clone());
                    if !answer.is_error {
                        backgrounded.insert(i);
                        self.emit(AgentEvent::BackgroundStarted {
                            call_id: calls[i].id.clone(),
                            tool_name: calls[i].name.clone(),
                            executed_tool: owned.name.clone(),
                            task: format!("t{}", self.started),
                        })
                        .await?;
                    }
                    set.spawn(async move { answer })
                } else {
                    set.spawn(span.instrument(async move {
                        if ctx.cancellation.is_cancelled() {
                            return ToolOutput::error(CANCELLED);
                        }
                        let output = run_chain(&middleware, &tools, &owned, &ctx).await;
                        tool_span.tool_ended(output.is_error);
                        output
                    }))
                };
                slot_of.insert(handle.id(), i);
                running.insert(i, Instant::now());
            }
            if set.is_empty() {
                break;
            }
            let joined = tokio::select! {
                () = self.tx.closed() => return Err(Stop::Closed),
                () = self.cancel.cancelled(), if immediate => {
                    set.abort_all();
                    break;
                }
                Some(report) = progress.recv() => {
                    self.emit_progress(report, calls, &slots, immediate).await?;
                    continue;
                }
                joined = set.join_next_with_id() => joined,
            };
            let Some(joined) = joined else { break };
            let (id, output) = match joined {
                Ok((id, output)) => (id, output),
                Err(error) => {
                    tool_usage.mark_incomplete();
                    let id = error.id();
                    if let Some((durable, sequence)) = self
                        .durable
                        .as_ref()
                        .zip(slot_of.get(&id).and_then(|&i| durable_sequences[i]))
                    {
                        let operation = durable.lock().await.operation_id(sequence);
                        return Err(Stop::Durable(
                            crate::session::SessionError::RecoveryRequired { operation },
                        ));
                    }
                    let name = slot_of.get(&id).map_or("", |&i| calls[i].name.as_str());
                    (
                        id,
                        ToolOutput::error(format!("Error: tool `{name}` panicked")),
                    )
                }
            };
            // A finished call has queued all its reports; they go out before its result.
            self.drain_progress(&mut progress, calls, &slots, immediate)
                .await?;
            let Some(&i) = slot_of.get(&id) else { continue };
            if let Some(started) = running.remove(&i) {
                self.count_tool(&plans[i], started, output.is_error);
            }
            // A call that asked something has no result yet, whatever it returned.
            let raised = std::mem::take(&mut links[i].lock().raised);
            if !raised.is_empty() {
                states[i].saved = links[i].lock().keep.take();
                let names = raised.iter().map(|r| r.name.clone());
                states[i].from_tool.extend(names);
                waiting[i] = raised;
                if sequential {
                    pending.clear();
                }
                continue;
            }
            stop_requests[i] = stop_flags[i].load(Ordering::Acquire);
            let ((output, again), mut cancelled) = self
                .live(
                    &mut set,
                    &mut progress,
                    calls,
                    &slots,
                    i,
                    immediate,
                    self.after_tool(i, retries[i], &plans[i].call, output, None),
                )
                .await?;
            let again = again
                && !backgrounded.contains(&i)
                && !self.cancel.is_cancelled()
                && self.tool_retries < self.config.max_tool_retries;
            let submitted = self.is_submission(&plans[i], &links[i], &output);
            // `None` while the call is queued to run again.
            let mut done = Some((output, None));
            if again {
                self.tool_retries += 1;
                retries[i] += 1;
                // The retry is a new call: it does not continue what the last one saved.
                states[i].saved = None;
                stop_flags[i] = Arc::default();
                stop_requests[i] = false;
                let ((plan, denial, asks), cancelled_again) = self
                    .live(
                        &mut set,
                        &mut progress,
                        calls,
                        &slots,
                        i,
                        immediate,
                        self.before_tool(i, retries[i], &calls[i], &states[i].answers),
                    )
                    .await?;
                cancelled |= cancelled_again;
                if self.durable.is_some()
                    && (plan.call != calls[i] || !Arc::ptr_eq(&plan.tools, &self.tools))
                {
                    return Err(Stop::Durable(crate::session::SessionError::Unsupported(
                        "dynamic tool replacement in a durable run",
                    )));
                }
                plans[i] = plan;
                match gate(&plans[i], denial, asks, &mut states[i]) {
                    Gate::Refused(output, denial) => done = Some((output, Some(denial))),
                    Gate::Wait(asks) => {
                        done = None;
                        waiting[i] = asks;
                        if sequential {
                            pending.clear();
                        }
                    }
                    Gate::Run => {
                        if let Some((previous, _)) = done.take() {
                            superseded.insert(i, (previous, submitted));
                            pending.push_front(i);
                        }
                    }
                }
            }
            if let Some((output, refused)) = done {
                let submitted = submitted && refused.is_none();
                let announce = async {
                    // A refused retry is a new result, so the hooks see it first.
                    let output = match refused {
                        Some(denial) => {
                            self.after_tool(i, retries[i], &plans[i].call, output, denial)
                                .await?
                                .0
                        }
                        None => output,
                    };
                    if let (Some(durable), Some(sequence)) = (&self.durable, durable_sequences[i]) {
                        let stop = submitted
                            || stop_requests[i]
                            || self.config.stop_at_tools.contains(&plans[i].call.name);
                        let mut durable = durable.lock().await;
                        durable.record_state(state.snapshot());
                        durable
                            .complete_tool(sequence, output.clone(), stop, submitted)
                            .await
                            .map_err(Stop::Durable)?;
                        durable_sequences[i] = None;
                    }
                    self.emit_result(&calls[i], &output).await?;
                    Ok(output)
                };
                let (output, cancelled_again) = self
                    .live(
                        &mut set,
                        &mut progress,
                        calls,
                        &slots,
                        i,
                        immediate,
                        announce,
                    )
                    .await?;
                cancelled |= cancelled_again;
                states[i].submitted = submitted;
                slots[i] = Some(output);
            }
            if cancelled {
                break; // cancelled while a hook ran: the rest was aborted
            }
        }
        // Calls aborted by a cancel may have been returning already: keep those results.
        let mut finished = Vec::new();
        let settle = tokio::time::sleep(SETTLE);
        tokio::pin!(settle);
        while !set.is_empty() {
            let joined = tokio::select! {
                biased;
                joined = set.join_next_with_id() => joined,
                () = &mut settle => break,
            };
            if let Some(Ok((id, output))) = joined
                && let Some(&i) = slot_of.get(&id)
                && slots[i].is_none()
                && links[i].lock().raised.is_empty()
            {
                stop_requests[i] = stop_flags[i].load(Ordering::Acquire);
                finished.push((i, output));
            }
        }
        // What a cancel cut off did run.
        for (i, started) in running.drain() {
            let failed = finished
                .iter()
                .find(|(done, _)| *done == i)
                .is_none_or(|(_, output)| output.is_error);
            self.count_tool(&plans[i], started, failed);
        }
        // Freeze the batch total. Anything an aborted tool reports later is dropped, not
        // counted, and nothing waits for it: abort only takes effect when a task yields, so a
        // tool blocked in synchronous code must not delay cancellation. The set is dropped
        // (aborting what is left) when this function returns. The total was already forwarded
        // to ancestors as it was reported, so it is only folded in here.
        if self.cancel.is_cancelled() || !set.is_empty() {
            tool_usage.mark_incomplete();
        }
        let spent = tool_usage.close();
        self.usage += spent;
        self.ctx.usage += spent;
        // Frozen like the usage: what an aborted tool writes from here on is refused.
        self.ctx.state = state.close();
        // Tools loaded by this batch are offered from the next model call.
        crate::tool::promote_loaded_map(&mut self.ctx.state);
        // What aborted tools reported before the cancel still happened.
        self.drain_progress(&mut progress, calls, &slots, immediate)
            .await?;
        for (i, output) in finished {
            let ran = &plans[i].call;
            self.finish_slot(&mut slots, i, retries[i], &calls[i], ran, output, None)
                .await?;
            if let Some(output) = &slots[i] {
                states[i].submitted = self.is_submission(&plans[i], &links[i], output);
            }
        }
        if !self.cancel.is_cancelled() && waiting.iter().any(|w| !w.is_empty()) {
            let history = self.ctx.messages.len();
            for (i, state) in states.iter_mut().enumerate() {
                state.result = slots[i].take();
                state.background_started = backgrounded.contains(&i);
                state.stop = state.result.is_some()
                    && (state.submitted
                        || stop_requests[i]
                        || self.config.stop_at_tools.contains(&plans[i].call.name));
                state.attempt = retries[i];
                state.asked += usize::from(!waiting[i].is_empty());
                let asked = state.asked;
                state.waiting = std::mem::take(&mut waiting[i])
                    .into_iter()
                    .map(|raised| self.interrupt(history, asked, &calls[i], &plans[i].call, raised))
                    .collect();
            }
            return Ok(Batch::Paused(states));
        }
        for (i, call) in calls.iter().enumerate() {
            if slots[i].is_none() {
                // A call that was waiting to be retried did run: report that, not a cancel.
                if let Some((previous, submitted)) = superseded.remove(&i) {
                    self.emit_result(call, &previous).await?;
                    states[i].submitted = submitted;
                    slots[i] = Some(previous);
                } else {
                    let ran = &plans[i].call;
                    self.finish_slot(&mut slots, i, retries[i], call, ran, aborted(), None)
                        .await?;
                }
            }
        }
        for (stop, plan) in stop_requests.iter_mut().zip(&plans) {
            *stop |= self.config.stop_at_tools.contains(&plan.call.name);
        }
        if !self.cancel.is_cancelled()
            && let Some(durable) = &self.durable
        {
            let mut durable = durable.lock().await;
            for (i, call) in calls.iter().enumerate() {
                if durable
                    .model
                    .is_some_and(|model| durable.record.journal.tool(model, call).is_none())
                    && let Some(output) = &slots[i]
                {
                    durable
                        .record_unstarted_result(call, output.clone(), stop_requests[i])
                        .await
                        .map_err(Stop::Durable)?;
                }
            }
        }
        let submission = Self::submission(&slots, &states);
        Ok(Batch::Done(FinishedBatch {
            outputs: unwrap_slots(slots),
            stops: stop_requests,
            backgrounded,
            submission,
        }))
    }

    /// Locate the first successful result from the actual submit tool.
    fn submission(slots: &[Option<ToolOutput>], states: &[PausedCall]) -> Option<usize> {
        slots.iter().zip(states).position(|(output, state)| {
            state.submitted && output.as_ref().is_some_and(|output| !output.is_error)
        })
    }

    fn is_submission(&self, plan: &Planned, link: &CallLink, output: &ToolOutput) -> bool {
        !output.is_error
            && self.config.submit_tool.as_ref().is_some_and(|submit| {
                plan.tools
                    .get(&plan.call.name)
                    .is_some_and(|tool| Arc::ptr_eq(tool, submit))
            })
            && link.lock().submission.as_ref() == Some(&output.content)
    }

    /// Emit the reports already queued. Only that many are taken, so a task that keeps
    /// reporting cannot hold the batch here.
    async fn drain_progress(
        &self,
        progress: &mut mpsc::Receiver<(usize, Value)>,
        calls: &[ToolCall],
        slots: &[Option<ToolOutput>],
        immediate: bool,
    ) -> Result<(), Stop> {
        for _ in 0..progress.len() {
            let Ok(report) = progress.try_recv() else {
                break;
            };
            self.emit_progress(report, calls, slots, immediate).await?;
        }
        Ok(())
    }

    /// Emit one report, unless its call already has a result. With `immediate`, a cancel
    /// does not wait on a reader that has stopped reading: the report is given up.
    async fn emit_progress(
        &self,
        (index, data): (usize, Value),
        calls: &[ToolCall],
        slots: &[Option<ToolOutput>],
        immediate: bool,
    ) -> Result<(), Stop> {
        let (Some(call), Some(None)) = (calls.get(index), slots.get(index)) else {
            return Ok(());
        };
        let event = AgentEvent::ToolProgress {
            call_id: call.id.clone(),
            tool_name: call.name.clone(),
            data,
        };
        tokio::select! {
            biased;
            sent = self.emit(event) => sent,
            () = self.cancel.cancelled(), if immediate => Ok(()),
        }
    }

    /// Ask the before-call hooks about one call, each seeing the changes of the ones before it.
    /// A denial ends the round. `retry` is how many times the call has been retried.
    async fn before_tool(
        &self,
        index: usize,
        retry: usize,
        call: &ToolCall,
        answers: &Map<String, Value>,
    ) -> Result<(Planned, Option<ToolDenial>, Vec<Raised>), Stop> {
        let mut asks = Vec::new();
        let mut planned = call.clone();
        let mut selected: Option<ReplacementTool> = None;
        let mut denial = None;
        for hook in &self.config.hooks {
            let kind = HookKind::BeforeToolCall {
                call: planned.clone(),
            };
            let mut event = self.event(retry, Some(index), kind);
            event.answers.clone_from(answers);
            match hook.on_event(&event).await.map_err(Stop::Hook)? {
                HookOutcome::Interrupt { name, reason } => asks.push(Raised {
                    name,
                    reason,
                    call: None,
                    agent: None,
                    shown: None,
                }),
                HookOutcome::DenyTool(denied) => {
                    denial = Some(denied);
                    break;
                }
                HookOutcome::ReplaceCall(new) => {
                    planned.arguments = new.arguments;
                    // A name the hook kept is not looked up again: if that tool is gone, a
                    // near miss must not take the call.
                    if selected.is_none() && new.name != planned.name {
                        planned.name = match self.tools.resolve(&new.name) {
                            Some(registered) => registered.to_owned(),
                            None => new.name,
                        };
                    }
                }
                HookOutcome::RunTool(tool) => {
                    tool.0.name().clone_into(&mut planned.name);
                    selected = Some(tool);
                }
                _ => {}
            }
        }
        let mut tools = self.tools.clone();
        if let Some(selected) = selected {
            // A set of its own gives the tool the same checks a registered one gets.
            let mut only = ToolSet::new();
            match only.add_shared(selected.0) {
                Ok(_) => tools = Arc::new(only),
                Err(error) => {
                    denial = Some(ToolDenial::new(DenialReason::Other, error.to_string()));
                }
            }
        }
        let planned = Planned {
            call: planned,
            tools,
        };
        Ok((planned, denial, asks))
    }

    /// The public form of a raised question.
    fn interrupt(
        &self,
        history: usize,
        asked: usize,
        call: &ToolCall,
        ran: &ToolCall,
        raised: Raised,
    ) -> Interrupt {
        // The round goes beside the number, where no call id or question name can imitate it.
        let round = if asked > 1 {
            format!("#{asked}")
        } else {
            String::new()
        };
        let id = format!("{history}{round}:{}:{}", call.id, raised.name);
        Interrupt {
            id,
            question: raised.shown.unwrap_or_else(|| raised.name.clone()),
            name: raised.name,
            reason: raised.reason,
            call: raised.call.unwrap_or_else(|| ran.clone()),
            agent: raised
                .agent
                .unwrap_or_else(|| self.config.agent_name.clone()),
        }
    }

    /// Ask the after-call hooks about one result. Returns the result to use and whether a
    /// hook asked to run the call again.
    async fn after_tool(
        &self,
        index: usize,
        retry: usize,
        call: &ToolCall,
        mut output: ToolOutput,
        denial: Option<ToolDenial>,
    ) -> Result<(ToolOutput, bool), Stop> {
        let mut again = false;
        for hook in &self.config.hooks {
            let kind = HookKind::AfterToolCall {
                call: call.clone(),
                output: output.clone(),
                denial: denial.clone(),
            };
            let event = self.event(retry, Some(index), kind);
            match hook.on_event(&event).await.map_err(Stop::Hook)? {
                HookOutcome::ReplaceResult(new) => output = new,
                HookOutcome::RetryTool => again = true,
                _ => {}
            }
        }
        Ok((output, again))
    }

    /// Run `work` (hooks, or a result event) while other tools are still running. Cancellation
    /// stays live: with `immediate`, a cancel aborts the running tools at once, and the second
    /// value says it did. Progress of the calls other than `index` keeps flowing meanwhile, so
    /// a hook may wait on a tool that is still reporting.
    #[allow(clippy::too_many_arguments)]
    async fn live<T>(
        &self,
        set: &mut JoinSet<ToolOutput>,
        progress: &mut mpsc::Receiver<(usize, Value)>,
        calls: &[ToolCall],
        slots: &[Option<ToolOutput>],
        index: usize,
        immediate: bool,
        work: impl Future<Output = Result<T, Stop>>,
    ) -> Result<(T, bool), Stop> {
        let finished = Notify::new();
        let watched = async {
            tokio::pin!(work);
            let mut cancelled = false;
            let result = loop {
                tokio::select! {
                    result = &mut work => break result,
                    () = self.cancel.cancelled(), if immediate && !cancelled => {
                        set.abort_all();
                        cancelled = true;
                    }
                }
            };
            finished.notify_one();
            result.map(|value| (value, cancelled))
        };
        // Joined, not selected, so a report half way to the caller is never dropped.
        let forward = async {
            loop {
                let report = tokio::select! {
                    biased;
                    () = finished.notified() => return Ok(()),
                    Some(report) = progress.recv() => report,
                };
                if report.0 != index {
                    self.emit_progress(report, calls, slots, immediate).await?;
                }
            }
        };
        let (done, forwarded): (Result<(T, bool), Stop>, Result<(), Stop>) =
            tokio::join!(watched, forward);
        forwarded?;
        done
    }

    async fn emit_result(&self, call: &ToolCall, output: &ToolOutput) -> Result<(), Stop> {
        self.emit(AgentEvent::ToolResult {
            call_id: call.id.clone(),
            tool_name: call.name.clone(),
            output: output.clone(),
        })
        .await
    }

    /// Finish a call while no tool is waiting on this one: after-call hooks, then the result
    /// event. A retry asked for here is ignored, as the call did not run or the run is over.
    #[allow(clippy::too_many_arguments)]
    async fn finish_slot(
        &self,
        slots: &mut [Option<ToolOutput>],
        index: usize,
        attempt: usize,
        call: &ToolCall,
        ran: &ToolCall,
        output: ToolOutput,
        denial: Option<ToolDenial>,
    ) -> Result<(), Stop> {
        let (output, _) = self.after_tool(index, attempt, ran, output, denial).await?;
        self.emit_result(call, &output).await?;
        slots[index] = Some(output);
        Ok(())
    }
}

/// How a batch ended.
enum Batch {
    Done(FinishedBatch),
    /// Some call waits for an answer.
    Paused(Vec<PausedCall>),
}

struct FinishedBatch {
    outputs: Vec<ToolOutput>,
    stops: Vec<bool>,
    backgrounded: HashSet<usize>,
    /// The first successful submit position.
    submission: Option<usize>,
}

/// What happens to a planned call.
enum Gate {
    Run,
    Refused(ToolOutput, Option<ToolDenial>),
    Wait(Vec<Raised>),
}

/// Apply the hooks' answers and the tool's approval rule to a planned call.
fn gate(
    plan: &Planned,
    denial: Option<ToolDenial>,
    mut asks: Vec<Raised>,
    state: &mut PausedCall,
) -> Gate {
    if let Some(denial) = denial {
        return Gate::Refused(denial.output(), Some(denial));
    }
    // What a tool asked, or kept, belongs to the call it was running. A changed call starts
    // over. Answers to a hook's own questions stay: the change may be the hook acting on them.
    if state.ran.as_ref().is_some_and(|ran| *ran != plan.call) {
        state.saved = None;
        for name in std::mem::take(&mut state.from_tool) {
            state.answers.remove(&name);
        }
    }
    if plan.tools.approval(&plan.call.name) == Some(Approval::Always) {
        // An approval covers the call that was shown, not a changed one.
        if state.ran.as_ref() != Some(&plan.call) {
            state.answers.remove(APPROVAL);
        }
        match state.answers.get(APPROVAL) {
            None => asks.push(Raised {
                name: APPROVAL.into(),
                reason: json!({"tool": plan.call.name, "arguments": plan.call.arguments}),
                call: None,
                agent: None,
                shown: None,
            }),
            Some(Value::Bool(true)) => {}
            Some(answer) if answer["approved"] == true => {}
            Some(answer) => {
                let why = answer["reason"].as_str().unwrap_or("not approved");
                let denial = ToolDenial::new(DenialReason::Permission, why);
                return Gate::Refused(denial.output(), Some(denial));
            }
        }
    }
    state.ran = Some(plan.call.clone());
    if asks.is_empty() {
        Gate::Run
    } else {
        Gate::Wait(asks)
    }
}

/// Give each call of one reply its own id. Results are matched to calls by id, and a saved
/// session refuses a reply that repeats one. A repeat of `c1` becomes the first free `c1-N`.
fn unique_ids(calls: &mut [ToolCall]) {
    let mut taken: HashSet<String> = calls.iter().map(|c| c.id.clone()).collect();
    let mut seen = HashSet::new();
    for call in calls {
        if seen.insert(call.id.clone()) {
            continue;
        }
        let mut n = 2;
        let id = loop {
            let id = format!("{}-{n}", call.id);
            if taken.insert(id.clone()) {
                break id;
            }
            n += 1;
        };
        seen.insert(id.clone());
        call.id = id;
    }
}

/// `instructions` followed by the recall block, when there is one.
fn join_block(instructions: String, block: Option<String>) -> String {
    match block {
        None => instructions,
        Some(block) if instructions.is_empty() => block,
        Some(block) => format!("{instructions}\n\n{block}"),
    }
}

/// A rejected reply as history keeps it: its text plus a note per call, and no tool calls,
/// so no call is left without a result.
fn rejected_reply(mut message: Message, calls: &[ToolCall]) -> Message {
    if let Message::Assistant {
        content,
        tool_calls,
        opaque_reasoning,
        ..
    } = &mut message
    {
        *opaque_reasoning = None;
        let notes = calls
            .iter()
            .map(|c| call_note(&c.id, &c.name, &c.arguments.to_string()));
        *content = reply_text(content, notes);
        tool_calls.clear();
    }
    message
}

fn unwrap_slots(slots: Vec<Option<ToolOutput>>) -> Vec<ToolOutput> {
    slots
        .into_iter()
        .map(|slot| slot.unwrap_or_else(|| ToolOutput::error("Error: tool did not run")))
        .collect()
}
