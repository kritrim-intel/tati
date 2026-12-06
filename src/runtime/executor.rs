//! The agent loop. It is written once: it emits [`AgentEvent`]s into a channel, and
//! `Agent::run` drains that channel while `Agent::run_stream` hands it to the caller.

use std::collections::{HashMap, HashSet};
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context as TaskContext, Poll};

use async_trait::async_trait;
use futures_core::Stream;
use tokio::sync::mpsc;
use tokio::task::{Id, JoinHandle, JoinSet};
use tokio_util::sync::CancellationToken;

use super::hook::{MAX_CONTRIBUTION_CHARS, ParentRef, next_run_id};
use super::projection::{Preflight, fixed_tokens, message_tokens, project};
use super::{
    AgentEvent, AgentResponse, CharTokenEstimator, Context, ContextPolicy, Hook, HookError,
    HookEvent, HookKind, HookOutcome, TokenEstimator, ToolDenial, ToolRepairPolicy,
};
use crate::error::ModelError;
use crate::memory::{MemoryEntry, Recall, render};
use crate::message::{Message, ToolCall, Usage, call_note, reply_text};
use crate::model::{
    ChatModel, ChatRequest, ChatResponse, FinishReason, GenerationOptions, RequestObserver,
    ResponseFormat, RetryControl, RetryEvent, RetryObserver, StreamAccumulator,
};
use crate::tool::{
    Approval, Claim, Limits, Reservation, ToolContext, ToolOutput, ToolSet, TreeLink, UsageSink,
};

/// Events buffered between the loop and its consumer. A slow consumer slows the loop.
const EVENT_BUFFER: usize = 64;

/// What cancellation does to a tool batch that is already running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CancelPolicy {
    /// Abort running tools at once. Tools that already finished keep their results; the
    /// rest get an error result so the history stays valid.
    #[default]
    Immediate,
    /// Let the current tool batch finish (tools see no cancellation), then end the run.
    AfterToolBatch,
}

/// Everything the loop needs from an agent, shared by every run.
#[derive(Clone)]
pub(crate) struct LoopConfig {
    pub agent_name: String,
    pub instructions: String,
    pub model: Arc<dyn ChatModel>,
    pub tools: Arc<ToolSet>,
    pub max_iterations: usize,
    pub finalize_on_exhaustion: bool,
    pub stop_at_tools: HashSet<String>,
    pub options: GenerationOptions,
    pub response_format: Option<ResponseFormat>,
    pub cancel_policy: CancelPolicy,
    pub cancel_message: Option<String>,
    pub tool_repair: ToolRepairPolicy,
    pub context_policy: Option<ContextPolicy>,
    pub hooks: Vec<Arc<dyn Hook>>,
    pub recall: Option<Recall>,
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
    spawn_child(config, ctx, task, cancel, None, None, None)
}

/// Start a run that was delegated by a tool call of another run (`parent`), or a top-level
/// run when `parent` is `None`. A delegated run owns its `reservation`: the turns it was
/// granted settle only when the run's task has really ended, not when the caller gives up.
pub(crate) fn spawn_child(
    config: Arc<LoopConfig>,
    ctx: Context,
    task: String,
    cancel: CancellationToken,
    parent: Option<ParentRef>,
    ancestor: Option<UsageSink>,
    reservation: Option<Reservation>,
) -> AgentStream {
    let (tx, rx) = mpsc::channel(EVENT_BUFFER);
    let handle = tokio::spawn(async move {
        // Declared first, so it is dropped last: after the run and everything it started.
        let reservation = reservation;
        let link = match &reservation {
            Some(reservation) => reservation.link(),
            None => TreeLink::root(),
        };
        if reservation.is_none()
            && let Some((max_depth, max_turns)) = config.tools.delegation_limits()
        {
            // The root run binds the tree's limits up front, so every run below it is
            // charged from its first turn.
            link.bind(Limits {
                max_depth,
                max_turns,
            });
        }
        let mut run = Run {
            run_id: next_run_id(),
            config,
            ctx,
            cancel,
            tx,
            usage: Usage::default(),
            iterations: 0,
            repairs: 0,
            task_index: 0,
            parent,
            ancestor,
            link,
            recalled: Vec::new(),
        };
        let finish = match run.drive(task).await {
            Ok(finish) => finish,
            Err(stop) => return run.abandon(stop).await,
        };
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
        let response = AgentResponse {
            context: run.ctx,
            message: finish.message,
            finish_reason: finish.reason,
            usage: run.usage,
            iterations: run.iterations,
            error: finish.error,
        };
        let _ = run.tx.send(AgentEvent::Done(Box::new(response))).await;
    });
    AgentStream { rx, task: handle }
}

/// Why the run stopped without a [`Finish`].
enum Stop {
    /// The event receiver is gone: stop working.
    Closed,
    /// A hook failed.
    Hook(HookError),
}

/// Run `hooks` on one event, in registration order, and collect their answers. A denial
/// ends the round for a tool call: later hooks do not see it.
async fn dispatch(
    hooks: &[Arc<dyn Hook>],
    event: &HookEvent,
) -> Result<Vec<HookOutcome>, HookError> {
    let first_denial_wins = matches!(event.kind, HookKind::BeforeToolCall { .. });
    let mut outcomes = Vec::new();
    for hook in hooks {
        let outcome = hook.on_event(event).await?;
        let denied = matches!(outcome, HookOutcome::DenyTool(_));
        outcomes.push(outcome);
        if denied && first_denial_wins {
            break;
        }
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
}

enum Call {
    Cancelled,
    Failed(ModelError),
    Done(ChatResponse),
}

struct Run {
    run_id: u64,
    config: Arc<LoopConfig>,
    ctx: Context,
    cancel: CancellationToken,
    tx: mpsc::Sender<AgentEvent>,
    usage: Usage,
    iterations: usize,
    /// Corrective turns spent so far.
    repairs: usize,
    /// Index in the history of the message that started this run.
    task_index: usize,
    /// The tool call of another run that started this one.
    parent: Option<ParentRef>,
    /// Usage sink of the tool call that started this run: every increment is forwarded.
    ancestor: Option<UsageSink>,
    /// This run's place in its root run's tree.
    link: TreeLink,
    /// Entries recalled for this run's task, best first (empty without recall).
    recalled: Vec<MemoryEntry>,
}

impl Run {
    async fn emit(&self, event: AgentEvent) -> Result<(), Stop> {
        self.tx.send(event).await.map_err(|_| Stop::Closed)
    }

    /// Count model usage the moment the runtime receives it (before any hook can fail the
    /// run), in this run and in every ancestor run, once.
    fn record(&mut self, usage: Usage) {
        self.usage += usage;
        self.ctx.usage += usage;
        if let Some(ancestor) = &self.ancestor {
            ancestor.add(usage);
        }
    }

    /// End a run that stopped without a finish: tell the consumer about a hook fault.
    async fn abandon(&self, stop: Stop) {
        if let Stop::Hook(error) = stop {
            let _ = self.tx.send(AgentEvent::HookFailed(error)).await;
        }
    }

    /// Run every hook on one event, in registration order, and collect their answers. The
    /// event is only built when a hook is registered. A denial ends the round for a tool
    /// call: later hooks do not see it.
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
            result = lookup => result,
        };
        match result {
            Ok(mut entries) => {
                entries.truncate(policy.max_entries());
                self.recalled = entries;
            }
            Err(error) => self.emit(AgentEvent::MemoryFailed(error)).await?,
        }
        Ok(())
    }

    async fn drive(&mut self, task: String) -> Result<Finish, Stop> {
        self.fire(0, None, || HookKind::RunStart { task: task.clone() })
            .await?;
        self.task_index = self.ctx.messages.len();
        self.recall(&task).await?;
        self.ctx.messages.push(Message::user(task));
        let max = self.config.max_iterations;
        let mut last_assistant = None;

        for iteration in 1..=max {
            if self.cancel.is_cancelled() {
                return Ok(self.cancelled());
            }
            let configured = self.is_finalizing(iteration);
            // The turn is claimed against the live tree balance before it is used. The
            // last turn the tree can give this run is a tool-free answer.
            let last = match self.link.claim_turn() {
                Claim::Denied => {
                    return Ok(Finish::new(FinishReason::IterationLimit, last_assistant));
                }
                Claim::Last => true,
                Claim::Open => false,
            };
            let finalizing = configured || last;
            self.iterations = iteration;
            self.emit(AgentEvent::ModelCall { iteration }).await?;
            let extra = self.contribution().await?;
            if self.cancel.is_cancelled() {
                return Ok(self.cancelled());
            }

            let response = match self.call_model(finalizing, &extra).await? {
                Call::Cancelled => return Ok(self.cancelled()),
                Call::Failed(ModelError::InvalidToolCall { message, reply })
                    if self.can_repair(iteration) =>
                {
                    self.repair(iteration, Message::assistant(reply), &message)
                        .await?;
                    continue;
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
                Call::Done(response) => response,
            };
            let mut message = response.message;
            self.emit(AgentEvent::ModelResponse {
                iteration,
                message: message.clone(),
                usage: response.usage,
                finish_reason: response.finish_reason.clone(),
            })
            .await?;

            let calls: Vec<ToolCall> = message.tool_calls().to_vec();
            if calls.is_empty() || finalizing {
                if let Message::Assistant { tool_calls, .. } = &mut message {
                    // Calls the model made without being offered tools are dropped: the
                    // history must not hold a call that has no result.
                    tool_calls.clear();
                }
                self.ctx.messages.push(message.clone());
                // A tool-free tree turn only counts as cut short if the model still wanted
                // tools; a plain answer on it is an ordinary answer.
                let cut_short = configured || (last && !calls.is_empty());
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
                self.ctx.messages.push(partial.clone());
                return Ok(Finish::new(FinishReason::MaxTokens, Some(partial)));
            }

            if self.config.tool_repair.max_attempts() > 0
                && let Err(problem) = self.config.tools.check_batch(&calls)
            {
                let rejected = rejected_reply(message, &calls);
                if self.can_repair(iteration) {
                    self.repair(iteration, rejected, &problem).await?;
                    continue;
                }
                let error = ModelError::InvalidToolCall {
                    message: problem,
                    reply: rejected.content().to_owned(),
                };
                self.ctx.messages.push(rejected);
                self.emit(AgentEvent::Error(error.clone())).await?;
                return Ok(Finish {
                    reason: FinishReason::Error,
                    message: None,
                    error: Some(error),
                });
            }

            self.ctx.messages.push(message.clone());
            last_assistant = Some(message);
            let outputs = self.run_tools(&calls).await?;
            let mut stop = None;
            for (call, output) in calls.iter().zip(&outputs) {
                let result = if output.is_error {
                    Message::tool_error(&call.id, &call.name, &output.content)
                } else {
                    Message::tool(&call.id, &call.name, &output.content)
                };
                if stop.is_none()
                    && !output.is_error
                    && self.config.stop_at_tools.contains(&call.name)
                {
                    stop = Some(result.clone());
                }
                self.ctx.messages.push(result);
            }
            // A stop tool that already succeeded wins over a cancel that landed after it.
            if let Some(result) = stop {
                return Ok(Finish::new(FinishReason::EndTurn, Some(result)));
            }
            if self.cancel.is_cancelled() {
                return Ok(self.cancelled());
            }
        }
        Ok(Finish::new(FinishReason::IterationLimit, last_assistant))
    }

    /// Whether `iteration` is the reserved tool-free answer turn.
    fn is_finalizing(&self, iteration: usize) -> bool {
        self.config.finalize_on_exhaustion
            && iteration == self.config.max_iterations
            && self.config.max_iterations >= 2
            && !self.config.tools.is_empty()
    }

    /// Whether a malformed call at `iteration` may still get a corrective turn: the policy
    /// has budget left and the next iteration exists and offers tools. A tool-free
    /// finalization turn cannot carry a corrected call, so it is never a repair turn.
    fn can_repair(&self, iteration: usize) -> bool {
        self.repairs < self.config.tool_repair.max_attempts()
            && iteration < self.config.max_iterations
            && !self.is_finalizing(iteration + 1)
            // The next turn must still offer tools, not be the tree's last.
            && self.link.remaining() >= 2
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
        self.ctx.messages.push(rejected);
        self.ctx.messages.push(Message::user(format!(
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
    fn recall_block(&self, estimator: &dyn TokenEstimator, room: usize) -> Option<String> {
        let recall = self.config.recall.as_ref()?;
        let cap = recall.policy.max_tokens().min(room);
        render(&self.recalled, estimator, cap)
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
        // Hook text is part of the protected system prompt, so the budget check sees it.
        let mut instructions = if extra.is_empty() {
            self.config.instructions.clone()
        } else {
            format!("{}\n\n{extra}", self.config.instructions)
        };
        let tools = if finalizing {
            Vec::new()
        } else {
            self.config.tools.specs()
        };
        let mut trimmed = None;
        let mut tokens = 0;
        let mut limit = usize::MAX;
        let mut recalled = false;
        let history = match &self.config.context_policy {
            None => {
                let block = with_recall
                    .then(|| self.recall_block(&CharTokenEstimator::default(), usize::MAX))
                    .flatten();
                recalled = block.is_some();
                instructions = join_block(instructions, block);
                self.ctx.messages.clone()
            }
            Some(policy) => {
                // `adapter` is what the model adds on the wire (prompt-protocol text).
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
                        fixed,
                        &self.ctx.messages,
                        self.task_index,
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
                if let Some(block) = block {
                    let with_recall = join_block(instructions.clone(), Some(block));
                    if let Ok(fitted) = fit(&with_recall)
                        && fitted.dropped_messages <= projection.dropped_messages
                        && fitted.shortened_results <= projection.shortened_results
                    {
                        recalled = true;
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
        let mut request = ChatRequest::new(messages).with_options(self.config.options.clone());
        if !finalizing {
            request = request.with_tools(tools);
        }
        request.response_format = self.config.response_format.clone();
        Ok(Prepared {
            request,
            tokens,
            trimmed,
            limit,
            recalled,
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
    ) -> Result<(Prepared, Option<ChatRequest>), Preflight> {
        let (prepared, wire) = self.prepare_with(finalizing, extra, level, cap, true)?;
        // The adapter's view of the final request is what the model receives. When recall
        // pushed it over the budget (dropping or refitting changed what the adapter adds),
        // send the request without recall instead.
        if prepared.recalled
            && let (Some(policy), Some(view)) = (&self.config.context_policy, &wire)
            && request_tokens(policy.estimator(), view) > prepared.limit
        {
            return self.prepare_with(finalizing, extra, level, cap, false);
        }
        Ok((prepared, wire))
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
        if let (Some(policy), Some(view)) = (&self.config.context_policy, &wire) {
            let estimator = policy.estimator();
            let overhead = request_tokens(estimator, view)
                .saturating_sub(request_tokens(estimator, &prepared.request));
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
    async fn call_model(&mut self, finalizing: bool, extra: &str) -> Result<Call, Stop> {
        let mut level = 0;
        let mut cap = None;
        let mut overflow: Option<ModelError> = None;
        let mut sent = usize::MAX;
        let mut attempt = 0;
        loop {
            attempt += 1;
            let (prepared, wire) = match self.prepare(finalizing, extra, level, cap) {
                Ok(prepared) => prepared,
                Err(Preflight {
                    required,
                    available,
                }) => {
                    // After a refused attempt, a protected payload that no longer fits
                    // means the request cannot shrink: report the server's overflow.
                    return Ok(Call::Failed(overflow.unwrap_or(
                        ModelError::ContextBudgetExceeded {
                            required,
                            available,
                        },
                    )));
                }
            };
            if let Some(error) = overflow.take_if(|_| prepared.tokens >= sent) {
                return Ok(Call::Failed(error));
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
            let mut forwarded = false;
            let call = self
                .call_once(prepared.request, attempt, &mut forwarded)
                .await?;
            if let Call::Done(response) = &call {
                self.record(response.usage);
            }
            self.fire(attempt, None, || match &call {
                Call::Done(response) => HookKind::AfterModelCall {
                    finish_reason: Some(response.finish_reason.clone()),
                    usage: response.usage,
                    message: Some(response.message.clone()),
                    error: None,
                },
                Call::Failed(error) => HookKind::AfterModelCall {
                    finish_reason: None,
                    usage: Usage::default(),
                    message: None,
                    error: Some(error.clone()),
                },
                Call::Cancelled => HookKind::AfterModelCall {
                    finish_reason: Some(FinishReason::Cancelled),
                    usage: Usage::default(),
                    message: None,
                    error: None,
                },
            })
            .await?;
            if let Call::Failed(ModelError::ContextOverflow(message)) = &call {
                let recovering = self.config.context_policy.as_ref().is_some_and(|policy| {
                    !forwarded && (level as usize) < policy.max_overflow_retries()
                });
                self.fire(attempt, None, || HookKind::ContextOverflow {
                    message: message.clone(),
                    recovering,
                })
                .await?;
            }
            let (Call::Failed(error @ ModelError::ContextOverflow(_)), Some(policy)) =
                (&call, &self.config.context_policy)
            else {
                return Ok(call);
            };
            // Once any event reached the caller, a replacement answer would mix with the
            // partial one, so only a refusal before the first event is retried.
            if forwarded || level as usize >= policy.max_overflow_retries() {
                return Ok(call);
            }
            // The estimate was too low. Retry only with a request that is smaller than the
            // one the server just refused.
            overflow = Some(error.clone());
            sent = prepared.tokens;
            level += 1;
            cap = Some(prepared.tokens * 3 / 4);
        }
    }

    /// Send one request, streamed and folded into a response. `forwarded` is set once a
    /// model event has been handed to the caller.
    async fn call_once(
        &self,
        request: ChatRequest,
        attempt: usize,
        forwarded: &mut bool,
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
            request.observer = RequestObserver::new(observer.clone());
        }
        let opened = tokio::select! {
            biased;
            () = self.cancel.cancelled() => return Ok(Call::Cancelled),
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
            Err(error) => return Ok(Call::Failed(error)),
        };
        let mut acc = StreamAccumulator::new();
        loop {
            let item = tokio::select! {
                biased;
                () = self.cancel.cancelled() => return Ok(Call::Cancelled),
                () = self.tx.closed() => return Err(Stop::Closed),
                item = poll_fn(|cx| stream.as_mut().poll_next(cx)) => item,
            };
            match item {
                None => break,
                Some(Err(error)) => return Ok(Call::Failed(error)),
                Some(Ok(event)) => {
                    acc.push(&event);
                    *forwarded = true;
                    self.emit(AgentEvent::Model(event)).await?;
                }
            }
        }
        Ok(match acc.finish() {
            Ok(response) => Call::Done(response),
            Err(error) => Call::Failed(error),
        })
    }

    /// Run one reply's tool calls concurrently, each on its own task. Returns exactly one
    /// output per call, in call order.
    async fn run_tools(&mut self, calls: &[ToolCall]) -> Result<Vec<ToolOutput>, Stop> {
        let mut slots: Vec<Option<ToolOutput>> = vec![None; calls.len()];
        for call in calls {
            self.emit(AgentEvent::ToolCall(call.clone())).await?;
        }
        let aborted = || ToolOutput::error("Error: cancelled before the tool finished");

        let mut denials: Vec<Option<ToolDenial>> = Vec::with_capacity(calls.len());
        for (i, call) in calls.iter().enumerate() {
            let outcomes = self
                .fire(0, Some(i), || HookKind::BeforeToolCall {
                    call: call.clone(),
                })
                .await?;
            denials.push(outcomes.into_iter().find_map(|outcome| match outcome {
                HookOutcome::DenyTool(denial) => Some(denial),
                _ => None,
            }));
        }
        // Calls that never run get their error result before anything is dispatched, so no
        // tool is live while those hooks run and a cancel they raise stops the whole batch.
        for (i, call) in calls.iter().enumerate() {
            if let Some(denial) = denials[i].take() {
                let output = denial.output();
                self.finish_slot(&mut slots, i, call, output, Some(denial))
                    .await?;
            } else if self.config.tools.approval(&call.name) == Some(Approval::Always) {
                let output = ToolOutput::error(format!(
                    "Error: tool `{}` requires approval, which the agent loop does not support yet",
                    call.name
                ));
                self.finish_slot(&mut slots, i, call, output, None).await?;
            }
        }

        if self.cancel.is_cancelled() {
            for (i, call) in calls.iter().enumerate() {
                if slots[i].is_none() {
                    self.finish_slot(&mut slots, i, call, aborted(), None)
                        .await?;
                }
            }
            return Ok(unwrap_slots(slots));
        }

        let immediate = self.config.cancel_policy == CancelPolicy::Immediate;
        let tool_token = if immediate {
            self.cancel.clone()
        } else {
            CancellationToken::new()
        };
        let metadata = Arc::new(self.ctx.metadata.clone());
        let tool_usage = UsageSink::new(self.ancestor.clone());
        let mut set: JoinSet<ToolOutput> = JoinSet::new();
        let mut slot_of: HashMap<Id, usize> = HashMap::new();
        for (i, call) in calls.iter().enumerate() {
            if slots[i].is_some() {
                continue; // denied by a hook, or needs approval
            }
            let tools = self.config.tools.clone();
            let owned = call.clone();
            let ctx = ToolContext::new(call.id.clone(), tool_token.clone())
                .with_agent_name(self.config.agent_name.clone())
                .with_shared_metadata(metadata.clone())
                .with_run(
                    self.run_id,
                    self.iterations,
                    i,
                    tool_usage.clone(),
                    self.link.clone(),
                );
            let handle = set.spawn(async move { tools.execute(&owned, &ctx).await });
            slot_of.insert(handle.id(), i);
        }

        while !set.is_empty() {
            let joined = tokio::select! {
                () = self.tx.closed() => return Err(Stop::Closed),
                () = self.cancel.cancelled(), if immediate => {
                    set.abort_all();
                    break;
                }
                joined = set.join_next_with_id() => joined,
            };
            let Some(joined) = joined else { break };
            let (id, output) = match joined {
                Ok((id, output)) => (id, output),
                Err(error) => {
                    let id = error.id();
                    let name = slot_of.get(&id).map_or("", |&i| calls[i].name.as_str());
                    (
                        id,
                        ToolOutput::error(format!("Error: tool `{name}` panicked")),
                    )
                }
            };
            if let Some(&i) = slot_of.get(&id)
                && self
                    .finish_live(&mut set, &mut slots, i, &calls[i], output, immediate)
                    .await?
            {
                break; // cancelled while the result hook ran: the rest was aborted
            }
        }
        // Freeze the batch total. Anything an aborted tool reports later is dropped, not
        // counted, and nothing waits for it: abort only takes effect when a task yields, so a
        // tool blocked in synchronous code must not delay cancellation. The set is dropped
        // (aborting what is left) when this function returns. The total was already forwarded
        // to ancestors as it was reported, so it is only folded in here.
        let spent = tool_usage.close();
        self.usage += spent;
        self.ctx.usage += spent;
        for (i, call) in calls.iter().enumerate() {
            if slots[i].is_none() {
                self.finish_slot(&mut slots, i, call, aborted(), None)
                    .await?;
            }
        }
        Ok(unwrap_slots(slots))
    }

    /// Finish a slot while other tools are still running. Cancellation stays live during the
    /// result events and hooks: with `immediate`, a cancel aborts the running tools at once.
    /// Returns whether it did.
    async fn finish_live(
        &self,
        set: &mut JoinSet<ToolOutput>,
        slots: &mut [Option<ToolOutput>],
        index: usize,
        call: &ToolCall,
        output: ToolOutput,
        immediate: bool,
    ) -> Result<bool, Stop> {
        let finish = self.finish_slot(slots, index, call, output, None);
        tokio::pin!(finish);
        let mut cancelled = false;
        loop {
            tokio::select! {
                result = &mut finish => {
                    result?;
                    return Ok(cancelled);
                }
                () = self.cancel.cancelled(), if immediate && !cancelled => {
                    set.abort_all();
                    cancelled = true;
                }
            }
        }
    }

    async fn finish_slot(
        &self,
        slots: &mut [Option<ToolOutput>],
        index: usize,
        call: &ToolCall,
        output: ToolOutput,
        denial: Option<ToolDenial>,
    ) -> Result<(), Stop> {
        self.emit(AgentEvent::ToolResult {
            call_id: call.id.clone(),
            tool_name: call.name.clone(),
            output: output.clone(),
        })
        .await?;
        self.fire(0, Some(index), || HookKind::AfterToolCall {
            call: call.clone(),
            output: output.clone(),
            denial,
        })
        .await?;
        slots[index] = Some(output);
        Ok(())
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

/// Estimated tokens of a whole request: messages, tool schemas and response format.
fn request_tokens(estimator: &dyn super::TokenEstimator, request: &ChatRequest) -> usize {
    let messages: usize = request
        .messages
        .iter()
        .map(|m| message_tokens(estimator, m))
        .sum();
    messages
        + fixed_tokens(
            estimator,
            "",
            &request.tools,
            request.response_format.as_ref(),
        )
}

/// A rejected reply as history keeps it: its text plus a note per call, and no tool calls,
/// so no call is left without a result.
fn rejected_reply(mut message: Message, calls: &[ToolCall]) -> Message {
    if let Message::Assistant {
        content,
        tool_calls,
        ..
    } = &mut message
    {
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
