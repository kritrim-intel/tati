//! [`AgentTool`]: an agent exposed as a tool another agent can call.

use std::cell::RefCell;
use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use super::HistoryInheritance;
use crate::message::result_text;
use crate::model::FinishReason;
use crate::runtime::{
    AgentEvent, AgentResponse, Context, LoopConfig, ParentRef, Start, answered, spawn_child,
};
use crate::tool::{
    Raised, Refusal, Reservation, Tool, ToolContext, ToolError, ToolOutput, cap_chars, schema_for,
};

/// Default most characters of a delegated agent's answer handed back to the parent.
pub const DEFAULT_MAX_RESULT_CHARS: usize = 4_000;

struct IncompleteOnDrop<'a> {
    ctx: &'a ToolContext,
    completed: bool,
}

impl Drop for IncompleteOnDrop<'_> {
    fn drop(&mut self) {
        if !self.completed {
            self.ctx.report_usage_incomplete();
        }
    }
}

/// The error result for a child run the run tree would not start.
pub(super) fn refused(refusal: Refusal) -> ToolOutput {
    ToolOutput::error(match refusal {
        Refusal::Depth(max) => {
            format!("Error: delegation depth limit ({max}) reached; do this task yourself")
        }
        Refusal::Turns => {
            "Error: the delegation turn budget is exhausted; do this task yourself".into()
        }
        Refusal::Closed => "Error: the run this call belongs to has already ended".into(),
    })
}

/// What `task` is for when the child also gets some of the conversation.
pub(super) const TASK_WITH_HISTORY: &str = "What the specialist agent should do. It may see \
    earlier messages of this conversation, but say everything it needs to know.";

/// The one argument of an agent tool.
#[derive(Debug, Deserialize, JsonSchema)]
struct TaskArgs {
    /// What the specialist agent should do, with everything it needs to know: it sees
    /// nothing else of the conversation.
    task: String,
}

thread_local! {
    /// The tool lists the current search for delegation limits is inside.
    static VISITING: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Marks one tool list as being searched until dropped.
struct Visit;

impl Visit {
    /// `None` when the search is already inside `list`.
    fn enter(list: usize) -> Option<Self> {
        VISITING.with_borrow_mut(|visiting| {
            (!visiting.contains(&list)).then(|| {
                visiting.push(list);
                Self
            })
        })
    }
}

impl Drop for Visit {
    fn drop(&mut self) {
        VISITING.with_borrow_mut(Vec::pop);
    }
}

/// An [`Agent`](super::Agent) exposed as a [`Tool`]. Create it with
/// [`Agent::as_tool`](super::Agent::as_tool) and register it on a parent agent.
///
/// Each call runs the wrapped agent once on a **fresh** [`Context`] (its own history, no
/// metadata), so concurrent calls and repeated calls never share a conversation. The tool
/// result is the child's final text, cut to [`max_result_chars`](Self::max_result_chars)
/// characters with a note saying how much was left out.
///
/// - **Failure is data.** A child that fails, is cancelled or stops before it finished
///   (iteration limit, token limit, context window, hook fault) gives the parent an error
///   [`ToolOutput`] naming the reason; the parent's run carries on.
/// - **Cancellation.** The child's run is cancelled with the call's token, and dropped
///   with the call when the parent aborts its tool batch (`CancelPolicy::Immediate`). With
///   `CancelPolicy::AfterToolBatch` the parent lets the batch finish, so the child does too.
/// - **Usage.** Every model call the child (and its own children) makes is reported to the
///   parent run through [`ToolContext::report_usage`] as it happens, once, and lands in the
///   parent's `AgentResponse::usage` and `Context::usage`.
/// - **Identity.** The child's hook events carry a [`ParentRef`] naming the parent run, its
///   agent, and the call that started the child.
/// - **Shared endpoint.** The child uses whatever model it was built with. Give parent and
///   child clones of one `ConcurrencyLimit` (through `Retry`) to share a server: the parent
///   holds no permit while its tools run, so a one-permit endpoint does not deadlock.
#[derive(Clone)]
pub struct AgentTool {
    config: Arc<LoopConfig>,
    name: String,
    description: String,
    max_result_chars: usize,
    history: HistoryInheritance,
    #[cfg(feature = "orchestration")]
    transfer: Option<(super::transfer::HistoryTransfer, String)>,
}

impl AgentTool {
    pub(super) fn new(config: Arc<LoopConfig>, name: String, description: String) -> Self {
        Self {
            config,
            name,
            description,
            max_result_chars: DEFAULT_MAX_RESULT_CHARS,
            history: HistoryInheritance::None,
            #[cfg(feature = "orchestration")]
            transfer: None,
        }
    }

    /// Most characters of the child's answer returned to the parent (default
    /// [`DEFAULT_MAX_RESULT_CHARS`]; zero is treated as 1). A longer answer is cut at a
    /// character boundary and followed by a one-line note, so the result can be a few
    /// dozen characters longer than this.
    #[must_use]
    pub fn max_result_chars(mut self, max: usize) -> Self {
        self.max_result_chars = max.max(1);
        self
    }

    /// How much of the parent's conversation the child starts with (default none). See
    /// [`HistoryInheritance`].
    #[must_use]
    pub fn history(mut self, history: HistoryInheritance) -> Self {
        self.history = history;
        #[cfg(feature = "orchestration")]
        {
            self.transfer = None;
        }
        self
    }

    /// Share sanitized history using the orchestration transfer policy.
    #[cfg(feature = "orchestration")]
    #[must_use]
    pub fn history_transfer(mut self, policy: super::transfer::HistoryTransfer) -> Self {
        self.transfer = Some((policy, self.name.clone()));
        self
    }

    #[cfg(feature = "orchestration")]
    pub(super) fn with_transfer_exclusion(mut self, name: &str) -> Self {
        if let Some((_, exclusion)) = &mut self.transfer {
            name.clone_into(exclusion);
        }
        self
    }

    fn agent(&self) -> &str {
        &self.config.agent_name
    }

    /// The tool result for a finished child run, before the size bound.
    fn output(&self, response: &AgentResponse) -> ToolOutput {
        let agent = self.agent();
        // A run that stopped at a tool can end on JSON or document blocks. Their text is
        // kept (and capped with the rest); images do not cross a delegation.
        let text = response.message.as_ref().map_or_else(String::new, |m| {
            result_text(m.content(), m.blocks(), |_| false)
        });
        if let Some(error) = &response.error {
            return ToolOutput::error(format!("Error: agent `{agent}` failed: {error}"));
        }
        let incomplete = |why: &str| {
            let mut content = format!("Error: agent `{agent}` {why}");
            if !text.trim().is_empty() {
                content.push_str(&format!("; incomplete answer so far:\n{text}"));
            }
            ToolOutput::error(content)
        };
        match &response.finish_reason {
            FinishReason::EndTurn => {}
            FinishReason::Cancelled => {
                return ToolOutput::error(format!("Error: agent `{agent}` was cancelled"));
            }
            FinishReason::IterationLimit => {
                return incomplete("stopped at its iteration limit before finishing");
            }
            FinishReason::TokenLimit => {
                return incomplete("reached its token limit before finishing");
            }
            FinishReason::MaxTokens => {
                return incomplete("ran out of output tokens before finishing");
            }
            other => {
                return ToolOutput::error(format!(
                    "Error: agent `{agent}` did not finish ({other:?})"
                ));
            }
        }
        if text.trim().is_empty() {
            return ToolOutput::new(format!("(agent `{agent}` returned no text)"));
        }
        ToolOutput::new(text)
    }

    /// The same tool with the wrapped agent's iteration limit lowered to `max` (at least 1).
    /// Delegation uses it to hand a specialist only the turns the run tree granted.
    pub(super) fn with_max_iterations(&self, max: usize) -> Self {
        let max = max.max(1);
        if max >= self.config.max_iterations {
            return self.clone();
        }
        let mut config = (*self.config).clone();
        config.max_iterations = max;
        Self {
            config: Arc::new(config),
            ..self.clone()
        }
    }

    /// The wrapped agent's iteration limit.
    pub(super) fn max_iterations(&self) -> usize {
        self.config.max_iterations
    }

    /// Run the child and describe how it ended.
    /// How many turns the child already used before the pause this call is resuming.
    fn turns_before(ctx: &ToolContext) -> usize {
        let call = ctx.call_link().lock();
        let saved = call.saved.as_ref();
        saved.map_or(0, |s| {
            s["pause"]["iterations"].as_u64().unwrap_or(0) as usize
        })
    }

    /// The turns to ask the delegation tree for. A resumed child always gets at least one, so
    /// the calls it was waiting on can still run.
    pub(super) fn turns_wanted(&self, ctx: &ToolContext) -> usize {
        // A resumed child asks for what its first grant left, not its configured limit.
        let limit =
            Self::limit_before(ctx).map_or(self.max_iterations(), |l| l.min(self.max_iterations()));
        limit.saturating_sub(Self::turns_before(ctx)).max(1)
    }

    /// The iteration limit the child had when it paused, if this call is resuming.
    fn limit_before(ctx: &ToolContext) -> Option<usize> {
        let call = ctx.call_link().lock();
        let saved = call.saved.as_ref()?;
        saved["pause"]["limit"].as_u64().map(|l| l as usize)
    }

    /// This tool limited to `granted` more turns.
    pub(super) fn granted(&self, ctx: &ToolContext, granted: usize) -> Self {
        self.with_max_iterations(Self::turns_before(ctx).saturating_add(granted))
    }

    /// Start the child, or resume it when this call is resuming after a pause inside it.
    fn start(&self, ctx: &ToolContext, task: String) -> Result<(Context, Start), String> {
        let call = ctx.call_link().lock();
        let Some(saved) = &call.saved else {
            let inherited = ctx
                .parent_history()
                .map(|parent| self.history.inherit(parent, ctx.metadata()))
                .unwrap_or_default();
            return Ok((Context::with_messages(inherited), Start::Task(task)));
        };
        let mut context: Context =
            serde_json::from_value(saved.clone()).map_err(|e| e.to_string())?;
        // The call's answers are keyed by the child's question ids.
        let ids: Vec<String> = context
            .pause
            .iter()
            .flat_map(|p| p.interrupts().map(|i| i.id.clone()))
            .collect();
        let answers = ids
            .into_iter()
            .filter_map(|id| call.answers.get(&id).map(|a| (id, a.clone())));
        let start = answered(&mut context, answers).map_err(|e| e.to_string())?;
        Ok((context, start))
    }

    /// Pass the child's questions up to the parent run and keep the child for the resume.
    fn suspend(&self, ctx: &ToolContext, response: &AgentResponse) -> ToolOutput {
        let saved = match serde_json::to_value(&response.context) {
            Ok(saved) => saved,
            Err(error) => {
                return ToolOutput::error(format!(
                    "Error: agent `{}` could not be paused: {error}",
                    self.agent()
                ));
            }
        };
        let mut call = ctx.call_link().lock();
        call.keep = Some(saved);
        call.raised
            .extend(response.interrupts().map(|interrupt| Raised {
                name: interrupt.id.clone(),
                reason: interrupt.reason.clone(),
                call: Some(interrupt.call.clone()),
                agent: Some(interrupt.agent.clone()),
                shown: Some(interrupt.name.clone()),
            }));
        ToolOutput::error(format!("Error: agent `{}` is paused", self.agent()))
    }

    async fn run_child(
        &self,
        args: Value,
        ctx: &ToolContext,
        reservation: Option<Reservation>,
    ) -> ToolOutput {
        let task = match serde_json::from_value::<TaskArgs>(args) {
            Ok(args) if !args.task.trim().is_empty() => args.task,
            Ok(_) => return ToolOutput::error("Error: `task` must not be empty"),
            Err(error) => return ToolOutput::error(format!("Error: invalid arguments: {error}")),
        };
        self.run_task(task, ctx, reservation).await
    }

    /// Run `task` as a child of the call. The child run takes over `reservation` (its turns
    /// in the run tree; a new tree when `None`) and settles it when it truly ends.
    pub(super) async fn run_task(
        &self,
        task: String,
        ctx: &ToolContext,
        reservation: Option<Reservation>,
    ) -> ToolOutput {
        let (context, start) = match self.start(ctx, task) {
            Ok(start) => start,
            Err(problem) => {
                return ToolOutput::error(format!(
                    "Error: agent `{}` could not be resumed: {problem}",
                    self.agent()
                ));
            }
        };
        #[cfg(feature = "orchestration")]
        let context = if let (Start::Task(_), Some((policy, name)), Some(parent)) =
            (&start, &self.transfer, ctx.parent_history())
        {
            let mut downgrades = 0;
            let messages = policy.transfer(
                &parent.transfer_messages,
                &self.config.tools.snapshot(),
                &[name, super::transfer::HANDOFF_TOOL],
                |_| downgrades += 1,
            );
            for _ in 0..downgrades {
                ctx.report_progress(serde_json::json!({"event": "history_transfer_downgraded"}))
                    .await;
            }
            Context::with_messages(messages)
        } else {
            context
        };
        let parent = match (ctx.run_id(), ctx.turn(), ctx.position()) {
            (Some(run_id), Some(turn), Some(position)) => Some(ParentRef::new(
                run_id,
                ctx.agent_name(),
                turn,
                ctx.call_id.clone(),
                position,
            )),
            _ => None,
        };
        // The child run records its model usage, and its own children's, straight into the
        // call's usage sink (and so up every ancestor) as it is received.
        let mut guard = IncompleteOnDrop {
            ctx,
            completed: false,
        };
        let mut stream = spawn_child(
            self.config.clone(),
            context,
            start,
            ctx.cancellation.child_token(),
            parent,
            Some(ctx.usage_sink()),
            reservation,
        );
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::HookFailed(error) => {
                    ctx.report_usage_incomplete();
                    let output = ToolOutput::error(format!(
                        "Error: agent `{}` failed: {error}",
                        self.agent()
                    ));
                    return output;
                }
                AgentEvent::Done(response) => {
                    guard.completed = true;
                    return match response.finish_reason {
                        FinishReason::Interrupt => self.suspend(ctx, &response),
                        _ => self.output(&response),
                    };
                }
                _ => {}
            }
        }
        ctx.report_usage_incomplete();
        ToolOutput::error(format!(
            "Error: agent `{}` ended without a result",
            self.agent()
        ))
    }
}

#[async_trait]
impl Tool for AgentTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> Value {
        let mut schema = schema_for::<TaskArgs>();
        if self.wants_history() {
            schema["properties"]["task"]["description"] = TASK_WITH_HISTORY.into();
        }
        schema
    }

    fn wants_history(&self) -> bool {
        #[cfg(feature = "orchestration")]
        if self.transfer.is_some() {
            return true;
        }
        !self.history.is_none()
    }

    fn result_cap(&self) -> Option<usize> {
        Some(self.max_result_chars)
    }

    fn delegation_limits(&self) -> Option<(usize, usize)> {
        let tools = self.config.tools.snapshot();
        // An agent can hold itself as a tool, directly or through others: look at each tool
        // list once on the way down.
        let _entered = Visit::enter(Arc::as_ptr(&tools) as usize)?;
        tools.delegation_limits()
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        // Inside a delegation tree, an agent-as-tool hop is a level and spends turns like
        // any other child, so wrapping a delegate in an `AgentTool` cannot get around the
        // limits. Elsewhere it runs under its own iteration limit.
        let (tool, reservation) = match ctx.tree() {
            Some(tree) => match tree.open_hop(self.turns_wanted(ctx)) {
                Ok(reservation) => (self.granted(ctx, reservation.granted()), Some(reservation)),
                Err(refusal) => return Ok(refused(refusal)),
            },
            None => (self.clone(), None),
        };
        let mut output = tool.run_child(args, ctx, reservation).await;
        // The bound applies to every result, error text included.
        output.content = cap_chars(&output.content, self.max_result_chars);
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cap_is_a_hard_ceiling_that_includes_the_note() {
        assert_eq!(cap_chars("abc", 3), "abc");
        let long = "x".repeat(500);
        for max in [1, 5, 40, 41, 60, 499] {
            let out = cap_chars(&long, max);
            assert!(out.chars().count() <= max, "max {max}: {out}");
        }
        let out = cap_chars(&long, 100);
        assert!(out.contains("more characters omitted"), "{out}");
    }

    #[test]
    fn cap_cuts_on_a_char_boundary() {
        let out = cap_chars(&"তাঁতি".repeat(40), 80);
        assert!(out.chars().count() <= 80);
        assert!(out.starts_with("তাঁতি"));
    }
}
