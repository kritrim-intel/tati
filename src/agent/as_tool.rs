//! [`AgentTool`]: an agent exposed as a tool another agent can call.

use std::sync::Arc;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::Value;

use crate::model::FinishReason;
use crate::runtime::{AgentEvent, AgentResponse, Context, LoopConfig, ParentRef, spawn_child};
use crate::tool::{
    Refusal, Reservation, Tool, ToolContext, ToolError, ToolOutput, cap_chars, schema_for,
};

/// Default most characters of a delegated agent's answer handed back to the parent.
pub const DEFAULT_MAX_RESULT_CHARS: usize = 4_000;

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

/// The one argument of an agent tool.
#[derive(Debug, Deserialize, JsonSchema)]
struct TaskArgs {
    /// What the specialist agent should do, with everything it needs to know: it sees
    /// nothing else of the conversation.
    task: String,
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
}

impl AgentTool {
    pub(super) fn new(config: Arc<LoopConfig>, name: String, description: String) -> Self {
        Self {
            config,
            name,
            description,
            max_result_chars: DEFAULT_MAX_RESULT_CHARS,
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

    fn agent(&self) -> &str {
        &self.config.agent_name
    }

    /// The tool result for a finished child run, before the size bound.
    fn output(&self, response: &AgentResponse) -> ToolOutput {
        let agent = self.agent();
        let text = response.text();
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
        self.run_task(task, ctx, Context::new(), reservation).await
    }

    /// Run `task` as a child of the call. The child run takes over `reservation` (its turns
    /// in the run tree; a new tree when `None`) and settles it when it truly ends.
    pub(super) async fn run_task(
        &self,
        task: String,
        ctx: &ToolContext,
        context: Context,
        reservation: Option<Reservation>,
    ) -> ToolOutput {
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
        let mut stream = spawn_child(
            self.config.clone(),
            context,
            task,
            ctx.cancellation.child_token(),
            parent,
            Some(ctx.usage_sink()),
            reservation,
        );
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::HookFailed(error) => {
                    let output = ToolOutput::error(format!(
                        "Error: agent `{}` failed: {error}",
                        self.agent()
                    ));
                    return output;
                }
                AgentEvent::Done(response) => return self.output(&response),
                _ => {}
            }
        }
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
        schema_for::<TaskArgs>()
    }

    fn result_cap(&self) -> Option<usize> {
        Some(self.max_result_chars)
    }

    fn delegation_limits(&self) -> Option<(usize, usize)> {
        self.config.tools.delegation_limits()
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        // Inside a delegation tree, an agent-as-tool hop is a level and spends turns like
        // any other child, so wrapping a delegate in an `AgentTool` cannot get around the
        // limits. Elsewhere it runs under its own iteration limit.
        let (tool, reservation) = match ctx.tree() {
            Some(tree) => match tree.open_hop(self.max_iterations()) {
                Ok(reservation) => (
                    self.with_max_iterations(reservation.granted()),
                    Some(reservation),
                ),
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
