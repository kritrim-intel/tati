//! [`DelegateTool`]: one `delegate` tool over a roster of preconfigured specialist agents,
//! with depth and model-turn limits shared by the whole run tree.

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use thiserror::Error;

use super::HistoryInheritance;
use super::as_tool::{AgentTool, refused};
use super::{Agent, DEFAULT_MAX_RESULT_CHARS};
use crate::tool::{Limits, Tool, ToolContext, ToolError, ToolOutput, TreeLink, cap_chars};

/// The depth and model-turn limits for one run tree: a template, not a counter.
///
/// Every root run that reaches a [`DelegateTool`] gets its own pool of turns made from these
/// limits, so a second `Agent::run` starts fresh and concurrent root runs never compete. The
/// limits of a tree are the ones of the first delegate tool called in it; give the delegate
/// tools of one agent team the same limits (cloning is the easy way).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegateBudget {
    max_depth: usize,
    max_turns: usize,
}

impl DelegateBudget {
    /// `max_depth` levels of delegation and `max_turns` model turns for the whole tree. Zero
    /// in either is refused by [`DelegateToolBuilder::build`].
    pub fn new(max_depth: usize, max_turns: usize) -> Self {
        Self {
            max_depth,
            max_turns,
        }
    }

    /// Most levels of delegation, agent-as-tool hops included: `1` lets the lead delegate
    /// but not its specialists.
    pub fn max_depth(&self) -> usize {
        self.max_depth
    }

    /// Most model turns the tree may spend, the lead's own turns included. The lead and each
    /// delegated run keep one turn for their own answer.
    pub fn max_turns(&self) -> usize {
        self.max_turns
    }

    pub(super) fn limits(&self) -> Limits {
        Limits {
            max_depth: self.max_depth,
            max_turns: self.max_turns,
        }
    }
}

/// Why [`DelegateToolBuilder::build`] refused a configuration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DelegateBuildError {
    /// No specialist was added.
    #[error("a delegate tool needs at least one specialist")]
    EmptyRoster,
    /// A role name is empty.
    #[error("role names must not be empty")]
    EmptyRole,
    /// Two specialists share a role name.
    #[error("role `{0}` is listed twice")]
    DuplicateRole(String),
    /// The budget allows no depth or no turns.
    #[error("the budget needs a depth and a turn limit of at least 1")]
    ZeroLimit,
    /// The tool name is empty.
    #[error("the tool name must not be empty")]
    EmptyName,
}

/// Arguments of one delegation.
#[derive(Debug, Deserialize)]
struct DelegateArgs {
    role: String,
    task: String,
}

/// One named specialist.
#[derive(Clone)]
struct Specialist {
    role: String,
    description: String,
    tool: AgentTool,
}

/// Builder for [`DelegateTool`].
pub struct DelegateToolBuilder {
    budget: DelegateBudget,
    name: String,
    specialists: Vec<(String, String, AgentTool)>,
    max_result_chars: usize,
}

impl DelegateToolBuilder {
    /// Add a specialist under `role`. The model picks it by that name; `description` tells
    /// it what the role is for. The specialist keeps its own model, instructions and tools,
    /// and runs on a fresh context for every call.
    #[must_use]
    pub fn specialist(
        mut self,
        role: impl Into<String>,
        description: impl Into<String>,
        agent: &Agent,
    ) -> Self {
        let role = role.into();
        let tool = agent.as_tool(role.clone(), String::new());
        self.specialists.push((role, description.into(), tool));
        self
    }

    /// Like [`specialist`](Self::specialist), starting it with some of the lead's
    /// conversation. See [`HistoryInheritance`].
    #[must_use]
    pub fn specialist_with_history(
        mut self,
        role: impl Into<String>,
        description: impl Into<String>,
        agent: &Agent,
        history: HistoryInheritance,
    ) -> Self {
        let role = role.into();
        let tool = agent.as_tool(role.clone(), String::new()).history(history);
        self.specialists.push((role, description.into(), tool));
        self
    }

    /// Add a specialist that opts into sanitized orchestration history transfer.
    #[cfg(feature = "orchestration")]
    #[must_use]
    pub fn specialist_with_transfer(
        mut self,
        role: impl Into<String>,
        description: impl Into<String>,
        agent: &Agent,
        policy: super::transfer::HistoryTransfer,
    ) -> Self {
        let role = role.into();
        let tool = agent
            .as_tool(role.clone(), String::new())
            .history_transfer(policy);
        self.specialists.push((role, description.into(), tool));
        self
    }

    /// Name of the tool (default `delegate`).
    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// Most characters of a specialist's answer handed to the lead (default
    /// [`DEFAULT_MAX_RESULT_CHARS`]).
    #[must_use]
    pub fn max_result_chars(mut self, max: usize) -> Self {
        self.max_result_chars = max.max(1);
        self
    }

    /// Validate the roster and build the tool.
    pub fn build(self) -> Result<DelegateTool, DelegateBuildError> {
        if self.budget.max_depth() == 0 || self.budget.max_turns() == 0 {
            return Err(DelegateBuildError::ZeroLimit);
        }
        if self.name.trim().is_empty() {
            return Err(DelegateBuildError::EmptyName);
        }
        if self.specialists.is_empty() {
            return Err(DelegateBuildError::EmptyRoster);
        }
        let mut roster: Vec<Specialist> = Vec::with_capacity(self.specialists.len());
        for (role, description, tool) in self.specialists {
            if role.trim().is_empty() {
                return Err(DelegateBuildError::EmptyRole);
            }
            if roster.iter().any(|s| s.role == role) {
                return Err(DelegateBuildError::DuplicateRole(role));
            }
            #[cfg(feature = "orchestration")]
            let tool = tool.with_transfer_exclusion(&self.name);
            roster.push(Specialist {
                role,
                description,
                tool,
            });
        }
        let lines: Vec<String> = roster
            .iter()
            .map(|s| format!("- {}: {}", s.role, s.description))
            .collect();
        let sees = if roster.iter().any(|s| s.tool.wants_history()) {
            "A specialist may see earlier messages, but include everything it needs."
        } else {
            "The specialist sees only the task, so include everything it needs."
        };
        let description = format!(
            "Hand a self-contained task to a specialist and get its answer back. {sees} Roles:\n{}",
            lines.join("\n")
        );
        Ok(DelegateTool {
            budget: self.budget,
            name: self.name,
            description,
            roster,
            max_result_chars: self.max_result_chars,
        })
    }
}

/// One tool, `delegate`, that hands a task to a named specialist agent. Create it with
/// [`DelegateTool::builder`].
#[derive(Clone)]
pub struct DelegateTool {
    budget: DelegateBudget,
    name: String,
    description: String,
    roster: Vec<Specialist>,
    max_result_chars: usize,
}

impl DelegateTool {
    /// Start a delegate tool that draws on `budget`.
    pub fn builder(budget: DelegateBudget) -> DelegateToolBuilder {
        DelegateToolBuilder {
            budget,
            name: "delegate".into(),
            specialists: Vec::new(),
            max_result_chars: DEFAULT_MAX_RESULT_CHARS,
        }
    }

    fn roles(&self) -> Vec<&str> {
        self.roster.iter().map(|s| s.role.as_str()).collect()
    }

    /// The specialist for a call's arguments, or what is wrong with them.
    fn resolve(&self, args: &Value) -> Result<(&Specialist, String), String> {
        let args =
            DelegateArgs::deserialize(args).map_err(|e| format!("invalid arguments: {e}"))?;
        let Some(specialist) = self.roster.iter().find(|s| s.role == args.role) else {
            return Err(format!(
                "unknown role `{}`; choose one of: {}",
                args.role,
                self.roles().join(", ")
            ));
        };
        if args.task.trim().is_empty() {
            return Err("`task` must not be empty".into());
        }
        Ok((specialist, args.task))
    }

    async fn delegate(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        let (specialist, task) = match self.resolve(&args) {
            Ok(resolved) => resolved,
            Err(problem) => return ToolOutput::error(format!("Error: {problem}")),
        };
        // A call made outside an agent run has no tree: it gets a fresh one.
        let link = ctx.tree().cloned().unwrap_or_else(TreeLink::root);
        // Reserve before the specialist starts, out of the caller's unspent turns: calls
        // running at the same time can never spend more than the tree holds. The guard hands
        // unused turns back once, however the call ends.
        let reservation =
            match link.reserve_child(specialist.tool.turns_wanted(ctx), self.budget.limits()) {
                Ok(reservation) => reservation,
                Err(refusal) => return refused(refusal),
            };
        let tool = specialist.tool.granted(ctx, reservation.granted());
        tool.run_task(task, ctx, Some(reservation)).await
    }
}

#[async_trait]
impl Tool for DelegateTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": self.roles(),
                    "description": "Which specialist should do the task."
                },
                "task": {
                    "type": "string",
                    "description": if self.wants_history() {
                        super::as_tool::TASK_WITH_HISTORY
                    } else {
                        "What the specialist should do, with everything it needs to know: it sees nothing else of the conversation."
                    }
                }
            },
            "required": ["role", "task"],
            "additionalProperties": false
        })
    }

    fn result_cap(&self) -> Option<usize> {
        Some(self.max_result_chars)
    }

    fn wants_history(&self) -> bool {
        self.roster.iter().any(|s| s.tool.wants_history())
    }

    fn delegation_limits(&self) -> Option<(usize, usize)> {
        Some((self.budget.max_depth(), self.budget.max_turns()))
    }

    fn check_args(&self, args: &Value) -> Result<(), String> {
        self.resolve(args).map(drop)
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let mut output = self.delegate(args, ctx).await;
        // Every result is bounded, early errors included.
        output.content = cap_chars(&output.content, self.max_result_chars);
        Ok(output)
    }
}
