//! [`SubagentTool`]: one `subagent` tool that starts a fresh child agent for a task, with
//! instructions and tools the model picks from a pool the application chose.

use std::sync::Arc;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Value, json};
use thiserror::Error;

use super::HistoryInheritance;
use super::as_tool::refused;
use super::delegate::DelegateBudget;
use super::{Agent, DEFAULT_MAX_RESULT_CHARS};
use crate::model::ChatModel;
use crate::tool::{Tool, ToolContext, ToolError, ToolOutput, TreeLink, cap_chars};

/// The most characters of extra instructions the model may give a subagent.
const MAX_INSTRUCTION_CHARS: usize = 2_000;
/// What every subagent is told unless the application says otherwise.
const DEFAULT_INSTRUCTIONS: &str = "You are a subagent. Do the task you are given, using your tools if they help, and reply \
     with the result only.";
/// The most model turns one subagent may take, however large the budget.
const DEFAULT_SUBAGENT_TURNS: usize = 10;

/// Why [`SubagentToolBuilder::build`] refused a configuration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SubagentBuildError {
    /// The budget allows no depth or no turns.
    #[error("the budget needs a depth and a turn limit of at least 1")]
    ZeroLimit,
    /// The tool name is empty.
    #[error("the tool name must not be empty")]
    EmptyName,
    /// The pool does not make a valid agent, for example two tools share a name.
    #[error("the subagent's tools are not valid: {0}")]
    Pool(String),
}

#[derive(Deserialize)]
struct SubagentArgs {
    task: String,
    instructions: Option<String>,
    tools: Option<Vec<String>>,
}

/// Builder for [`SubagentTool`].
pub struct SubagentToolBuilder {
    budget: DelegateBudget,
    model: Arc<dyn ChatModel>,
    name: String,
    instructions: String,
    pool: Vec<Arc<dyn Tool>>,
    max_iterations: usize,
    max_result_chars: usize,
    history: HistoryInheritance,
}

impl SubagentToolBuilder {
    /// Add a tool the model may give a subagent. A subagent has only tools from this pool.
    #[must_use]
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        self.pool.push(Arc::new(tool));
        self
    }

    /// Add a shared tool to the pool.
    #[must_use]
    pub fn tool_shared(mut self, tool: Arc<dyn Tool>) -> Self {
        self.pool.push(tool);
        self
    }

    /// Instructions every subagent gets, before the ones the model adds. Replaces a short
    /// built-in default.
    #[must_use]
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = instructions.into();
        self
    }

    /// Most model turns for one subagent (default 10, at least 1). The run tree's budget can
    /// grant fewer.
    #[must_use]
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max.max(1);
        self
    }

    /// Name of the tool (default `subagent`).
    #[must_use]
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    /// How much of the caller's conversation the subagent starts with (default none). See
    /// [`HistoryInheritance`].
    #[must_use]
    pub fn history(mut self, history: HistoryInheritance) -> Self {
        self.history = history;
        self
    }

    /// Most characters of a subagent's answer handed to its parent (default
    /// [`DEFAULT_MAX_RESULT_CHARS`]).
    #[must_use]
    pub fn max_result_chars(mut self, max: usize) -> Self {
        self.max_result_chars = max.max(1);
        self
    }

    /// Check the configuration and build the tool.
    pub fn build(self) -> Result<SubagentTool, SubagentBuildError> {
        if self.budget.max_depth() == 0 || self.budget.max_turns() == 0 {
            return Err(SubagentBuildError::ZeroLimit);
        }
        if self.name.trim().is_empty() {
            return Err(SubagentBuildError::EmptyName);
        }
        let tool = SubagentTool {
            budget: self.budget,
            model: self.model,
            name: self.name,
            instructions: self.instructions,
            pool: self.pool,
            max_iterations: self.max_iterations,
            max_result_chars: self.max_result_chars,
            history: self.history,
        };
        // Building once now means a bad pool fails here, not in the middle of a run.
        tool.child(&None, None).map_err(SubagentBuildError::Pool)?;
        Ok(tool)
    }
}

/// One tool, `subagent`, that starts a new agent for a task. Create it with
/// [`SubagentTool::builder`].
///
/// The model gives a `task` and may add `instructions` and choose which of the pooled
/// `tools` the subagent gets (all of them by default). By default the subagent sees only
/// that, on a fresh context ([`history`](SubagentToolBuilder::history) adds some of the
/// conversation), and draws its turns and depth from the run tree like a
/// [`DelegateTool`](super::DelegateTool): it can never spend more than the tree holds. It
/// has no tools but the pool's, so it cannot start another subagent unless the pool holds
/// this tool. The model's instructions are untrusted input: keep powerful tools out of the
/// pool, or put them behind approval.
#[derive(Clone)]
pub struct SubagentTool {
    budget: DelegateBudget,
    model: Arc<dyn ChatModel>,
    name: String,
    instructions: String,
    pool: Vec<Arc<dyn Tool>>,
    max_iterations: usize,
    max_result_chars: usize,
    history: HistoryInheritance,
}

impl SubagentTool {
    /// Start a subagent tool that draws on `budget` and runs its agents on `model`.
    pub fn builder(budget: DelegateBudget, model: Arc<dyn ChatModel>) -> SubagentToolBuilder {
        SubagentToolBuilder {
            budget,
            model,
            name: "subagent".into(),
            instructions: DEFAULT_INSTRUCTIONS.into(),
            pool: Vec::new(),
            max_iterations: DEFAULT_SUBAGENT_TURNS,
            max_result_chars: DEFAULT_MAX_RESULT_CHARS,
            history: HistoryInheritance::None,
        }
    }

    fn pool_names(&self) -> Vec<&str> {
        self.pool.iter().map(|t| t.name()).collect()
    }

    /// The child agent for one call: `extra` instructions and the pooled tools named in
    /// `tools` (all when omitted, none when the list is empty).
    fn child(&self, extra: &Option<String>, tools: Option<&[String]>) -> Result<Agent, String> {
        let mut text = self.instructions.clone();
        if let Some(extra) = extra.as_deref().map(str::trim).filter(|e| !e.is_empty()) {
            if !text.is_empty() {
                text.push_str("\n\n");
            }
            text.push_str(extra);
        }
        let mut builder = Agent::builder("subagent", self.model.clone())
            .instructions(text)
            .max_iterations(self.max_iterations);
        for tool in &self.pool {
            if tools.is_none_or(|names| names.iter().any(|t| t == tool.name())) {
                builder = builder.tool_shared(tool.clone());
            }
        }
        builder.build().map_err(|e| e.to_string())
    }

    fn resolve(&self, args: &Value) -> Result<(SubagentArgs, Agent), String> {
        let args =
            SubagentArgs::deserialize(args).map_err(|e| format!("invalid arguments: {e}"))?;
        if args.task.trim().is_empty() {
            return Err("`task` must not be empty".into());
        }
        let extra = args
            .instructions
            .as_deref()
            .map_or(0, |i| i.chars().count());
        if extra > MAX_INSTRUCTION_CHARS {
            return Err(format!(
                "`instructions` has {extra} characters; the limit is {MAX_INSTRUCTION_CHARS}"
            ));
        }
        let wanted = args.tools.clone();
        if let Some(unknown) = wanted
            .iter()
            .flatten()
            .find(|name| !self.pool.iter().any(|t| t.name() == name.as_str()))
        {
            return Err(format!(
                "unknown tool `{unknown}`; choose from: {}",
                self.pool_names().join(", ")
            ));
        }
        let agent = self.child(&args.instructions, wanted.as_deref())?;
        Ok((args, agent))
    }

    async fn start(&self, args: Value, ctx: &ToolContext) -> ToolOutput {
        let (args, agent) = match self.resolve(&args) {
            Ok(resolved) => resolved,
            Err(problem) => return ToolOutput::error(format!("Error: {problem}")),
        };
        let tool = agent
            .as_tool(self.name.clone(), String::new())
            .history(self.history.clone());
        let link = ctx.tree().cloned().unwrap_or_else(TreeLink::root);
        let reservation = match link.reserve_child(tool.turns_wanted(ctx), self.budget.limits()) {
            Ok(reservation) => reservation,
            Err(refusal) => return refused(refusal),
        };
        let tool = tool.granted(ctx, reservation.granted());
        tool.run_task(args.task, ctx, Some(reservation)).await
    }
}

#[async_trait]
impl Tool for SubagentTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        if self.history.is_none() {
            "Start a new agent for one self-contained task and get its answer back. It sees only \
             what you give it: the task, and optionally extra instructions and a choice of tools. \
             Use it to keep a long side task out of your own conversation."
        } else {
            "Start a new agent for one self-contained task and get its answer back. It may see \
             earlier messages; give it the task, and optionally extra instructions and a choice \
             of tools. Use it to keep a long side task out of your own conversation."
        }
    }

    fn wants_history(&self) -> bool {
        !self.history.is_none()
    }

    fn parameters(&self) -> Value {
        let mut properties = json!({
            "task": {
                "type": "string",
                "description": "What the subagent should do, with everything it needs to know."
            },
            "instructions": {
                "type": "string",
                "maxLength": MAX_INSTRUCTION_CHARS,
                "description": "Optional guidance on how it should work or what role it plays."
            }
        });
        if !self.pool.is_empty() {
            properties["tools"] = json!({
                "type": "array",
                "items": {"type": "string", "enum": self.pool_names()},
                "uniqueItems": true,
                "description": "Which tools it gets. Leave out for all of them."
            });
        }
        json!({
            "type": "object",
            "properties": properties,
            "required": ["task"],
            "additionalProperties": false
        })
    }

    fn result_cap(&self) -> Option<usize> {
        Some(self.max_result_chars)
    }

    fn delegation_limits(&self) -> Option<(usize, usize)> {
        Some((self.budget.max_depth(), self.budget.max_turns()))
    }

    fn check_args(&self, args: &Value) -> Result<(), String> {
        self.resolve(args).map(drop)
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let mut output = self.start(args, ctx).await;
        output.content = cap_chars(&output.content, self.max_result_chars);
        Ok(output)
    }
}
