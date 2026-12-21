//! [`AgentBuilder`]: configuration validated up front.

use std::collections::HashSet;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::{Serialize, de::DeserializeOwned};
use serde_json::Value;
use thiserror::Error;

use super::{Agent, Plugin};
use crate::memory::{Memory, Recall, RecallPolicy};
use crate::model::{ChatModel, ModelMiddleware, ResponseFormat};
use crate::output::OutputConstraint;
use crate::runtime::{
    CancelPolicy, ContextPolicy, Hook, LoopConfig, RunLimits, ToolExecution, ToolRepairPolicy,
};
use crate::tool::{
    FunctionTool, LiveTools, Tool, ToolMiddleware, ToolOutput, ToolSet, ToolSetError, ToolSource,
};

/// Why [`AgentBuilder::build`] refused a configuration.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum AgentBuildError {
    /// The name is empty.
    #[error("agent name must not be empty")]
    EmptyName,
    /// No instructions were given.
    #[error("agent instructions must not be empty")]
    EmptyInstructions,
    /// `max_iterations` is zero.
    #[error("max_iterations must be at least 1")]
    ZeroIterations,
    /// A token limit is zero.
    #[error("token limits must be at least 1")]
    ZeroTokenLimit,
    /// Retained for compatibility; configurable context windows are no longer rejected here.
    #[error("context window of {window} tokens is below the {minimum}-token minimum")]
    ContextWindowTooSmall {
        /// The configured window.
        window: usize,
        /// The previous minimum, `ContextBudget::MIN_CONTEXT_WINDOW`.
        minimum: usize,
    },
    /// The context budget leaves no room for a request (reserve and overhead use the whole
    /// window).
    #[error("context budget leaves no tokens for the request")]
    EmptyContextBudget,
    /// The summary policy of the context policy cannot work with the budget.
    #[error("invalid summary policy: {0}")]
    InvalidSummaryPolicy(String),
    /// A plugin has no name, repeats the name of another, or adds a tool that cannot be added.
    #[error("plugin `{plugin}`: {reason}")]
    Plugin {
        /// The plugin's name (empty when it has none).
        plugin: String,
        /// What was wrong.
        reason: String,
    },
    /// A tool was rejected (duplicate or empty name).
    #[error(transparent)]
    Tool(#[from] ToolSetError),
    /// A recall limit (`max_entries` or `max_tokens`) is zero.
    #[error("recall max_entries and max_tokens must be at least 1")]
    ZeroRecallLimit,
    /// `stop_at_tools` names a tool that is not registered.
    #[error("stop_at_tools names unknown tool `{0}`")]
    UnknownStopTool(String),
    /// `background` names a tool that is not registered.
    #[error("background names unknown tool `{0}`")]
    UnknownBackgroundTool(String),
    /// A tool is both a `stop_at_tools` tool and a background tool: its acknowledgement
    /// would end the run before the tool ran.
    #[error("tool `{0}` cannot be both a stop tool and a background tool")]
    BackgroundStopTool(String),
    /// More than one terminal submit tool was configured.
    #[error("an agent can have only one submit tool")]
    MultipleSubmitTools,
    /// The submit type cannot be represented by object arguments.
    #[error("submit tool `{0}` must have an object parameter schema")]
    NonObjectSubmit(String),
    /// Background tools need `ToolExecution::Concurrent`: sequential execution runs one
    /// tool at a time, which a task that goes on would break.
    #[error("background tools cannot be combined with sequential tool execution")]
    BackgroundSequential,
}

impl From<AgentBuildError> for crate::Error {
    fn from(error: AgentBuildError) -> Self {
        crate::Error::Agent(error.to_string())
    }
}

const DEFAULT_MAX_TOOL_RETRIES: usize = 3;
const DEFAULT_OUTPUT_CORRECTION: &str = "Your answer was rejected: {problem}. \
    Reply again with only JSON in the required format.";

/// Builder for [`Agent`]. `build()` validates everything.
pub struct AgentBuilder {
    name: String,
    instructions: String,
    model: Arc<dyn ChatModel>,
    tools: ToolSet,
    tool_error: Option<ToolSetError>,
    max_iterations: usize,
    finalize_on_exhaustion: bool,
    stop_at_tools: Vec<String>,
    submit_tool: Option<Arc<dyn Tool>>,
    submit_error: Option<AgentBuildError>,
    output_correction: String,
    response_format: Option<ResponseFormat>,
    checked_output: Option<(OutputConstraint, usize)>,
    cancel_policy: CancelPolicy,
    tool_execution: ToolExecution,
    cancel_message: Option<String>,
    tool_repair: ToolRepairPolicy,
    context_policy: Option<ContextPolicy>,
    hooks: Vec<Arc<dyn Hook>>,
    tool_middleware: Vec<Arc<dyn ToolMiddleware>>,
    model_middleware: Vec<Arc<dyn ModelMiddleware>>,
    plugin_names: Vec<String>,
    plugin_instructions: Vec<String>,
    plugin_error: Option<AgentBuildError>,
    max_tool_retries: usize,
    empty_reply_retries: usize,
    recall: Option<Recall>,
    limits: RunLimits,
    checkpoints: bool,
    background: Option<crate::runtime::BackgroundPolicy>,
}

impl AgentBuilder {
    pub(super) fn new(name: impl Into<String>, model: Arc<dyn ChatModel>) -> Self {
        Self {
            name: name.into(),
            instructions: String::new(),
            model,
            tools: ToolSet::new(),
            tool_error: None,
            max_iterations: 10,
            finalize_on_exhaustion: false,
            stop_at_tools: Vec::new(),
            submit_tool: None,
            submit_error: None,
            output_correction: DEFAULT_OUTPUT_CORRECTION.into(),
            response_format: None,
            checked_output: None,
            cancel_policy: CancelPolicy::default(),
            tool_execution: ToolExecution::default(),
            cancel_message: None,
            tool_repair: ToolRepairPolicy::disabled(),
            context_policy: None,
            hooks: Vec::new(),
            tool_middleware: Vec::new(),
            model_middleware: Vec::new(),
            plugin_names: Vec::new(),
            plugin_instructions: Vec::new(),
            plugin_error: None,
            max_tool_retries: DEFAULT_MAX_TOOL_RETRIES,
            empty_reply_retries: 1,
            recall: None,
            limits: RunLimits::default(),
            checkpoints: false,
            background: None,
        }
    }

    /// Send an [`AgentEvent::Checkpoint`](crate::runtime::AgentEvent::Checkpoint) after each
    /// batch of tool calls, with a copy of the context. Off by default, because the copy
    /// costs; a session that saves after each batch needs it.
    pub fn checkpoints(mut self, on: bool) -> Self {
        self.checkpoints = on;
        self
    }

    /// Run the named tools in the background: a call returns an acknowledgement at once, the
    /// tool goes on, and its result is added to the history, as a `task_result` call and
    /// result, before a later model call. The run does not end while tasks run. See
    /// [`BackgroundPolicy`](crate::runtime::BackgroundPolicy). Build fails for a name that is
    /// not a registered tool.
    pub fn background(mut self, policy: crate::runtime::BackgroundPolicy) -> Self {
        self.background = Some(policy);
        self
    }

    /// The system prompt (required, non-empty).
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = instructions.into();
        self
    }

    /// Add a tool. A duplicate or empty name is reported by `build()`.
    pub fn tool(mut self, tool: impl Tool + 'static) -> Self {
        if let Err(e) = self.tools.add(tool) {
            self.tool_error.get_or_insert(e);
        }
        self
    }

    /// Add an already shared tool.
    pub fn tool_shared(mut self, tool: Arc<dyn Tool>) -> Self {
        if let Err(e) = self.tools.add_shared(tool) {
            self.tool_error.get_or_insert(e);
        }
        self
    }

    /// Add a tool the model sees by name and one line first. It loads the full schema with
    /// `load_tools` when it needs the tool. This saves the schema tokens of tools a run never
    /// uses; see the deferred loading guide.
    pub fn deferred_tool(mut self, tool: impl Tool + 'static) -> Self {
        if let Err(e) = self.tools.add_deferred(tool) {
            self.tool_error.get_or_insert(e);
        }
        self
    }

    /// Add a group of tools, all deferred (see [`deferred_tool`](Self::deferred_tool)).
    pub fn deferred_tools(mut self, source: &impl ToolSource) -> Self {
        for tool in source.tools() {
            if let Err(e) = self.tools.add_deferred_shared(tool) {
                self.tool_error.get_or_insert(e);
            }
        }
        self
    }

    /// Add a group of tools (see [`ToolSource`]).
    pub fn tools(mut self, source: &impl ToolSource) -> Self {
        for tool in source.tools() {
            self = self.tool_shared(tool);
        }
        self
    }

    /// Most model calls one run may make (default 10, must be at least 1).
    pub fn max_iterations(mut self, max: usize) -> Self {
        self.max_iterations = max;
        self
    }

    /// Most tokens one run may spend, delegated runs included (default: no limit). See
    /// [`RunLimits`].
    pub fn limits(mut self, limits: RunLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Reserve the last iteration for a tool-free answer, so a run that would run out of
    /// iterations ends with a message (finish reason `IterationLimit`). Needs
    /// `max_iterations >= 2` and at least one tool; otherwise it has no effect.
    pub fn finalize_on_exhaustion(mut self, on: bool) -> Self {
        self.finalize_on_exhaustion = on;
        self
    }

    /// End the run as soon as one of these tools succeeds in a tool batch. Each name must
    /// be a registered tool.
    pub fn stop_at_tools<S: Into<String>>(mut self, names: impl IntoIterator<Item = S>) -> Self {
        self.stop_at_tools = names.into_iter().map(Into::into).collect();
        self
    }

    /// Register a terminal tool whose object arguments describe the submitted Rust value.
    ///
    /// Arguments are validated as for any other tool. A submit tool is always a stop tool,
    /// even if [`stop_at_tools`](Self::stop_at_tools) is set later. Decode the result with
    /// [`AgentResponse::submitted`](crate::runtime::AgentResponse::submitted).
    /// Build fails if the name collides or the derived schema does not describe objects.
    pub fn submit<T: JsonSchema + DeserializeOwned + Serialize + 'static>(
        mut self,
        name: &str,
    ) -> Self {
        if self.submit_tool.is_some() {
            self.submit_error
                .get_or_insert(AgentBuildError::MultipleSubmitTools);
            return self;
        }
        let tool = match submission_tool::<T>(name) {
            Ok(tool) => tool,
            Err(error) => {
                self.submit_error.get_or_insert(error);
                return self;
            }
        };
        self.submit_tool = Some(tool.clone());
        self.tool_shared(tool)
    }

    /// Set the corrective user message sent by [`output_checked`](Self::output_checked).
    /// Every literal `{problem}` is replaced by the validation error text.
    #[must_use]
    pub fn output_correction(mut self, template: impl Into<String>) -> Self {
        self.output_correction = template.into();
        self
    }

    /// Required answer shape for every model call.
    pub fn response_format(mut self, format: ResponseFormat) -> Self {
        self.response_format = Some(format);
        self.checked_output = None;
        self
    }

    /// Constrain the final answer to this shape. Same as setting
    /// [`response_format`](Self::response_format) from the constraint; decode the result with
    /// [`AgentResponse::decode_output`](crate::runtime::AgentResponse::decode_output).
    /// The constraint applies to every model call of the run, so use it on agents without
    /// tools or with a model whose server allows tools and constraints together.
    pub fn output(self, constraint: OutputConstraint) -> Self {
        self.response_format(constraint.response_format())
    }

    /// Like [`output`](Self::output), and also check the final answer inside the run: a reply
    /// that does not decode is answered with what was wrong and asked for again, at most
    /// `retries` times. Each corrective turn uses an iteration. With none left the run ends
    /// with `FinishReason::Error` and `ModelError::InvalidOutput`.
    ///
    /// Only a completed answer is checked, so a run that ends another way (cancelled, a
    /// limit, a `stop_at_tools` result) may hold something else: decode with
    /// [`AgentResponse::decode_output`](crate::runtime::AgentResponse::decode_output). A
    /// blank answer is handled first, by [`empty_reply_retries`](Self::empty_reply_retries).
    pub fn output_checked(mut self, constraint: OutputConstraint, retries: usize) -> Self {
        self = self.output(constraint.clone());
        self.checked_output = Some((constraint, retries));
        self
    }

    /// Run the tool calls of one reply together (the default) or one at a time. Use
    /// [`ToolExecution::Sequential`] when tools change shared state and must not race.
    pub fn tool_execution(mut self, execution: ToolExecution) -> Self {
        self.tool_execution = execution;
        self
    }

    /// What cancellation does to a running tool batch (default: abort it).
    pub fn cancel_policy(mut self, policy: CancelPolicy) -> Self {
        self.cancel_policy = policy;
        self
    }

    /// A closing assistant message added to the history when a run is cancelled.
    pub fn cancel_message(mut self, message: impl Into<String>) -> Self {
        self.cancel_message = Some(message.into());
        self
    }

    /// Answer malformed tool calls with up to this many corrective model turns per run
    /// (default: none). See [`ToolRepairPolicy`].
    pub fn tool_repair(mut self, policy: ToolRepairPolicy) -> Self {
        self.tool_repair = policy;
        self
    }

    /// Most times one run asks again after a reply with no answer text and no tool call.
    /// Default 1; zero ends the run with `ModelError::EmptyReply` at once. When the empty reply
    /// held reasoning, the retry turns thinking off. Each retry uses an iteration.
    pub fn empty_reply_retries(mut self, max: usize) -> Self {
        self.empty_reply_retries = max;
        self
    }

    /// Most times hooks may have tool calls run again in one run, counted over all calls
    /// (see `HookOutcome::RetryTool`). Default 3; zero turns retries off.
    pub fn max_tool_retries(mut self, max: usize) -> Self {
        self.max_tool_retries = max;
        self
    }

    /// Trim every model request to a context budget, keeping the canonical history whole
    /// (default: send the whole history). See [`ContextPolicy`].
    pub fn context_policy(mut self, policy: ContextPolicy) -> Self {
        self.context_policy = Some(policy);
        self
    }

    /// Observe the run with a hook. Hooks run in the order they were added. See [`Hook`].
    pub fn hook(self, hook: impl Hook + 'static) -> Self {
        self.hook_shared(Arc::new(hook))
    }

    /// Wrap the execution of every tool call. The first one added is the outermost. See
    /// [`ToolMiddleware`] for where it sits among hooks and approval.
    pub fn tool_middleware(self, middleware: impl ToolMiddleware + 'static) -> Self {
        self.tool_middleware_shared(Arc::new(middleware))
    }

    /// Add already shared tool middleware.
    pub fn tool_middleware_shared(mut self, middleware: Arc<dyn ToolMiddleware>) -> Self {
        self.tool_middleware.push(middleware);
        self
    }

    /// Wrap every model call of the agent. The first one added is the outermost. See
    /// [`ModelMiddleware`] for where it sits among hooks and what it may do.
    pub fn model_middleware(self, middleware: impl ModelMiddleware + 'static) -> Self {
        self.model_middleware_shared(Arc::new(middleware))
    }

    /// Add already shared model middleware.
    pub fn model_middleware_shared(mut self, middleware: Arc<dyn ModelMiddleware>) -> Self {
        self.model_middleware.push(middleware);
        self
    }

    /// Add a [`Plugin`]: its tools, hooks, middleware and instructions. A problem with it is
    /// reported by `build()` and names the plugin.
    pub fn plugin(mut self, plugin: impl Plugin) -> Self {
        let name = plugin.name().to_owned();
        let mut fail = |reason: String| {
            self.plugin_error.get_or_insert(AgentBuildError::Plugin {
                plugin: name.clone(),
                reason,
            });
        };
        if name.trim().is_empty() {
            fail("the name must not be empty".into());
        } else if self.plugin_names.contains(&name) {
            fail("another plugin has this name".into());
        }
        // Add the tools to a copy and keep it only if all of them fit.
        let mut staged = self.tools.clone();
        let failure = plugin
            .tools()
            .into_iter()
            .find_map(|tool| staged.add_shared(tool).err());
        match failure {
            None => self.tools = staged,
            Some(error) => {
                self.plugin_error.get_or_insert(AgentBuildError::Plugin {
                    plugin: name.clone(),
                    reason: error.to_string(),
                });
            }
        }
        self.hooks.extend(plugin.hooks());
        self.tool_middleware.extend(plugin.tool_middleware());
        self.model_middleware.extend(plugin.model_middleware());
        if let Some(text) = plugin.instructions().filter(|t| !t.trim().is_empty()) {
            self.plugin_instructions.push(text);
        }
        self.plugin_names.push(name);
        self
    }

    /// Add an already shared hook.
    pub fn hook_shared(mut self, hook: Arc<dyn Hook>) -> Self {
        self.hooks.push(hook);
        self
    }

    /// Recall stored facts from `memory` into every model request of a run, as a delimited
    /// block of task data in the request only (never in the history). Opt-in; see
    /// [`RecallPolicy`] and the [`memory`](crate::memory) module.
    pub fn recall(mut self, memory: Arc<dyn Memory>, policy: RecallPolicy) -> Self {
        self.recall = Some(Recall { memory, policy });
        self
    }

    /// Validate and build the agent.
    pub fn build(self) -> Result<Agent, AgentBuildError> {
        if self.name.trim().is_empty() {
            return Err(AgentBuildError::EmptyName);
        }
        if self.instructions.trim().is_empty() {
            return Err(AgentBuildError::EmptyInstructions);
        }
        if self.max_iterations == 0 {
            return Err(AgentBuildError::ZeroIterations);
        }
        if self.limits.is_zero() {
            return Err(AgentBuildError::ZeroTokenLimit);
        }
        if let Some(policy) = &self.context_policy
            && policy.budget().available() == 0
        {
            return Err(AgentBuildError::EmptyContextBudget);
        }
        if let Some(policy) = &self.context_policy
            && let Some(summary) = policy.summary_policy()
            && let Some(problem) = summary.problem(policy.budget().available())
        {
            return Err(AgentBuildError::InvalidSummaryPolicy(problem));
        }
        if self
            .recall
            .as_ref()
            .is_some_and(|r| r.policy.max_entries() == 0 || r.policy.max_tokens() == 0)
        {
            return Err(AgentBuildError::ZeroRecallLimit);
        }
        if let Some(e) = self.tool_error {
            return Err(e.into());
        }
        if let Some(e) = self.plugin_error {
            return Err(e);
        }
        if let Some(error) = self.submit_error {
            return Err(error);
        }
        let tools = self.tools;
        // What plugins add to the system prompt comes after the agent's own instructions.
        let mut instructions = self.instructions;
        for text in self.plugin_instructions {
            instructions.push_str("\n\n");
            instructions.push_str(&text);
        }
        if let Some(unknown) = self.stop_at_tools.iter().find(|n| {
            // The loader is not registered; the set supplies it while a tool is deferred.
            !(tools.contains(n) || (tools.has_deferred() && n.as_str() == crate::tool::LOAD_TOOLS))
        }) {
            return Err(AgentBuildError::UnknownStopTool(unknown.clone()));
        }
        if let Some(policy) = &self.background
            && let Some(unknown) = policy.names().find(|n| !tools.contains(n))
        {
            return Err(AgentBuildError::UnknownBackgroundTool(unknown.clone()));
        }
        if let Some(policy) = &self.background {
            let mut stops = self
                .stop_at_tools
                .iter()
                .map(String::as_str)
                .chain(self.submit_tool.as_ref().map(|tool| tool.name()));
            if let Some(stop) = stops.find(|name| policy.contains(name)) {
                return Err(AgentBuildError::BackgroundStopTool(stop.to_owned()));
            }
            if self.tool_execution == crate::runtime::ToolExecution::Sequential {
                return Err(AgentBuildError::BackgroundSequential);
            }
        }
        #[cfg(feature = "otel")]
        crate::otel::init_from_env();
        let model = if self.model_middleware.is_empty() {
            self.model
        } else {
            Arc::new(crate::model::Wrapped::new(
                self.model,
                self.model_middleware,
            ))
        };
        Ok(Agent {
            name: self.name.clone(),
            config: Arc::new(LoopConfig {
                agent_name: self.name,
                instructions,
                model,
                tools: LiveTools::new(tools),
                max_iterations: self.max_iterations,
                finalize_on_exhaustion: self.finalize_on_exhaustion,
                #[cfg(feature = "orchestration")]
                preferred_stop_tool: None,
                stop_at_tools: self.stop_at_tools.into_iter().collect::<HashSet<_>>(),
                submit_tool: self.submit_tool,
                response_format: self.response_format,
                output_correction: self.output_correction,
                checked_output: self.checked_output,
                cancel_policy: self.cancel_policy,
                tool_execution: self.tool_execution,
                cancel_message: self.cancel_message,
                tool_repair: self.tool_repair,
                context_policy: self.context_policy,
                hooks: self.hooks,
                tool_middleware: self.tool_middleware,
                max_tool_retries: self.max_tool_retries,
                empty_reply_retries: self.empty_reply_retries,
                recall: self.recall,
                limits: self.limits,
                checkpoints: self.checkpoints,
                background: self.background,
            }),
        })
    }
}

pub(crate) fn submission_tool<T: JsonSchema + DeserializeOwned + Serialize + 'static>(
    name: &str,
) -> Result<Arc<dyn Tool>, AgentBuildError> {
    let tool = FunctionTool::new(name, "Submit the final result.", |value: T, ctx| {
        let result = serde_json::to_string(&value).map(|content| {
            ctx.call_link().lock().submission = Some(content.clone());
            ToolOutput::new(content)
        });
        std::future::ready(result.map_err(Into::into))
    });
    if !is_object_schema(&tool.parameters()) {
        return Err(AgentBuildError::NonObjectSubmit(name.to_owned()));
    }
    Ok(Arc::new(tool.with_object_parameters()))
}

/// An object can be described directly, or through schema combinators (e.g. tagged enums).
fn is_object_schema(schema: &Value) -> bool {
    schema["type"] == "object"
        || ["anyOf", "oneOf"].iter().any(|key| {
            schema[*key]
                .as_array()
                .is_some_and(|arms| !arms.is_empty() && arms.iter().all(is_object_schema))
        })
        || schema["allOf"]
            .as_array()
            .is_some_and(|arms| arms.iter().any(is_object_schema))
}
