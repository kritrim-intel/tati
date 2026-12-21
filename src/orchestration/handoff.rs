use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Value, json};
use thiserror::Error;

use super::HistoryTransfer;
use crate::agent::{Agent, AgentBuildError, AgentEvent, submission_tool};
use crate::message::Message;
use crate::model::{ChatModel, ChatRequest, FinishReason};
use crate::runtime::Context;
use crate::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolSet, ToolSetError};
use crate::workflow::{
    Step, StepContext, StepError, StepSchemas, TypedWorkflow, Workflow, WorkflowBuildError,
    WorkflowBuilder, decode_submission,
};

use crate::agent::transfer::HANDOFF_TOOL as TRANSFER;

/// How to obtain the final answer after routing finishes.
#[derive(Clone, Default)]
pub enum FinalResponder {
    /// Return the last specialist's text or, for a typed team, its submission.
    #[default]
    LastAgent,
    /// Return the most recent text produced by this registered agent unchanged.
    Forward {
        /// The registry key of the agent whose text to return.
        from: String,
    },
    /// Make one tool-free model request with the task and specialist answers.
    Synthesize {
        /// Model for the final request.
        model: Arc<dyn ChatModel>,
        /// Instructions for the synthesis.
        instructions: String,
    },
}

/// A handoff configuration or routing failure.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HandoffError {
    /// The registry does not contain this agent key.
    #[error("unknown handoff target `{0}`")]
    UnknownTarget(String),
    /// The selected agent never produced text in this run.
    #[error("no answer from `{0}` to forward")]
    MissingAnswer(String),
    /// Typed teams require the last specialist to respond.
    #[error("typed handoffs require FinalResponder::LastAgent")]
    TypedResponder,
    /// A specialist already has a standalone submit tool configured.
    #[error("specialist `{0}` already has a submit tool")]
    ExistingSubmission(String),
    /// The shared submission tool cannot be built.
    #[error(transparent)]
    Submission(#[from] AgentBuildError),
    /// A specialist's tool set cannot accept the team tools.
    #[error("cannot register handoff tools for `{agent}`: {source}")]
    TeamTools {
        /// The registry key of the specialist.
        agent: String,
        /// The tool set rejected the registration.
        source: ToolSetError,
    },
    /// The workflow rejected the resulting graph.
    #[error(transparent)]
    Workflow(#[from] WorkflowBuildError),
}

/// A registry of agents used to construct an ordinary checkpointable workflow.
///
/// Workflow input is a JSON string containing the initial task. Use a new workflow version
/// when changing registry bindings or policies. Each completed hop is a workflow node.
pub struct HandoffTeam {
    agents: BTreeMap<String, Arc<Agent>>,
    entry: String,
    max_handoffs: usize,
    transfer: HistoryTransfer,
    responder: FinalResponder,
    submit: Option<Arc<dyn Tool>>,
}

impl HandoffTeam {
    /// Create a team. Zero permits the entry agent to answer but disallows transfer.
    pub fn new(
        agents: BTreeMap<String, Arc<Agent>>,
        entry: impl Into<String>,
        max_handoffs: usize,
    ) -> Self {
        Self {
            agents,
            entry: entry.into(),
            max_handoffs,
            transfer: HistoryTransfer::default(),
            responder: FinalResponder::default(),
            submit: None,
        }
    }

    /// Set how complete tool exchanges cross specialist boundaries.
    #[must_use]
    pub fn history(mut self, transfer: HistoryTransfer) -> Self {
        self.transfer = transfer;
        self
    }

    /// Select how the workflow returns the answer.
    #[must_use]
    pub fn final_responder(mut self, responder: FinalResponder) -> Self {
        self.responder = responder;
        self
    }

    /// Append the handoff nodes to a workflow builder and validate the graph.
    pub fn build(self, builder: WorkflowBuilder) -> Result<Workflow, HandoffError> {
        self.resolve(&self.entry)?;
        if let FinalResponder::Forward { from } = &self.responder {
            self.resolve(from)?;
        }
        let team = Arc::new(self);
        let builder = team.append_hops(builder);
        Ok(builder.step(Respond(team)).build()?)
    }

    /// Build a checkpointable runner that returns the last specialist's submitted value.
    ///
    /// The team installs one shared submit tool on every specialist for each hop.
    /// Use agents without a standalone submit tool and choose a tool name that is
    /// free on every specialist. Only [`FinalResponder::LastAgent`] supports typed output.
    /// The derived output schema is part of checkpoint compatibility. Change the
    /// workflow version when the registry, submit name, or transfer policy changes.
    pub fn build_typed<O: JsonSchema + DeserializeOwned + Serialize + 'static>(
        mut self,
        builder: WorkflowBuilder,
        submit_name: &str,
    ) -> Result<TypedWorkflow<String, O>, HandoffError> {
        self.resolve(&self.entry)?;
        if !matches!(self.responder, FinalResponder::LastAgent) {
            return Err(HandoffError::TypedResponder);
        }
        let submit = submission_tool::<O>(submit_name)?;
        let schemas = StepSchemas::new().output(submit.parameters());
        self.submit = Some(submit);
        for (name, agent) in &self.agents {
            if agent.has_submission() {
                return Err(HandoffError::ExistingSubmission(name.clone()));
            }
            for terminal in [TRANSFER, submit_name] {
                if agent.backgrounds_tool(terminal) {
                    return Err(AgentBuildError::BackgroundStopTool(terminal.to_owned()).into());
                }
            }
            let mut tools = (*agent.tools().snapshot()).clone();
            self.register_tools(&mut tools)
                .map_err(|source| HandoffError::TeamTools {
                    agent: name.clone(),
                    source,
                })?;
        }
        let workflow = Arc::new(self)
            .append_hops(builder)
            .step_checked(RespondTyped, schemas)
            .build()?;
        Ok(TypedWorkflow::from_workflow(workflow))
    }

    fn register_tools(&self, tools: &mut ToolSet) -> Result<(), ToolSetError> {
        tools.add(TransferTool(self.agents.keys().cloned().collect()))?;
        if let Some(submit) = &self.submit {
            tools.add_shared(submit.clone())?;
        }
        Ok(())
    }

    fn append_hops(self: &Arc<Self>, mut builder: WorkflowBuilder) -> WorkflowBuilder {
        for index in 0..=self.max_handoffs {
            builder = builder.step(Hop {
                name: format!("handoff-{index}"),
                team: self.clone(),
                index,
            });
        }
        builder
    }

    fn resolve(&self, target: &str) -> Result<&Agent, HandoffError> {
        self.agents
            .get(target)
            .map(Arc::as_ref)
            .ok_or_else(|| HandoffError::UnknownTarget(target.to_owned()))
    }
}

#[derive(Deserialize, Serialize)]
struct Transfer {
    target: String,
    reason: String,
}

struct TransferTool(Vec<String>);

#[async_trait]
impl Tool for TransferTool {
    fn name(&self) -> &str {
        TRANSFER
    }

    fn description(&self) -> &str {
        "Pass control to another specialist. Include a task or reason for the recipient."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "target": {"type": "string", "enum": self.0},
                "reason": {"type": "string"}
            },
            "required": ["target", "reason"],
            "additionalProperties": false
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let transfer: Transfer = serde_json::from_value(args).map_err(ToolError::from)?;
        if !self.0.contains(&transfer.target) {
            return Ok(ToolOutput::error(
                HandoffError::UnknownTarget(transfer.target).to_string(),
            ));
        }
        ctx.stop_run();
        Ok(ToolOutput::new(
            serde_json::to_string(&transfer).map_err(ToolError::from)?,
        ))
    }
}

#[derive(Serialize, Deserialize)]
struct HandoffState {
    original_task: String,
    next: Option<Transfer>,
    history: Vec<Message>,
    answers: BTreeMap<String, String>,
    last: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    submitted: Option<Value>,
}

struct Hop {
    name: String,
    team: Arc<HandoffTeam>,
    index: usize,
}

#[async_trait]
impl Step for Hop {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        let mut state = if self.index == 0 {
            let task: String = decode(input)?;
            HandoffState {
                original_task: task.clone(),
                next: Some(Transfer {
                    target: self.team.entry.clone(),
                    reason: task,
                }),
                history: Vec::new(),
                answers: BTreeMap::new(),
                last: String::new(),
                submitted: None,
            }
        } else {
            decode(input)?
        };
        let Some(next) = state.next.take() else {
            return encode(state);
        };
        let agent = self.team.resolve(&next.target).map_err(failed)?;
        let mut tools = (*agent.tools().snapshot()).clone();
        let mut private = vec![TRANSFER];
        if let Some(submit) = &self.team.submit {
            private.push(submit.name());
        }
        // Recheck stored history against the active tool set after a restart or live update.
        let history = if self.team.transfer == HistoryTransfer::Keep {
            HistoryTransfer::Keep.transfer(&state.history, &tools, &private, |event| {
                ctx.emit(crate::workflow::WorkflowEventKind::HistoryTransfer(event));
            })
        } else {
            std::mem::take(&mut state.history)
        };
        self.team.register_tools(&mut tools).map_err(failed)?;
        let agent = agent.scoped_tools(tools, TRANSFER, self.team.submit.clone());
        let mut stream = agent.run_stream_metered(
            next.reason,
            Context::with_messages(history),
            ctx.cancel().clone(),
            ctx.meter.clone(),
        );
        let response = loop {
            let event = tokio::select! {
                biased;
                () = ctx.cancel().cancelled() => return Err(StepError::Cancelled),
                event = stream.next() => event,
            };
            match event {
                Some(AgentEvent::Done(response)) => break response,
                Some(AgentEvent::HookFailed(error)) => return Err(StepError::Hook(error)),
                Some(event) => ctx.emit_agent(event),
                None => return Err(failed("specialist ended without a response")),
            }
        };
        if self.team.submit.is_some()
            && !matches!(&response.message, Some(Message::Tool { tool_name, is_error: false, .. })
                if tool_name == TRANSFER && response.finish_reason == FinishReason::EndTurn)
        {
            state.submitted = Some(decode_submission(&response)?);
            state.last = next.target;
            state.history.clear();
            return encode(state);
        }
        match response.finish_reason {
            FinishReason::EndTurn => {}
            FinishReason::Cancelled => return Err(StepError::Cancelled),
            _ => {
                return Err(match response.error {
                    Some(error) => StepError::Model(error),
                    None => StepError::Incomplete(response.finish_reason),
                });
            }
        }
        let transfer = match &response.message {
            Some(Message::Tool {
                tool_name, content, ..
            }) if tool_name == TRANSFER => {
                Some(serde_json::from_str::<Transfer>(content).map_err(failed)?)
            }
            _ => None,
        };
        let answer = if transfer.is_some() {
            response
                .context
                .messages
                .iter()
                .rev()
                .find_map(|message| match message {
                    Message::Assistant {
                        content,
                        tool_calls,
                        ..
                    } if tool_calls.iter().any(|call| call.name == TRANSFER) => {
                        Some(content.clone())
                    }
                    _ => None,
                })
                .unwrap_or_default()
        } else {
            response.output_text().into_owned()
        };
        state.history.clear();
        if let Some(transfer) = &transfer {
            let recipient = self.team.resolve(&transfer.target).map_err(failed)?;
            if self.index == self.team.max_handoffs {
                return Err(StepError::HandoffLimit);
            }
            state.history = self.team.transfer.transfer(
                &response
                    .context
                    .transfer_messages(response.context.messages.len()),
                &recipient.tools().snapshot(),
                &private,
                |event| ctx.emit(crate::workflow::WorkflowEventKind::HistoryTransfer(event)),
            );
        }
        if transfer.is_none() || !answer.trim().is_empty() {
            state.answers.insert(next.target.clone(), answer);
        }
        state.last = next.target;
        state.next = transfer;
        encode(state)
    }
}

struct RespondTyped;

#[async_trait]
impl Step for RespondTyped {
    fn name(&self) -> &str {
        "handoff-submission"
    }

    async fn run(&self, input: Value, _: &StepContext) -> Result<Value, StepError> {
        decode::<HandoffState>(input)?
            .submitted
            .ok_or(StepError::Output(
                crate::output::OutputError::MissingSubmission,
            ))
    }
}

struct Respond(Arc<HandoffTeam>);

#[async_trait]
impl Step for Respond {
    fn name(&self) -> &str {
        "handoff-response"
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        let state: HandoffState = decode(input)?;
        let from = match &self.0.responder {
            FinalResponder::LastAgent => &state.last,
            FinalResponder::Forward { from } => from,
            FinalResponder::Synthesize {
                model,
                instructions,
            } => {
                if ctx.meter.exhausted() {
                    return Err(StepError::Incomplete(FinishReason::TokenLimit));
                }
                let evidence = json!({
                    "task": state.original_task,
                    "answers": state.answers,
                    "last_agent": state.last,
                })
                .to_string();
                let request =
                    ChatRequest::new(vec![Message::system(instructions), Message::user(evidence)]);
                let reply = tokio::select! {
                    biased;
                    () = ctx.cancel().cancelled() => return Err(StepError::Cancelled),
                    reply = model.chat(request) => reply.map_err(StepError::Model)?,
                };
                ctx.meter.add(reply.usage);
                if reply.finish_reason != FinishReason::EndTurn
                    || !reply.message.tool_calls().is_empty()
                {
                    return Err(StepError::Incomplete(reply.finish_reason));
                }
                return Ok(Value::String(reply.message.content().to_owned()));
            }
        };
        state
            .answers
            .get(from)
            .cloned()
            .map(Value::String)
            .ok_or_else(|| failed(HandoffError::MissingAnswer(from.clone())))
    }
}

fn failed(error: impl std::fmt::Display) -> StepError {
    StepError::Failed(error.to_string())
}

fn encode(value: impl Serialize) -> Result<Value, StepError> {
    serde_json::to_value(value).map_err(failed)
}

fn decode<T: serde::de::DeserializeOwned>(value: Value) -> Result<T, StepError> {
    serde_json::from_value(value).map_err(failed)
}
