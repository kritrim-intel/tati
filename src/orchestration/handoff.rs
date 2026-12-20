use std::{collections::BTreeMap, sync::Arc};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use thiserror::Error;

use super::HistoryTransfer;
use crate::agent::{Agent, AgentEvent};
use crate::message::Message;
use crate::model::{ChatModel, ChatRequest, FinishReason};
use crate::runtime::Context;
use crate::tool::{Tool, ToolContext, ToolError, ToolOutput};
use crate::workflow::{
    Step, StepContext, StepError, Workflow, WorkflowBuildError, WorkflowBuilder,
};

use crate::agent::transfer::HANDOFF_TOOL as TRANSFER;

/// How to obtain the final answer after routing finishes.
#[derive(Clone, Default)]
pub enum FinalResponder {
    /// Return the last specialist's text unchanged.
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
    pub fn build(self, mut builder: WorkflowBuilder) -> Result<Workflow, HandoffError> {
        self.resolve(&self.entry)?;
        if let FinalResponder::Forward { from } = &self.responder {
            self.resolve(from)?;
        }
        let team = Arc::new(self);
        for index in 0..=team.max_handoffs {
            builder = builder.step(Hop {
                name: format!("handoff-{index}"),
                team: team.clone(),
                index,
            });
        }
        Ok(builder.step(Respond(team)).build()?)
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
            }
        } else {
            decode(input)?
        };
        let Some(next) = state.next.take() else {
            return encode(state);
        };
        let agent = self.team.resolve(&next.target).map_err(failed)?;
        let mut tools = (*agent.tools().snapshot()).clone();
        // Recheck stored history against the active tool set after a restart or live update.
        let history = if self.team.transfer == HistoryTransfer::Keep {
            HistoryTransfer::Keep.transfer(&state.history, &tools, &[TRANSFER], |event| {
                ctx.emit(crate::workflow::WorkflowEventKind::HistoryTransfer(event));
            })
        } else {
            std::mem::take(&mut state.history)
        };
        tools
            .add(TransferTool(self.team.agents.keys().cloned().collect()))
            .map_err(failed)?;
        let agent = agent.scoped_tools(tools, TRANSFER);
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
                &[TRANSFER],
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
