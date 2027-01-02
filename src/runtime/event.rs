//! Events the agent loop emits, and the response a run ends with.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::time::Duration;

use serde_json::Value;

use crate::error::ModelError;
use crate::message::{Message, ToolCall, Usage, result_text};
use crate::model::{FinishReason, StreamEvent};
use crate::tool::ToolOutput;

use super::{Context, HookError, Interrupt, Pause};

/// Something that happened during a run. Non-exhaustive: match with a wildcard arm.
///
/// Order within one iteration: `ModelCall`, any number of `Model` events,
/// `ModelResponse`, then for tool turns one `ToolCall` per call (request order) and one
/// `ToolResult` per call (completion order). `ToolSelected` and `BackgroundStarted` come
/// after a call starts and before its `ToolResult`. A call's `ToolProgress` events come before
/// its `ToolResult`; those of concurrent calls interleave. The last event of a run is `Done`,
/// or `HookFailed` when a hook failed.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AgentEvent {
    /// A model call is about to start (`iteration` counts from 1).
    ModelCall {
        /// Iteration number.
        iteration: usize,
    },
    /// A granular event of the streamed model reply.
    Model(StreamEvent),
    /// A batch of tool calls is done and the history is whole again: every call has its
    /// result. Sent only by an agent built with
    /// [`checkpoints`](crate::agent::AgentBuilder::checkpoints); a
    /// [`Session`](crate::session::Session) with
    /// [`SaveStrategy::AfterEachBatch`](crate::session::SaveStrategy::AfterEachBatch) saves it.
    Checkpoint(Box<Context>),
    /// The model reply is complete.
    ModelResponse {
        /// Iteration number.
        iteration: usize,
        /// The assistant message.
        message: Message,
        /// Usage of this call.
        usage: Usage,
        /// Why the model stopped.
        finish_reason: FinishReason,
    },
    /// A tool call is starting.
    ToolCall(ToolCall),
    /// The tool selected for a requested call after before-call hooks.
    ToolSelected {
        /// Requested call ID.
        call_id: String,
        /// Requested tool name.
        tool_name: String,
        /// Selected tool name.
        executed_tool: String,
    },
    /// A tool call started a background task; its ordinary result is an acknowledgement.
    BackgroundStarted {
        /// Original call ID.
        call_id: String,
        /// Original tool name.
        tool_name: String,
        /// Name of the tool actually started after hooks.
        executed_tool: String,
        /// Background task ID.
        task: String,
    },
    /// A running tool reported progress (see `ToolContext::report_progress`).
    ToolProgress {
        /// Id of the call that reported.
        call_id: String,
        /// Tool name.
        tool_name: String,
        /// Whatever the tool reported.
        data: Value,
    },
    /// A tool call finished (or was cancelled; then `output.is_error` is set).
    ToolResult {
        /// Id of the call this answers.
        call_id: String,
        /// Tool name.
        tool_name: String,
        /// What the model will see.
        output: ToolOutput,
    },
    /// The reply ended with no answer and no tool call, or thinking used the whole reply
    /// limit; it is dropped and the next model call asks again.
    EmptyReply {
        /// Iteration whose reply was empty.
        iteration: usize,
    },
    /// A malformed tool call was rejected before anything ran; the next model call is the
    /// corrective turn (see `ToolRepairPolicy`).
    ToolRepair {
        /// Iteration whose reply was rejected.
        iteration: usize,
        /// What was wrong, as told to the model.
        problem: String,
    },
    /// A final answer did not have the shape asked for with `output_checked`; the next model
    /// call is the corrective turn. Discard the rejected text if you have shown it.
    OutputRepair {
        /// Iteration whose reply was rejected.
        iteration: usize,
        /// What was wrong, as told to the model.
        problem: String,
    },
    /// The request view of the history was trimmed to the context budget before a model
    /// call (see `ContextPolicy`). Canonical history is untouched. Emitted after
    /// `ModelCall`, once per attempt that trimmed anything.
    ContextTrimmed {
        /// Iteration of the model call.
        iteration: usize,
        /// Messages left out of the request.
        dropped_messages: usize,
        /// Tool results shortened in the request.
        shortened_results: usize,
    },
    /// A model call ran out of memory and is tried once more in a smaller context window,
    /// which then holds for the rest of the run. Emitted after `ModelCall`.
    WindowShrunk {
        /// Iteration of the model call.
        iteration: usize,
        /// The window that did not fit, in tokens.
        from: u32,
        /// The window of the retry and of the later calls of this run.
        to: u32,
    },
    /// Old turns were summarised (see `ContextPolicy::with_summarizer`). Canonical history is
    /// untouched; requests now send the summary in place of those messages. Emitted before
    /// the model call it was made for.
    ContextSummarized {
        /// Iteration of the model call.
        iteration: usize,
        /// Messages the summary newly covers.
        summarised_messages: usize,
        /// Estimated tokens of the summary.
        summary_tokens: usize,
    },
    /// A summary could not be made; old turns are dropped as without a summarizer.
    ContextSummaryFailed {
        /// Iteration of the model call.
        iteration: usize,
        /// Why.
        error: ModelError,
    },
    /// The estimated size of the request about to be sent, for a gauge. Emitted before each
    /// model call when the agent has a `ContextPolicy`. It is an estimate; the server
    /// reports the real count with the reply.
    RequestSized {
        /// Iteration of the model call.
        iteration: usize,
        /// Estimated tokens of the whole request.
        estimated_tokens: usize,
        /// Tokens the budget allows a request.
        available: usize,
    },
    /// Recalling from the agent's memory failed. The run continues without recall.
    MemoryFailed(crate::memory::MemoryError),
    /// The model call failed; the run ends next.
    Error(ModelError),
    /// A hook failed and the run was stopped (see [`HookError`]). Last event of the run, in
    /// place of `Done`.
    HookFailed(HookError),
    /// The run is over. Always the last event, unless a hook failed.
    Done(Box<AgentResponse>),
}

/// What one run did: its model and tool calls. It covers this run only, not the runs a tool
/// delegated to; token usage is in [`AgentResponse::usage`].
///
/// A run resumed after an interrupt starts a new summary. Equality ignores the times.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct RunSummary {
    /// Model calls the loop made, including the ones after an empty reply, a tool repair or a
    /// context overflow. The attempts inside a `Retry` wrapper count as one.
    pub model_calls: usize,
    /// At least one contributing model call had missing token usage.
    pub usage_incomplete: bool,
    /// Time spent waiting for those calls.
    pub model_time: Duration,
    /// By tool name. Only calls that ran are counted, so not a denied or unknown one.
    pub tools: BTreeMap<String, ToolStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) submission_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) rejected_submission_at: Option<usize>,
}

impl PartialEq for RunSummary {
    fn eq(&self, other: &Self) -> bool {
        self.model_calls == other.model_calls
            && self.usage_incomplete == other.usage_incomplete
            && self.tools == other.tools
            && self.submission_call_id == other.submission_call_id
            && self.rejected_submission_at == other.rejected_submission_at
    }
}

/// The calls of one tool in a run. Equality ignores the time.
#[derive(Debug, Clone, Copy, Default, serde::Serialize, serde::Deserialize)]
#[non_exhaustive]
pub struct ToolStats {
    /// Times the tool ran.
    pub calls: usize,
    /// How many of those ended in an error result.
    pub errors: usize,
    /// Time they took, added up: concurrent calls overlap.
    pub time: Duration,
}

impl PartialEq for ToolStats {
    fn eq(&self, other: &Self) -> bool {
        self.calls == other.calls && self.errors == other.errors
    }
}

/// How a run ended.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentResponse {
    /// The updated context (history and usage), ready to reuse.
    pub context: Context,
    /// The final message: the last assistant message, the result of the `stop_at_tools` tool
    /// that ended the run, or the cancellation notice. `None` if the run produced none.
    pub message: Option<Message>,
    /// Why the run ended. A failed model call is `FinishReason::Error` with
    /// [`error`](AgentResponse::error) set. With a `ContextPolicy`, a request that cannot
    /// fit the context window ends with `FinishReason::ContextWindowExceeded` and the error
    /// set; a preflight failure does so before any request was sent.
    pub finish_reason: FinishReason,
    /// Usage of this run only (`context.usage` is the running total).
    pub usage: Usage,
    /// Number of agent loop iterations that started a model call. It is not a count of
    /// requests: a preflight failure counts one iteration with zero requests sent, and
    /// overflow recovery can send two or more requests within one iteration.
    pub iterations: usize,
    /// The model failure that ended the run, if any.
    pub error: Option<ModelError>,
    /// The model and tool calls of this run, and how long they took.
    pub summary: RunSummary,
}

impl AgentResponse {
    /// The questions the run is waiting on; empty unless `finish_reason` is `Interrupt`.
    pub fn interrupts(&self) -> impl Iterator<Item = &Interrupt> {
        self.context.pause.iter().flat_map(Pause::interrupts)
    }

    /// The final answer as text: [`text`](AgentResponse::text), or when that is empty the
    /// text of the message's blocks, as a stop tool returning only JSON leaves it.
    pub fn output_text(&self) -> Cow<'_, str> {
        match &self.message {
            Some(m) if m.content().is_empty() => Cow::Owned(result_text("", m.blocks(), |_| false)),
            _ => Cow::Borrowed(self.text()),
        }
    }

    /// Text of the final message, or `""` if there is none. A tool result that is only blocks
    /// has none: see [`output_text`](AgentResponse::output_text).
    pub fn text(&self) -> &str {
        self.message.as_ref().map_or("", Message::content)
    }

    /// Decode the result of the terminal tool registered with
    /// [`AgentBuilder::submit`](crate::agent::AgentBuilder::submit).
    ///
    /// An ordinary stop tool or a text response cannot be decoded as a submission.
    pub fn submitted<T: serde::de::DeserializeOwned>(
        &self,
    ) -> Result<T, crate::output::OutputError> {
        use crate::output::OutputError;

        if let Some(error) = &self.error {
            return Err(OutputError::Model(error.clone()));
        }
        match &self.finish_reason {
            FinishReason::EndTurn => {}
            FinishReason::MaxTokens => return Err(OutputError::Truncated),
            other => return Err(OutputError::Incomplete(other.clone())),
        }
        match &self.message {
            Some(Message::Tool {
                call_id,
                content,
                is_error: false,
                ..
            }) if self.summary.submission_call_id.as_ref() == Some(call_id) => {
                serde_json::from_str(content)
                    .map_err(|error| OutputError::Decode(error.to_string()))
            }
            _ => Err(OutputError::MissingSubmission),
        }
    }

    /// Validate and decode the final message into `T` under `constraint`.
    ///
    /// Fails with `OutputError::Model` when the run ended on a model error and
    /// `OutputError::Truncated` when it stopped at the token limit. Only a run that ended with
    /// `FinishReason::EndTurn` decodes; any other ending (cancelled, iteration limit) is
    /// `OutputError::Incomplete`, so a cancel message never passes as an answer.
    pub fn decode_output<T: serde::de::DeserializeOwned>(
        &self,
        constraint: &crate::output::OutputConstraint,
    ) -> Result<T, crate::output::OutputError> {
        if let Some(error) = &self.error {
            return Err(crate::output::OutputError::Model(error.clone()));
        }
        match &self.finish_reason {
            FinishReason::EndTurn => {}
            FinishReason::MaxTokens => return Err(crate::output::OutputError::Truncated),
            other => return Err(crate::output::OutputError::Incomplete(other.clone())),
        }
        constraint.decode(&self.output_text())
    }
}
