//! A paused run: the questions waiting for an answer and what is needed to carry on.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use thiserror::Error;

use crate::message::{Message, ToolCall, Usage};
use crate::tool::ToolOutput;

/// The version of the [`Pause`] record this build writes and resumes.
pub const PAUSE_VERSION: u32 = 2;

/// The result an unfinished call gets in a session whose answers were taken but whose run did
/// not finish.
pub(crate) const INTERRUPTED: &str =
    "Error: the answered call did not finish; it may or may not have run";

/// The result a call gets when its pause is abandoned.
const ABANDONED: &str = "Error: the call was waiting for an answer and was abandoned";

/// One question a paused run is waiting on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Interrupt {
    /// Give this back with the answer.
    pub id: String,
    /// What is asked, as named by whoever raised it. `approval` is the built-in question of a
    /// tool that always needs approval.
    pub name: String,
    /// What is asked, by the name the code that asked gave it. It equals `name` except for a
    /// question forwarded from a delegated agent, whose `name` is the child's question id.
    /// Dispatch on this one: `handoff_to_user` or `approval` match here at any depth.
    #[serde(default)]
    pub question: String,
    /// Details for whoever answers.
    pub reason: Value,
    /// The tool call the question is about, as it would run.
    pub call: ToolCall,
    /// The agent that made that call: a delegated agent when the pause came from inside one.
    pub agent: String,
}

/// Where one call of the paused batch stands.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(crate) struct PausedCall {
    /// This result acknowledges background work rather than delivering its output.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) background_started: bool,
    /// Set when the call is finished; it is never run again.
    pub result: Option<ToolOutput>,
    /// A finished call that ends the run once the batch is complete.
    #[serde(default)]
    pub stop: bool,
    /// The completed result came from the configured submit tool.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) submitted: bool,
    /// The call as the hooks left it. An approval holds only for exactly this.
    #[serde(default)]
    pub ran: Option<ToolCall>,
    #[serde(default)]
    pub waiting: Vec<Interrupt>,
    #[serde(default)]
    pub answers: Map<String, Value>,
    #[serde(default)]
    pub saved: Option<Value>,
    /// Which of the answers are to questions the tool itself asked.
    #[serde(default)]
    pub from_tool: Vec<String>,
    /// How many times a hook has had the call run again.
    #[serde(default)]
    pub attempt: usize,
    /// How many times the call has paused, so that each question gets an id of its own.
    #[serde(default)]
    pub asked: usize,
}

/// A run stopped in the middle of a tool batch. It lives in
/// [`Context::pause`](super::Context::pause), outside the history, and holds everything
/// `Agent::resume` needs, so it can be saved and resumed by another process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pause {
    pub(crate) version: u32,
    /// The reply whose calls are being run; it joins the history with their results.
    pub(crate) message: Message,
    pub(crate) calls: Vec<PausedCall>,
    pub(crate) task_index: usize,
    pub(crate) iterations: usize,
    /// The iteration limit the run had when it paused, so a resumed delegated child asks its
    /// tree for what its first grant left, not for its configured limit.
    #[serde(default)]
    pub(crate) limit: Option<usize>,
    pub(crate) repairs: usize,
    pub(crate) tool_retries: usize,
    /// Turns the run's delegation tree had used.
    pub(crate) tree_turns: usize,
    /// The tree's `(max_depth, max_turns)`, which a resumed root run keeps even if the tool
    /// that set them is gone.
    #[serde(default)]
    pub(crate) tree_limits: Option<(usize, usize)>,
    /// The pause is of a direct tool call, which ends without a model call.
    #[serde(default)]
    pub(crate) direct: bool,
    /// Tokens the run had spent, so a resume does not start its limits over.
    #[serde(default)]
    pub(crate) spent: Usage,
    /// Corrective turns already used for a checked output.
    #[serde(default)]
    pub(crate) output_repairs: usize,
    /// Background results that arrived while the run waited to pause. They join the history
    /// after the reply's results, when the run resumes.
    #[serde(default)]
    pub(crate) late: Vec<Message>,
}

impl Pause {
    /// The questions waiting for an answer, in call order.
    pub fn interrupts(&self) -> impl Iterator<Item = &Interrupt> {
        self.calls.iter().flat_map(|call| &call.waiting)
    }

    /// The reply whose tool calls are waiting.
    pub fn message(&self) -> &Message {
        &self.message
    }

    /// Record an answer for every waiting question, or say why the answers do not fit. Nothing
    /// changes on an error.
    pub(crate) fn answer(
        &mut self,
        answers: impl IntoIterator<Item = (String, Value)>,
    ) -> Result<(), ResumeError> {
        if self.version != PAUSE_VERSION {
            return Err(ResumeError::Version(self.version));
        }
        let mut given = Map::new();
        for (id, value) in answers {
            if !self.interrupts().any(|i| i.id == id) {
                return Err(ResumeError::Unknown(id));
            }
            if given.insert(id.clone(), value).is_some() {
                return Err(ResumeError::Duplicate(id));
            }
        }
        if let Some(open) = self.interrupts().find(|i| !given.contains_key(&i.id)) {
            return Err(ResumeError::Unanswered(open.id.clone()));
        }
        for call in &mut self.calls {
            for interrupt in std::mem::take(&mut call.waiting) {
                if let Some(value) = given.remove(&interrupt.id) {
                    call.answers.insert(interrupt.name, value);
                }
            }
        }
        Ok(())
    }

    /// Append the reply and results, giving up on the unfinished calls.
    pub(crate) fn abandon(self, context: &mut super::Context) {
        self.close(context, ABANDONED);
    }

    /// Append the reply and results, filling any unfinished slots with `why`.
    pub(crate) fn close(self, context: &mut super::Context, why: &str) {
        let calls = self.message.tool_calls().to_vec();
        context.messages.push(self.message);
        for (call, paused) in calls.into_iter().zip(self.calls) {
            let output = paused.result.unwrap_or_else(|| ToolOutput::error(why));
            let message = Message::Tool {
                call_id: call.id,
                tool_name: call.name,
                content: output.content,
                is_error: output.is_error,
                blocks: output.blocks,
            };
            if paused.background_started {
                context.push_internal_history(message);
            } else {
                context.messages.push(message);
            }
        }
    }
}

/// Why a run could not be resumed, or could not start.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ResumeError {
    /// A new task was given while the conversation is paused.
    #[error("the conversation is paused: resume it or abandon the pause")]
    Paused,
    /// There is nothing to resume.
    #[error("the conversation is not paused")]
    NotPaused,
    /// An answer names no waiting question: it is stale or mistyped.
    #[error("no question `{0}` is waiting")]
    Unknown(String),
    /// Two answers for one question.
    #[error("question `{0}` was answered twice")]
    Duplicate(String),
    /// A waiting question got no answer.
    #[error("question `{0}` has no answer")]
    Unanswered(String),
    /// The pause was written by a different version of tati.
    #[error("pause record version {0} is not supported")]
    Version(u32),
}
