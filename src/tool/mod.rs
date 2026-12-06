//! Tool layer: named capabilities an agent can call.
//!
//! A [`Tool`] has a name, a description and a JSON Schema for its arguments. A [`ToolSet`]
//! holds tools by exact name and runs calls safely: unknown tools, bad arguments and tool
//! failures all come back as an error [`ToolOutput`] the model can read and retry.

mod schema;
mod set;
mod tree;
mod usage;
mod validate;

use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

pub(crate) use schema::{normalize_output_schema, schema_for_output};
pub use schema::{normalize_schema, schema_for};
pub use set::{ToolSet, ToolSetError};
pub(crate) use tree::{Claim, Limits, Refusal, Reservation, TreeLink};
pub(crate) use usage::UsageSink;
pub use validate::{ValidationError, validate_args};

use crate::message::Usage;
use crate::model::ToolSpec;

/// Whether a call needs a human go-ahead before it runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Approval {
    /// Run without asking (the default).
    #[default]
    Never,
    /// Pause and ask first. The agent loop decides how; the hook exists from day one.
    Always,
}

/// What a tool returns to the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolOutput {
    /// Text the model sees.
    pub content: String,
    /// The call failed; the model should read `content` as an error and may retry.
    pub is_error: bool,
}

impl ToolOutput {
    /// A successful result.
    pub fn new(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
        }
    }

    /// A failed result shown to the model.
    pub fn error(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
        }
    }
}

/// The error a tool body returns, much like `anyhow::Error`.
///
/// Any [`std::error::Error`] converts into it with `?`. The model sees a failure as an error
/// output with the text `Error: <message>`. It does not implement `std::error::Error`
/// itself, which is what lets every error type convert into it.
pub struct ToolError(Box<dyn StdError + Send + Sync>);

#[derive(Debug)]
struct Message(String);

impl fmt::Display for Message {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl StdError for Message {}

impl ToolError {
    /// An error from a message.
    pub fn msg(message: impl fmt::Display) -> Self {
        Self(Box::new(Message(message.to_string())))
    }

    /// The error as the model sees it: `Error: <message>`.
    pub fn into_output(self) -> ToolOutput {
        ToolOutput::error(format!("Error: {self}"))
    }
}

impl<E: StdError + Send + Sync + 'static> From<E> for ToolError {
    fn from(error: E) -> Self {
        Self(Box::new(error))
    }
}

impl fmt::Display for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.0, f)
    }
}

impl fmt::Debug for ToolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.0, f)
    }
}

/// Per-call context handed to [`Tool::call`].
#[derive(Debug, Clone, Default)]
#[non_exhaustive]
pub struct ToolContext {
    /// Id of the model's tool call being served (empty outside an agent run).
    pub call_id: String,
    /// Cancelled when the run is abandoned; long tools should watch it.
    pub cancellation: CancellationToken,
    agent_name: String,
    metadata: Arc<Map<String, Value>>,
    run_id: Option<u64>,
    turn: Option<usize>,
    position: Option<usize>,
    usage: UsageSink,
    tree: Option<TreeLink>,
}

impl ToolContext {
    /// A context for one call.
    pub fn new(call_id: impl Into<String>, cancellation: CancellationToken) -> Self {
        Self {
            call_id: call_id.into(),
            cancellation,
            agent_name: String::new(),
            metadata: Arc::default(),
            run_id: None,
            turn: None,
            position: None,
            usage: UsageSink::default(),
            tree: None,
        }
    }

    /// Set the name of the agent running the call.
    #[must_use]
    pub fn with_agent_name(mut self, name: impl Into<String>) -> Self {
        self.agent_name = name.into();
        self
    }

    /// Set the run metadata the tool can read.
    #[must_use]
    pub fn with_metadata(mut self, metadata: Map<String, Value>) -> Self {
        self.metadata = Arc::new(metadata);
        self
    }

    pub(crate) fn with_shared_metadata(mut self, metadata: Arc<Map<String, Value>>) -> Self {
        self.metadata = metadata;
        self
    }

    /// Tell the tool which run and batch position it serves, and where to report usage.
    pub(crate) fn with_run(
        mut self,
        run_id: u64,
        turn: usize,
        position: usize,
        usage: UsageSink,
        tree: TreeLink,
    ) -> Self {
        self.run_id = Some(run_id);
        self.turn = Some(turn);
        self.position = Some(position);
        self.usage = usage;
        self.tree = Some(tree);
        self
    }

    /// The run tree this call belongs to (`None` outside an agent run).
    pub(crate) fn tree(&self) -> Option<&TreeLink> {
        self.tree.as_ref()
    }

    /// Id of the run serving this call (`None` outside an agent run).
    pub fn run_id(&self) -> Option<u64> {
        self.run_id
    }

    /// Model-call iteration whose reply holds this call (`None` outside an agent run).
    pub fn turn(&self) -> Option<usize> {
        self.turn
    }

    pub(crate) fn usage_sink(&self) -> UsageSink {
        self.usage.clone()
    }

    /// Index of this call in the model's tool batch (`None` outside an agent run). A
    /// provider call id can repeat; the run id, turn and this index together do not.
    pub fn position(&self) -> Option<usize> {
        self.position
    }

    /// Report model usage the tool spent on the run's behalf (for example a delegated
    /// agent's), so the run counts it in its own usage. Report each token once, as it is
    /// spent: the run adds every report, and a tool that is aborted keeps what it already
    /// reported. A no-op outside an agent run.
    pub fn report_usage(&self, usage: Usage) {
        self.usage.add(usage);
    }

    /// Name of the agent running this call (empty outside an agent run).
    pub fn agent_name(&self) -> &str {
        &self.agent_name
    }

    /// The run's `Context::metadata` (for example a session id), as it was when the tool
    /// batch started. Empty outside an agent run.
    pub fn metadata(&self) -> &Map<String, Value> {
        &self.metadata
    }
}

/// A named capability the model can call. Object-safe: hold it as `Box<dyn Tool>` or
/// `Arc<dyn Tool>`.
///
/// Return `Ok(ToolOutput::error(..))` or `Err(ToolError)` for a failed call: both reach the
/// model as data. Arguments are validated against [`parameters`](Tool::parameters) before
/// `call` runs, so a tool may rely on required fields and JSON types.
#[async_trait]
pub trait Tool: Send + Sync {
    /// Exact name the model calls.
    fn name(&self) -> &str;

    /// What the tool does, shown to the model.
    fn description(&self) -> &str;

    /// JSON Schema of the arguments object. Derive it with [`schema_for`] or write it by
    /// hand; a [`ToolSet`] runs it through [`normalize_schema`] either way.
    fn parameters(&self) -> Value;

    /// Whether a call needs approval first.
    fn approval(&self) -> Approval {
        Approval::Never
    }

    /// Check arguments that already passed the schema, for rules a schema cannot state (for
    /// example a role that must exist). The agent loop runs it with the schema check, so a
    /// call that fails it rejects the whole batch before any sibling is dispatched, and a
    /// direct dispatch answers with the message as an error result. The default accepts.
    fn check_args(&self, _args: &Value) -> Result<(), String> {
        Ok(())
    }

    /// The most characters this tool's results may have, when it bounds them. A [`ToolSet`]
    /// applies it to the validation errors it answers with itself (a call the schema or
    /// [`check_args`](Tool::check_args) refused), so the bound holds on every path. The
    /// default is no bound.
    fn result_cap(&self) -> Option<usize> {
        None
    }

    /// Framework use: the `(max_depth, max_turns)` of a delegation tree this tool starts or
    /// forwards to, so the root run can bind the tree's limits before any child runs. A
    /// wrapper around a delegating tool should forward it. The default is `None`.
    #[doc(hidden)]
    fn delegation_limits(&self) -> Option<(usize, usize)> {
        None
    }

    /// Run the tool.
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError>;

    /// The advertisement sent to the model, with the schema normalized.
    fn spec(&self) -> ToolSpec {
        ToolSpec {
            name: self.name().to_owned(),
            description: self.description().to_owned(),
            parameters: normalize_schema(&self.parameters()),
        }
    }
}

/// `text` as at most `max` characters. A longer text is cut at a character boundary and
/// ends with a note of how much was left out, and the note counts toward `max`. When `max`
/// is too small for the note, the text is cut with no note.
pub(crate) fn cap_chars(text: &str, max: usize) -> String {
    let total = text.chars().count();
    if total <= max {
        return text.to_owned();
    }
    let note = |omitted: usize| format!("\n[truncated: {omitted} more characters omitted]");
    // The note for the largest possible omission is the longest one, so this always fits.
    let keep = max.saturating_sub(note(total).chars().count());
    if keep == 0 {
        return text.chars().take(max).collect();
    }
    let kept: String = text.chars().take(keep).collect();
    format!("{kept}{}", note(total - keep))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tool_error_converts_from_any_error_and_prefixes_for_the_model() {
        fn parse(s: &str) -> Result<u32, ToolError> {
            Ok(s.parse::<u32>()?)
        }
        let err = parse("x").unwrap_err();
        assert_eq!(err.to_string(), "invalid digit found in string");
        assert_eq!(
            err.into_output(),
            ToolOutput::error("Error: invalid digit found in string")
        );
    }

    #[test]
    fn tool_error_from_message() {
        assert_eq!(
            ToolError::msg("city not found").into_output(),
            ToolOutput::error("Error: city not found")
        );
    }

    #[test]
    fn output_constructors() {
        assert_eq!(
            ToolOutput::new("5"),
            ToolOutput {
                content: "5".into(),
                is_error: false
            }
        );
        assert!(ToolOutput::error("x").is_error);
    }

    #[test]
    fn approval_defaults_to_never() {
        assert_eq!(Approval::default(), Approval::Never);
        assert_eq!(
            serde_json::to_string(&Approval::Always).ok().as_deref(),
            Some("\"always\"")
        );
    }
}
