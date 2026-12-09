//! `sleep`, `stop` and `handoff_to_user`: tools that steer the run itself.

use std::time::Duration;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::tool::{
    FunctionTool, Tool, ToolAnnotations, ToolContext, ToolError, ToolOutput, cap_chars,
};

/// The longest `sleep` waits when no other cap is given.
pub const DEFAULT_MAX_SLEEP: Duration = Duration::from_secs(60);
/// The longest `stop` message when no other cap is given, in characters.
pub const DEFAULT_MAX_STOP_CHARS: usize = 2_000;
/// The answer `stop` gives when the model sends no message.
pub const DEFAULT_STOP_MESSAGE: &str = "Done.";
/// The name of the question `handoff_to_user` asks, so a caller can tell handoffs from other
/// questions in [`AgentResponse::interrupts`](crate::runtime::AgentResponse::interrupts).
pub const HANDOFF_QUESTION: &str = "handoff_to_user";

/// `sleep`: wait for a number of seconds, up to `max`. A cancelled run ends the wait at once.
pub struct Sleep {
    max: Duration,
}

/// Make the `sleep` tool, which waits at most [`DEFAULT_MAX_SLEEP`].
pub fn sleep() -> Sleep {
    Sleep {
        max: DEFAULT_MAX_SLEEP,
    }
}

impl Sleep {
    /// Allow waits up to `max` (a zero `max` is treated as one second).
    #[must_use]
    pub fn max(mut self, max: Duration) -> Self {
        self.max = if max.is_zero() {
            Duration::from_secs(1)
        } else {
            max
        };
        self
    }
}

#[derive(Deserialize)]
struct SleepArgs {
    seconds: f64,
}

#[async_trait]
impl Tool for Sleep {
    fn name(&self) -> &str {
        "sleep"
    }

    fn description(&self) -> &str {
        "Wait for a number of seconds, for example before checking again whether something \
         has finished. Do not use it to pass time you do not need to."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": self.max.as_secs_f64(),
                    "description": format!("How long to wait, at most {} seconds.", self.max.as_secs()),
                }
            },
            "required": ["seconds"],
            "additionalProperties": false
        })
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::new().read_only(true)
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let SleepArgs { seconds } = serde_json::from_value(args)?;
        let wait = Duration::try_from_secs_f64(seconds)
            .ok()
            .filter(|wait| *wait <= self.max)
            .ok_or_else(|| {
                ToolError::msg(format!(
                    "`seconds` must be a number from 0 to {}",
                    self.max.as_secs()
                ))
            })?;
        tokio::select! {
            () = tokio::time::sleep(wait) => {
                Ok(ToolOutput::new(format!("Waited {} seconds.", wait.as_secs_f64())))
            }
            () = ctx.cancellation.cancelled() => Ok(ToolOutput::error("The wait was cancelled.")),
        }
    }
}

/// `stop`: end the run with a final message.
pub struct Stop {
    max_chars: usize,
}

/// Make the `stop` tool.
pub fn stop() -> Stop {
    Stop {
        max_chars: DEFAULT_MAX_STOP_CHARS,
    }
}

impl Stop {
    /// Cut the message to `max` characters (at least 1).
    #[must_use]
    pub fn max_chars(mut self, max: usize) -> Self {
        self.max_chars = max.max(1);
        self
    }
}

#[derive(Deserialize)]
struct StopArgs {
    message: Option<String>,
}

#[async_trait]
impl Tool for Stop {
    fn name(&self) -> &str {
        "stop"
    }

    fn description(&self) -> &str {
        "End the run when the task is done or cannot be done. The message is the final answer \
         the user sees. Call it alone, not together with other tools."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "message": {
                    "type": ["string", "null"],
                    "description": "The final answer for the user. A longer one is cut.",
                }
            },
            "additionalProperties": false
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let StopArgs { message } = serde_json::from_value(args)?;
        let message = message
            .filter(|m| !m.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_STOP_MESSAGE.to_owned());
        ctx.stop_run();
        Ok(ToolOutput::new(cap_chars(&message, self.max_chars)))
    }
}

#[derive(JsonSchema, Deserialize)]
struct HandoffArgs {
    /// What the user needs to see or decide, in full sentences.
    message: String,
}

/// `handoff_to_user`: pause the run with a message for the user. The user's reply is the
/// result. Answer it as any other [question](HANDOFF_QUESTION), also after a restart.
pub fn handoff_to_user() -> FunctionTool {
    FunctionTool::new(
        "handoff_to_user",
        "Ask the user for something only they can give: a decision, a missing fact, or a step \
         you cannot do. The run pauses until they answer; their reply is the result.",
        |args: HandoffArgs, ctx: ToolContext| async move {
            if args.message.trim().is_empty() {
                return Err(ToolError::msg("`message` must not be empty"));
            }
            let answer = ctx.interrupt(HANDOFF_QUESTION, json!({"message": args.message}))?;
            Ok(ToolOutput::new(match answer {
                Value::String(text) => text,
                other => other.to_string(),
            }))
        },
    )
    .with_annotations(ToolAnnotations::new().read_only(true))
}
