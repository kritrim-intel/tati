//! `shell` and `python_repl`: one program per call, through the sandbox.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc;

use super::Limits;
use crate::sandbox::{ExecRequest, ExecResult, Exit, OutputStream, Sandbox};
use crate::tool::{FunctionTool, ToolAnnotations, ToolContext, ToolError, ToolOutput};

#[derive(JsonSchema, Deserialize)]
struct ShellArgs {
    /// The command line for `sh`.
    command: String,
    /// Seconds before the command is stopped.
    timeout_seconds: Option<u64>,
}

/// `shell`: run a command line. Each call starts afresh: no variables and no `cd` carry over.
pub fn shell(sandbox: Arc<dyn Sandbox>, limits: Limits) -> FunctionTool {
    FunctionTool::new(
        "shell",
        "Run a shell command and get its output. Each call starts afresh: cd and variables do \
         not carry over to the next call.",
        move |args: ShellArgs, ctx: ToolContext| {
            let sandbox = sandbox.clone();
            async move {
                let request = ExecRequest::shell(args.command);
                run(sandbox, request, args.timeout_seconds, limits, ctx).await
            }
        },
    )
    .with_annotations(ToolAnnotations::new().destructive(true).open_world(true))
}

#[derive(JsonSchema, Deserialize)]
struct PythonArgs {
    /// Python source. Print what you want to see.
    code: String,
    /// Seconds before the program is stopped.
    timeout_seconds: Option<u64>,
}

/// `python_repl`: run Python with `python3`. Each call is a new interpreter.
pub fn python_repl(sandbox: Arc<dyn Sandbox>, limits: Limits) -> FunctionTool {
    FunctionTool::new(
        "python_repl",
        "Run Python code and get what it prints. Each call is a new interpreter: variables and \
         imports do not carry over.",
        move |args: PythonArgs, ctx: ToolContext| {
            let sandbox = sandbox.clone();
            async move {
                let request = ExecRequest::new("python3", ["-"]).stdin(args.code);
                run(sandbox, request, args.timeout_seconds, limits, ctx).await
            }
        },
    )
    .with_annotations(ToolAnnotations::new().destructive(true).open_world(true))
}

async fn run(
    sandbox: Arc<dyn Sandbox>,
    request: ExecRequest,
    seconds: Option<u64>,
    limits: Limits,
    ctx: ToolContext,
) -> Result<ToolOutput, ToolError> {
    let time = limits.time(seconds);
    let request = request
        .timeout(time)
        .max_output(limits.output_bytes)
        .cancellation(ctx.cancellation.clone());
    let (sender, mut pieces) = mpsc::channel(64);
    // Joined, not nested: a slow event reader must not stop the clock on the program.
    let (result, ()) = tokio::join!(sandbox.execute(request, Some(sender)), async {
        while let Some(piece) = pieces.recv().await {
            let stream = match piece.stream {
                OutputStream::Stdout => "stdout",
                OutputStream::Stderr => "stderr",
            };
            ctx.report_progress(json!({"stream": stream, "text": piece.text}))
                .await;
        }
    });
    Ok(report(&result?, time.as_secs()))
}

/// What the model reads: how it ended, then whatever it printed.
fn report(result: &ExecResult, seconds: u64) -> ToolOutput {
    let ending = match result.exit {
        Exit::Code(0) => None,
        Exit::Code(code) => Some(format!("exit code {code}")),
        Exit::Signal => Some("ended by a signal".to_owned()),
        Exit::TimedOut => Some(format!("stopped: still running after {seconds} seconds")),
        Exit::Cancelled => Some("cancelled".to_owned()),
    };
    printed(ending, &result.stdout, &result.stderr)
}

/// A result from the output of a program, an error one when `ending` says it failed.
pub(super) fn printed(ending: Option<String>, stdout: &str, stderr: &str) -> ToolOutput {
    let failed = ending.is_some();
    let mut parts: Vec<String> = ending.into_iter().collect();
    if !stdout.is_empty() {
        parts.push(stdout.trim_end().to_owned());
    }
    if !stderr.is_empty() {
        parts.push(format!("stderr:\n{}", stderr.trim_end()));
    }
    let text = if parts.is_empty() {
        "(no output)".to_owned()
    } else {
        parts.join("\n")
    };
    if failed {
        ToolOutput::error(text)
    } else {
        ToolOutput::new(text)
    }
}
