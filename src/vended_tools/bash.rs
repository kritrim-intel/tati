//! `bash`: one shell process kept between calls.

use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use schemars::JsonSchema;
use serde::Deserialize;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::{Child, ChildStderr, ChildStdin, ChildStdout};
use tokio::sync::Mutex;

use super::Limits;
use super::run::printed;
use crate::sandbox::{Capture, LocalSandbox, ProcessGroup};
use crate::tool::{FunctionTool, ToolAnnotations, ToolContext, ToolError, ToolOutput};

#[derive(JsonSchema, Deserialize)]
struct BashArgs {
    /// The command to run in the session.
    command: Option<String>,
    /// Start a new session first, forgetting variables and the working directory.
    #[serde(default)]
    restart: bool,
    /// Seconds before the command is stopped, which ends the session.
    timeout_seconds: Option<u64>,
}

struct Session {
    // Dropped first, so the whole group goes before the shell is reaped.
    group: ProcessGroup,
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    stderr: ChildStderr,
}

impl Session {
    fn start(host: &LocalSandbox) -> Result<Self, ToolError> {
        let mut child = host
            .command("bash")
            .args(["--noprofile", "--norc"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()?;
        let group = ProcessGroup::of(&child);
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            return Err(ToolError::msg("could not open the pipes of bash"));
        };
        Ok(Self {
            group,
            child,
            stdin,
            stdout,
            stderr,
        })
    }
}

/// Longest text after the marker on its line: a space and an exit code.
const STATUS: usize = 8;

/// Read until a line made of `marker` and a short status, keeping what came before it.
/// Returns the status, or `None` when the stream ended first.
async fn until(
    pipe: &mut (impl AsyncRead + Unpin),
    marker: &str,
    keep: &mut Capture,
) -> Option<String> {
    // The marker only counts at the start of a line, so a trace of the script (`set -x`,
    // `set -v`), which has it in the middle of one, is just output.
    let needle = format!("\n{marker}").into_bytes();
    let mut pending: Vec<u8> = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        while let Some(at) = pending.windows(needle.len()).position(|w| w == needle) {
            let rest = &pending[at + needle.len()..];
            let end = rest.iter().position(|&b| b == b'\n');
            let status = &rest[..end.unwrap_or(rest.len())];
            let fits =
                status.len() <= STATUS && status.iter().all(|b| *b == b' ' || b.is_ascii_digit());
            match end {
                Some(_) if fits => {
                    keep.push(&pending[..at]);
                    return Some(String::from_utf8_lossy(status).trim().to_owned());
                }
                None if fits => break,
                // Not our line: hand it on and keep looking.
                _ => {
                    keep.push(&pending[..=at]);
                    pending.drain(..=at);
                }
            }
        }
        // All but a possible start of the marker's line is output.
        let hold = needle.len() + STATUS + 1;
        if pending.len() > hold {
            let safe = pending.len() - hold;
            keep.push(&pending[..safe]);
            pending.drain(..safe);
        }
        match pipe.read(&mut buffer).await {
            Ok(n @ 1..) => pending.extend_from_slice(&buffer[..n]),
            _ => {
                keep.push(&pending);
                return None;
            }
        }
    }
}

/// A marker no command output is likely to hold.
fn marker() -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("__tati_{}_{nanos}_{n}__", std::process::id())
}

/// Run `command` in the session. The second value is false when the session is over.
async fn exchange(
    session: &mut Session,
    command: &str,
    limits: Limits,
) -> Result<(ToolOutput, bool), ToolError> {
    let marker = marker();
    // The command is read as data and then run with `eval`, so a syntax error fails the
    // command rather than the shell, and a command that reads input gets none.
    let script = format!(
        "IFS= read -r -d '' __tati <<'{marker}end'\n{command}\n{marker}end\n\
         eval \"$__tati\" </dev/null\n\
         __code=$?\nprintf '\\n%s\\n' '{marker}' >&2\n\
         printf '\\n%s %s\\n' '{marker}' \"$__code\"\n"
    );
    session.stdin.write_all(script.as_bytes()).await?;
    let mut stdout = Capture::new(limits.output_bytes);
    let mut stderr = Capture::new(limits.output_bytes);
    let (out, err) = {
        let read = async {
            tokio::join!(
                until(&mut session.stdout, &marker, &mut stdout),
                until(&mut session.stderr, &marker, &mut stderr),
            )
        };
        tokio::pin!(read);
        tokio::select! {
            biased;
            done = &mut read => done,
            // The shell is gone while something it started still holds the pipes.
            _ = session.child.wait() => {
                session.group.kill();
                read.await
            }
        }
    };
    let (ending, alive) = match (out, err) {
        (Some(code), Some(_)) => {
            let ending = (code != "0").then(|| format!("exit code {code}"));
            (ending, true)
        }
        _ => {
            session.group.kill();
            let code = session.child.wait().await.ok().and_then(|s| s.code());
            let code = code.map_or_else(|| "unknown".to_owned(), |c| c.to_string());
            let ending = format!("the shell exited with code {code}; the next call starts anew");
            (Some(ending), false)
        }
    };
    Ok((printed(ending, &stdout.text(), &stderr.text()), alive))
}

/// `bash`: commands in one shell that keeps its variables and working directory between calls.
///
/// It runs on the host itself, so it takes a [`LocalSandbox`] and not any
/// [`Sandbox`](crate::sandbox::Sandbox). Each tool built here has one shell, shared by every
/// conversation that uses it; build one per conversation to keep them apart. Calls run one at
/// a time. A timeout ends the shell, and so does dropping the tool.
pub fn bash(host: LocalSandbox, limits: Limits) -> FunctionTool {
    let session: Arc<Mutex<Option<Session>>> = Arc::default();
    FunctionTool::new(
        "bash",
        "Run a command in a persistent bash session: cd and variables carry over to later \
         calls. Set restart to begin a clean session.",
        move |args: BashArgs, ctx: ToolContext| {
            let (session, host) = (session.clone(), host.clone());
            async move {
                let mut slot = session.lock().await;
                if args.restart {
                    *slot = None;
                }
                let Some(command) = args.command else {
                    return if args.restart {
                        Ok(ToolOutput::new("restarted"))
                    } else {
                        Err(ToolError::msg("give a command, or set restart"))
                    };
                };
                // Out of the slot while it runs: however the call ends short of a complete
                // exchange, the shell is dropped and its processes with it.
                let mut running = match slot.take() {
                    Some(running) => running,
                    None => Session::start(&host)?,
                };
                let time = limits.time(args.timeout_seconds);
                let (output, alive) = tokio::select! {
                    done = exchange(&mut running, &command, limits) => done?,
                    () = tokio::time::sleep(time) => {
                        let seconds = time.as_secs();
                        return Ok(ToolOutput::error(format!(
                            "stopped: still running after {seconds} seconds; the session was ended"
                        )));
                    }
                    () = ctx.cancellation.cancelled() => {
                        return Ok(ToolOutput::error("cancelled; the session was ended"));
                    }
                };
                if alive {
                    *slot = Some(running);
                }
                Ok(output)
            }
        },
    )
    .with_annotations(ToolAnnotations::new().destructive(true).open_world(true))
}
