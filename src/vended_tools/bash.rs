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

/// What reading one stream found.
struct Read {
    /// The text after the marker on its line; `None` when the stream ended first.
    status: Option<String>,
}

/// Read until the line holding `marker`, keeping what came before it.
async fn until(pipe: &mut (impl AsyncRead + Unpin), marker: &[u8], keep: &mut Capture) -> Read {
    let mut pending: Vec<u8> = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        if let Some(at) = find(&pending, marker) {
            let rest = &pending[at + marker.len()..];
            if let Some(end) = rest.iter().position(|&b| b == b'\n') {
                keep.push(&pending[..at]);
                let status = String::from_utf8_lossy(&rest[..end]).trim().to_owned();
                return Read {
                    status: Some(status),
                };
            }
        } else if pending.len() > marker.len() {
            // All but a possible start of the marker is output.
            let safe = pending.len() - marker.len();
            keep.push(&pending[..safe]);
            pending.drain(..safe);
        }
        match pipe.read(&mut buffer).await {
            Ok(n @ 1..) => pending.extend_from_slice(&buffer[..n]),
            _ => {
                keep.push(&pending);
                return Read { status: None };
            }
        }
    }
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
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
         __code=$?\nprintf '%s\\n' '{marker}' >&2\nprintf '%s %s\\n' '{marker}' \"$__code\"\n"
    );
    session.stdin.write_all(script.as_bytes()).await?;
    let mut stdout = Capture::new(limits.output_bytes);
    let mut stderr = Capture::new(limits.output_bytes);
    let (out, err) = tokio::join!(
        until(&mut session.stdout, marker.as_bytes(), &mut stdout),
        until(&mut session.stderr, marker.as_bytes(), &mut stderr),
    );
    let (ending, alive) = match (out.status, err.status) {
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
