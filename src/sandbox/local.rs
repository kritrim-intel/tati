//! [`LocalSandbox`]: the host machine.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio::sync::mpsc;

use super::{
    ExecRequest, ExecResult, Exit, FileEntry, OutputChunk, OutputStream, Sandbox, SandboxError,
};

/// Variables a program gets unless [`LocalSandbox::inherit_env`] is used. Anything else, API
/// keys included, stays out of reach of what a model runs.
const BASE_ENV: [&str; 8] = [
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR",
];

/// How long output is still collected after the program itself has exited, for the processes
/// it left behind.
const DRAIN: Duration = Duration::from_millis(200);

/// The host machine as a [`Sandbox`], starting in a working directory.
///
/// **This isolates nothing.** A program run here can read, change and send anything your user
/// can, and the file methods accept absolute paths and `..`. Give it only to a model you would
/// let type in your terminal, put `Approval::Always` on the tools that change things, or
/// implement [`Sandbox`] over a container.
///
/// Programs get a short list of environment variables (`PATH`, `HOME`, `LANG` and the like),
/// so secrets in your environment are not passed on. Each program starts its own process
/// group, which is killed on timeout, on cancel and when the program exits. Only that group: a
/// child that leaves it (`setsid`, or a job under bash's `set -m`) lives on.
#[derive(Debug, Clone)]
pub struct LocalSandbox {
    dir: PathBuf,
    inherit_env: bool,
    env: Vec<(String, String)>,
}

impl LocalSandbox {
    /// Programs start in `dir`, and relative paths are relative to it.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            inherit_env: false,
            env: Vec::new(),
        }
    }

    /// Pass this process's whole environment to programs, secrets and all.
    #[must_use]
    pub fn inherit_env(mut self) -> Self {
        self.inherit_env = true;
        self
    }

    /// Set a variable for programs.
    #[must_use]
    pub fn env(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        self.env.push((name.into(), value.into()));
        self
    }

    /// The working directory.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    fn resolve(&self, path: &str) -> PathBuf {
        self.dir.join(path)
    }

    /// A command set up the way every program here is: directory, environment and a process
    /// group of its own.
    pub(crate) fn command(&self, program: &str) -> Command {
        let mut command = Command::new(program);
        command.current_dir(&self.dir).process_group(0);
        if !self.inherit_env {
            command.env_clear();
            for name in BASE_ENV {
                if let Some(value) = std::env::var_os(name) {
                    command.env(name, value);
                }
            }
        }
        command.envs(self.env.iter().map(|(k, v)| (k, v)));
        command.kill_on_drop(true);
        command
    }
}

/// Kills a process group when dropped, so no way of leaving a call leaves its processes
/// running.
#[derive(Debug)]
pub(crate) struct ProcessGroup(Option<u32>);

impl ProcessGroup {
    pub(crate) fn of(child: &tokio::process::Child) -> Self {
        Self(child.id())
    }

    pub(crate) fn kill(&mut self) {
        let Some(id) = self.0.take() else { return };
        // std has no call for signalling a group and this crate has no `unsafe`, so the
        // shell's built-in does it. It takes a few milliseconds and fails quietly when the
        // group is already empty.
        let _ = std::process::Command::new("/bin/sh")
            .args(["-c", "kill -s KILL -- \"-$0\"", &id.to_string()])
            .env_clear()
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();
    }
}

impl Drop for ProcessGroup {
    fn drop(&mut self) {
        self.kill();
    }
}

/// The start and the end of a stream, at most `max` bytes between them.
#[derive(Debug, Default)]
pub(crate) struct Capture {
    max: usize,
    head: Vec<u8>,
    tail: Vec<u8>,
    dropped: usize,
}

impl Capture {
    pub(crate) fn new(max: usize) -> Self {
        Self {
            max,
            ..Self::default()
        }
    }

    pub(crate) fn push(&mut self, bytes: &[u8]) {
        let room = (self.max / 2).saturating_sub(self.head.len());
        let (first, rest) = bytes.split_at(room.min(bytes.len()));
        self.head.extend_from_slice(first);
        self.tail.extend_from_slice(rest);
        let keep = self.max - self.max / 2;
        if self.tail.len() > keep {
            let over = self.tail.len() - keep;
            self.tail.drain(..over);
            self.dropped += over;
        }
    }

    pub(crate) fn text(&self) -> String {
        if self.dropped == 0 {
            let whole = [self.head.as_slice(), self.tail.as_slice()].concat();
            return String::from_utf8_lossy(&whole).into_owned();
        }
        format!(
            "{}\n[... {} bytes omitted ...]\n{}",
            String::from_utf8_lossy(&self.head),
            self.dropped,
            String::from_utf8_lossy(&self.tail)
        )
    }
}

async fn collect(
    pipe: Option<impl AsyncRead + Unpin>,
    stream: OutputStream,
    into: &mut Capture,
    live: Option<&mpsc::Sender<OutputChunk>>,
) {
    let Some(mut pipe) = pipe else { return };
    let mut buffer = [0_u8; 8192];
    while let Ok(n @ 1..) = pipe.read(&mut buffer).await {
        into.push(&buffer[..n]);
        if let Some(live) = live {
            let text = String::from_utf8_lossy(&buffer[..n]).into_owned();
            // A slow reader misses pieces rather than stalling the program.
            let _ = live.try_send(OutputChunk { stream, text });
        }
    }
}

#[async_trait]
impl Sandbox for LocalSandbox {
    async fn execute(
        &self,
        request: ExecRequest,
        live: Option<mpsc::Sender<OutputChunk>>,
    ) -> Result<ExecResult, SandboxError> {
        let mut stdout = Capture::new(request.max_output);
        let mut stderr = Capture::new(request.max_output);
        if request.cancellation.is_cancelled() {
            return Ok(ExecResult {
                exit: Exit::Cancelled,
                stdout: String::new(),
                stderr: String::new(),
            });
        }
        let stdin = if request.stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        };
        let mut child = self
            .command(&request.program)
            .args(&request.args)
            .stdin(stdin)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|source| SandboxError::Spawn {
                program: request.program.clone(),
                source,
            })?;
        let mut group = ProcessGroup::of(&child);
        let (input, out, err) = (child.stdin.take(), child.stdout.take(), child.stderr.take());

        let exit = {
            let feed = async {
                if let (Some(mut input), Some(text)) = (input, request.stdin.as_deref()) {
                    // A program may exit without reading it all.
                    let _ = input.write_all(text.as_bytes()).await;
                }
            };
            let output = async {
                tokio::join!(
                    collect(out, OutputStream::Stdout, &mut stdout, live.as_ref()),
                    collect(err, OutputStream::Stderr, &mut stderr, live.as_ref()),
                );
            };
            let run = async { tokio::join!(feed, output) };
            tokio::pin!(run);
            let mut drained = false;
            let ended = async {
                tokio::select! {
                    status = child.wait() => status.map(|s| s.code().map_or(Exit::Signal, Exit::Code)),
                    () = tokio::time::sleep(request.timeout) => Ok(Exit::TimedOut),
                    () = request.cancellation.cancelled() => Ok(Exit::Cancelled),
                }
            };
            tokio::pin!(ended);
            let exit = loop {
                tokio::select! {
                    exit = &mut ended => break exit,
                    _ = &mut run, if !drained => drained = true,
                }
            };
            // Whatever it started goes with it, which also closes the pipes they hold.
            group.kill();
            if !drained {
                let _ = tokio::time::timeout(DRAIN, run).await;
            }
            exit
        };
        let exit = exit.map_err(|source| SandboxError::Io {
            path: request.program.clone(),
            source,
        })?;
        // Reap the program if it was killed rather than waited for. Killing it directly too,
        // and not waiting for ever, covers a group kill that failed.
        let _ = child.start_kill();
        let _ = tokio::time::timeout(DRAIN, child.wait()).await;
        Ok(ExecResult {
            exit,
            stdout: stdout.text(),
            stderr: stderr.text(),
        })
    }

    async fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, SandboxError> {
        let full = self.resolve(path);
        // Looked at before it is opened: opening a pipe would wait for a writer.
        let metadata = tokio::fs::metadata(&full)
            .await
            .map_err(|e| failed(path, e))?;
        if metadata.is_dir() {
            return Err(SandboxError::IsDirectory(path.to_owned()));
        }
        if !metadata.is_file() {
            return Err(SandboxError::NotAFile(path.to_owned()));
        }
        let file = tokio::fs::File::open(&full)
            .await
            .map_err(|e| failed(path, e))?;
        let mut bytes = Vec::new();
        file.take((max_bytes as u64).saturating_add(1))
            .read_to_end(&mut bytes)
            .await
            .map_err(|e| failed(path, e))?;
        if bytes.len() > max_bytes {
            return Err(SandboxError::TooLarge {
                path: path.to_owned(),
                limit: max_bytes,
            });
        }
        Ok(bytes)
    }

    async fn write_file(&self, path: &str, content: &[u8]) -> Result<(), SandboxError> {
        let full = self.resolve(path);
        match tokio::fs::metadata(&full).await {
            Ok(metadata) if metadata.is_dir() => {
                return Err(SandboxError::IsDirectory(path.to_owned()));
            }
            Ok(metadata) if !metadata.is_file() => {
                return Err(SandboxError::NotAFile(path.to_owned()));
            }
            _ => {}
        }
        if let Some(parent) = full.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| failed(path, e))?;
        }
        tokio::fs::write(&full, content)
            .await
            .map_err(|e| failed(path, e))
    }

    async fn list_files(
        &self,
        path: &str,
        max_entries: usize,
    ) -> Result<Vec<FileEntry>, SandboxError> {
        let mut dir = tokio::fs::read_dir(self.resolve(path))
            .await
            .map_err(|e| failed(path, e))?;
        let mut entries = Vec::new();
        while entries.len() < max_entries
            && let Some(entry) = dir.next_entry().await.map_err(|e| failed(path, e))?
        {
            let is_dir = entry.file_type().await.is_ok_and(|t| t.is_dir());
            entries.push(FileEntry {
                name: entry.file_name().to_string_lossy().into_owned(),
                is_dir,
            });
        }
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(entries)
    }
}

fn failed(path: &str, source: std::io::Error) -> SandboxError {
    if source.kind() == std::io::ErrorKind::NotFound {
        SandboxError::NotFound(path.to_owned())
    } else {
        SandboxError::Io {
            path: path.to_owned(),
            source,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_stream_keeps_its_start_and_end() {
        let mut capture = Capture::new(10);
        for piece in ["abc", "defgh", "ijklmnop", "qrst"] {
            capture.push(piece.as_bytes());
        }
        assert_eq!(capture.text(), "abcde\n[... 10 bytes omitted ...]\npqrst");

        let mut short = Capture::new(10);
        short.push(b"abcdefgh");
        assert_eq!(short.text(), "abcdefgh");
    }
}
