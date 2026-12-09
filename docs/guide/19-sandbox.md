# Sandbox: where shell and file tools work

Needs the `tools` cargo feature.

A tool that runs commands or touches files needs somewhere to do it. In tati that place is a
`Sandbox`, and you pass it in. There is no default, so a library upgrade or a new tool never
gives a model your machine by accident.

## The interface

```rust
async fn execute(&self, request: ExecRequest, live: Option<Sender<OutputChunk>>) -> Result<ExecResult, SandboxError>;
async fn read_file(&self, path: &str, max_bytes: usize) -> Result<Vec<u8>, SandboxError>;
async fn write_file(&self, path: &str, content: &[u8]) -> Result<(), SandboxError>;
async fn list_files(&self, path: &str, max_entries: usize) -> Result<Vec<FileEntry>, SandboxError>;
```

`ExecRequest` is a program and its arguments (or `ExecRequest::shell("..")` for `sh -c`), with
optional standard input, a timeout (two minutes), an output limit (64 KiB per stream) and a
cancellation token. A program that fails, times out or is cancelled is an `ExecResult` with that
`Exit`, so the model still reads what it printed. `SandboxError` is for what could not be done
at all.

Output over the limit keeps the start and the end, which is where a compiler names the problem
and a test run sums up.

## LocalSandbox

`LocalSandbox::new(dir)` is the host machine (Unix only).

**It isolates nothing.** Programs can do whatever your user can, and file paths may be absolute
or climb out of `dir`. `dir` is a starting point, not a boundary. Use it for a model you would
let type in your terminal, put `Approval::Always` on tools that change things, or implement
`Sandbox` over a container or a remote machine.

Two things it does do:

- **Environment.** Programs get `PATH`, `HOME`, `USER`, `LOGNAME`, `SHELL`, `LANG`, `LC_ALL` and
  `TMPDIR` only, so an API key in your environment does not reach a command the model wrote.
  Add one with `.env(name, value)`, or pass everything with `.inherit_env()`. This controls
  what a program inherits, not what it can reach: files your user can read, `.env` files
  included, are readable, and on Linux so is your process's own environment through `/proc`.
  Keeping a secret out of reach takes real isolation.
- **Cleanup.** Each program leads its own process group. The group is killed when the program
  exits, times out, is cancelled, or the call is dropped, so `server &` does not outlive the
  call. A child that leaves the group (`setsid`, or a job under bash's `set -m`) escapes. The kill goes through `/bin/sh`,
  because tati has no `unsafe` code.

## Writing your own

Implement the four methods. Keep the promises of `execute`: stop the program and everything it
started on timeout, cancel and drop, and bound the output.

Run it: `cargo run --example sandbox --features tools`.
