# Ready-made tools: files and code

Needs the `tools` cargo feature. They live in `tati::vended_tools` and work through a
[sandbox](02-sandbox.md) you pass in.

| Tool | Arguments | What the model gets |
| --- | --- | --- |
| `read` | `path`, `offset?`, `limit?` | numbered lines; a listing for a directory; an image or PDF, Word or Excel block |
| `write` | `path`, `content` | the file created or replaced |
| `edit` | `path`, `old_str`, `new_str` | one exact occurrence replaced, or why not |
| `shell` | `command`, `timeout_seconds?` | output of `sh -c`; each call starts afresh |
| `python_repl` | `code`, `timeout_seconds?` | what `python3` prints; each call is a new interpreter |
| `bash` | `command?`, `restart?`, `timeout_seconds?` | one shell that keeps `cd` and variables |

```rust
let sandbox: Arc<dyn Sandbox> = Arc::new(LocalSandbox::new("/path/to/project"));
let agent = Agent::builder("coder", model)
    .tool(read(sandbox.clone(), Limits::new()))
    .tool(edit(sandbox.clone(), Limits::new()))
    .tool(shell(sandbox, Limits::new()).with_approval(Approval::Always))
    .build()?;
```

## Safety

With `LocalSandbox` these tools act on your machine with your user's rights. Give an agent only
the tools its job needs, and put [`Approval::Always`](../4-agents/04-interrupts.md) on those that change
things. The annotations (`read_only`, `destructive`) are labels for your code, not protection.

## Bounds

The defaults are sized for a 32k window: 400 lines or 16 KiB per read, 16 KiB per output
stream, 120 seconds per command (the model may ask for up to 600). Change them with `Limits`:

```rust
Limits::new().lines(200).output_bytes(8 * 1024).media(false)
```

A cut result says what is missing: `read` ends with `[lines 1-400 of 1200]` so the model can ask
for the rest, and long command output keeps its start and end.

## Choices worth knowing

- **Failures are results.** A missing file, a non-zero exit or a timeout comes back as an error
  result with the reason, for the model to act on.
- **`edit` needs a unique match.** Zero or several matches change nothing, and the message says
  which it was.
- **Images** need a model with vision; set `media(false)` otherwise. A PDF, Word or Excel file
  reaches an OpenAI-compatible model only as a "not shown" note: tati does not extract text.
- **`bash` takes a `LocalSandbox`**, not any sandbox: it keeps a process running on the host.
  One tool has one shell; build one per conversation to keep them apart. A timeout ends the
  shell, and background processes end with it.
- **`write` and `edit` are not atomic.** A crash mid-write can leave a partial file. Edits
  made by one `edit` tool take turns, so two in one reply both land; another tool or program
  changing the file at the same moment can still be overwritten.

Run it: `cargo run --example coding_tools --features tools`.
