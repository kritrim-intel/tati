# Sessions

A session lets a conversation outlive the process: save it at the end of a run, resume it by
id after a restart. Companion program: `cargo run --example sessions`
([`examples/sessions.rs`](../../../examples/sessions.rs)); it uses a scripted `MockModel` unless
`TATI_MODEL` names a local model.

## What is stored

A snapshot is the run [`Context`](../4-agents/01-agent-loop.md) as of a completed run: the canonical
messages (including whole tool-call and tool-result exchanges), the cumulative `Usage` and
the free-form `metadata` and the tools' `state`. It does **not** hold the agent: model, instructions, tools, hooks
and context policy are code, so you build the agent again and hand it to the session. A
resumed conversation therefore runs on whatever agent you supply today.

## Using a session

```rust
let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new("sessions"));
let id = SessionId::new("ada-chat")?;

let mut session = Session::open(store, id).await?;   // resumes, or starts empty
let reply = session.run(&agent, "My name is Ada.").await?;   // runs, then saves
```

- `Session::open` resumes the snapshot or starts empty; `Session::resume` fails with
  `SessionError::NotFound` instead of starting empty.
- `session.run(&agent, task)` calls `agent.run` on a copy of the session context and commits
  only a run that ends with `FinishReason::EndTurn`: the new context replaces the old one and
  is saved. For any other outcome (model error, cancellation, iteration limit, context
  overflow, a tool stop) the session keeps its prior context, nothing is saved, and the
  response is returned for inspection. Retrying the same task therefore does not leave a
  duplicate user message. A run that died with `Err` (hook failure) changes nothing either.
- `session.context()` / `context_mut()` read and edit the live context, for example
  `metadata`. `context_mut()` marks the session unsaved; `session.save()` persists it.
- If a save fails, `run` returns the error but keeps the new context in memory
  (`is_saved()` is `false`, `revision()` unchanged); call `save()` again once the cause is
  fixed. The stored snapshot is still the previous one.

## Ids

`SessionId::new` accepts 1 to 128 characters from `A-Z a-z 0-9 - _ .` and not a leading dot.
Path separators and `..` cannot be written, so an id never leaves the store's directory;
a bad id is `SessionError::InvalidId` before any file is touched.

## The store

`SessionStore` is an object-safe async trait. Two methods are required: `load(id) ->
SessionSnapshot` and `save(id, &Context, expected_revision) -> new revision`. Four more have
defaults that return `SessionError::Unsupported`, so a store written earlier still compiles:
`list`, `delete`, `revisions` and `load_revision` (see below). Inject your own to keep sessions
in a database; follow the same contract: atomic replace, stale-revision rejection and the
distinct errors below.

### Revisions

Each snapshot has a revision counting from 1. A save names the revision it loaded
(`expected_revision`, 0 for a brand-new session); if the store holds anything else the save
fails with `SessionError::StaleRevision { expected, actual }` and writes nothing. Two
`Session` handles on one id therefore cannot silently overwrite each other: the second save
is rejected and you decide whether to reload or merge.

### Errors

| Error | Meaning |
| --- | --- |
| `NotFound` | no snapshot for the id |
| `Corrupt` | a file exists but is truncated, not JSON, or the wrong shape |
| `UnsupportedVersion` | the file's `version` is not the one this library reads (`SNAPSHOT_VERSION`) |
| `StaleRevision` | the save was based on an old revision |
| `InvalidId` | the id failed validation |
| `Io` | a file operation failed |

`UnsupportedVersion` is decided before the rest of the file is parsed, so a newer layout is
reported as unsupported, not corrupt. A save never overwrites a file it cannot read.

## FileSessionStore

One JSON file per session; the directory is created on the first save.

```json
{ "version": 1, "id": "ada-chat", "revision": 3, "messages": [...], "usage": {...}, "metadata": {...} }
```

`state` is written only when it is not empty. A file without it loads with empty state, so the
version stays 1; a build from before `state` existed ignores it and drops it on its next save.

A checked-in v1 file lives at `tests/fixtures/session_v1.json`.

**Atomic replace (what a live reader sees).** The snapshot is written to a unique hidden
sibling file (`.s-<name>.<pid>.<n>.tmp`, created with `create_new`; if the name is taken the
save retries with a fresh one and never touches the other file), flushed and `sync_all`ed,
then renamed over the snapshot. A rename inside one directory is atomic on POSIX file
systems, so a concurrent reader or a process that crashes mid-save sees the old snapshot or
the new one, never a mix. A failed save deletes the temp file it created and leaves the old
snapshot untouched.

**Crash durability (what survives power loss).** This is a separate, weaker guarantee. File
contents are synced before the rename. On Unix the directory is synced after it so the new
name is recorded; that sync is best effort and a failure is not reported, because the
snapshot is already visible to readers. The store directory itself is not created durably
either. After a power failure the first save of a session can therefore be lost (the session
reads as missing), and a later save can revert to the previous whole snapshot. On other
platforms no directory sync is attempted. Callers who need the stronger guarantee should
inject a transactional `SessionStore`.

**Locking across processes.** A save also holds an operating-system file lock on the hidden
`.s-<name>.lock` next to the snapshot (never deleted) while it checks the revision and
renames. Another process, or another store value on the same directory, waits for it and then
gets `StaleRevision` if it saved from an older revision. This is what lets `Session::answer`
promise that a paused call runs at most once even when two processes try to answer it. The
lock needs a file system with advisory locks (a local disk is fine); where it is missing, a
save fails with an I/O error rather than going unprotected. It is why tati needs Rust 1.89.

**File names.** The file is `<dir>/s-<name>.json`, where `<name>` is the id with every
uppercase letter written as `~` plus its lowercase form. Ids that differ only by case stay
distinct on case-insensitive volumes, and the `s-` prefix keeps Windows device names such as
`NUL` out. The id is also stored in the file and checked on load; a mismatch is `Corrupt`.

**Tool exchanges.** On save and on load, every assistant tool call must have exactly one
result directly after it, and no tool result may appear without its call; otherwise the
snapshot is `Corrupt` (a save is refused, nothing is written).

**Concurrency and cancellation.** Saves through one `FileSessionStore` are serialized by an
internal lock and the revision check runs under it. The whole commit runs in a spawned task
that owns the lock, so dropping the `save` future (a timeout, an aborted caller) cannot leave
a half-finished commit or let a second save with the same revision slip in. The commit also holds an
operating-system lock on a per-session file, so another process, or a second store value on the
same directory, waits for it and then sees the new revision. That needs a file system with
advisory locks (a save fails with an I/O error where there are none). Storage uses Tokio's `fs`, which runs file calls
on its blocking pool; no extra crate is needed.

## Resuming a long conversation

Canonical history is stored whole. When the agent has a
[`ContextPolicy`](01-context-management.md), every request is reprojected from the resumed
history: old messages are dropped to fit the window, and a tool call is always dropped or
kept together with its results, so the model never sees an orphan result. Nothing about the
snapshot changes; only the request view is trimmed.

## Not covered

Resuming in the middle of a tool call (a snapshot is taken at the end of a run, or after a
finished batch of tool calls with `SaveStrategy::AfterEachBatch`, never inside a batch),
encryption of snapshots, and compacting old snapshots.

## Streaming, listing, deleting, history

Runnable: [`examples/session_lifecycle.rs`](../../../examples/session_lifecycle.rs).

- **Streaming.** `session.run_stream(&agent, task)` returns a `SessionStream` with the same
  events as `agent.run_stream`. The session saves when `Done` arrives for a run that ends with
  `EndTurn` or `Interrupt`, before `Done` is handed to you. Dropping the stream aborts the run
  and leaves the session and the store as they were (with `AfterEachBatch`, as of the last
  saved batch, so do not retry the same task: continue from the saved conversation).
  A session that is waiting for answers is refused (`ResumeError::Paused`), as `run` does. A save that
  failed is kept for `stream.take_save_error()`; the context stays in memory and
  `session.save()` retries. Do not drop a single `stream.next()` future part way (for example
  with a timeout) during a save: the store may commit while the session misses the new
  revision, and the next save is then `StaleRevision`. Drop the whole stream and open the
  session again. `stream.finish()` reads to the end and returns the response.
- **List and delete.** `store.list()` returns the ids. `store.delete(id, revision)` and
  `session.delete()` check the revision like a save does: a session someone else has continued
  since you loaded it is not deleted (`StaleRevision`), and one that was never saved is
  `NotFound`. A session made again under a deleted id goes on from the revision the deleted one
  had reached, so a handle left over from before never matches it. (The file store keeps a
  small `.s-<name>.floor` file for this.)
- **History and restore.** `FileSessionStore::new(dir).with_history(n)` keeps the last `n`
  earlier snapshots of each session (off by default). `session.revisions()` lists what can be
  loaded, oldest first, the current one last. `session.restore(revision)` makes that snapshot
  the current context by saving it as a **new** revision, so history is never rewritten and
  you can restore again to undo. A restore is checked against the current revision like any
  save. A snapshot that was waiting for answers (a pause) cannot be restored
  (`SessionError::Refused`): its calls may have run since, and they would run again. A store that keeps no history can only restore its current revision.
- **Saving after each tool batch.** A long run that dies loses everything since its start under
  the default. Build the agent with `.checkpoints(true)` (it then sends
  `AgentEvent::Checkpoint(context)` after each batch of tool calls, when every call has its
  result, at the price of one copy of the context per batch) and give the session
  `.with_save_strategy(SaveStrategy::AfterEachBatch)`. Each batch is saved as a revision, so
  after a crash the session resumes at the last finished batch with a valid history. The
  trade-off: a run that then fails leaves the session at its last batch, not at the start of
  the run, so the usual "a failed run changes nothing" no longer holds. With an agent that has
  no checkpoints the strategy saves as `AfterRun` does. `session.run` and `session.answer`
  follow the strategy too. Only a batch after which the run goes on is a checkpoint. One that ends the run (a stop tool,
  a direct call, the last allowed iteration, a cancel) is reported by `Done`: it is saved if the
  run ends with `EndTurn` or `Interrupt`, and not saved otherwise, so a cancelled run leaves
  the last saved batch. A checkpoint save that failed is an error of
  `run` only if the session ended unsaved; a later save carries everything.

Known limits of the file store's lifecycle operations: a delete that fails half way (after it
recorded the revision it removed, before the snapshot was unlinked) can hide earlier history
once the session is saved again; history files of a deleted session may be left behind if
cleanup fails; `revisions()` reads without the save lock, so during a concurrent save it can
return a set that is one save behind. A checkpoint can be emitted for a batch after which the
run ends because a shared token or turn budget ran out. None of these loses the current
snapshot.

## Recover a durable agent run

Use `Session::run_durable` for a turn that must survive a process restart. Reopen
the session from the same store and use the same run ID, task, and compatible agent.
Use a fresh run ID for a new turn. File stores claim the session for the duration
of a durable run. Custom stores must implement claims and revision-checked run
records. Ordinary session APIs use the session revision checks independently.

The executor saves completed model replies and individual tool results in a separate
run record. Recovery reuses those outcomes. A model stream that ends before a complete
reply is requested again. Tool intent is saved before dispatch. If the process stops
before a result is saved, recovery returns `SessionError::RecoveryRequired` with the
operation ID. Pass `ToolRecovery::Retry` to dispatch again with the same
`ToolContext::operation_id()`, or `ToolRecovery::Fail(message)` to continue with a tool
error. Use the operation ID to deduplicate external effects where your tool supports it.
Durability cannot guarantee exactly-once external effects.

A paused run returns `FinishReason::Interrupt`. Use `Session::answer_durable` with the
same run ID and the questions' answer IDs. Answers are persisted before dispatch. If
that dispatch is interrupted, recovery uses the saved answers and still requires a
decision for an uncertain call. An explicit cancellation recorded by the runtime
requires a new run ID to start again.

After the session commit, the runtime clears the operation journal by default and
keeps a compact completion receipt to prevent replaying that run. Pass
`keep_journal = true` to keep the operations. Treat the store as sensitive data: it can
contain prompts, answers, and tool results. The filesystem store fails closed for
unreadable records. Restore a verified backup before trying to resume one.

Durable runs currently refuse background tools and hook-driven tool replacement.
Build the agent with the same tool definitions and settings when recovering a run.

Run [the offline example](../../../examples/durable_agent.rs) with
`cargo run --example durable_agent`. It reopens a file-backed session and prints
the saved result without invoking the model again.
