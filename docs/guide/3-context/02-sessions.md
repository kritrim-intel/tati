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

`SessionStore` is an object-safe async trait with two methods: `load(id) -> SessionSnapshot`
and `save(id, &Context, expected_revision) -> new revision`. Inject your own to keep sessions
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
a half-finished commit or let a second save with the same revision slip in. The lock does not
reach other processes or a second store value on the same directory; use one store per
directory, or a backend with transactions. Storage uses Tokio's `fs`, which runs file calls
on its blocking pool; no extra crate is needed.

## Resuming a long conversation

Canonical history is stored whole. When the agent has a
[`ContextPolicy`](01-context-management.md), every request is reprojected from the resumed
history: old messages are dropped to fit the window, and a tool call is always dropped or
kept together with its results, so the model never sees an orphan result. Nothing about the
snapshot changes; only the request view is trimmed.

## Not covered

Resuming in the middle of a tool call (snapshots are taken between runs), cross-process
write coordination, encryption of snapshots, and automatic summarization of old history.
