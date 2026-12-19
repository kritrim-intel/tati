# Sessions: Session, SessionStore, FileSessionStore

Read this to save a conversation and resume it by id after a restart, or to plug in your own
session storage.

## Contents

- Use a session
- Rules and errors
- FileSessionStore guarantees
- Custom store
- Gotchas

## Use a session

```rust
use tati::session::{FileSessionStore, Session, SessionId, SessionStore};

let store: Arc<dyn SessionStore> = Arc::new(FileSessionStore::new("sessions"));
let mut session = Session::open(store, SessionId::new("ada-chat")?).await?; // resume or empty
let reply = session.run(&agent, "My name is Ada.").await?;                 // run, then save
```

- `Session::resume` fails with `NotFound` instead of starting empty; `Session::fresh` never loads.
- A snapshot holds `Context` only: messages, cumulative usage, metadata, tool state. Build the agent
  again on every start and pass it to `run`.
- `context_mut()` edits (for example metadata) and marks the session unsaved; `save()` persists.
- A failed save keeps the new context in memory (`is_saved() == false`); call `save()` to retry.
  The stored snapshot stays the previous one.
- Resumed history is reprojected by the agent's `ContextPolicy`; tool-call/result groups stay
  whole.

## Rules and errors

- `SessionId::new`: 1 to 128 chars of `A-Z a-z 0-9 - _ .`, no leading dot; else `InvalidId`.
- Revisions count from 1. `save(id, ctx, expected)` needs `expected` equal to the stored
  revision (0 = new session); else `StaleRevision`. `Error::Session` wraps all of these.
- Distinct errors: `NotFound`, `Corrupt`, `UnsupportedVersion`, `StaleRevision`, `InvalidId`, `Io`.
  A save never overwrites a file it cannot read.

## FileSessionStore guarantees

`<dir>/s-<name>.json` (uppercase escaped, so ids differing by case stay distinct), version 1,
id stored inside and checked. Save: exclusive unique temp file, `sync_all`, atomic rename (live
readers see old or new), best-effort Unix directory sync (a first save can still be lost on
power failure). The commit runs in a spawned task holding the lock, so dropping the future
cannot half-commit. Serialized across processes by a file lock. Tool-call/result groups
are validated on save and load (`Corrupt`).

## Custom store

Implement `SessionStore` (`#[async_trait]`, object-safe): `load(&SessionId)` and
`save(&SessionId, &Context, expected_revision) -> new revision`. Keep the same contract:
atomic replace, stale rejection, the distinct errors.

## Lifecycle (G7)

- `SessionStore` has four defaulted methods returning `SessionError::Unsupported`: `list`,
  `delete(id, expected_revision)`, `revisions(id)`, `load_revision(id, revision)`.
- `FileSessionStore::with_history(n)` keeps the last n earlier snapshots (`.s-<name>.r<rev>.hist`).
- `Session::run_stream(agent, task) -> SessionStream` (`next()`, `take_save_error()`): saves before
  `Done` for EndTurn/Interrupt; dropping it changes nothing. `Session::revisions()`,
  `restore(rev)` (saved as a new revision, stale-checked), `delete(self)` (stale-checked).
- `SaveStrategy::AfterEachBatch` via `Session::with_save_strategy`, needs
  `AgentBuilder::checkpoints(true)` (sends `AgentEvent::Checkpoint(Box<Context>)` after each tool
  batch). A failing run then leaves the session at its last batch. Example
  `examples/session_lifecycle.rs`.

## Gotchas

- Only an `EndTurn` run is committed; other outcomes (error, cancel, limits) and `Err` runs
  keep the prior context and save nothing, so a retry adds one user message.
- Two handles on one id: the second save is `StaleRevision`; reload and retry.
- Guide: `docs/guide/3-context/02-sessions.md`; example: `examples/sessions.rs`.

## Durable runs

Call `Session::run_durable` with a stable run ID and reuse that ID, task and compatible
agent on recovery. Match `SessionError::RecoveryRequired { operation }` and pass
`ToolRecovery::Retry` or `ToolRecovery::Fail(message)` under that ID. A deliberate retry
has the same `ToolContext::operation_id()`. Use `answer_durable` for a persisted pause.
Default cleanup keeps a completion receipt and discards operation entries. Use
`keep_journal` for inspection. See the [sessions guide](../../../../docs/guide/3-context/02-sessions.md).
