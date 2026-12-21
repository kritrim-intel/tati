# Durable agent execution: design note

Status: historical design proposal. Durable agent and workflow recovery were implemented in
[#21](https://github.com/kritrim-intel/tati/issues/21) and [#22](https://github.com/kritrim-intel/tati/issues/22).
The baseline, future tense and proposed interfaces below describe the design at the time, not
the current API. For current behavior and limitations, see the [workflow recovery guide](../guide/5-multi-agent/03-workflow.md#pause-and-resume-an-agent-step) and [roadmap status](status.md).
Scope: local-first, opt-in durability for agent runs and resumable workflows. No new crates,
no external service, backend-agnostic (Ollama, llama-server, or any `ChatModel`).

## Baseline

What exists today:

- **Sessions** (`session::Session`, `SessionStore`, `FileSessionStore`) commit a `Context`
  at turn boundaries: after a run finishes, or after it pauses for an interrupt. Saves are
  revision-checked and atomic. A save made inside a run is not visible until the turn ends.
- **Pauses** (`runtime::pause::Pause`, version `PAUSE_VERSION = 2`) are serializable records of
  the questions a run waits on (`Interrupt`). `Agent::resume` continues a paused context in
  another process. Answers are recorded before the tools run.
- **Workflows** (`workflow`, #12) run ordered nodes and checkpoint each completed node with
  `run_resumable` and a `CheckpointStore`. A completed node is not re-run. The active node
  is not checkpointed, so it can repeat.
- `Message::Assistant` holds `content`, `reasoning`, `tool_calls` and `usage`. It has no
  field for provider-specific reasoning data.

The gap: between two turn commits, nothing is durable. If the process dies mid-loop, a
session loses every model reply and tool result of the unfinished turn. Recovery calls the
model again, which may answer differently, and may repeat tools that already ran. For local
models a single call can take minutes, so this is the expensive case.

`INTERRUPTED` in `runtime/pause.rs` already records this ambiguity for one case: an
answered call whose run did not finish, whose effect is unknown.

## Guarantee

The contract this design targets is **at-least-once for the unit that was in flight**:

> A model reply or tool result that has been durably journaled is never requested again.
> A unit that was started but has no journaled result is either retried (model calls) or
> surfaced as `RecoveryRequired` (tool calls with possible side effects). Nothing promises
> exactly-once execution of external effects.

This is the same boundary Temporal, Restate and DBOS document for activities and steps. It
holds for arbitrary tools, so it does not depend on tool idempotency.

## Identity

| Id | Scope | Existing? |
| --- | --- | --- |
| `SessionId` | long-lived conversation | yes |
| `RunId` | one execution of an agent or workflow | workflow only (`checkpoint::RunId`) |
| `OperationId` | one model call or one tool call inside a run | no |

A session holds many runs. A run holds many operations. `OperationId` is derived from the run
and a sequence number (`{session}/{run}/{seq}`), so it is stable across a restart and usable as an
idempotency key. A workflow step that runs an agent uses a derived run id
(`{workflow run}/{node}`).

## Journal

Each completed operation is appended to the run's journal before its effect is used:

- **Model operation:** the full assistant message (content, reasoning, tool calls, usage),
  stored after the stream finishes. A streamed reply that was cut off is not journaled.
- **Tool operation:** the result, stored after the tool returns and before its hooks see it
  as final. Batch results are stored in call order.
- **Intent:** before a tool call starts, a marker `started(op)` is written. A tool operation
  with a started marker and no result is `RecoveryRequired` on resume.

On resume, the loop replays the journal: a journaled model reply is used instead of a new
request, a journaled tool result is used instead of a new call. Only the first operation with
no journal entry runs again. Model operations with no entry are retried. Tool operations with
a started marker and no result are not retried unless the caller explicitly asks for it.

The journal lives in a separate run record, so sessions stay small and a finished run can be
removed after its session commit. Existing snapshots must remain readable.

## Decisions

1. **Journal at operation granularity, not per turn.** A turn can contain several model and
   tool operations. Per-turn journaling would re-run tools of a turn that had already
   finished.
2. **Durability is opt-in.** An agent without a store behaves exactly as today. The
   journal is written only when a store is attached, so ordinary agents keep their current
   cost.
3. **Checkpoint-based, not deterministic code replay.** Recovery loads saved state and
   journaled operation results. It does not re-execute arbitrary Rust code to reach that state.
4. **Model replies are recovered, not regenerated.** Once a reply is journaled, a later
   request for the same turn uses it. This is the main benefit for local models.
5. **Tool side effects are not silently repeated.** A started-but-unfinished tool call
   becomes `RecoveryRequired`. The caller decides: retry with the same `OperationId` as the
   idempotency key, or record the failure and continue.
6. **Sessions keep their turn commit.** The journal is an additional layer. A session commit
   still records the finished turn. Journal entries of a finished run may be dropped once
   the turn is committed.
7. **Workflow steps become resumable through the agent.** A checkpoint-backed `AgentStep`
   derives its run id from the workflow run and node, restores its `Context` and `Pause`, and
   resumes the same agent. A paused agent makes the workflow `Paused`, not failed.
8. **No new store.** Journal persistence reuses the `SessionStore` and `CheckpointStore`
   patterns: atomic replace, revision check, and an exclusive claim while a run executes.

## Phase A: harden resumable workflows

Small and additive; can ship before the agent work. Tracked by [#21](https://github.com/kritrim-intel/tati/issues/21).

- `StepContext` exposes `run_id()`, `attempt()` and `idempotency_key()` (`{run}/{node}`) under
  `Option`, so non-durable runs are unchanged.
- A `Running(node, attempt)` marker is saved before each node. Recovery can then tell "not
  started" from "uncertain".
- `FileCheckpointStore` takes an exclusive per-run lock while a run executes. A second runner
  gets `Busy`. Today "one writer per run" is only documented.
- Persisted cancel intent, so a cancelled run is not resumed by accident.
- An `inspect` call returns status, next node and attempts.
- An explicit workflow `version` string, checked with the existing node-list check.
- Store errors mirror `SessionError`: `Busy`, `StaleRevision`, `Corrupt`, `UnsupportedVersion`.

## Phase B: durable agent execution

Tracked by [#22](https://github.com/kritrim-intel/tati/issues/22), after phase A.

- Journal model and tool operations inside the agent loop, as described above.
- Resume a journaled run: replay completed operations, run the first unfinished one.
- `RecoveryRequired` for tool operations with a started marker and no result.
- Checkpoint-backed `AgentStep` with a derived run id, restoring `Context` and `Pause`.
- Pause-to-`Paused` mapping for workflows, so a human answer after a restart continues the
  same agent.

## Crash matrix (agent loop)

| Crash point | Persisted state | Recovery |
| --- | --- | --- |
| Before the model request is sent | no entry for the model operation | send the request |
| During the model stream | no entry; stream partly received | send the request again (reply not used) |
| After the reply is journaled | reply entry | use the journaled reply, no request |
| Before a tool call starts | no started marker | run the call |
| After `started`, before the result | started marker, no result | `RecoveryRequired` |
| After the tool result is journaled | result entry | use the journaled result, no call |
| After a pause is raised, before answers | pause record | resume waits for answers |
| After answers, before the tool result | answers recorded, `started` marker | `RecoveryRequired` (the `INTERRUPTED` case) |

## Decisions on open questions

Accepted by the owner. These settle the open questions before implementation.

1. **Batch granularity:** journal per tool call, so a batch resumes partway.
2. **Reasoning replay:** an optional provider- and model-tagged field on `Message::Assistant`, replayed only to the model that produced it. Decided before the first public release.
3. **Journal location:** a separate run record, so sessions stay small and finished runs can be dropped.
4. **Partial streams:** a cut-off reply has no journal entry and the request is sent again. Partial text is kept for inspection only, never replayed.
5. **Context trimming:** the full reply is journaled. Trimming applies only when building each request.
6. **Retention:** after the session commit, operation entries are dropped by default and a completion receipt is kept. Use `keep_journal` to retain entries.

Original questions, for reference:

1. **Journal granularity for batches.** Per call (proposed) or per batch? Per call lets a
   batch resume partway; per batch is simpler but re-runs the whole batch.
2. **Reasoning replay.** `Message::Assistant` needs an opaque, provider-tagged field for
   provider reasoning blocks (see [providers plan](providers-plan.md)). It must be decided
   before the first public release, because it changes a public message shape. Proposed:
   an optional field tagged with provider and model, replayed only to the same model.
3. **Journal location.** Inside `SessionSnapshot` (additive) or a separate run record
   (proposed: separate, so a session stays small and a finished run can be dropped).
4. **Partial streams.** A streamed reply cut off mid-way is not journaled. Proposed: treat it
   as no entry and send the request again. Open: whether a partial text should be kept for
   inspection.
5. **Context trimming.** `ContextPolicy` can drop or shorten messages before a request. A
   journaled reply must replay the same message regardless of trimming. Proposed: the journal
   stores the reply, and trimming applies only to the request projection.
6. **Journal retention.** Keep finished-run journals for inspection, or drop them at commit?
   Proposed: drop after the session commit, with a `keep_journal` option.

## Explicitly out of scope

- Deterministic replay of Rust code, and any event-sourced history format.
- Exactly-once guarantees for external effects.
- Timers, `WaitingUntil`, background schedulers and automatic wake-up.
- Retry policies beyond a caller-invoked `resume` or `retry`.
- SQLite or other databases as a store. Only after a use case exists.
- Compensation and sagas.
- Branching graphs.

## Testing

Test the crash boundaries with a deterministic `ChatModel` (such as the existing
`MockModel`) and a fake tool that records how often it ran. For each row of the crash matrix:

- the model is not called again for a journaled reply;
- a journaled tool result is returned without running the tool;
- a started-but-unfinished tool call yields `RecoveryRequired` and does not run;
- a paused run keeps its pause across a store reload and resumes with the answers.

Phase A needs the workflow-level equivalents: no node re-runs after its completion is saved,
a `Running` node re-runs with a new attempt, and a second runner on the same run gets `Busy`.

## Relation to other tickets

- [#13](https://github.com/kritrim-intel/tati/issues/13) (handoff and planner) needs the same
  pause and resume path for agent-to-agent handoff. Decide the `Pause` shape once.
- The reasoning-replay field (decision 2) is also required by
  [#15](https://github.com/kritrim-intel/tati/issues/15) if that provider is ever built.
- The small-model work in [#10](https://github.com/kritrim-intel/tati/issues/10) benefits from
  journaled model replies, because a long local call no longer has to be repeated.
