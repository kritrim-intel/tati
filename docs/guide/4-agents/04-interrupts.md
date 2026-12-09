# Approval and interrupts: pause and resume

A run can stop in the middle of a tool batch to ask the caller something, and carry on later,
in the same process or another one. Companion program: `cargo run --example interrupts`
([`examples/interrupts.rs`](../../../examples/interrupts.rs)).

## What can ask

| Who | How | Question name |
| --- | --- | --- |
| a tool marked `Approval::Always` | nothing to write | `approval` (reserved) |
| a tool | `ctx.interrupt(name, reason)?` | yours |
| a before-call hook | `HookOutcome::Interrupt { name, reason }` | yours |

```rust
let paused = agent.run("Clean up", Context::new()).await?;
if paused.finish_reason == FinishReason::Interrupt {
    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))     // show i.call and i.reason to a person first
        .collect();
    let done = agent.resume(paused.context, answers).await?;
}
```

Each `Interrupt` has an `id`, a `name` (the key of its answer), a `question` (what was asked, by its own name: dispatch on this one, since a question forwarded from a delegated agent keeps its name there but not in `name`), a `reason`, the `call` it is about and the `agent` that
made that call. An approval is granted by `true` or `{"approved": true}`; anything else rejects
it, and `{"approved": false, "reason": ".."}` tells the model why.

## What runs again

**A waiting call runs again from the start.** `ctx.interrupt` returns an error the first time;
on resume the whole `call` is entered again and the same line returns the answer. Ask before
doing anything that must not happen twice.

- Calls of the batch that finished before the pause keep their result and never run again.
- Before-call hooks run again for waiting calls and read the answer with
  `event.answer(name)`. A hook that returns `Interrupt` again pauses again, so check the answer
  first. A denial wins over a pause.
- An approval covers the call that was shown. If a hook changes the call on resume, it is asked
  again under a new id, so a late answer to the first question is `Unknown`.
- The same goes for what a tool asked or kept itself: if a hook changes or redirects the call,
  those answers are dropped and a child agent starts over. Answers to the hook's own questions
  stay.
- A call that paused during a hook's retry resumes as that same attempt.
- A hook that retries an agent used as a tool starts the child over, which asks again for
  whatever needs approval. Retrying an approved tool runs the same call again under the same
  approval.
- If the waiting call's tool was removed, it answers as unknown. A similar name never takes it.
- Under `ToolExecution::Sequential`, calls after a waiting one are held back too. Concurrent
  calls that do not wait run to completion.
- State written by a call before it asked is kept.

## Where the pause lives

In `context.pause`, outside the history: the reply and its calls join the history only when
every call has a result, so the history is always valid. The record is versioned and plain data
(`Context` implements `serde`), and [sessions](../3-context/02-sessions.md) save it. Resume with
`Session::answer(&agent, answers)`. The agent is not part of the record: build it the same way
again.

While paused, `agent.run` fails with `ResumeError::Paused` and `run_stream` ends at once with
`FinishReason::Interrupt`. To give up, call `context.abandon_pause()`: finished calls keep their
results, waiting ones get an error result, and a new task can start.

Answers are checked before anything runs: `Unknown` (stale or mistyped id), `Duplicate`,
`Unanswered` (every waiting question needs one), `NotPaused`, `Version`. A pause saved by an
earlier build with another record version cannot be answered: abandon it and ask again.

## Side effects and crashes

`Session::answer` uses the pause up in the store before anything runs, so the waiting calls run
at most once. A second handle answering the same pause gets `StaleRevision`. This is as strong
as the store's revision check: `FileSessionStore` serializes saves within one store value only,
so share one between handles, and let only one process answer a session. If the run then
fails, is dropped or the process dies, the stored conversation shows those calls as failed with
"may or may not have run", and there is no pause left to answer. It is saved however the resumed
run ends.

`Agent::resume` keeps no record: the `Context` is yours. Resuming a copy of it again, after an
error or a crash, runs the waiting calls again. For calls that must happen at most once, use a
session or make the tool idempotent.

## Delegated agents

A pause inside an agent used as a tool (or a `DelegateTool` specialist) reaches the root run.
The child's history and its own pause are kept in the root's record; on resume the child carries
on where it stopped rather than starting its task again. Turns already used still count against
the child's iteration limit and the delegation budget.

A [workflow](../5-multi-agent/03-workflow.md) step cannot pause: it fails as incomplete.

## Limits

- Cancelling a run that has waiting calls gives them a cancelled result instead of pausing.
- A pause is resumed with `response.usage` covering the resumed part only.
