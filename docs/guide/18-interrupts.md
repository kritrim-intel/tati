# Approval and interrupts: pause and resume

A run can stop in the middle of a tool batch to ask the caller something, and carry on later,
in the same process or another one. Companion program: `cargo run --example interrupts`
([`examples/interrupts.rs`](../../examples/interrupts.rs)).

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

Each `Interrupt` has an `id`, a `name`, a `reason`, the `call` it is about and the `agent` that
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
  again.
- Under `ToolExecution::Sequential`, calls after a waiting one are held back too. Concurrent
  calls that do not wait run to completion.
- State written by a call before it asked is kept.

## Where the pause lives

In `context.pause`, outside the history: the reply and its calls join the history only when
every call has a result, so the history is always valid. The record is versioned and plain data
(`Context` implements `serde`), and [sessions](13-sessions.md) save it. Resume with
`Session::answer(&agent, answers)`. The agent is not part of the record: build it the same way
again.

While paused, `agent.run` fails with `ResumeError::Paused` and `run_stream` ends at once with
`FinishReason::Interrupt`. To give up, call `context.abandon_pause()`: finished calls keep their
results, waiting ones get an error result, and a new task can start.

Answers are checked before anything runs: `Unknown` (stale or mistyped id), `Duplicate`,
`Unanswered` (every waiting question needs one), `NotPaused`, `Version`.

## Side effects and crashes

Resuming does not mark the saved pause as used. If the process dies while resuming, the saved
copy is unchanged and resuming it runs the waiting calls again. For calls that must happen at
most once, make the tool idempotent (the interrupt id is a usable key). `Session::answer` saves
however the resumed run ends, so a model error after the tools ran does not bring them back.

## Delegated agents

A pause inside an agent used as a tool (or a `DelegateTool` specialist) reaches the root run.
The child's history and its own pause are kept in the root's record; on resume the child carries
on where it stopped rather than starting its task again. Turns already used still count against
the child's iteration limit and the delegation budget.

A [workflow](17-workflow.md) step cannot pause: it fails as incomplete.

## Limits

- Cancelling a run that has waiting calls gives them a cancelled result instead of pausing.
- A pause is resumed with `response.usage` covering the resumed part only.
