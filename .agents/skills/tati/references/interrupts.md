# Approval and interrupts: pause and resume

Read this when a person or another system must approve or answer something mid-run.

## Contents

- Ask
- Resume
- Rules

## Ask

- `Approval::Always` on a tool (`FunctionTool::with_approval`): asks `approval` by itself.
- In a tool: `let answer = ctx.interrupt("city", "Which city?")?;`
- In a `BeforeToolCall` hook: `match event.answer("confirm") { None =>
  HookOutcome::Interrupt { name: "confirm".into(), reason }, .. }`.

## Resume

```rust
let paused = agent.run(task, context).await?;          // FinishReason::Interrupt
let answers: Vec<_> = paused.interrupts().map(|i| (i.id.clone(), json!(true))).collect();
let done = agent.resume(paused.context, answers).await?;
```

`resume_stream` streams it; `Session::answer(&agent, answers)` resumes a saved session. An
approval takes `true` or `{"approved": false, "reason": ".."}`. `context.abandon_pause()` gives
up.

## Rules

- A waiting call runs again from the start: ask before side effects.
- Finished sibling calls never run again.
- Answer every waiting id exactly once, or `ResumeError`.
- Rebuild the agent the same way before resuming; the pause holds no configuration.
- `Session::answer` uses the pause up before running, so waiting calls run at most once; if the
  run fails they show as "may or may not have run". With `FileSessionStore` this holds within
  one store value, not across processes. With plain `Agent::resume`, never resume the
  same `Context` copy twice.
- A question asked again gets a new id.
- A hook that changes a call on resume drops that tool's own answers and child agent.
- Pauses inside delegated agents reach the root and resume in place.
- Workflow steps cannot pause.
