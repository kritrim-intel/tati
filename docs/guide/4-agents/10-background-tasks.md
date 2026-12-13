# Background tasks

Runnable: [`examples/background.rs`](../../../examples/background.rs). No feature flag.

A slow tool blocks the run: the model can do nothing else until it returns. Name the tools that
should not, and the model gets an acknowledgement at once and carries on. The result is added to
the history later, before a model call.

```rust
let agent = Agent::builder("helper", model)
    .instructions("...")
    .tool(crawl)
    .background(BackgroundPolicy::new(["crawl"]).with_max_concurrent(2))
    .build()?;
```

The application decides which tools run in the background, never the model. Build fails with
`AgentBuildError::UnknownBackgroundTool` for a name that is not a registered tool.

## What the model sees

1. The call to `crawl` gets the result "Started `crawl` in the background (task t1). Its result
   will arrive later as a `task_result` call." The call goes through approval, before-hooks and
   middleware as any other. After-hooks see the acknowledgement, not the real result.
2. When a task finishes, the history gets one assistant message with a `task_result` call for
   each finished task (arguments `task`, `call_id` and `tool`; task ids are unique in a run)
   and one result each, in the order they finished. A failed or panicked task is an error result. `ToolCall` and `ToolResult` events
   are emitted for them, so a UI sees them.
3. Delivery happens at the start of every model turn (what has finished by then), and when the
   model would end the run or the batch would pause (see below).

## The run does not end while tasks run

If the model answers without tool calls while tasks are out, the run keeps that answer in the
history (when it has text), waits for the next task to finish, delivers, and asks the model
again. This costs a turn from `max_iterations` and from the delegation tree. If no turn is
left, the run ends as usual and the tasks are aborted: their results are lost.

A pause (an approval or a question to the user) never leaves tasks running. The run waits for
all of them, keeps their results in the pause, and adds them to the history after the resumed
batch's results (no `ToolCall` events are emitted for those). Cancelling during that wait ends
the run as `Cancelled` with no pause. A task that is waiting for a human therefore delays the
pause; keep background tools to work that finishes.

## Limits

`with_max_concurrent(n)` (default 4) bounds tasks that are running or finished and not yet
delivered. A call over the cap gets an error result and does not run. A background child agent
(a `DelegateTool` named in the policy) takes its turns from the same delegation budget as in the
foreground.

Build fails (`AgentBuildError::BackgroundStopTool`, `BackgroundSequential`) for a tool that is
also in `stop_at_tools`, and for `ToolExecution::Sequential`. A direct call (`Agent::call_tool`)
always runs in the foreground. A run with an exhausted token limit or a `MaxTokens` reply does
not wait for tasks.

Cancelling the run, dropping its stream, or the run ending aborts every task. A background tool
gets no progress channel, no way to ask the user, and no parent history; tasks do not outlive
the run or survive a restart (resume starts with none).

## Limits to know

- **Hooks.** After-call hooks see the acknowledgement. The real result is not passed through
  them, so a hook that redacts results does not see it: redact in the tool or in middleware,
  which wraps the real execution. A hook that asks for a retry of the acknowledgement starts a
  second copy.
- **State and usage.** A background tool's writes to the run state after the batch has ended
  are not kept, and tokens a background child agent reports late may not count against the
  parent's token limit. Keep background tools to work that returns its result.
- **Last turns.** The wait costs a turn. With `finalize_on_exhaustion` and the last turn
  reached, a task still out is aborted. Give a run that uses background tools room.
- **Context budget.** All results that finished together form one group; under a tight context
  budget a group that does not fit is left out of the next request.
- **Stats.** The tool's statistics count the acknowledgement, not the work.

## Seeing it

Two background tools finishing out of order are delivered in the order they finish:

```text
assistant: crawl(a), crawl(b)
tool: Started `crawl` in the background (task a)...
tool: Started `crawl` in the background (task b)...
assistant: (waiting)
assistant: task_result(call_id=b)    tool: b done
assistant: task_result(call_id=a)    tool: a done
```
