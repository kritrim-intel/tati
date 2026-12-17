# Background tasks

`tati::runtime::BackgroundPolicy::new(names).with_max_concurrent(n)` (default 4) and
`AgentBuilder::background(policy)`; unknown name fails the build (`UnknownBackgroundTool`). No feature.

- The application picks the tools. A call returns an acknowledgement at once; the tool (with
  middleware) runs on the run's task set. After-hooks see the acknowledgement. A `BackgroundStarted`
  event identifies the original call and task before the acknowledgement.
- Finished tasks become one assistant message of `task_result` calls (args `call_id`, `tool`) plus
  results, completion order, at the start of each model turn, and (waiting) when the model would end
  or a batch would pause. `ToolCall`/`ToolResult` events are emitted. Failure or panic = error result.
- Model answers with no calls while tasks are out and a turn is left: answer kept (if text), wait,
  deliver, ask again. No turn left: run ends, tasks aborted.
- Over the cap: error result, tool not run. Cancel, stream drop, run end abort all tasks. No progress
  channel, no ask/pause link, no parent history for background tools. Tasks do not survive a restart.
- Build errors: `BackgroundStopTool`, `BackgroundSequential`. Direct calls run in the foreground. A pause
  waits for tasks and carries their results in `Pause` (added after the resumed results).
- After-hooks run on the acknowledgement and again on the real result (retry ignored). Each task has its
  own state and usage, folded in at delivery. Before the last turn the run waits for all tasks. Each
  result is its own call/result pair. Stats count the acknowledgement.
- A `DelegateTool` can be background; it shares the delegation budget. Example `examples/background.rs`;
  guide `docs/guide/4-agents/10-background-tasks.md`.
