# Agent as a tool: Agent::as_tool, AgentTool

Read this to let one agent ask a specialist agent for focused work.

## Contents

- Wrap an agent
- Per-call behavior
- Failure, cancellation, usage
- Identity in hooks
- Shared endpoint
- Rules

## Wrap an agent

```rust
let tool = specialist.as_tool("ask_specialist", "Ask for one focused piece of work.")
    .max_result_chars(2_000);                 // optional; default DEFAULT_MAX_RESULT_CHARS (4000)
let lead = Agent::builder("lead", model).instructions("..").tool(tool).build()?;
```

`AgentTool` implements `Tool`; its schema is one required string, `task`. Exported from
`tati::agent` (`AgentTool`, `DEFAULT_MAX_RESULT_CHARS`, `ParentRef`).

## Per-call behavior

- Each call runs the wrapped agent on a fresh `Context` (no shared history or metadata), so
  concurrent and repeated calls are isolated. By default the child only sees `task`.
- `.history(HistoryInheritance::{LastUserTask, Recent(n), Full, Custom(selector)})` also gives it
  the parent's conversation before the calling reply (no system messages, reasoning or unpaired
  tool calls). `HistorySelector::select(history, metadata)` picks per run from `Context::metadata`.
  History can carry secrets and untrusted text to the child's model.
- The result is the child's final text, held to `max_result_chars` characters as a hard
  ceiling (the `[truncated: N more characters omitted]` note counts); error text is bounded too;
  an empty answer becomes a placeholder.

## Failure, cancellation, usage

- Failure is data: a failed, cancelled, iteration-limited, token-limited, context-exceeded or
  hook-faulted child gives an error `ToolOutput` naming the agent; the parent run continues.
  Only `FinishReason::EndTurn` is an answer.
- Cancellation: the child's run gets a child token of the call's token. `CancelPolicy::Immediate`
  drops the call and the child with it; `AfterToolBatch` lets the batch (child included) finish.
- A child stopped by iteration or token limit with text puts it in the error, labelled incomplete.
- Usage: a run records usage when received (before hooks) and forwards each increment once up
  the chain of ancestor usage sinks; the batch total is folded into the parent's
  `AgentResponse::usage` and `Context::usage`. Totals saturate. Immediate cancel never waits for
  aborted tools. Custom tools that
  spend model tokens can call it too; report each token once.

## Identity in hooks

Child hook events have `HookEvent::parent = Some(ParentRef { run_id, agent, call_id, position })`;
top-level runs have `None`. Tell calls apart by `(run_id, turn, position)`, not by call id. Custom
tools read `ToolContext::run_id()` and `position()`.

## Shared endpoint

Clone one `ConcurrencyLimit` into the `Retry` of both parent and child. The parent holds no
permit while tools run, so a one-permit endpoint completes; parallel children queue.

## Rules

- No new constructor options on the child: configure the child agent itself.
- Never hold an inference permit across a tool call.
- Do not rely on call ids to match child runs to parent calls.
