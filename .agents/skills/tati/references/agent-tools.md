# Agent tools (feature `tools`; `mcp_router` also `mcp`)

`tati::vended_tools`: tools that act on the run, not on files. No sandbox needed.

```rust
use tati::vended_tools::{SubagentTool, handoff_to_user, notebook, sleep, stop};

Agent::builder("lead", model)
    .instructions("..")
    .tool(sleep())            // `seconds`, capped at 60; .max(Duration) changes it
    .tool(stop())             // `message` is the final answer; ends the run after the batch
    .tool(handoff_to_user())  // pauses with question "handoff_to_user"; the reply is the result
    .tool(notebook())         // action: create|list|read|append|replace|insert|clear
    .build()?;
```

- `handoff_to_user`: answer with `agent.resume(context, [(interrupt.id, reply)])`. The reason is
  `{"message": ..}`. The constant `HANDOFF_QUESTION` names the question.
- `notebook`: notes live in `Context::state["notebooks"]` (`NOTEBOOK_STATE_KEY`), so they persist
  with sessions. `notebook_with(max_bytes)` sets the size cap (64 KiB default).
- `SubagentTool::builder(DelegateBudget::new(depth, turns), model)` then `.history(HistoryInheritance::..)` (default none), `.instructions(..)`,
  `.tool(..)` (the pool), `.max_iterations(n)`, `.max_result_chars(n)`, `.name(..)`, `.build()?`.
  The model gives `task`, optional `instructions`, optional `tools` (names from the pool). It
  shares the run-tree budget with `DelegateTool`. Its instructions are model-written: keep
  dangerous tools out of the pool or behind approval.
- `mcp_router(McpConfig, McpOptions).max_connections(n)`: actions `list_servers`, `connect`,
  `list_tools`, `describe_tool`, `call_tool`, `disconnect`. Only servers in the allowlist can be
  named; connections close on `disconnect` and on drop; approval of a target tool is asked as
  `approve_<server>_<tool>#<n>` (`<n>` numbers the connection, so a reconnect asks again).
