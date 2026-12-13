# Extension points: tool middleware and plugins

Opt-in. `tati::tool::{ToolMiddleware, Next}` and `tati::agent::Plugin`.

- `ToolMiddleware::call(&self, call, ctx, next: Next<'_>) -> ToolOutput`. `next.run().await`
  runs the rest of the chain and the tool; not calling it answers the call (cache). It cannot
  change the call (use a hook's `ReplaceCall`). `AgentBuilder::tool_middleware(m)`; the first one
  registered is the outermost.
- Order of one call: before-call hooks, approval, middleware, the tool (the one a hook's
  `RunTool` chose), after-call hooks. A denied or unapproved call never reaches middleware.
  Every execution goes through it (retry hook re-runs, the run after approval, `call_tool`), not
  the wait for an answer. It runs on the tool's task, so cancel and panic work as for a tool.
- `Plugin` (`name`, and defaults for `tools`, `hooks`, `tool_middleware`, `instructions`),
  `AgentBuilder::plugin(p)`: static; parts are added in call order. Instructions are appended to
  the agent's after a blank line and counted by `ContextPolicy`. An empty or repeated plugin
  name, or a tool name already taken, is `AgentBuildError::Plugin { plugin, reason }`.
- No model-middleware trait: a `ChatModel` wrapper (`Retry`, `Logged`) is it. No intervention
  trait: hooks deny, change and interrupt.
- Example: `examples/extension_points.rs`. Guide: `docs/guide/4-agents/08-extension-points.md`.
