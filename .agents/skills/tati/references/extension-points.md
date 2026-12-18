# Extension points: tool and model middleware, and plugins

Opt-in. `tati::tool::{ToolMiddleware, Next}`, `tati::model::{ModelMiddleware, ModelContext}` and `tati::agent::Plugin`.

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
- `ModelMiddleware::call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError>`
  (`tati::model`), `AgentBuilder::model_middleware(m)`, `Plugin::model_middleware()`. Stream-shaped,
  because the loop streams. `next.run(request)` runs the rest and the model, can be run again only
  before a stream is returned; it puts the call's observer back on the request. Not calling it
  answers the call (`reply_stream(&response)`). First registered outermost, a plugin's where `plugin(..)` was called.
  `next.run` after a hook veto or a spent token limit errors. Hooks fire once per call however often it runs `next`; a refused call never reaches it;
  cancel drops it. The summarizer's model is not wrapped. Helpers: `map_request`, `map_reply`,
  `tool::map_output`. No built-in middleware. A `ChatModel` wrapper still fits per-model things.
- No intervention trait: hooks deny, change and interrupt.
- Examples: `examples/extension_points.rs`, `examples/model_middleware.rs`. Guide: `docs/guide/4-agents/08-extension-points.md`.

Model middleware counts usage read through `Next::run`, including fully read replies
it discards. A cache hit without a downstream call contributes zero. Implement
`usage_tracked` only when all model calls go through `Next` and downstream streams
stay within the call or its returned stream. Unread provider usage remains incomplete.
