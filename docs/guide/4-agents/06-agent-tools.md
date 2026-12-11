# Agent tools: steer the run, keep notes, start helpers

Needs the `tools` cargo feature (`mcp_router` also needs `mcp`). Companion program:
`cargo run --example agent_tools --features tools`
([`examples/agent_tools.rs`](../../../examples/agent_tools.rs)).

Six ready-made tools in `tati::vended_tools` that act on the run, not on files or commands. None
of them touches a [sandbox](../1-tools/02-sandbox.md). Add the ones the agent needs:

| Tool | The model uses it to | Built with |
| --- | --- | --- |
| `sleep` | wait a number of seconds | `sleep()` |
| `stop` | end the run with a final answer | `stop()` |
| `handoff_to_user` | ask the user something and wait for the reply | `handoff_to_user()` |
| `notebook` | keep named notes between turns | `notebook()` |
| `subagent` | give one task to a new agent | `SubagentTool::builder(budget, model)` |
| `mcp_router` | connect to an allowlisted MCP server and use its tools | `mcp_router(config, options)` |

```rust
use tati::vended_tools::{handoff_to_user, notebook, sleep, stop};

let agent = Agent::builder("lead", model)
    .instructions("You are a careful assistant.")
    .tool(notebook())
    .tool(handoff_to_user())
    .tool(sleep())
    .tool(stop())
    .build()?;
```

## sleep

`sleep` takes `seconds`, from 0 up to a cap (60 by default; `sleep().max(Duration::from_secs(5))`
changes it). The cap is in the schema and checked again in the tool. A cancelled run ends the
wait at once and the model gets an error result.

## stop

`stop` ends the run after the current tool batch with no further model call. Its `message`
becomes the final answer (`response.text()`); without one the answer is `Done.`. A message past
`max_chars` (default 2,000) is cut. It uses `ToolContext::stop_run` (see [Tools](../1-tools/01-tools.md)), so a failed
`stop` call does not end the run.

## handoff_to_user

`handoff_to_user` pauses the run with a [question](04-interrupts.md) named `handoff_to_user`
whose reason is `{"message": ".."}`. Answer it with `agent.resume(context, [(id, reply)])`; the
reply is the tool's result. This works across a restart, and from inside a subagent: the
question reaches the parent run. Use it for a decision or fact only a person has. For plain
permission use `Approval::Always` instead.

## notebook

One tool with an `action`: `create`, `list`, `read`, `append`, `replace`, `insert`, `clear`.
Notes are named text. `read` shows numbered lines (`start_line`, `end_line`; at most 200 at
once), `replace` needs a unique `old_text`, `insert` takes `after_line` (0 is the top).

The notes live in the run's tool state under `notebooks`, so they travel with the `Context`
and a saved [session](../3-context/02-sessions.md). Two calls on one notebook never lose a
write. A notebook holds 64 KiB by default; `notebook_with(max_bytes)` changes that. Keep the
number small for a 32k model: everything the model reads back uses its window.

## subagent

`SubagentTool` starts a new agent for one `task`. Unlike [delegation](../5-multi-agent/02-delegation.md),
where you build the specialists, here the model may add `instructions` (up to 2,000 characters)
and pick which of the pooled `tools` the subagent gets.

```rust
let tool = SubagentTool::builder(DelegateBudget::new(1, 12), model)
    .instructions("Answer in one word.")   // every subagent gets this first
    .tool(read(sandbox, Limits::new()))     // the pool: the only tools a subagent can have
    .max_iterations(6)
    .build()?;
```

- **Budget.** It draws on the same run-tree budget as `DelegateTool`: `DelegateBudget::new(depth,
  turns)`. Turns are reserved before the subagent starts, so concurrent calls never overspend
  and a refusal reaches the model as a readable error. A subagent cannot start another unless
  the pool holds a subagent tool, and then depth still limits it.
- **Fresh context.** By default the subagent sees its instructions and the task, nothing else.
  `SubagentToolBuilder::history` lets it start with
  [some of the conversation](../5-multi-agent/01-agent-as-a-tool.md#what-the-child-inherits).
- **The model's text is untrusted.** `instructions` is model-written, and a subagent runs with
  tools you chose. Keep powerful tools out of the pool, or put them behind `Approval::Always`:
  approval of a pooled tool pauses the whole run, subagent included.
- **Failure is data.** A subagent that fails or hits its limit gives the parent an error result.
- The result is cut to `max_result_chars` (4,000 by default). Usage counts toward the parent.

The pool is checked when you call `build()`: two tools with one name are refused then.

## mcp_router

`mcp_router` lets the model reach MCP servers without putting their tools in its list. You give
it an allowlist (an [`McpConfig`](../1-tools/04-mcp.md)); the model can only name servers from
it, never a command, address or header. Its actions: `list_servers`, `connect`, `list_tools`,
`describe_tool`, `call_tool`, `disconnect`.

```rust
use tati::mcp::{McpConfig, McpOptions};
use tati::vended_tools::mcp_router;

let allowlist = McpConfig::from_file("mcp.json")?;
let router = mcp_router(allowlist, McpOptions::new()).max_connections(2);
```

- Connections open on `connect`, close on `disconnect`, and close when the router is dropped.
  At most four servers (`max_connections`) are connected at once.
- Each server's own `include` and `exclude` decide which tools exist; names are the ones the
  [MCP client](../1-tools/04-mcp.md) gives them.
- Arguments are checked against the tool's schema before the call. The check uses the schema
  as the client normalizes it, so a recursive part of a schema is checked loosely (the server
  still checks its own), and a tool that needs
  approval (`McpOptions::approval(Approval::Always)`) asks the same question an agent would,
  named `approve_<server>_<tool>#<n>` (`<n>` numbers the connection, so a reconnect asks again).
- Prefer adding a server's tools to the agent directly when you know you need them: the router
  costs extra model turns (connect, list, describe, call). It suits many optional servers.

## Troubleshooting

- *The run does not stop after `stop`.* Only a successful call stops it, and the current batch
  finishes first. Do not offer `stop` together with other tools in one turn.
- *A subagent is refused with "depth" or "turn".* The budget is spent; raise it or let the
  parent do the work.
- *`mcp_router` says "unknown server".* The name is not in the allowlist, or the entry is
  `disabled`.

See also: [Hooks](03-hooks.md), [Interrupts](04-interrupts.md),
[Delegation](../5-multi-agent/02-delegation.md), [Security](../security/01-overview.md).
