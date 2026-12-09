# Direct tool calls: your code calls, the model sees

`Agent::call_tool(name, args, context)` runs one of the agent's tools with no model call and
records it in the conversation, as if the model had asked.

```rust
let loaded = agent.call_tool("load_notes", json!({"user": "Mina"}), Context::new()).await?;
let answer = agent.run("What do I need to buy?", loaded.context).await?;
```

Use it when you already know what the model will need (preload a file or notes), when the user
asks for an action through your own UI and may then ask about its output, or for a step that
must always happen. If the model never needs to see the result, call your function directly.

## It goes the way a model's call goes

- The name is [resolved](../1-tools/01-tools.md) and the arguments are checked.
- [Hooks](03-hooks.md) run before and after, and can deny, change or retry the call.
- A tool with `Approval::Always`, or one that asks a question, [pauses](04-interrupts.md).
  Answer with `resume` or `Session::answer`; that also ends without a model call.
- A failure is an error result in the history, not an `Err`. The exception: an unknown name,
  or arguments that are not an object, gives the error result and records nothing, so a typo
  cannot leave a call a server would refuse.

Strands' direct calls skip hooks and turn a question into an error. tati does not, so a direct
call cannot get round a check.

## What you get back

An ordinary `AgentResponse`: `message` is the tool result, `finish_reason` is `EndTurn` (or
`Interrupt`), `iterations` is 0. The history gains an assistant message holding the call and the
tool message holding its result. The call id is `direct-<n>`.

`call_tool_stream` streams events, including the tool's progress. To keep a direct call in a
session, assign `response.context` to `session.context_mut()` and call `session.save()`.

A direct call in an empty conversation puts a tool call before the first user message. Qwen
accepts that; a chat template that insists on starting with the user would not.

Memory recall does not run for a direct call: there is no task to recall for.

Run it: `cargo run --example direct_calls`.
