# Agent as a tool

A specialist agent can be handed to another agent as an ordinary tool. The parent decides when
to ask, the specialist runs a full agent loop of its own, and the parent gets back a short text
answer. Companion program: `cargo run --example agent_as_tool`
([`examples/agent_as_tool.rs`](../../../examples/agent_as_tool.rs)); it uses scripted `MockModel`s
unless `TATI_MODEL` names a local model.

## Public API

```rust
let researcher = Agent::builder("researcher", model.clone())
    .instructions("Answer factual questions in one or two sentences.")
    .build()?;

let lead = Agent::builder("lead", model)
    .instructions("Delegate lookups to the researcher tool.")
    .tool(researcher.as_tool("ask_researcher", "Ask the researcher a focused question."))
    .build()?;
```

`Agent::as_tool(name, description)` returns an `AgentTool`, which implements `Tool`. Its
argument schema has one required string field, `task`. By default nothing else of the parent's
conversation is passed down, so the model must put everything the specialist needs into
`task`; see [what the child inherits](#what-the-child-inherits) to change that.
`AgentTool::max_result_chars(n)` sets the answer cap.

## What the child inherits

A small model's task for its child often leaves out what the user said. `history` lets the
application pass some of the conversation along:

```rust
let tool = researcher
    .as_tool("ask_researcher", "Ask the researcher a focused question.")
    .history(HistoryInheritance::LastUserTask);
```

| `HistoryInheritance` | The child starts with |
| --- | --- |
| `None` (default) | nothing |
| `LastUserTask` | the task the parent run was given (a direct call has none) |
| `Recent(n)` | at least the last `n` messages, more where needed to keep a call with its results |
| `Full` | the whole conversation |
| `Custom(selector)` | what your `HistorySelector` returns |

The model never chooses. To choose per user or per request, read the run's
`Context::metadata` in a selector, which saves building one agent per policy:

```rust
struct ByUser;

impl HistorySelector for ByUser {
    fn select(&self, history: &[Message], metadata: &Map<String, Value>) -> Vec<Message> {
        match metadata.get("share_history") {
            Some(Value::Bool(true)) => history.to_vec(),
            _ => Vec::new(),
        }
    }
}
```

- "History" is the parent's conversation **before** the reply that made the call, so a child
  never sees its own call or its siblings'. The `task` follows it as a new user message.
- System messages and reasoning are never passed, and neither is a tool call without its
  result. The parent's system prompt, metadata and state stay with the parent.
- What is inherited is not copied back into the parent's history.
- A child paused for approval keeps the history it started with.
- The child's own `ContextPolicy` trims what it received; the task is always sent.
- Inherited user messages can sit right before the task, which is a user message too. A chat
  template that insists on alternating roles may refuse that; try yours before relying on it.
- The tool descriptions change so the model is not told the child sees nothing.

**Security.** History can hold secrets, personal data and untrusted tool output, and it goes
to whatever model the child uses. A child on another server, or one with powerful tools,
should get as little as it needs.

For specialists use `DelegateToolBuilder::specialist_with_history`, and for the `subagent`
tool `SubagentToolBuilder::history`.

## What one call does

1. The `task` is validated (a missing or blank `task` is an error result, and no model call
   is made).
2. The wrapped agent runs once, on a **fresh `Context`**: no history unless you ask for it,
   empty metadata, its
   own instructions and tools. Concurrent calls (several tool calls in one model reply) and
   repeated calls never share a history; nothing the child learns is kept for the next call.
3. The child's final text becomes the tool result, capped.

### Bounded result

The result is the child's final text, held to `max_result_chars` characters (default
`DEFAULT_MAX_RESULT_CHARS`, 4,000) as a hard ceiling: a longer text is cut at a character
boundary and ends with a note such as `[truncated: 16 more characters omitted]` that counts
toward the limit (a limit too small for the note cuts with no note). The same bound applies
to error text. An empty answer becomes a short placeholder so the result is never blank.

### Failure is data

A child that does not return an answer gives the parent an error `ToolOutput` (paired with
the call as usual) and the parent's run continues. That covers a failed model call, a
cancelled child, a child that hit its iteration limit or token limit, one that exceeded its
context window, and a hook fault inside the child. A child that stopped at its iteration or
token limit but has text gives that text in the error, labelled `incomplete answer so far`. The text names the agent and the reason,
for example `Error: agent `researcher` failed: ...`. Only a child that ended normally
(`FinishReason::EndTurn`) counts as an answer: a half-finished iteration-limit message is
never passed off as a result.

## Cancellation

The child's run gets a child token of the call's `ToolContext::cancellation`.

- With the default `CancelPolicy::Immediate`, cancelling the parent aborts the tool batch.
  The in-flight call (and the child run it owns) is dropped at once; the child's model call is
  dropped and its hooks run no more events, like any dropped stream.
- With `CancelPolicy::AfterToolBatch` the parent deliberately lets started tools finish and
  hands them no cancellation, so the child finishes its work too.
- A tool called directly with an already cancelled token ends the child as `Cancelled`, which
  comes back as an error result.

## Usage is counted once

A tool cannot return usage through `ToolOutput` without changing its public shape, so usage
travels through the call context. Each tool batch has one usage sink; a run that was started
by a tool call forwards **every increment to the sink of that call**, which forwards to its own
ancestors, so every ancestor run is credited at once.

- A run records model usage where it receives it, before any hook runs, so a failing
  `AfterModelCall` or `RunEnd` hook cannot lose it.
- Each increment is added once per ancestor, as it happens; a grandchild's usage reaches the
  root when the grandchild's model call completes, not when its parent finishes.
- After a batch the run freezes the sink and folds the total into `AgentResponse::usage` and
  `Context::usage`. Anything an aborted tool reports later is dropped.
- Totals saturate at `u64::MAX` instead of overflowing.

`CancelPolicy::Immediate` does not wait for aborted tools (abort only takes effect when a task
yields, so a tool blocked in synchronous code would otherwise delay cancellation); it freezes
the sink and drops the tasks. `ToolContext::report_usage(Usage)` is available to your own
tools for model spend they cause; report each token once.

## Identity in hook events

Every hook event of a child run carries `HookEvent::parent: Option<ParentRef>`:

| Field | Meaning |
| --- | --- |
| `run_id` | the parent run |
| `agent` | the parent agent's name |
| `turn` | the parent's model-call iteration that made the call |
| `call_id` | the parent's tool call id, as the model gave it |
| `position` | the call's index in the parent's batch |

Provider call ids can repeat across turns, so tell calls apart by `(run_id, turn, position)`. Top-level runs have
`parent: None`. `ToolContext::run_id()`, `turn()` and `position()` expose the same identity to custom
tools.

## Sharing one endpoint

Give parent and child clones of one `ConcurrencyLimit` (through `Retry`) to share a
single-slot server such as one `llama-server`. The parent never holds an inference permit
while its tools run: a permit lives only for the request and its stream. With a one-permit
limit the parent finishes its model turn, releases the permit, and the child can take it.
Several children in one batch queue on the permit and all complete. Do not hold a permit
yourself across a tool call.

## When to use it

Use `as_tool` for focused, single-purpose delegation where the parent writes a full brief. For
a fixed sequence of steps use a workflow (later milestone); for several named specialists with
shared depth and turn budgets use the delegation tool (M3.5).

## Testing

Seam: the parent's `Agent::run` with `MockModel` children (`tests/agent_as_tool.rs`). Assert
the child model's recorded requests (fresh history), the parent's tool results and usage, and
hook events' `parent` link. For the shared endpoint, wrap both models in `Retry` with clones
of one `ConcurrencyLimit::new(1)` under a timeout.
