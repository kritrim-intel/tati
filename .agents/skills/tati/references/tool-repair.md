# Bounded tool-call repair: ToolRepairPolicy

Read this when a small model sends tool calls that are malformed (broken JSON, unknown tool,
arguments that fail the schema) and you want the agent to ask it to try again instead of
failing or half-running a batch.

## Contents

- Enable it
- What is repaired
- What a repair does
- Budget and limits
- Testing
- Rules

## Enable it

```rust
let agent = Agent::builder("helper", model)
    .instructions("..")
    .tool(Add)
    .tool_repair(ToolRepairPolicy::new(2))   // default: ToolRepairPolicy::disabled()
    .build()?;
```

`ToolRepairPolicy::new(n)`: at most `n` corrective turns per run (0 = off). Works with native
tools and `ToolCallMode::PromptJson`. Exported from `tati::agent` (and `tati::runtime`).

## What is repaired

- `ModelError::InvalidToolCall { message, reply }`: native arguments or a prompt-JSON
  envelope that are not valid JSON. Separate from `ModelError::Decode` (not repairable, not
  retried). `ModelError` is non-exhaustive.
- A decoded batch where a call names no registered tool or fails schema validation.

## What a repair does

The whole batch is validated before any dispatch (one bad call rejects all: zero dispatch).
The rejected reply goes into history as an assistant message with no tool calls (text plus a
note per call), then a user message says what was wrong. The next loop turn is a normal model
call. `AgentEvent::ToolRepair { iteration, problem }` is emitted. A dispatched batch is never
replayed.

## Budget and limits

- A repair spends one of `max_iterations`; none left means no repair. With
  `finalize_on_exhaustion`, the tool-free final turn is not a repair turn either.
- `InvalidToolCall` carries the whole reply (text, every call, every problem). With repair off,
  callers matching `ModelError::Decode` for bad tool arguments must also match it.
- Budget spent: run ends `FinishReason::Error`, `response.error` is `InvalidToolCall`.
- `FinishReason::MaxTokens` replies are never repaired and never dispatched: the run ends `MaxTokens`.
- `Retry` does not retry `InvalidToolCall`.
- Policy off: a decodable invalid batch still becomes per-call error results (old behavior).

## Testing

Stub server (`tests/tool_repair.rs`): queue a broken reply then a good one, count tool runs
with an atomic, assert on `stub.requests()` (the corrective user message) and on
`response.context.messages` (no call without a result). Runnable demo:
`examples/tool_repair.rs`.

## Rules

- Keep the budget small (1 to 3); each repair is a full model call.
- Do not rely on repair for tools that must not be called twice: it never re-dispatches, but
  a rejected batch is not partially run either.
