# Bounded tool-call repair

Small local models sometimes emit a tool call that cannot run: the arguments are cut-off or
invalid JSON, the call names a tool that does not exist, or the arguments break the tool's
schema. Without repair the run either ends with an error or feeds an error result back
after other calls in the same reply already ran. `ToolRepairPolicy` gives such a reply a
bounded, safe second chance. Companion program: `cargo run --example tool_repair`
([`examples/tool_repair.rs`](../../../examples/tool_repair.rs)); it uses a scripted `MockModel`
unless `TATI_MODEL` names a local model.

## Turning it on

```rust
let agent = Agent::builder("helper", model)
    .instructions("..")
    .tool(Add)
    .tool_repair(ToolRepairPolicy::new(2)) // at most 2 corrective turns per run
    .build()?;
```

The default is off (`ToolRepairPolicy::disabled()`): no corrective turn ever happens. One
error change applies even with repair off: native arguments that are not valid JSON and a
malformed prompt-JSON envelope used to be `ModelError::Decode` and are now
`ModelError::InvalidToolCall`. Callers that match `ModelError::Decode` for these cases must
also match `InvalidToolCall`.
`ToolRepairPolicy::new(n)` allows `n` repair turns **per run**, not per reply. It works with
native tool calls and with `ToolCallMode::PromptJson`.

## What counts as malformed

Two kinds of failure, both found on a *completed* reply:

1. **Undecodable call.** Native arguments that are not valid JSON, or a prompt-JSON envelope
   that is not valid. The model layer reports this as `ModelError::InvalidToolCall { message,
   reply }`, distinct from `ModelError::Decode` (a body that is not a chat completion at all,
   which is not repairable). `reply` is the offending text.
2. **Rejected batch.** The calls decoded, but a call names no registered tool or its
   arguments fail the tool's schema (`ToolSet` validation, the same checks tools get at
   execution).

## What a repair does

1. The whole reply is checked before anything is dispatched. One bad call rejects the
   **entire batch**: a valid sibling call never runs, so a repair cannot leave the world
   half-changed or run a side effect twice.
2. The rejected reply is kept in history as an assistant message **without tool calls** (its
   text plus a one-line note per call, such as ``[tool call c0 `add` with arguments {..}]``).
   So history never holds a call without a result. When one call of a reply is undecodable,
   the error still reports the whole reply: its text, **every** call (id, name, raw
   arguments, including the valid ones) and every problem, so no sibling call is lost.
3. A user message follows: "Your tool call was rejected and nothing was run: <what was
   wrong>. Reply again with a corrected tool call, or answer in plain text." All problems of
   a batch are listed together.
4. The next loop turn is an ordinary model call. `AgentEvent::ToolRepair { iteration,
   problem }` is emitted for the rejected iteration.

A batch that was dispatched is never replayed: repair applies only to a reply that is
rejected before dispatch, and later turns only see its results as history.

## Budget and limits

- A repair is a normal model call, so it **consumes one of the run's iterations**
  (`max_iterations`). A malformed reply on the last iteration cannot be repaired.
- With `finalize_on_exhaustion(true)` the last iteration is a tool-free answer turn, which
  cannot carry a corrected call. So a repair is only granted when the next iteration still
  offers tools; otherwise the run ends with the `InvalidToolCall` error.
- When the repair budget (or the iteration budget) is spent, the run ends with
  `FinishReason::Error` and `response.error` is `ModelError::InvalidToolCall`. For a
  rejected batch the rejected reply is still in history (without calls) and nothing ran.
- A reply cut off by the token limit (`FinishReason::MaxTokens`) is **never repaired**:
  `MaxTokens` stands and nothing is dispatched, even when the calls parse (see the agent-loop
  guide): the run ends with the partial reply kept as text.
- `ModelError::InvalidToolCall` is not retried by `Retry`: resending the same request
  would not change the model's reply.
- Without a policy, an invalid but decodable batch keeps the old behavior (each bad call
  becomes an error result the model reads; valid calls in it run).

## Why this design

- The loop owns repair because only it sees history and the iteration budget; wrappers like
  `Retry` operate on a single request.
- Validating the whole batch first is the one rule that makes repair safe with tools that
  have side effects.
- Keeping the rejected reply as text (not as calls) is what keeps history valid for strict
  chat templates and for prompt-JSON projection.
- Usage of a reply that failed to decode is not counted (the model layer returns an error
  instead of a response); the corrective turn's usage is.

## Testing it

`tests/tool_repair.rs` drives `Agent::run` / `run_stream` against the stub server: repair
that succeeds, exhausted budgets, iteration limits, truncation, zero dispatch from a rejected
batch, no replay of a dispatched batch, and the prompt-JSON envelope.
