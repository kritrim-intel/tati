# Runtime hooks

A hook watches a run from inside and can steer it in a few narrow ways: it can refuse, change or
retry a tool call, replace a tool's result, and add a short piece of text to the next request.
Everything else is observation: logging, tracing, your own recording. Companion program:
`cargo run --example hooks` ([`examples/hooks.rs`](../../../examples/hooks.rs)); it uses a
scripted `MockModel` unless `TATI_MODEL` names a local model.

## Registering a hook

```rust
struct Audit;

#[async_trait]
impl Hook for Audit {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> {
        if let HookKind::BeforeToolCall { call } = &event.kind {
            if call.name == "delete_all" {
                return Ok(HookOutcome::DenyTool(ToolDenial::new(
                    DenialReason::Policy,
                    "deleting is not allowed",
                )));
            }
        }
        Ok(HookOutcome::Continue)
    }
}

let agent = Agent::builder("ops", model)
    .instructions("..")
    .hook(Audit)          // or .hook_shared(Arc<dyn Hook>)
    .build()?;
```

`Hook` is one async method over one event type, object-safe like `Tool` and `ChatModel`.
Hooks run in registration order, one at a time, inside the run. An agent with no hooks
behaves exactly as before.

## The event

`HookEvent` carries where it happened, then what happened (`kind`, a non-exhaustive
`HookKind`):

| Field | Meaning |
| --- | --- |
| `run_id` | process-unique id of the run |
| `agent` | the agent's name |
| `turn` | model-call iteration, from 1 (0 before the first) |
| `attempt` | request attempt within the turn; above 1 only after a context overflow was recovered; 0 outside a model call. For tool events: retries so far, 0 the first time |
| `position` | index of the tool call in the model's batch; set for tool events only |
| `parent` | for a delegated child run (`Agent::as_tool`), the parent run's tool call; `None` otherwise (see [agent as a tool](../5-multi-agent/01-agent-as-a-tool.md)) |

A provider's tool call id can repeat across turns, so use `run_id`, `turn` and `position` to
tell calls apart.

| `HookKind` | When |
| --- | --- |
| `RunStart { task }` | first event |
| `PrepareRequest` | once per turn, before the request is built (see contributions) |
| `BeforeModelCall { request }` | each request, exactly as the model puts it on the wire: after context projection and contributions, and after the client's own adaptation (with `ToolCallMode::PromptJson` the protocol text is in the system message and native tools are gone; see `ChatModel::wire_request`) |
| `AfterModelCall { finish_reason, usage, message, error, timing }` | each request, whether it succeeded, failed or was cancelled |
| `Retry(RetryEvent)` | `Retry` is about to wait and try the same request again |
| `ContextOverflow { message, recovering }` | the server refused a request as too large |
| `ToolRepair { problem }` | a malformed tool call was rejected for a corrective turn |
| `BeforeToolCall { call }` | before dispatch; may be denied or changed |
| `AfterToolCall { call, output, denial }` | the call has a result (ran, denied, cancelled, needs approval); `call` is as it ran; may replace the result or retry |
| `RunEnd { finish_reason, usage, iterations, error }` | last event |

`run` and `run_stream` share one executor, so they fire the same events in the same order.
For a plain tool turn: `RunStart`, `PrepareRequest`, `BeforeModelCall`, `AfterModelCall`,
`BeforeToolCall`, `AfterToolCall`, then the next turn, ending in `RunEnd`.

## Denying a tool call

Answer `HookOutcome::DenyTool(ToolDenial::new(reason, message))` from `BeforeToolCall`. The
tool does not run. The model sees an ordinary error result for that call
(`Error: tool call denied (policy): ...`), so the history stays valid: every call has exactly
one result. Other calls in the same batch are unaffected. The first denial wins: hooks
registered after the denying one do not see that call's `BeforeToolCall`, but every hook sees
its `AfterToolCall`, with `denial` set. `DenialReason` says why (`Policy`, `Permission`,
`Other`).

A denial is data, not an error. A hook that itself fails returns `Err(HookError)`:

- `Agent::run` returns `Err(Error::Hook(..))`; `run_stream` ends with `AgentEvent::HookFailed`
  instead of `Done`.
- The run stops where it was. `RunEnd` does not fire after a hook fault.

## Changing a call

From `BeforeToolCall`:

- `HookOutcome::ReplaceCall(call)` runs that name and those arguments instead. The id stays the
  model's. The name resolves like a model's, the arguments are validated again, and a tool that
  needs approval still needs it.
- `HookOutcome::RunTool(ReplacementTool::new(tool))` runs a tool object instead, registered or
  not, with the call's arguments. It stays selected even if a later hook changes the name.

Later hooks see the changed call. `stop_at_tools` follows the tool that ran. The history and the
`ToolCall`, `ToolProgress` and `ToolResult` events keep the model's call, so the history never
claims the model asked for something it did not. The model therefore sees its own request next
to the result of the changed one: say so in the result when that could mislead it.

## Changing a result

From `AfterToolCall`:

- `HookOutcome::ReplaceResult(output)` is what the model, the `ToolResult` event and later hooks
  get. A replaced result is not cut to the tool's result cap.
- `HookOutcome::RetryTool` runs the call again, starting from the before-call hooks with the
  model's call. `event.attempt` counts the retries, so `attempt == 0` retries once.

Retries are bounded per run, over all calls: `AgentBuilder::max_tool_retries`, default 3. Past
the bound the result stands. Each run of a tool is real: side effects, state writes and the
usage of a delegated agent all count. Only a call that ran can be retried. If a cancel arrives
before the retry starts, the result of the run that happened is kept.

The `ToolResult` event is sent after the after-call hooks, once, with the final result.

## Pausing

`HookOutcome::Interrupt { name, reason }` from `BeforeToolCall` pauses the run to ask the caller
about the call; see [approval and interrupts](04-interrupts.md).

## Cancellation and dropping

Explicit cancellation (`run_with_cancel`) ends the run with `FinishReason::Cancelled` and
`RunEnd` is still the last hook event, so a recorder always sees how the run ended. A cancel that arrives while a
hook runs is honored at the next boundary: after `PrepareRequest` (before the request is
built or budget-checked) and before any tool is dispatched, so a cancelling hook never starts
more tools; `CancelPolicy::AfterToolBatch` only protects tools that already started. With
`CancelPolicy::Immediate`, a slow `AfterToolCall` hook does not delay aborting sibling tools
that are still running. Dropping
an `AgentStream` is different: it stays an immediate abort. The task is cancelled where it
stands, a hook in progress is dropped, and no further hooks run. Hooks are not interrupted by
cancellation, so keep them quick.

## Retry and overflow

`Retry` reports its own backoffs: each time it will wait and try the same request again it
calls a `RetryObserver` with a `RetryEvent { attempt, delay, error }` and awaits the answer
(`RetryControl::Continue` or `GiveUp`) before it sleeps or sends anything. The failed attempt's
endpoint permit is already released, so a slow observer, even one that calls the same
endpoint, cannot deadlock the limit; and a failing hook answers `GiveUp`, so no further
request is sent. Inside an agent run these reach your hooks as `HookKind::Retry`, with no
setup. Outside a run you can inject an observer on the wrapper:

```rust
Retry::builder(inner).observer(Arc::new(MyObserver)).build()?;
```

How a run's hooks reach the `Retry` that is buried in your model stack: the observer travels
on the request (`ChatRequest::with_observer`; the field is ignored by equality and
serialization). Every wrapper that passes the request on carries it along, so it follows the
call, not the task that happens to poll it: an unrelated `Retry` that a wrapper polls inline
is not attributed to the run, and a wrapper that `tokio::spawn`s the real call still reports.
A wrapper that rebuilds the request from scratch must copy `request.observer` to keep it.

Retry's other rules are unchanged by observing: it still retries only before any content
reached the caller, so an error after streamed output is neither retried nor reported as a
retry. The final failure of a call is not a `Retry` event; it is the `error` of
`AfterModelCall`. Agents without hooks attach no observer and do no observation work.

`ContextOverflow` fires when the server refuses a request as too large; `recovering` says
whether the context policy will try a smaller one (`BeforeModelCall` with `attempt` 2 follows).
`ToolRepair` mirrors `AgentEvent::ToolRepair`.

## Adding text to the request

On `PrepareRequest`, answer `HookOutcome::AddToRequest(text)`. The text of all hooks is joined
and appended to the system prompt of that turn's requests (every attempt of the turn), cut at
`MAX_CONTRIBUTION_CHARS` (4,000 characters). It is added before the context budget is
checked, as part of the protected system prompt: with a `ContextPolicy`, a contribution that
does not fit ends the run with `FinishReason::ContextWindowExceeded` before any request is
sent, exactly like an oversized system prompt. What the client adds on the wire (the prompt-protocol text in `PromptJson` mode) is counted too, via `ChatModel::wire_request`, before the history is fitted. Hook text never bypasses budget validation,
and it is never stored in the canonical history.

## Testing

Seam: `Agent::run` / `run_stream` with `MockModel` and a recording hook
(`tests/hooks.rs`). Record events into a shared `Vec`, compare the labels of both entry
points, and assert on `mock.requests()` for the request a hook saw. Retry observation uses
`ManualClock` and `FixedJitter`, so nothing sleeps.
