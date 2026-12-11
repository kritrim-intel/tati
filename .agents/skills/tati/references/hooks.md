# Runtime hooks: Hook, HookEvent, HookOutcome

Read this to observe a run (logging, tracing, recording), refuse, change or retry a tool call,
replace its result, or add a small piece of text to each model request.

## Contents

- Register a hook
- Events
- Deny a tool call
- Change a call or its result
- Faults, cancellation, drop
- Retry and overflow observation
- Request contribution
- Rules

## Register a hook

```rust
#[async_trait]
impl Hook for MyHook {
    async fn on_event(&self, event: &HookEvent) -> Result<HookOutcome, HookError> { /* .. */ Ok(HookOutcome::Continue) }
}
Agent::builder("a", model).instructions("..").hook(MyHook).build()?;   // or .hook_shared(arc)
```

Hooks run in registration order, one at a time, inside the run. No hooks means no change.
Exported from `tati::agent` and `tati::runtime`.

## Events

`HookEvent { run_id, agent, turn, attempt, position, kind, parent }` (`parent` is `Some(ParentRef)` inside an `as_tool` child run); `kind` is the non-exhaustive
`HookKind` (use a wildcard arm): `RunStart`, `PrepareRequest`, `BeforeModelCall { request }`
(exactly what was sent), `AfterModelCall { finish_reason, usage, message, error }`,
`Retry(RetryEvent)`, `ContextOverflow`, `ToolRepair`, `OutputRepair`, `BeforeToolCall`, `AfterToolCall`,
`RunEnd`. `turn` is the iteration (1-based), `attempt` the request attempt within the turn
(0 outside a model call; for tool events the retries so far), `position` the tool call's index in its batch. Provider call ids can
repeat: do not key on them. `run` and `run_stream` fire the same events.

## Deny a tool call

From `BeforeToolCall` return `HookOutcome::DenyTool(ToolDenial::new(DenialReason::Policy,
"why"))`. The tool never runs; the model sees a paired error result; siblings still run; the
first denial wins; `AfterToolCall` carries `denial`.

## Change a call or its result

- From `BeforeToolCall`: `HookOutcome::ReplaceCall(ToolCall)` (name and arguments; revalidated,
  approval still applies) or `HookOutcome::RunTool(ReplacementTool::new(tool))`.
- From `AfterToolCall`: `HookOutcome::ReplaceResult(ToolOutput)` or `HookOutcome::RetryTool`.
  Retries restart at the before-call hooks, `event.attempt` counts them, and a run allows
  `max_tool_retries` (default 3) over all calls.
- History and agent events keep the model's call; hooks and `stop_at_tools` see what ran.

## Faults, cancellation, drop

- `Err(HookError)` is a framework error: `run` returns `Error::Hook`, a stream ends with
  `AgentEvent::HookFailed` (no `Done`), and `RunEnd` does not fire.
- `run_with_cancel`: the run ends `Cancelled` and `RunEnd` is still the last event.
- A cancel raised by a hook is honored before the request is built and before tool dispatch;
  `AfterToolBatch` only protects tools already started.
- Dropping an `AgentStream` aborts immediately; no further hooks run. Hooks are not interrupted
  by cancellation: keep them quick.

## Retry and overflow observation

`Retry` awaits an async `RetryObserver` (`on_retry(&RetryEvent { attempt, delay, error }) ->
RetryControl`) before each backoff, permit released; `GiveUp` stops retrying. Inject one with
`Retry::builder(..).observer(arc)`. Inside a run the same events reach hooks as
`HookKind::Retry` with no wiring: the observer rides on `ChatRequest::observer`, so wrappers
that rebuild a request must copy it. `BeforeModelCall` shows `ChatModel::wire_request` (the
PromptJson projection), which the budget also counts. Retry's partial-output and
permit rules are unchanged. `ContextOverflow { message, recovering }` fires when the server
refuses a request as too large.

## Request contribution

On `PrepareRequest` return `HookOutcome::AddToRequest(text)`: appended to the system prompt,
capped at `MAX_CONTRIBUTION_CHARS`, counted in the context budget (so it can end the run with
`ContextWindowExceeded`), never stored in history.

## Rules

- A denial is data; use `Err` only for a hook that is itself broken.
- Never block in a hook; the run waits for it.
- Hooks must not assume a `RunEnd` after a drop or a hook fault.
