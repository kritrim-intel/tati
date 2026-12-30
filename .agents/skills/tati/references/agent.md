# Agent

Read this to build an agent, run its tool loop, stream events or cancel a run. Modules:
`tati::agent` (builder, `Agent`) and `tati::runtime` (`Context`, `AgentEvent`,
`AgentResponse`, `CancelPolicy`; also re-exported from `tati::agent`).

## Contents

- Build and run
- Loop rules
- Events
- Cancellation
- Rules

## Build and run

```rust
let agent = Agent::builder("helper", model)       // model: Arc<dyn ChatModel>
    .instructions("Be concise.")                  // required, non-empty
    .tool(Add)                                    // or .tool_shared(Arc<dyn Tool>)
    .max_iterations(10)                           // default 10, at least 1
    .limits(RunLimits::default().output_tokens(4_000))   // or total_tokens; default none
    .finalize_on_exhaustion(true)                 // last call is tool-free
    .stop_at_tools(["submit"])                    // end when one succeeds
    .build()?;                                    // Err(AgentBuildError), converts to tati::Error

let response = agent.run("task", Context::new()).await?;
let next = agent.run("more", response.context).await?;        // continue the conversation
let mut stream = agent.run_stream("task", Context::new());    // inside a tokio runtime
while let Some(event) = stream.next().await { /* AgentEvent */ }
```

Other builder methods: `response_format(..)` (sampling and thinking live on the client, see model-client),
`cancel_policy(..)`, `cancel_message(..)`. `Agent` is stateless; `Context` holds `messages`
(no system prompt; `response.output_text()` also reads a final result made of blocks), `usage` (running total), `metadata` and `state` (kept by tools).

`AgentResponse`: `context`, `message` (final), `finish_reason`, `usage` (this run),
`iterations`, `error: Option<ModelError>`, `text()`.

## Loop rules

- Each iteration streams one model turn. A turn must complete before any tool is dispatched. A `MaxTokens` reply is never dispatched even if its calls parse: the run ends `MaxTokens`, keeping the partial text (calls dropped from history).
- Tool calls from one reply run concurrently by default, isolated per task;
  `tool_execution(ToolExecution::Sequential)` runs them one at a time in model order. A panic or
  error becomes an `Error: ...` result and later calls still run. History holds one result per call id in call order.
- A final reply with no text and no tool call is asked again once (thinking off if it held
  reasoning), then ends `Error` with `ModelError::EmptyReply`; see `empty_reply_retries`.
  A `MaxTokens` turn with only reasoning gets the same retry, and stays `MaxTokens` without it.
- `Approval::Always` tools pause the run (`FinishReason::Interrupt`); see
  [interrupts](interrupts.md).
- Ends: no tool calls (model's finish reason), `stop_at_tools` success (`EndTurn`, message is
  the tool result), `IterationLimit`, `TokenLimit`, `Cancelled`, or `Error` with `response.error`.
- `limits` count what one run spends, child runs included, not `Context::usage`. Checked before
  each model call (it can overshoot by the calls in flight); a resumed pause keeps its count; a
  child also obeys every limit above it. No limit applies when the server reports no usage.
- A failed model call is reported in the response, not as `Err`. `Err` means the run died.

## Events

`AgentEvent` is non-exhaustive: `ModelCall`, `Model(StreamEvent)`, `ModelResponse`, `ToolCall`
(request order), `ToolSelected` (tool chosen after before-call hooks), `BackgroundStarted`
(a background task started and the call's result is an acknowledgement), `ToolProgress` (from
`ToolContext::report_progress`, before that call's result),
`ToolResult` (completion order), `ToolRepair` (a malformed call was rejected; see
[tool-repair.md](tool-repair.md)), `OutputRepair` (see [constrained-output.md](constrained-output.md)), `Error`, `Done(Box<AgentResponse>)` (always
last). Match with a wildcard arm.

## Cancellation

`run_with_cancel` / `run_stream_with_cancel` take a `CancellationToken`. It races the model
call and each stream item. A kept tool-call turn always has exactly one result per call, in call
order (finished results kept, the rest error results), so the returned context is reusable.
`CancelPolicy::Immediate` (default) aborts running tools; `AfterToolBatch` lets the batch finish
(including queued sequential calls, which `Immediate` never starts).
Dropping the stream aborts the run and in-flight tools.

## Rules

- Pass the returned `context` back in to continue; never keep your own copy of the history.
- Test loop logic with `MockModel`, wire behavior with the stub server; see [testing.md](testing.md).
- Tool details: [tool.md](tool.md). Model details: [model-client.md](model-client.md).
