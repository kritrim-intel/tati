# The agent: builder, loop, events and cancellation

An `Agent` weaves a model, instructions and tools into a loop: call the model, run the tools
it asks for, feed the results back, repeat until it answers. This guide explains the public
API and what happens inside a run. Run the companion program with
`cargo run --example agent` ([`examples/agent.rs`](../../../examples/agent.rs)); it uses a scripted
`MockModel` unless `TATI_MODEL` names a local Ollama model.

## Empty replies

A reply that ends the turn with no tool call and no text is not an answer. Thinking models
sometimes leave the answer in their reasoning and send nothing else (seen with Qwen3.5 9B). The
agent drops the reply, emits `AgentEvent::EmptyReply` and asks again, with thinking off when the
reply held reasoning. The retry uses an iteration. `empty_reply_retries(n)` sets how often
(default 1); when they run out the run ends with `FinishReason::Error` and
`ModelError::EmptyReply`, and a [delegated agent](../5-multi-agent/01-agent-as-a-tool.md) reports an error result.

Thinking can also use the whole reply limit, leaving reasoning, no text and
`FinishReason::MaxTokens`. That turn gets the same retry without thinking. When the retry
cannot run, or is cut again, the run ends with `MaxTokens`, not `EmptyReply`.

A client that cannot switch thinking off refuses that retry. The default `Dialect`'s refusal ends
the run with `MaxTokens` as above. A custom `Dialect` that refuses with its own `InvalidRequest`
ends it with `FinishReason::Error`, and the cut reply is still in the response and the history.

## Token limits

`max_iterations` bounds how many model calls a run makes. `limits` bounds what it spends:

```rust
let agent = Agent::builder("helper", model)
    .instructions("Be concise.")
    .limits(RunLimits::default().output_tokens(4_000).total_tokens(40_000))
    .build()?;
```

- The count is this run's, delegated child runs included. Usage already in the `Context` from
  earlier runs does not count. A run paused for approval keeps its count when it resumes.
- It is checked before each model call, and a run that has used at least the limit ends with
  `FinishReason::TokenLimit`. The tool calls of the last reply still run, so the history stays
  valid and you can continue it with a new run. No extra final answer is asked for.
- A child agent stops at its own limit or at any limit above it, so a child can only be held
  tighter than its parent.
- Usage is known only once a reply is in, so a run can overshoot by the calls in flight: one,
  or one per child running at the same time.
- A server that reports no usage cannot be limited; nothing is estimated.

See [`examples/run_limits.rs`](../../../examples/run_limits.rs)
(`cargo run --example run_limits`).

## Build, then run

```rust
let agent = Agent::builder("helper", model)      // model: Arc<dyn ChatModel>
    .instructions("Be concise.")
    .tool(Add)
    .max_iterations(10)
    .build()?;                                   // validates everything up front

let response = agent.run("What is 2 + 3?", Context::new()).await?;
println!("{}", response.text());
let next = agent.run("And plus one?", response.context).await?;   // continue
```

`Agent` is stateless and holds only configuration, so one agent serves many concurrent runs.
All continuity lives in the `Context` you pass in and get back (`tati::runtime::Context`):

| Field | Meaning |
| --- | --- |
| `messages` | conversation so far, without the system prompt (the loop prepends it on each call) |
| `usage` | tokens summed over every model call made with this context |
| `metadata` | free-form `serde_json` map for you; the loop never reads it |
| `state` | what tools keep for the conversation ([guide 03](../1-tools/01-tools.md)) |

### Builder options

| Method | Default | Notes |
| --- | --- | --- |
| `instructions(s)` | required | system prompt, must be non-empty |
| `tool(t)` / `tool_shared(arc)` | none | duplicate or empty names are reported by `build()` |
| `max_iterations(n)` | 10 | model calls per run, at least 1 |
| `limits(RunLimits)` | none | token caps per run (see Token limits) |
| `finalize_on_exhaustion(bool)` | off | reserve the last call for a tool-free answer |
| `stop_at_tools([names])` | none | end the run when one of these succeeds; names must exist |
| `response_format(..)` | server default | applied to every model call. Sampling and thinking are not set here: put them on the client with `default_options` |
| `tool_execution(ToolExecution)` | `Concurrent` | `Sequential` runs one call at a time, in order |
| `cancel_policy(CancelPolicy)` | `Immediate` | see Cancellation |
| `cancel_message(text)` | none | closing assistant message added when cancelled |
| `tool_repair(policy)` | off | bounded corrective turns for malformed tool calls ([guide 09](02-tool-call-repair.md)) |

`build()` returns `AgentBuildError` (`EmptyName`, `EmptyInstructions`, `ZeroIterations`,
`ZeroTokenLimit`, `Tool(ToolSetError)`, `UnknownStopTool(name)`), which converts into `tati::Error::Agent`.

## The loop

Written once in `runtime/executor.rs`. Each iteration:

1. Build the request: system prompt, then `context.messages`, plus the tool specs.
2. Call `chat_stream`, folding the events with `StreamAccumulator` into one `ChatResponse`.
   Every stream event is also forwarded as an `AgentEvent::Model(..)`.
3. Only a completed turn counts. If the call fails, or the stream ends without a stop (a
   truncated reply, bad tool-call JSON), the run ends with the error and **no tool is
   dispatched** from the partial reply.
   A reply that finished with `MaxTokens` is also never dispatched, even when its calls
   parse: the batch may be incomplete. The run ends with `FinishReason::MaxTokens`, keeping
   the partial assistant message (its text plus a note per call, with the tool calls
   removed so no call lacks a result) and the usage. This holds for native and prompt-JSON
   calls, with or without a repair policy, in `run` and `run_stream`.
4. No tool calls: the run ends with the model's finish reason (`EndTurn`, `MaxTokens`, ...).
5. Otherwise append the assistant message, run every call (below), append one
   `Message::Tool` per call, and go around again.

A reply is a tool turn because it has `tool_calls`, whatever `finish_reason` says (some local
servers answer `stop` with calls), with one exception: a `MaxTokens` reply never dispatches,
even when its calls parse (see step 3).

### Running tools

Calls from one reply run concurrently by default, each on its own tokio task, through
`ToolSet::execute`. Set `tool_execution(ToolExecution::Sequential)` when tools write to the same
place: each call then starts only after the previous result and its hooks are done, in the order
the model made them, and a failed call does not stop the later ones. `ToolSet::execute` which never fails: unknown tools, invalid arguments and tool errors become
`Error: ...` outputs the model sees. A tool that **panics** also becomes an error output and
does not disturb its siblings. A tool whose `approval()` is `Approval::Always` pauses the run
until the caller answers ([approval and interrupts](04-interrupts.md)).

`ToolResult` events arrive in completion order. The history always holds results in **call
order**, exactly one per call id, so a slow first tool never reorders the transcript.

### How a run ends

| `finish_reason` | When |
| --- | --- |
| `EndTurn` (or `MaxTokens`, ...) | the model answered without tool calls |
| `EndTurn` | a `stop_at_tools` tool succeeded, or a successful tool called `ctx.stop_run()`; `response.message` is its result |
| `IterationLimit` | `max_iterations` model calls were used (the last tool batch still ran), or the finalization turn answered |
| `TokenLimit` | the run, or a run above it, reached a [token limit](#token-limits) |
| `Cancelled` | the cancellation token fired |
| `Error` | the model call failed; `response.error` holds the `ModelError`, the context keeps the history up to the failure |

With `finalize_on_exhaustion` (and `max_iterations >= 2`, at least one tool), the last
iteration is sent **without tools**, so the run ends in text. If the model still emits calls,
they are dropped from the history, because nothing could answer them.

## Events and streaming

`run` drains `run_stream`; there is one loop. `run_stream` returns an `AgentStream`
(`futures_core::Stream<Item = AgentEvent>` plus an inherent `next()`), and must be called
inside a tokio runtime because the loop runs on a spawned task.

| `AgentEvent` | Emitted |
| --- | --- |
| `ModelCall { iteration }` | before each model call |
| `Model(StreamEvent)` | each granular model event (text and reasoning deltas, tool-call fragments) |
| `ModelResponse { iteration, message, usage, finish_reason }` | when the reply is complete |
| `ToolCall(ToolCall)` | per call, in request order, when the batch starts |
| `ToolProgress { call_id, tool_name, data }` | when a running tool calls `ctx.report_progress`, before that call's result |
| `ToolSelected { call_id, tool_name, executed_tool }` | after hooks select the tool that will run; emitted again for retries |
| `BackgroundStarted { call_id, tool_name, executed_tool, task }` | a background task started before its acknowledgement |
| `ToolResult { call_id, tool_name, output }` | per call, in completion order |
| `ToolRepair { iteration, problem }` | a malformed tool call was rejected and a corrective turn follows (needs a `ToolRepairPolicy`) |
| `Error(ModelError)` | when a model call fails |
| `Done(Box<AgentResponse>)` | last event, always |

The enum is `#[non_exhaustive]`: match with a wildcard. The channel is bounded (64), so a slow
consumer slows the loop instead of buffering without limit.

`AgentResponse` carries `context`, `message` (final message), `finish_reason`, `usage` (this
run), `iterations`, `error`, and `text()`.

Its `summary` counts the model and tool calls of the run and how long they took; see
[Observability](../6-quality/04-observability.md).

## Cancellation

Pass a `tokio_util::sync::CancellationToken` to `run_with_cancel` or
`run_stream_with_cancel`. Cancellation **races** the pending model call and each next stream
item, so a hung server cannot hold a cancelled run. The run ends with `Cancelled`.

What the history looks like is the part that matters, because you reuse the context:

- Cancelled mid model call: the partial reply is discarded; the history ends at your task.
- Cancelled with a completed tool-call turn: the assistant turn is **kept** and gets exactly
  one result per call id, in call order. Results that already finished are kept; the rest are
  error results ("cancelled before the tool finished"). This also holds when the token fires
  before dispatch, when no tool starts at all.
- `CancelPolicy::Immediate` (default): running tools are aborted, and see the token through
  `ToolContext::cancellation` first. `CancelPolicy::AfterToolBatch`: tools do not see the
  cancellation, the batch finishes, and the run ends before another model call.
- With `ToolExecution::Sequential`, `Immediate` also keeps queued calls from starting (they get
  the same error result), while `AfterToolBatch` still runs them.
- With `cancel_message`, a final assistant message is appended and returned.

Dropping the `AgentStream` (or the future from `run`) aborts the run and every tool call in
flight. The loop also stops when its event receiver closes.

## Known behaviors

- **Cancel during the model call:** the user message stays in the context with no assistant
  reply after it. If you reuse the context, the next task follows an unanswered user message.
- **Mid-run model error:** the run ends with `FinishReason::Error`; text the model had
  streamed before the failure is dropped, not kept as a partial assistant message.
- **`Approval::Always`:** the run ends with `FinishReason::Interrupt`; `agent.resume` runs or
  rejects the call.
- **API keys:** presets (`ollama`, `llama_server`) only set the base URL and read no default
  API key environment variable. Call `api_key_env("VAR")` on the builder to read a key.
- **Streaming:** the agent always streams from the model; `chat` is a client-only call, the
  loop never uses it.

## Testing agents

Test against the stub HTTP server (`tests/agent.rs`) for wire behavior, or script a
`MockModel` for loop logic (see [testing](../6-quality/01-testing-with-the-mock-model.md)). Live runs are opt-in
with `TATI_LIVE_OLLAMA_MODEL` / `TATI_LIVE_LLAMA_SERVER_MODEL`.
