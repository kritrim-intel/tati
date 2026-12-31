# Prompt tool protocol: ToolCallMode::PromptJson

Read this when a model has no native tool calling (the server rejects or ignores the
`tools` field) and you still want an `Agent` to use tools.

## Contents

- Enable it
- What the model sees
- How replies are decoded
- Tool-free turns
- Testing
- Rules

## Enable it

```rust
let model = OpenAiCompatClient::ollama_openai("some-model")
    .tool_call_mode(ToolCallMode::PromptJson)   // default is ToolCallMode::Native
    .build()?;
let agent = Agent::builder("helper", Arc::new(model)).instructions("..").tool(Add).build()?;
```

Choose it per model (it follows the chat template). Agents, tools, events and history are
unchanged. `ToolCallMode` is non-exhaustive.

## What the model sees

No `tools` field. The system message gets a short protocol plus each tool's name,
description and JSON Schema (a system message is inserted if there is none). The model
replies with one JSON object:

```text
{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}
{"answer":"The sum is 5."}
```

Prior calls become `assistant` messages holding the envelope; the results of one tool batch
become a single `user` message (`Tool result for call_0 (add): ...`, or `Tool error for ..`).
Canonical `Context` history keeps real `ToolCall`s and `Message::Tool`; it is never rewritten.

## How replies are decoded

One codec for `chat` and `chat_stream`. The stream is buffered until complete, decoded, then
replayed as events, so both paths return the same `ChatResponse` (no incremental tokens on a
tool-offering turn).

- Calls get ids `call_0`, `call_1`, ... by position; finish reason `ToolUse`.
- Text not starting with `{` (after an optional code fence) is a plain answer.
- A `{` reply that is not a valid envelope (bad JSON, no `name`, neither `tool_calls` nor
  `answer`) is `ModelError::InvalidToolCall`: nothing is dispatched and `chat_stream` fails
  before any event; the run ends `FinishReason::Error` unless a `ToolRepairPolicy` is set
  (see [tool-repair.md](tool-repair.md)).
- A reply cut off by the token limit keeps `MaxTokens`, raw text, no calls, whatever is
  wrong with the envelope.
- A tool-offering request with a `response_format` fails with `ModelError::InvalidRequest`
  (the format would forbid the envelope); tool-free turns may set one.

## Tool-free turns

A request without tools (for example the last turn of `finalize_on_exhaustion`) gets no
protocol and no decoding; earlier calls and results appear as prose. A request with no tools
and no tool history is sent untouched.

## Testing

`tests/prompt_tools.rs` uses the stub server: queue replies whose content is the envelope
text (JSON or SSE), run `Agent::run`, and assert on `stub.requests()` (no `tools` field,
projected roles) and on `response.context.messages`. Runnable demo: `examples/prompt_tools.rs`
(`TATI_MODEL` for a live model).

## Rules

- Do not enable it for models with working native tool calls; it costs prompt tokens.
- Do not expect token-by-token streaming on tool-offering turns.
- Malformed envelopes are repairable with `AgentBuilder::tool_repair`; see [tool-repair.md](tool-repair.md).
