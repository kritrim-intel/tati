# Core types: message, error, ChatModel

Read this when you build or consume conversations, implement a `ChatModel`, handle model
errors or process streamed model output.

## Contents

- Messages
- Errors and classification
- ChatModel, request and response
- Streaming
- Rules

## Messages

`tati::message::Message` is an enum with a lowercase `role` serde tag:

- `System { content }`, `User { content }`
- `Assistant { content, reasoning: Option<String>, opaque_reasoning: Option<Box<OpaqueReasoning>>, tool_calls: Vec<ToolCall>, usage: Option<Usage> }`
- `Tool { call_id, tool_name, content, is_error }`

Constructors: `Message::system/user/assistant/assistant_with_tools/tool/tool_error`.
Accessors: `content()`, `tool_calls()`. `ToolCall { id, name, arguments: serde_json::Value }`.
`Usage { input_tokens, output_tokens, cached_tokens }` supports `+`, `+=`, `total_tokens()`.
`usage.cost(&TokenPrice::new(input, output)?)` estimates what those tokens would cost at a
hosted model's prices per million (`.cached_input(price)` for cache reads); tati ships no
prices.

## Errors and classification

`tati::error::ModelError` (non-exhaustive): `RateLimit { retry_after, message }`,
`ContextOverflow(String)`, `Auth`, `InvalidRequest`, `Api { status, body, retry_after }`, `Transport`,
`Decode`. `tati::Error::Model(ModelError)` wraps it (`From` impl).

- `ModelError::classify(status, code, message, retry_after)` is pure; overflow is checked
  before the generic 400.
- `ModelError::from_http(status, body, retry_after)` parses the `{"error": {...}}` envelope,
  then classifies. Use it at the client boundary; never leak `reqwest` errors.

## ChatModel, request and response

```rust
#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError>;
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError>;
    async fn model_info(&self) -> Result<ModelInfo, ModelError>;
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError>; // default replays chat()
}
```

- `ChatRequest::new(messages)` with `.with_tools(Vec<ToolSpec>)`, `.with_response_format(..)`,
  `.with_options(GenerationOptions)`, `.with_extra(key, json)`.
- `ToolSpec { name, description, parameters }`; `ResponseFormat::{Text, JsonObject, JsonSchema{..}}`.
- `ChatResponse { message, usage, model, finish_reason }`.
- `count_tokens` returns `TokenCount::{Exact, Estimated}` (`.tokens()`); `model_info` returns
  `ModelInfo { context_window, vision, thinking, tools }`, `None` when unknown. Both are
  required methods: a wrapper forwards them. `OpenAiCompatClient` counts exactly and reads `/props` for
  `llama-server`; otherwise it estimates (corrected by reported usage) and knows no facts. A
  `Dialect` adds this with `count_path`/`read_count` and `facts_path`/`read_facts`.
- `FinishReason` (non-exhaustive): `EndTurn, ToolUse, MaxTokens, Cancelled, IterationLimit,
  ContextWindowExceeded, Error, Other(String)`. Map provider text with `FinishReason::from_provider`.

## Streaming

`ChatStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ModelError>> + Send>>`.
`StreamEvent` (non-exhaustive): `MessageStart`, `ContentStart{index, BlockStart}`,
`ContentDelta{index, BlockDelta}`, `ContentStop`, `Usage`, `MessageStop{finish_reason}`.
Blocks are `Text`, `Reasoning`, `ToolCall{id, name}`; tool arguments stream as raw JSON text.

- Implement streaming with `ChannelStream::channel(buffer)`: spawn a task that sends events,
  return `stream.boxed()`. Dropping the stream makes `send` fail so the task can stop.
- `StreamAccumulator::push(&event)` then `.finish()` rebuilds a `ChatResponse`.
- Read a stream with `std::future::poll_fn(|cx| stream.as_mut().poll_next(cx))`; no
  `futures-util` is available.

## Rules

- Hold models as `Arc<dyn ChatModel>` / `Box<dyn ChatModel>`.
- Put unknown provider options in `ChatRequest::extra`, not in new fields.
- Never mix framework `FinishReason` values and raw provider strings in one string.

`OpaqueReasoning` stores provider, model and JSON data; `for_origin` returns data only on an exact match. `StreamEvent::OpaqueReasoning` preserves it through accumulation.
