# Core types: messages, errors and the ChatModel trait

Every other part of tati is built on three small modules: `message` (what a conversation
is), `error` (what can go wrong when talking to a model) and `model` (the async trait a
backend implements). This guide explains how they work and why they look the way they do.
Run the companion program with `cargo run --example core_types`
([`examples/core_types.rs`](../../../examples/core_types.rs)).

## Messages

`Message` is one enum, not a class hierarchy:

| Variant | Fields |
| --- | --- |
| `System` | `content` |
| `User` | `content` |
| `Assistant` | `content`, `reasoning: Option<String>`, `opaque_reasoning: Option<Box<OpaqueReasoning>>`, `tool_calls: Vec<ToolCall>`, `usage: Option<Usage>` |
| `Tool` | `call_id`, `tool_name`, `content`, `is_error` |

An assistant message that only requests tools has empty `content`. `reasoning` holds the
thinking text of a reasoning model so it is never mixed into the answer. A `Tool` message
echoes the `call_id` of the `ToolCall` it answers, which is how the model matches results to
requests, and `is_error` tells it the call failed. Use the constructors (`Message::user`,
`Message::assistant_with_tools`, `Message::tool_error`, ...) and the accessors `content()` and
`tool_calls()`.

Messages serialize with a lowercase `role` tag, and optional or empty fields are omitted, so
`Message::assistant("ok")` is `{"role":"assistant","content":"ok"}`. This is tati's own format,
not the OpenAI wire format; the client converts between them in one place.

`Usage` counts `input_tokens`, `output_tokens` and `cached_tokens`; `+` and `+=` aggregate it
across the model calls of a run.

## Errors

`ModelError` is what a `ChatModel` returns:

| Variant | Meaning |
| --- | --- |
| `RateLimit { retry_after, message }` | throttled; the hint is kept for a later retry wrapper |
| `ContextOverflow(msg)` | the prompt does not fit; trim history and retry |
| `OutOfMemory(msg)` | the server had no memory for the model; the agent loop [tries a smaller window once](02-model-client.md#out-of-memory), else use a smaller model or window |
| `Auth(msg)` | missing or rejected credentials |
| `InvalidRequest(msg)` | malformed request, unknown model, unsupported option |
| `Api { status, body, retry_after }` | any other failed status |
| `Transport(msg)` | no response: connection, timeout, dropped stream |
| `Decode(msg)` | a response arrived but could not be parsed |

HTTP and provider errors are converted at the client boundary, so no `reqwest` type leaks
into agent code. The crate-wide `tati::Error` wraps `ModelError` (`Error::Model`) next to the
tool, agent and workflow variants.

### Classification

`ModelError::classify(status, code, message, retry_after)` is a pure function. It looks at
three signals because servers disagree on which one they fill in:

1. **Overflow first.** Status 413, or message/code text such as `context_length_exceeded`
   (OpenAI), `exceed_context_size_error` and "exceeds the available context size"
   (`llama-server`), or "prompt too long; exceeded max context length" (Ollama). This runs
   before the generic 400 bucket because overflow is reported as a 400.
2. **Rate limit.** Status 429, a `rate_limit` code, or "rate limit" in the text.
3. **By status.** 401 and 403 are `Auth`; 400, 404 and 422 are `InvalidRequest` (an unknown
   model is a 404); everything else is `Api`.

`ModelError::from_http(status, body, retry_after)` first reads the
`{"error": {"message", "code", "type"}}` envelope both local servers use (falling back to the
raw body), then classifies. Unclassified errors keep the raw body in `Api`. The unit tests
use error bodies captured from a real Ollama and `llama-server`.

## The ChatModel trait

```rust
#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError>;
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError>;
    async fn model_info(&self) -> Result<ModelInfo, ModelError>;
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError>; // default provided
}
```

`count_tokens` says what a request costs as sent: `TokenCount::Exact` when the server counted
it, `TokenCount::Estimated` when the client did. A failure is an error, never a zero.
`model_info` returns a `ModelInfo` with the window the server really uses and whether the model
reads images, thinks and calls tools; an unknown fact is `None`. Both are required, so that a
wrapper cannot forget to forward them and quietly turn an exact count into an estimate.
`OpenAiCompatClient` counts and describes a `llama-server` model; for other servers it
estimates and knows no facts. See [token counts](../3-context/04-token-counts.md).

Anyone who writes a `ChatModel` can check it with `tati::testing::conformance`: give it a model
whose server answers each `Scenario`, and it holds `chat` and `chat_stream` to the same result.
See `tests/conformance.rs`.

`async-trait` keeps it object-safe, so `Box<dyn ChatModel>` and `Arc<dyn ChatModel>` work.
That is the point: tests swap in a fake, and retry or logging wrappers implement
`ChatModel` around another `ChatModel`.

`ChatRequest` carries `messages`, `tools: Vec<ToolSpec>`, a typed `response_format`
(`Text`, `JsonObject`, `JsonSchema`), typed `GenerationOptions` (temperature, top_p,
max_tokens, stop, seed, top_k, min_p, penalties, thinking) and an `extra` map of provider-specific fields passed through
untouched. `ChatResponse` has the assistant `message`, `usage`, `model` and `finish_reason`.

### FinishReason

`FinishReason` is non-exhaustive with an `Other(String)` fallback. Named values are framework
reasons: `EndTurn`, `ToolUse`, `MaxTokens`, `Cancelled`, `IterationLimit`,
`ContextWindowExceeded`. Provider strings pass through `FinishReason::from_provider`
(`stop` becomes `EndTurn`, `tool_calls` becomes `ToolUse`, `length` becomes `MaxTokens`); a
value tati does not know stays verbatim in `Other`, and serde round-trips it. The two
vocabularies never mix in one raw string the way agentbyte's does.

## Streaming

`chat_stream` returns a `ChatStream`, a boxed futures-core `Stream` of
`Result<StreamEvent, ModelError>`. Events are granular and ordered:

```text
MessageStart -> (ContentStart -> ContentDelta* -> ContentStop)* -> Usage -> MessageStop
```

A content block is `Text`, `Reasoning` or a `ToolCall` (id and name known when it opens;
its deltas are raw JSON argument fragments). `Usage` and `MessageStop { finish_reason }`
finish the reply. `StreamEvent` is non-exhaustive so new event kinds are not breaking.

Three helpers make this easy to implement and consume:

- `ChannelStream` is the hand-written bridge from a tokio channel to a `Stream` (no
  `tokio-stream`). A backend spawns a task that sends events; the caller reads the stream.
  Dropping the stream closes the channel, so the producer's `send` fails and it stops.
- `StreamAccumulator` folds events back into a `ChatResponse`, joining tool-call argument
  fragments and parsing them. Streaming and non-streaming therefore yield the same shape.
- The default `chat_stream` calls `chat` and replays the response as events
  (`response_to_events`), so a backend without native streaming still works.

## Where this fits

`message` sits under every layer; `model` depends only on `message` and `error`. The next
parts build on these types: the OpenAI-compatible client implements `ChatModel`, the tool
module produces `Message::Tool` results, and the agent loop drives a `ChatModel`.

Provider integrators can retain opaque reasoning as `OpaqueReasoning { provider, model, data }`. Its `for_origin` method returns data only when both identifiers match. The optional field defaults to absent when reading older messages.
