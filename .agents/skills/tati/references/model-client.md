# Model clients

Read this when you talk to Ollama, `llama-server` or any OpenAI-compatible server, stream a
reply, or test code that depends on a `ChatModel`.

## Contents

- Build a client
- Chat and stream
- Errors
- Testing with the stub server
- Rules

## Build a client

```rust
use tati::model::{ChatModel, LlamaServerClient, OllamaClient, OpenAiCompatClient};

let client = OllamaClient::builder("qwen3.5:9b").context_size(8_192).build()?; // Ollama's own API
let client = LlamaServerClient::builder("my-model").build()?;  // http://localhost:8080/v1
let client = OpenAiCompatClient::builder("https://host/v1", "m") // https needs feature `tls`
    .api_key_env("MY_API_KEY")        // read at build(); never hardcode keys
    .timeout(std::time::Duration::from_secs(60))
    .build()?;
```

Ollama's `/v1` address is `OpenAiCompatClient::ollama_openai(model)`; it cannot be given a
window and can cut a long prompt without an error (seen on 0.40.16 and 0.40.26).

Every builder has `base_url`, `api_key`, `api_key_env`, `timeout` (default 300 s; also the
idle gap for streams), `http_client(reqwest::Client)`, `capabilities(ModelCapabilities)`, `default_options(GenerationOptions)` (client-wide sampling and thinking; a request's own set fields win; merged in `wire_request`, so `BeforeModelCall` hooks see them, and wrappers must forward `wire_request`), `tool_call_mode`. Only `OpenAiCompatClient` has `stream_usage(bool)` (default true; false omits `stream_options`) and `dialect(impl Dialect)` (built in: `GenericDialect`, `OllamaDialect`, `LlamaServerDialect`; implement `Dialect::sampling`/`thinking`/`tool_choice`/`reasoning` (the Ollama and llama-server dialects send reasoning back during a tool loop, which stops repeated calls; the generic one does not; a custom `ChatModel` reports it with `sends_reasoning`, and wrappers forward it), reusing `standard_sampling`/`standard_tool_choice`, for another compatible provider; refuse what cannot be sent; a non-compatible provider implements `ChatModel`). `tool_call_mode` is `Native` or
`PromptJson` for models without native tools; see [prompt-tools.md](prompt-tools.md)). `build()` returns
`Result<_, ModelError>`. Constants `OLLAMA_URL`, `LLAMA_SERVER_URL`. Accessors `base_url()`,
`model()`. Each client is `Clone` and implements `ChatModel`, so hold it as
`Arc<dyn ChatModel>`.

## Ollama's own API

`OllamaClient::builder(model).context_size(8_192).build()?` uses `/api/chat` at
`OLLAMA_NATIVE_URL` (no `/v1`). `context_size` is required; `keep_alive(Duration)` is
optional. It always sends `truncate: false` and `shift: false`, so a prompt that does not fit
is `ContextOverflow`, and it sends `top_k` and `min_p`. `model_info` reads `/api/show`.
Refused: a `/v1` URL, a forced tool choice, an image given as a URL.
Ollama's MLX runner ignores `num_ctx` as a limit (seen on 0.40.16): the client also returns
`ContextOverflow` when the reported prompt tokens are past the window, after the server answered, so
an agent run ends without a retry. Use a `ContextPolicy`.
Every other preset refuses `context_size` and `keep_alive`. Live tests:
`TATI_LIVE_OLLAMA_API=native`; eval: `TATI_BACKEND=ollama-native`.

## Chat and stream

- `client.chat(request).await` returns a `ChatResponse` (assistant message with
  `tool_calls` and `reasoning`, `usage`, `model`, `finish_reason`).
- `client.chat_stream(request).await` returns a `ChatStream` of `StreamEvent`s; fold them
  with `StreamAccumulator` to get the same `ChatResponse`. Tool arguments stream as raw JSON
  text fragments; fragments are merged by index.
- Unknown server options go in `ChatRequest::with_extra(key, value)` and are merged into the
  request body.
- `ChatRequest::with_tool_choice(ToolChoice::{Auto, Any, Tool(name)})`. `Any` and `Tool` are
  refused (`InvalidRequest`) by the Ollama, `llama-server` and generic dialects and by
  prompt-JSON mode: the local servers do not enforce them. Only a custom dialect that calls
  `standard_tool_choice` sends them. Agents do not set a choice.
- `stop` reported with tool calls present is returned as `FinishReason::ToolUse`.

## Errors

`ModelError`: `RateLimit { retry_after, .. }` (from `Retry-After`), `ContextOverflow`, `OutOfMemory` (not retried by `Retry`; the agent loop tries once in half the window, `OllamaClient` only, floor 2048, without a `ContextPolicy` only if the whole history fits; `AgentEvent::WindowShrunk`; wrappers forward `ChatModel::smaller_window`),
`Auth`, `InvalidRequest`, `Api { status, body, retry_after }`, `Transport` (connect, timeout, stalled
stream), `Decode` (bad body, bad tool arguments, stream without a finish reason).
`chat_stream` returns pre-stream failures from the call and later ones as an `Err` item
(including an SSE `error` payload after partial text). Dropping a stream or call aborts the
HTTP request. With finish `length`, cut-off tool arguments keep `MaxTokens` and yield no tool
calls; with a tool-use finish they are a `Decode` error.

## Testing with the stub server

`tests/common/mod.rs` (declare `mod common;` in an integration test file):

- `StubServer::start(vec![replies]).await` binds `127.0.0.1:0`; replies are served in
  order, then 500. `.base_url()` is the `http://127.0.0.1:<port>/v1` to give the client;
  `.requests()` returns `RecordedRequest { method, path, headers (lowercase keys), body }`.
- `StubReply::json(v)`, `::status(code, v)`, `::text(code, s)`, `.with_header(k, v)`,
  `.delayed(d)`, `::sse(vec![chunk json..])` (ends with `[DONE]`), `::sse_raw(packets)`.
- Builders `completion(model, text, finish_reason, (in, out))` and
  `chunk(model, delta, finish_reason)`.

Live tests: `TATI_LIVE_OLLAMA_MODEL`, `TATI_LIVE_LLAMA_SERVER_MODEL` (and `*_URL`); skipped
when unset.

## Rules

- One client for every OpenAI-compatible server; never add a per-provider client.
- Test against the stub server; live tests stay opt-in and assert structure only.
- Do not leak `reqwest` types into agent code; errors are `ModelError`.

Opaque reasoning is replayed only to a matching provider and configured model. Compatible custom dialects opt in using `provider_id`, `read_opaque_reasoning` and `opaque_reasoning`; custom `ChatModel` implementations must enforce matching themselves.

A dialect that drops textual reasoning also drops the opaque payload attached to that
message. Budget estimates before wire projection can include omitted reasoning.
