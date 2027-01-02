# Model clients

tati has one client per server: `OllamaClient` for Ollama's own API, `LlamaServerClient` for
llama.cpp's `llama-server`, and `OpenAiCompatClient` for any other server that speaks the
OpenAI chat completions API. All three implement `ChatModel`, so agents do not care which one
they hold, and they share the HTTP, timeout, cancel and error code. This guide explains how
they turn tati's types into HTTP and back, and how streaming works. Run the companion program
with `TATI_MODEL=<model> cargo run --example openai_client`
([`examples/openai_client.rs`](../../../examples/openai_client.rs)).

## Building a client

```rust
use tati::model::{ChatModel, ChatRequest, OllamaClient};
use tati::message::Message;

let client = OllamaClient::builder("qwen3.5:9b").context_size(8_192).build()?;
let reply = client.chat(ChatRequest::new(vec![Message::user("hi")])).await?;
```

| Constructor | Default base URL | Only this one has |
| --- | --- | --- |
| `OllamaClient::builder(model)` | `http://localhost:11434` (`OLLAMA_NATIVE_URL`) | `context_size` (required), `keep_alive` |
| `LlamaServerClient::builder(model)` | `http://localhost:8080/v1` (`LLAMA_SERVER_URL`) | exact token counts and facts |
| `OpenAiCompatClient::builder(base_url, model)` | whatever you pass | `dialect`, `stream_usage` |
| `OpenAiCompatClient::ollama_openai(model)` | `http://localhost:11434/v1` (`OLLAMA_URL`) | the builder above with `OllamaDialect` |

Every builder has `base_url`, `api_key`, `api_key_env`, `timeout`, `http_client`,
`tool_call_mode`, `capabilities`, `default_options` and `build()`, which returns
`Result<_, ModelError>` and rejects an empty model or URL up front. A setting that a server
cannot obey is not on its builder, so it does not compile.

- **HTTPS.** An `https://` endpoint needs the `tls` feature (`cargo add tati --features tls`);
  without it the call fails with `ModelError::Transport`. Local servers use plain http.
- **API key.** Local servers need none. For others use `api_key_env("MY_VAR")`, which reads
  the variable when `build` runs, or `api_key(..)`. The key is sent as
  `Authorization: Bearer ..` and never appears in `Debug` output. Never hardcode it.
- **Timeout.** One duration, default 300 s (a cold local model can take a while to load). It
  bounds a non-streaming call, the wait for response headers, and, for streams, the gap
  between two chunks, so a long generation that keeps producing tokens is never cut off.
- **`http_client`.** Inject your own `reqwest::Client` for proxies, TLS roots or pooling.
- **`tool_call_mode`.** `ToolCallMode::Native` (default: tools go in the `tools` field and
  replies carry native `tool_calls`) or `ToolCallMode::PromptJson` for models whose template
  has no tool support: tools move into the prompt and calls are decoded from a JSON envelope.
  See [05-prompt-tool-protocol.md](05-prompt-tool-protocol.md).
- **`default_options`.** Sampling and thinking defaults for every request this client sends
  (`temperature`, `top_p`, `top_k`, `min_p`, penalties, `seed`, `max_tokens`, `stop`,
  `thinking`). A field set on a request's own `GenerationOptions` wins; unset fields use the
  client's. Agents set no sampling of their own, so give a specialist that needs different
  settings its own client. Hooks see the merged options in `BeforeModelCall`, so a recorder
  captures what was really sent. See [../6-quality/02-small-model-readiness.md](../6-quality/02-small-model-readiness.md).
- **Example.** `examples/client_config.rs` configures a client once and uses it directly, with
  no agent: defaults, a per-request override, the merged request, and streaming.
- **`dialect`** (`OpenAiCompatClient` only). How generation options are spelled and which settings
  are refused. `ollama_openai` sets `OllamaDialect`; `builder` uses `GenericDialect`, which
  refuses `thinking`.
  `OllamaDialect` also refuses `top_k` and `min_p`, which its endpoint ignores. For another
  OpenAI-compatible provider implement the `Dialect` trait (`sampling`, `thinking`,
  `tool_choice`, `reasoning`) and pass it in. A provider with a different wire format implements `ChatModel` instead. See the
  provider plan in the repository (`docs/roadmap/providers-plan.md`).

## Ollama's own API

`OllamaClient` talks to Ollama's `/api/chat` instead of its OpenAI-compatible address. The
errors and the `ChatModel` interface are those of the other clients; only the wire format
differs (`model/ollama_wire.rs`).

```rust
let client = OllamaClient::builder("qwen3.5:4b")
    .context_size(8_192)                       // required: `num_ctx`
    .keep_alive(Duration::from_secs(600))      // optional
    .build()?;
```

Use it when the window matters:

- **The window is set by the client.** The compatible address has no field for it. Changing
  the size makes Ollama load a llama.cpp (GGUF) model again, so it belongs to the client, not
  the request.
- **Nothing is cut in silence.** Every request carries `truncate: false` and `shift: false`, so
  a prompt that does not fit is `ModelError::ContextOverflow` and the agent loop can trim and
  retry.
- **The MLX runner does not enforce the window.** Seen on Ollama 0.40.16 with Qwen3.5 2B: a
  longer prompt is read and answered, even straight after loading, and a loaded model keeps the
  window it shows in `ollama ps`. The client therefore also returns `ContextOverflow` when the
  server reports more prompt tokens than the window asked for. That comes after the server
  has answered, so an agent run does not try it again: it ends with `ContextWindowExceeded`
  with a context policy, and with `Error` without one. Set a [`ContextPolicy`](../3-context/01-context-management.md) to stay inside the
  window in the first place.
- **`top_k` and `min_p` work.** The compatible address ignores them.
- **`model_info`** reads `/api/show`: vision, thinking and tools, and as the window the size
  you set, or the model's own limit if that is smaller.
- **Counts** are estimates, corrected by what the server reports; Ollama has no count endpoint.

Differences to know: the base URL has no `/v1` (`OLLAMA_NATIVE_URL`); images must be base64,
not a URL; a forced tool choice is refused; there is no `dialect` or `stream_usage`. Replies recorded from a real server, with its version, are in
`tests/fixtures/ollama/`. Live tests use this client with `TATI_LIVE_OLLAMA_API=native`, the
eval runner with `TATI_BACKEND=ollama-native`.

## Out of memory

A server that cannot fit the model in memory answers `ModelError::OutOfMemory`. If that
happens before any output, an agent using `OllamaClient` halves the window (never below 2,048
tokens) and tries once more, and reports `AgentEvent::WindowShrunk { from, to, .. }`.

- The smaller window lasts for that run. The next run asks for the client's window again.
- On the MLX runner the smaller window limits nothing on the server. With a context policy
  the retry still sends less history; without one it sends the same history again.
- With a [`ContextPolicy`](../3-context/01-context-management.md) the history is trimmed to the
  new window, and the reply reserve takes at most half of it. No new summary is made.
- Without a policy nothing is trimmed. The call is tried again only if the whole history, recalled memory and
  any reply limit fit the new window by estimate: short chats recover, long ones do not.
- A reply limit larger than half the new window is lowered to it.
- The run ends with the first `OutOfMemory` if the window cannot shrink, the request does not
  fit, or the second try fails. Other clients cannot shrink, so they are never retried.

A wrapper of your own forwards `ChatModel::smaller_window`; `Router` shrinks only if every
candidate for the request can. A direct `chat` call is never retried: set
`ChatRequest::context_window` yourself if you want a smaller window.

## What works where

Measured with `cargo run --example client_scenarios` on Qwen3.5 4B, Ollama 0.40.26 and
`llama-server` build b12993, window 4096 where the client or server could set it.

| Scenario | `OllamaClient` | `LlamaServerClient` | `ollama_openai` | `OpenAiCompatClient`, no dialect |
| --- | --- | --- | --- | --- |
| Model facts | yes | yes, but not thinking | none | none |
| Thinking off and on | yes | yes | yes | refused |
| Reply cut while thinking, in an agent | answers on retry | answers on retry | answers on retry | keeps the cut, empty reply |
| Tool call through an agent | yes | yes | yes | ran out of reply room thinking |
| JSON schema reply | yes | yes | yes | ran out of reply room thinking |
| Streaming | yes | yes | yes | yes |
| Token count before sending | estimate | exact | estimate | estimate |
| 8,127-token prompt, window 4096 | `ContextOverflow` | `ContextOverflow` | answered: the server's own window, 32768, applied | answered nothing: thinking used the 40-token limit |
| `top_k` | sent | sent | refused | sent |
| Forced tool call | refused | refused | refused | refused |

The last column is what an unknown server with a thinking model looks like: pass a
[`Dialect`](#building-a-client) that can switch thinking off, or give replies much more room.
Not measured: images, other models, concurrent calls.

## Moving from 0.4

| In 0.4 | In 0.5 |
| --- | --- |
| `OpenAiCompatClient::ollama(m)` | `OllamaClient::builder(m).context_size(n)`, or `OpenAiCompatClient::ollama_openai(m)` to stay on `/v1` |
| `OpenAiCompatClient::llama_server(m)` | `LlamaServerClient::builder(m)` |
| `provider: "ollama"` in `AgentConfig` | add `context_size`; drop `/v1` from `base_url` and `TATI_BASE_URL` |
| `AgentConfig::model_client` returns `OpenAiCompatClient` | it returns `ConfiguredClient`, with the same `base_url()` and `model()` |
| your own `impl ChatModel` | add `count_tokens` and `model_info`; `TokenCount::Estimated` and `ModelInfo::default()` will do |

The two old presets still build what they built, are marked deprecated, and go in 0.6.0. An
empty reply with `empty_reply_retries(0)` is `ModelError::EmptyReply`.

## Tool choice

`ChatRequest::with_tool_choice` takes `ToolChoice::Auto` (the default), `Any` (call some tool)
or `Tool(name)` (call that one).

**The local servers cannot force a call**, so `OllamaDialect`, `LlamaServerDialect` and the
default `GenericDialect` refuse `Any` and `Tool` with `ModelError::InvalidRequest`, before
anything is sent. Sending a field the server ignores would look like it had obeyed. Checked with
Qwen3.5 4B, thinking off:

| Server | `required` | a named tool |
| --- | --- | --- |
| Ollama 0.40.16 | ignored: plain chat answered in text 3 of 3 | ignored: the other tool was called 3 of 3 |
| `llama-server` build 12993 | not reliable: a text-only prompt called a tool 1 of 3 times, otherwise ran to the token limit | name is validated, but the other tool was still called |

To steer a local model, offer only the tool you want and say so in the prompt. That narrows
the choice but does not force a call, so check the reply.

For a provider that does enforce it (OpenAI does), write the dialect:

```rust
#[derive(Debug)]
struct MyProvider;

impl Dialect for MyProvider {
    fn tool_choice(&self, choice: &ToolChoice, body: &mut Map<String, Value>) -> Result<(), ModelError> {
        standard_tool_choice(choice, body);
        Ok(())
    }
}
```

A name that is not among the offered tools, or `Any` with no tools, is refused by every dialect.
Prompt-JSON mode refuses `Any` and `Tool`. The choice belongs to one request: agents do not set
it, because forcing a call on every turn would never let a run finish.

## One place for the wire format

`src/model/openai_wire.rs` is the only code that knows the OpenAI JSON shape.

Request: `model`, `stream`, `messages`, `tools` (as `{"type":"function","function":{..}}`),
`temperature`, `top_p`, `max_tokens`, `stop`, `seed`, `response_format`, then every key of
`ChatRequest::extra` merged in (so you can pass `keep_alive` or `chat_template_kwargs`
without waiting for the library; a key that collides with a typed field is an
`InvalidRequest` error, see [constrained output](04-constrained-output.md)). Messages convert like this:

| tati | wire |
| --- | --- |
| `System`, `User` | `{"role", "content"}` |
| `Assistant` | `content` (null when empty and there are tool calls) plus `tool_calls` whose `arguments` is a JSON string |
| `Tool` | `{"role":"tool","tool_call_id","content"}`; `is_error` stays in tati, the model sees the text |

Response: the first choice's `message` becomes the assistant message. Reasoning text is read
from `reasoning_content` (llama-server) or `reasoning` (Ollama) into its own field. Tool
arguments are parsed from the JSON string (or taken as-is if a server sends an object); bad
JSON is a `ModelError::Decode`. A missing tool-call id is generated (`call_0`, ...). Usage
reads `prompt_tokens`, `completion_tokens` and `prompt_tokens_details.cached_tokens`.
`finish_reason` maps through `FinishReason::from_provider`; some servers say `stop` while
returning tool calls, so tool calls present with `stop` is reported as `ToolUse`.

### Reasoning goes back during a tool loop

A thinking model that does not see its own earlier reasoning between tool calls tends to start
the task again and repeat calls. So `OllamaDialect` (as `reasoning`) and `LlamaServerDialect`
(as `reasoning_content`) send it back with the assistant turns that follow the latest user
message. Older reasoning is not sent, and the context budget counts only what is sent. A
`ChatModel` of your own says whether it sends any through `sends_reasoning` (the default says
yes), and a wrapper forwards that method.
`GenericDialect` sends none, because an unknown server may reject the field: pick the dialect
that matches your server. `ToolCallMode::PromptJson` sends none either.

## Errors

Nothing from `reqwest` escapes. A non-2xx status goes through
`ModelError::from_http(status, body, retry_after)` (the `Retry-After` header in seconds is
kept on `RateLimit`), which sorts the response into `RateLimit`, `ContextOverflow`,
`OutOfMemory` (read from the error text, also in an error inside a stream), `Auth`,
`InvalidRequest` or `Api`. Connection failures, timeouts and stalled streams are
`Transport`; unparseable bodies, bad tool arguments and streams that end without a finish
reason are `Decode`. For `chat_stream`, failures before the first event come back as the
`Err` of the call itself; later ones arrive as an `Err` item and end the stream.

## Streaming

`chat_stream` posts with `stream: true` and `stream_options.include_usage` (turn the latter
off with the builder's `stream_usage(false)` for a server that rejects it), then spawns a
task that reads the body and sends events into a bounded channel; the returned
`ChannelStream` is boxed as a `ChatStream`. Dropping the stream closes the channel, the
task stops reading and the connection closes. The task also waits on the channel closing
while it is blocked reading the next chunk, so dropping a stream that is stalled between
chunks aborts the request at once. Dropping the `chat` or `chat_stream` future before the
response headers arrive cancels the request the same way.

The pipeline has two small state machines, both pure and unit-testable:

1. **`SseDecoder`** buffers raw bytes and splits on newlines, so a line cut across network
   packets (even in the middle of a multibyte character) is reassembled before it is decoded.
   It accepts `\n` and `\r\n`, ignores comment lines and returns the payload of each
   `data:` line.
2. **`ChunkTranslator`** turns each JSON chunk into granular `StreamEvent`s: `MessageStart`
   on the first chunk, then `ContentStart`/`ContentDelta`/`ContentStop` for text, reasoning
   and tool-call blocks. Tool-call fragments are merged **by their `index`**: the first
   fragment opens a `ToolCall` block (id and name), the rest are `ToolArguments` deltas that
   carry raw JSON text. The finish reason and the usage chunk (which arrives after it) are
   held back and emitted as `Usage` then `MessageStop` when the stream ends with
   `data: [DONE]` or the connection closes. Usage is picked up wherever it arrives: on the
   finish chunk, or on a later chunk with `choices: []`. A server that never sends it
   gives zero usage, not an error. A top-level `error` payload becomes an `Err` item even
   after HTTP 200 and partial text; the text deltas already sent stay delivered.

### Token-limit truncation

When the finish reason is `length` (`MaxTokens`) and a tool call's JSON arguments were cut
off, the response keeps `MaxTokens`, carries no tool calls (dispatching a half-written call
is unsafe) and is not an error. The same cut-off with a tool-use finish is a `Decode` error.
This holds for `chat` and for `StreamAccumulator`.

`StreamAccumulator` folds the events back into a `ChatResponse`, and a test asserts it equals
what `chat` returns for the same reply, so both paths have one shape.

## Testing it

The client is tested against a local stub server (`tests/common/mod.rs`), never a real
model: `StubServer::start(vec![StubReply::json(..), StubReply::sse(..)])` answers requests in
order and records them. Live tests are opt-in: set `TATI_LIVE_OLLAMA_MODEL` and/or
`TATI_LIVE_LLAMA_SERVER_MODEL` (plus `TATI_LIVE_OLLAMA_URL` / `TATI_LIVE_LLAMA_SERVER_URL`
to move the endpoint) and run `cargo test --test openai_client live_`. They assert structure
(roles, usage present, stream completes), never exact wording.

## Timing

Every reply from this client carries `timing`: duration, time to first token when streamed, and
the server's own figures when it sends them. See [Observability](../6-quality/04-observability.md).

Opaque provider reasoning survives stream accumulation and serialization. A compatible custom dialect opts in with `provider_id`, `read_opaque_reasoning` and `opaque_reasoning`; the client calls the latter only for a matching provider and configured model in the current turn. Capture tags the configured model name, even if a server reports an alias; streamed deltas must carry a single complete payload; a second opaque payload fails the stream. PromptJson rewrites assistant messages and therefore does not replay opaque data. Built-in dialects do not send opaque payloads. Non-compatible provider implementations must perform the same origin check.

When a dialect drops textual reasoning from a projected message, opaque data attached
to that message is also dropped. Context budgets without an exact wire projection may
count reasoning the dialect later omits.
