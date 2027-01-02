# Model client proposal: one interface, one client per backend, shared wire formats

Status: proposal, 2026-12-30. Nothing here is built. Written against 0.4.0 and Ollama 0.40.16.
Target release: 0.5.0, because two parts are breaking.

Decision, 2026-12-31 (owner): one public client per backend instead of a single `ModelClient`.

## Summary

- `ChatModel` stays the only interface an agent sees. It gains two required methods:
  `count_tokens` and `model_info`.
- Three public clients: `OpenAiCompatClient`, `LlamaServerClient` and `OllamaClient`. The HTTP,
  timeout, cancellation and error code and the wire formats are shared and private.
- Two wire formats ship: OpenAI chat completions (`llama-server`, vLLM, other compatible servers)
  and Ollama's own `/api/chat`.
- One public set of conformance checks says what every `ChatModel` must do.
- Agents, tools, workflows, retry, routing and middleware keep their public API. Code that
  implements `ChatModel` itself must add the two methods.

## Why

| Problem today | Evidence |
| --- | --- |
| On Ollama's OpenAI-compatible address, the context size cannot be set | The request type has no such field: [openai.go, v0.40.16](https://github.com/ollama/ollama/blob/v0.40.16/openai/openai.go) |
| Ollama cuts a long prompt there and reports success, so overflow recovery never runs | [Token counts guide](../guide/3-context/04-token-counts.md) and the 4K and 8K runs in [qualification](../guide/6-quality/03-qualification.md) |
| `top_k` and `min_p` are refused for Ollama, because that address ignores them | `OllamaDialect` in `src/model/dialect.rs` |
| Every count before a call is an estimate, even where the server can count exactly | [Token counts guide](../guide/3-context/04-token-counts.md) |
| The window is typed in by the caller and can differ from what the server runs | `ContextBudget` in `src/runtime/budget.rs` |

Ollama's native `/api/chat` accepts `options.num_ctx`, `truncate` and `shift`
([types.go, v0.40.16](https://github.com/ollama/ollama/blob/v0.40.16/api/types.go)). With
`truncate: false` it answers HTTP 400 for a prompt that does not fit, which
`ModelError::classify` already maps to `ContextOverflow`.

A `Dialect` cannot solve this. It changes fields inside one request format. The native API has
another path, another body, and a stream of JSON lines instead of SSE.

## Design

```text
Agent, Retry, Router, Logged, middleware
        |  Arc<dyn ChatModel>
OpenAiCompatClient, LlamaServerClient, OllamaClient
        |
Shared transport     HTTP, API key, timeouts, cancellation, error mapping,
        |            capability check, default options, prompted tools, timing
Wire (private)       path, body, reply parser, stream decoder, count, model facts
   |         |
OpenAiWire   OllamaWire
   |
Dialect (public)     small differences between compatible servers
```

### The interface

```rust
#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError>;

    /// Tokens this request costs as sent: system prompt, tools, history and template.
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError>;

    /// What the server says about the model. Unknown facts are `None`, never a guess.
    async fn model_info(&self) -> Result<ModelInfo, ModelError>;

    // Unchanged, with their defaults:
    // chat_stream, wire_request, sends_reasoning, max_wire_request_cost
}

#[non_exhaustive]
pub enum TokenCount {
    /// Counted by the server with the model's own tokenizer and template.
    Exact(usize),
    /// Estimated by the client.
    Estimated(usize),
}

#[non_exhaustive]
pub struct ModelInfo {
    /// The window the server will really use, not the model's maximum.
    pub context_window: Option<usize>,
    pub vision: Option<bool>,
    pub thinking: Option<bool>,
    pub tools: Option<bool>,
}
```

**Why required, not defaulted.** With a default, a wrapper that forgets to forward the call
compiles and quietly turns an exact count into an estimate. A required method makes the compiler
find every implementation. It is a breaking change for anyone who implements `ChatModel`.

**Same methods, different strength.** Every client answers both calls. Not every server can count
exactly, so the answer says which kind it is. A caller must not treat `Estimated` as a guarantee.

### What each server gives

| | `llama-server` | Ollama, native | vLLM (later) |
| --- | --- | --- | --- |
| Wire | OpenAI | Ollama | OpenAI |
| Count | Exact: `POST /v1/chat/completions/input_tokens` | Estimated, corrected by reported usage | Exact: `POST /tokenize` |
| Window | `GET /props` | The size set on the client | `max_model_len` |
| Prompt too long | HTTP 400 with both numbers | HTTP 400, because `truncate: false` is always sent | Error naming the limit |
| Context size per request | No, server start option | Yes | No, server start option |

vLLM is out of scope for 0.5.0. The table shows that it needs a dialect, not a third wire format.
These rows come from reading source and documentation, so confirm each against the installed version.

### The clients

```rust
let ollama = OllamaClient::builder("qwen3.5:4b").context_size(8_192).build()?;
let llama = LlamaServerClient::builder("qwen3.5-4b").build()?;
let other = OpenAiCompatClient::builder(url, "model").dialect(MyDialect).build()?;
```

- A setting that does not apply to a backend is not on its builder.
- `context_size` is required for `OllamaClient`. Without it Ollama picks a size from GPU memory,
  and the budget would not match. `build()` fails with a message that says what to set.
- The size belongs to the client, not the request. Changing it between calls makes Ollama reload
  the model.
- Native Ollama always sends `truncate: false` and `shift: false`. There is no option to turn
  silent cutting back on.
- `keep_alive` is an optional setting on the Ollama builder.
- A base URL ending in `/v1` is refused for native Ollama, with the corrected address in the
  message.

### The wire part

A private trait. It is not public API, so it can change freely.

| Job | OpenAI wire | Ollama wire |
| --- | --- | --- |
| Path | `/chat/completions` | `/api/chat` |
| Options | Top level | Inside `options`; `num_predict` for the reply limit |
| Tool arguments | JSON text | JSON object, both directions |
| Tool result | `tool_call_id` | `tool_call_id` and `tool_name` |
| Missing call id | Generated | Generated |
| Thinking | Through `Dialect` | `think`, and `message.thinking` in the reply |
| Schema | `response_format` | `format`, holding the schema itself; no `strict` flag |
| Images | `image_url` parts | `images`, base64 only; a URL image is refused |
| End reason | `finish_reason` | `done_reason`; a reply with tool calls maps to `ToolUse` |
| Usage | `usage` | `prompt_eval_count`, `eval_count` |
| Stream | SSE, ends with `[DONE]` | JSON lines, ends with `done: true` |
| Broken stream | Error | Error when `done: true` never came |

Rules kept from today: a setting that cannot be sent is `InvalidRequest`, never dropped. Client
defaults are merged in `wire_request`, so hooks see what is sent. A partial stream never runs a
tool. A dropped stream stops the request at once.

`Dialect` stays public, for OpenAI-compatible servers only. It gains optional hooks for the count
and model-facts requests. Their defaults say "this server has none", so existing dialects compile.

### Counting

1. The loop keeps using the cheap estimate for trimming. Trimming counts many small pieces, so a
   server call for each piece would be too slow.
2. After each reply, the client compares the reported input tokens with its own estimate and keeps
   a correction ratio. It rises at once and falls slowly. Replies without usage and requests with
   images do not change it.
3. When the corrected estimate passes 80% of the budget, the loop calls `count_tokens`. If the
   answer is `Exact` and too large, the request is fitted again, at most twice.
4. If the count call fails, the loop goes on with the estimate. A count must never fail a run.
5. Overflow recovery stays the last guard. It now works on Ollama too.

The estimator lives in `runtime/`, but the client sits below it. `TokenEstimator`,
`CharTokenEstimator` and the request counting move to `model/` and are re-exported from
`runtime/`, so the dependency direction holds and callers change nothing.

The 80% mark is a starting value. The benchmark reports how often it triggers.

### Wrappers

| Type | `count_tokens` | `model_info` |
| --- | --- | --- |
| `Retry`, `Logged`, middleware | Forward | Forward |
| `Router` | Largest count among the routes it may use; `Exact` only if all are | Smallest window; a feature is `true` only if every route has it |
| `MockModel` | Scripted, `Estimated` by default | Scripted, all `None` by default |

### Two behaviour fixes that belong with this

- **Thinking used the whole reply limit.** The loop retries an empty reply without thinking only
  when the turn ended normally. A turn that ended with `MaxTokens`, no text and some reasoning
  should get the same single retry.
- **Out of memory.** A failed model load arrives as a general server error and is retried. Add
  `ModelError::OutOfMemory`, and do not retry it.

## Compatibility

| Change | Breaking? | What a user does |
| --- | --- | --- |
| Two required methods on `ChatModel` | Yes, for own implementations | Add them; return `Estimated` and `ModelInfo::default()` if nothing better exists |
| The `ollama` and `llama_server` presets on `OpenAiCompatClient` are deprecated | No, for 0.5.x | Use `OllamaClient` or `LlamaServerClient`; removed in 0.6.0 |
| `provider: "ollama"` in `AgentConfig` | **Yes** | Add `context_size`. The error names the field |
| Ollama through its compatible address | No | Use `OpenAiCompatClient::ollama_openai` |

A changed provider fails loudly at `build()`. It never changes behaviour in silence.

## Alternatives

| Option | Why not |
| --- | --- |
| Keep one format, set the size on the server or in a model file | The library's user may not control the server, and the silent cut stays |
| Two separate clients | HTTP, timeout, cancellation and error code would exist twice |
| `if ollama` checks in the current client | The two formats differ in body, reply and stream, so the checks would be everywhere |
| Optional methods with defaults | A forgetful wrapper hides the loss |

**The strongest argument against this work.** The silent cut only matters when the estimate is
wrong, `llama-server` needs none of it, and a second format must be maintained as Ollama changes.
The answer is that a cut prompt gives a wrong answer that nobody notices, and the caller has no
other way to detect it.

## Tests

### Conformance checks

Public, in `tati::testing`, so anyone who writes a `ChatModel` can run them. They run against a
stub server for each wire.

| Area | Must hold |
| --- | --- |
| Chat and stream | The same reply gives the same `ChatResponse` through both calls |
| Stream splits | Same result when bytes are cut anywhere, including inside a multi-byte character |
| Unfinished stream | An error, and no tool runs |
| Tools | One call, two calls, missing id, broken arguments, result sent back with the right id |
| Thinking | On, off, replayed inside a tool turn, never mixed into the answer |
| Schema | Sent in the wire's own form; refused when declared unsupported |
| Limits | A cut reply is `MaxTokens`; a long prompt is `ContextOverflow` |
| Cancel and timeout | Dropping the stream closes the connection; a stall is a transport error |
| Usage | Complete, missing and partial usage are told apart |
| Count and facts | The right kind is returned; a failure is an error, not a zero |
| Settings | An unsupported setting is refused before any network call |

### Live benchmark

Run one server at a time. Record versions, model ids, quantisation, window and settings.

| Part | What | Pass |
| --- | --- | --- |
| Tasks | The four tasks in the qualification guide, Qwen3.5 4B and 9B, windows 4,096 and 8,192, 20 seeds, on native Ollama and `llama-server` | 18 of 20 per task, and no task more than 2 below the matching earlier or same-day run on `/v1` |
| Overflow | A code word at the start of a prompt longer than the window | An error or a trimmed retry every time; never a normal answer to a cut prompt |
| Counting | At least 20 texts for each of en, cs, de, es, fr, zh, bn, one more language, code, digits and emoji | `Exact` equals the reported input tokens. For `Estimated`, report the error per language before and after correction |
| Streaming | 50 replies per server | Streamed text equals the final text; time to first token reported |
| Speed | The same 50 requests on the old and new Ollama paths | Median total time no more than 5% slower |
| Reload | Ten calls in a row, then two agents sharing one client | One model load |

Languages are always reported one by one. An average hides a weak one.

## Order of work

Each step is one ticket and leaves `main` working.

1. **Split, no behaviour change.** Separate the shared client from the OpenAI wire. Every existing
   test passes without being edited.
2. **Interface.** Add the two methods and types, forward them in every wrapper, move the
   estimator, and write the conformance checks. The OpenAI wire passes them.
3. **`llama-server` count and facts.** Then the count step and the correction in the loop.
4. **Ollama wire.** With fixtures recorded from a real server.
5. **Fixes.** The thinking retry and the out-of-memory error.
6. **Clients, configuration and documents.** The three clients, `context_size` in `AgentConfig`, guides,
   `docs/design.md`, the repo skill, a migration note.
7. **Live benchmark.** Results go in the qualification guide.
8. **Release 0.5.0,** only after step 7 passes and the owner agrees.

Rough size of step 4: 750 to 950 lines of code, plus tests. This is an estimate from reading the
current client.

## Risks

- **Ollama's native API changes.** Fixtures carry the server version, and the live check runs
  before each release.
- **The new path is not qualified.** Earlier results all used the compatible address. Step 7 is
  therefore a gate, not a formality.
- **Ollama parses tool calls itself** and may turn a badly written value into a valid-looking one,
  such as an unreadable boolean into `false`. The client cannot see that. Destructive tools need
  approval regardless.
- **An exact count costs a request.** The 80% mark limits it. Step 7 measures it.

## Open decisions

| Question | Suggestion |
| --- | --- |
| Should `ollama` mean the native API from 0.5.0? | Yes. The safe path should be the short name |
| Is `context_size` required for native Ollama? | Yes. A guessed window is the original problem |
| How long does the old client name stay? | Until 0.6.0 |
| Is the vLLM dialect part of 0.5.0? | No. Add it when there is a server to test against |

## Not verified

- No code was compiled or run for this proposal.
- Native streaming, tool calls, images and schema replies were not tested through tati.
- The server rows for `llama-server` and vLLM come from source and documentation.
- Line counts are estimates.

## Corrections from the code check (2026-12-30)

Found by reading the code again. Nothing here is measured yet. These override the text above.

| Topic | Correction |
| --- | --- |
| Thinking off on `llama-server` | `LlamaServerDialect` sends only `chat_template_kwargs`. Some templates read `reasoning_effort` instead. For `Thinking::Off`, send both. Belongs to step 5 |
| Out of memory | Say how it is found: by the server's error text (for example "requires more system memory", "out of memory", "unable to allocate", "failed to allocate", "resource limitations"), in an HTTP error body and in an error line inside a stream |
| Errors inside an Ollama stream | A JSON line with `error` after HTTP 200 must map to a `ModelError`, never to a finished reply |
| Default address | `OLLAMA_URL` ends in `/v1`, which native Ollama refuses. Add a constant for the native address and keep `OLLAMA_URL` for `ollama_openai` and the embedder |
| Required methods | Many test and example types implement `ChatModel`, so step 2 edits tests. The "no test is edited" rule applies to step 1 only |
| Live tests and `small_model_eval` | They take `/v1` addresses and `TATI_CTX`. Step 4 or 6 must let them select native Ollama and keep the old path for comparison |
| Speed test | No speed test exists in the repository. Step 7 needs a small runner with 50 fixed requests |
| Empty reply with `empty_reply_retries(0)` | The loop returns `ModelError::EmptyReply`, while `ChatModel::chat` returns an empty message. Keep this, and say so in the migration note |


## Deviation found while building

An agent with model middleware gets a local estimate from `count_tokens`, not the server count:
an exact count would send the prompt before the middleware could redact it.
