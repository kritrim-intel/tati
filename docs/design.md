# Tati design: models, tools and agents

Status: draft. Implemented so far (Milestone 1): `message`, `error`, the `ChatModel` trait
with its request, response and stream-event types, the OpenAI-compatible client, the tool
module, `testing::MockModel`, and the agent (builder, loop, events, streaming,
cancellation). Milestone 2.1 adds the `Retry` wrapper and `ConcurrencyLimit`; Milestone 2.2
adds constrained output (`output` module) and `ModelCapabilities`. Milestone 3.3 adds bounded
memory recall (`memory` module). Milestone 3.6 adds the `workflow` module; parallel groups, branches and resumable checkpoints follow (ticket #12). Config is not built yet.

Tati (তাঁতি) is the Bengali word for a weaver. The library weaves models, tools, agents
and workflows into intelligent systems. Goals: lightweight, local-first, modular,
developer-friendly.

Primary inference targets are Ollama and llama.cpp (`llama-server`), serving small models:
Qwen3.5 4B and 9B, with a configurable context window (32k by default). Each backend has its
own public client (`OllamaClient` for Ollama's own API, `LlamaServerClient`, and
`OpenAiCompatClient` for other compatible servers) over shared transport and wire code.

Dependencies are a small set of established crates: `tokio`, `reqwest`, `serde`,
`serde_json`, `thiserror`. Anything beyond these is listed under "Open decisions".

## 1. Reference: what agentbyte does today

This section records the Python library (agentbyte) that tati learns from. Tati is not a
port of it; it keeps the ideas that earn their place and drops Python-shaped ones.

### Messages

A class hierarchy: `SystemMessage`, `UserMessage`, `AssistantMessage`, `ToolMessage`,
`MultiModalMessage`. All carry `content`, `source` and `timestamp`.

- `AssistantMessage` adds `tool_calls` (`ToolCallRequest` with `tool_name`, `parameters`,
  `call_id`), `structured_content` and `usage`.
- `ToolMessage` adds `tool_call_id`, `tool_name`, `success` and `error`.
- `Usage` tracks `duration_ms`, `llm_calls`, `tokens_input`, `tokens_output`,
  `tokens_cached`, `tool_calls`, `memory_operations` and `cost_estimate`.

### Tool interface (`BaseTool`)

- Metadata: `name`, `description`, `version`, `approval_mode` (`never_require` or
  `always_require`).
- `parameters`: a JSON Schema dict.
- `execute(params) -> ToolResult{success, result, error, metadata}`, plus
  `execute_stream` (default wraps `execute`) and `accepts_context()` to opt in to the
  calling agent's context.
- `validate_parameters`: checks required fields and a basic JSON-type map.
- `to_llm_format()`: OpenAI function-calling shape. A version other than `1.0.0` is
  appended to the name (`name_v2.0.0`), and the agent resolves names with
  `split("_v")[0]`, which breaks for any tool whose name contains `_v`.
- `FunctionTool` builds the schema from Python type hints through pydantic.

### LLM interface (`BaseChatCompletionClient`)

- Constructed with `(model, injected client, config dict, middlewares)`.
- `create(messages, tools, output_format, **kwargs) -> ChatCompletionResult` with
  `message`, `usage`, `model`, `metadata`, `finish_reason`, `structured_output`.
- `create_stream(...)` yields `ChatCompletionChunk` with `content`, `model`,
  `is_complete`, `tool_call_chunk`, `usage`.
- `_to_config` / `_from_config` for serializable client configuration.
- A single `ModelClientError` base; its docstring names rate-limit, authentication,
  invalid-request and API subclasses.
- Retry policy, pricing and embeddings are separate modules.
- The Ollama client already subclasses a shared OpenAI-compatible chat client, which is
  the shape tati wants from the start.

### Agent interface (`BaseAgent`, `Agent`)

- Constructor: `name`, `description`, `instructions`, `model_client`, `tools`, `memory`,
  `middlewares`, `max_iterations=10`, `finalize_on_exhaustion`, `required_tools`,
  `stop_at_tools`, `summarize_tool_result`, `output_format`, `context_providers`.
- `run(task, context, cancellation_token) -> AgentResponse` with `context`,
  `finish_reason`, `usage`, `error`, `orchestration`. Agents are stateless: the context is
  passed in and returned.
- The loop lives only in `run_stream`; `run` drains the stream. The stream yields
  messages, events (`ToolCallEvent`, `ModelResponseEvent`, ...), token chunks and a final
  `AgentResponse`.
- Loop behavior worth keeping: the last of `max_iterations` is reserved for a tool-free
  answer when `finalize_on_exhaustion` is on; `stop_at_tools` ends a run once a named
  tool succeeds; configuration is validated up front (non-empty fields, unknown
  `stop_at_tools` names, duplicate tool names).
- `as_tool()` wraps an agent as a tool for hierarchical composition.

## 2. Tati design

### Module layout

```text
src/
  lib.rs
  error.rs         # crate error type (thiserror)
  config.rs        # serializable client and agent configuration (serde)
  message.rs       # Message, ToolCall, Usage (shared by every layer)
  model/           # ChatModel trait, request/response types, OpenAI-compatible client
  tool/            # Tool trait, ToolSet, ToolOutput
  agent/           # Agent, AgentBuilder, AgentResponse
  memory/          # Memory trait and an in-memory implementation
  workflow/        # Step, AgentStep, Workflow (steps, parallel groups, branches, checkpoints; JSON in and out)
  runtime/         # Context, events, cancellation, the agent loop executor
  session/         # SessionStore, Session, FileSessionStore (versioned snapshots)
```

Dependency direction: `workflow -> agent -> tool, memory -> model -> message`.
`runtime` holds what agent and workflow share (context, events, cancellation).
`message.rs` sits at the top level because every layer uses it, as agentbyte keeps
`messages.py`, `types.py` and `context.py` outside its subpackages.

### Messages

One enum, not a class hierarchy:

```rust
pub enum Message {
    System { content: String },
    User { content: String },
    Assistant { content: String, reasoning: Option<String>, opaque_reasoning: Option<Box<OpaqueReasoning>>, tool_calls: Vec<ToolCall>, usage: Option<Usage> },
    Tool { call_id: String, tool_name: String, content: String, is_error: bool, blocks: Vec<ContentBlock> },
}

pub struct ToolCall { pub id: String, pub name: String, pub arguments: serde_json::Value }
pub struct Usage { pub input_tokens: u64, pub output_tokens: u64, pub cached_tokens: u64 }
```

Implemented as designed; serde uses a lowercase `role` tag. See `docs/guide/2-models/01-core-types.md`.

`source` and `timestamp` are dropped from the first cut; add them if tracing needs them.
Only tool results carry more than text: `ContentBlock` is text, JSON, image or document. User and assistant
messages stay plain text. `content` stays a `String` with `blocks` after it (Strands has only a block list), so
text tools and saved sessions are unchanged. An older build reading a newer session drops the blocks.

### Tools

```rust
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> serde_json::Value;          // JSON Schema
    fn approval(&self) -> Approval { Approval::Never }
    fn output_schema(&self) -> Option<serde_json::Value> { None }
    fn annotations(&self) -> ToolAnnotations { ToolAnnotations::default() }
    async fn call(&self, args: serde_json::Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError>;
    fn spec(&self) -> ToolSpec;                          // default: normalized schema
}

pub struct ToolOutput { pub content: String, pub is_error: bool, pub blocks: Vec<ContentBlock> }
```

Differences from agentbyte:

- **Result content.** The OpenAI-compatible client puts text-like blocks in the `tool` message, sends images
  in a user message after the batch, and replaces binary documents (and, in prompt-JSON mode, images)
  with a note: refusing the request would refuse every later one, since the result stays in history. Context trimming counts and shortens blocks under the same per-result limit.
- **A failed tool call is data, not a Rust error.** The model must see "the tool failed:
  ..." and can retry, so a tool returns `ToolOutput { is_error: true, .. }`. `Err` is for
  framework faults (unknown tool, malformed arguments) and the agent turns those into an
  error `ToolOutput` too.
- **One `call` method that always receives context.** `execute`, `execute_stream` and
  `accepts_context` collapse into one. Progress is reported through the context
  (`ToolContext::report_progress`, surfaced as `AgentEvent::ToolProgress`), not by making a tool
  a stream as Strands does. Reports go over a bounded per-batch channel, drained before a result
  is emitted, so each call's order holds; late reports are dropped.
- **No version in the tool name.** The version suffix and `split("_v")` resolution are
  dropped. Tools are looked up by name (see Names below); duplicates are rejected when the `ToolSet`
  is built.
- **Closure tools.** `FunctionTool::new(name, description, closure)` covers agentbyte's `@tool`
  without a proc macro (which would need new dependencies): the schema comes from the closure's
  argument type and the closure gets an owned `ToolContext`.
- **Output schema and annotations** are trait methods, not fields of `ToolSpec` (Strands puts
  the output schema on its spec). `ToolSpec` is what a request carries to any `ChatModel`, so
  keeping them off it means no client can send them by serializing the spec. They are
  descriptive: no result check, and annotations are never a security boundary.
- **Portable names.** `ToolSet` accepts only 1 to 64 of `A-Za-z0-9_-`, the hosted providers' rule.
- **Validation** is a small check of required fields and JSON types against the schema,
  done before `call`. Failures are reported to the model as an error `ToolOutput`.
- **Schema.** Derived with `schemars` from a typed argument struct (`#[derive(JsonSchema,
  Deserialize)]`), which also deserializes the arguments. A tool may still return a
  hand-written JSON Schema. One `normalize_schema` function (no `$schema`, `$ref`s inlined,
  `additionalProperties: false`) runs over every schema. Implemented; see
  `docs/guide/1-tools/01-tools.md`.
- **`ToolError`** converts from any `std::error::Error`; the model sees `Error: <message>`.
  `ToolContext` also carries the agent name and `Context::metadata` (story 31).
- **Names.** `ToolSet::resolve` follows Strands: exact, `_` for a registered `-`, then case;
  `-`/`_` twins are rejected at registration, case twins resolve to the first registered. Unlike
  a lookup at dispatch only, the loop rewrites the call to the registered name when the reply
  arrives, so no later path can disagree. Ids repeated within one reply are renumbered there too.
- **Cancel and finished tools.** After an immediate cancel the loop waits up to 100 ms for the
  aborted tasks, so a tool that was already returning keeps its result.
- **State and stopping.** `ToolContext::state` is a shared store seeded from `Context::state`
  and written back when the batch ends, kept apart from `metadata`, which stays read-only to
  tools. Strands Rust hands tools the agent's `app_state`; tati's agent is stateless, so the
  state travels in the `Context`. `ToolContext::stop_run` ends the run after the batch with
  `stop_at_tools` semantics (`EndTurn`, so a session commits it; failed calls are ignored).
  `ToolSet::execute(&ToolCall, &ToolContext) -> ToolOutput` never fails: unknown tool,
  invalid arguments and tool errors all become error outputs.

### Models

```rust
#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError>;
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError>;
    async fn model_info(&self) -> Result<ModelInfo, ModelError>;
    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError>;
    // default replays chat() as events
}

pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub response_format: Option<ResponseFormat>,   // JSON schema for structured output
    pub options: GenerationOptions,                // temperature, top_p, top_k, min_p, penalties, thinking, ...
}

pub struct ChatResponse {
    pub message: Message,            // always Message::Assistant
    pub usage: Usage,
    pub model: String,
    pub finish_reason: FinishReason, // non-exhaustive enum, see below
}

// ChatStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ModelError>> + Send>>
```

`count_tokens` and `model_info` are required: a defaulted method would let a wrapper hide an
exact count behind an estimate. `TokenCount` is `Exact` or `Estimated`; unknown `ModelInfo`
facts are `None`. `Retry` and `Logged` forward both. Model middleware forwards `model_info`, but its count is
always a local estimate, so that the model is never sent a request no middleware has seen. `Router` gives the largest count among the
candidates that may serve the request, `Exact` only if all are, the smallest window (unknown if
any is) and a feature only if every candidate has it. The token estimator and request counting
live in `model/` and are re-exported from `runtime/`. `llama-server`
counts exactly through `POST /v1/chat/completions/input_tokens` and gives its facts at
`GET /props`; other compatible servers estimate, with a ratio learned from reported input
tokens. The loop counts after the before-call hooks, only near the budget (four fifths, by estimate or the last reported
input tokens), refits at most twice on an exact count over the window less the reserve, and
ignores a failed count. `testing::conformance` holds any
`ChatModel` to the same replies through `chat` and `chat_stream`.

`ChatRequest` replaces agentbyte's `**kwargs` plus `config` dict with typed fields.
Unknown provider-specific options go in a `extra: serde_json::Map` passed through.
Client-wide sampling and thinking defaults are set with `OpenAiCompatBuilder::default_options`,
as in agentbyte and Strands; a request's own set fields override them. Agents carry no sampling
options. The `Dialect` trait on the client spells generation options for OpenAI-compatible
servers and can be implemented by callers; a provider with another wire format implements
`ChatModel`.

`OpaqueReasoning` holds provider and model identifiers and provider-owned JSON. It survives
message serialization and streaming. Compatible dialects explicitly opt in and receive it
only when both identifiers match the receiving provider and configured model; generic and
built-in dialects do not send opaque data. PromptJson projection clears it, as do assistant
message mutations; a stream with multiple opaque payloads fails rather than discarding data. Provider integrators must preserve this check.

The dialect also sends reasoning back, for assistant turns after the latest user message only.
Without it Qwen3.5 9B repeated tool calls it had already made. Qwen's template drops older
reasoning, so sending or budgeting it would be waste. `ChatModel::sends_reasoning` tells the
loop whether to budget it at all: charging for text that is never sent could push a tool result
out of the window.

`ToolChoice` (auto, any, a named tool) is a request field, as in Strands. A dialect refuses a
forced choice unless it says the server enforces it: Ollama ignores the field and `llama-server`
does not reliably apply it to Qwen3.5, and a silently ignored constraint looks obeyed. See [the provider plan](roadmap/providers-plan.md).

**One client per server.** `OllamaClient` (Ollama's `/api/chat`, `model/ollama_wire.rs`),
`LlamaServerClient` and `OpenAiCompatClient` (`/chat/completions`, `model/openai_wire.rs`).

```rust
OllamaClient::builder(model).context_size(8_192)     // http://localhost:11434
LlamaServerClient::builder(model)                    // http://localhost:8080/v1
OpenAiCompatClient::builder(base_url, model)         // plus `dialect`, `stream_usage`
OpenAiCompatClient::ollama_openai(model)             // http://localhost:11434/v1
```

All three are thin public types over one private core (`model/client.rs`): HTTP, API key, one
timeout (whole call, and idle gap for streams), error mapping, capability check, default
options, prompted tools and timing. A private `Wire` holds what differs between formats, and a
public `Dialect` the small differences between OpenAI-compatible servers. A builder offers only
what its server can obey. `AgentConfig` builds a `ConfiguredClient`, whichever of the three its
`provider` names. Guide: `docs/guide/2-models/02-model-client.md`.

**Prompt tool protocol** (`model/prompt_tools.rs`, implemented, Milestone 2): with
`ToolCallMode::PromptJson` the client sends no `tools` field. `project` appends a small
text-or-call JSON protocol and the tool schemas to the system message and rewrites prior
calls and results as ordinary `assistant`/`user` messages (a parallel batch's results merge
into one `user` message); canonical history is never changed. `decode` is the single codec
for both paths: `chat` decodes the response, `chat_stream` buffers the upstream stream until
the envelope is complete, decodes, and replays canonical events. Calls get positional ids
(`call_0`, ...). Prose without an envelope is a plain answer; a malformed envelope is
`ModelError::InvalidToolCall` and dispatches nothing (repairable, see below); a
`MaxTokens` cut-off keeps `MaxTokens` and makes no call. When a streamed reply that reported
usage fails to decode, the stream yields that usage and then the error, so it is still counted;
without usage `chat_stream` itself returns the error. The agent loop never dispatches any reply that finished with `MaxTokens` (even with parsed calls): the run ends `MaxTokens` with the partial text kept and its calls dropped from history. A tool-offering request with a `response_format` is rejected (`InvalidRequest`). Tool-free turns (no tools offered)
get no protocol and are not decoded. See `docs/guide/2-models/05-prompt-tool-protocol.md`.

**Tool-call repair (M2.4, implemented).** `runtime::ToolRepairPolicy` (default off;
`AgentBuilder::tool_repair`) gives a malformed *completed* reply a bounded corrective model
turn. `ModelError::InvalidToolCall { message, reply }` is the distinct repairable outcome
(native arguments or prompt-JSON envelope that are not valid JSON), separate from `Decode`
and never retried by `Retry`. The loop also validates a decoded batch (unknown tool name,
arguments against the schema) via `ToolSet::check_batch` **before dispatching anything**: one
bad call rejects the whole batch, so a repair cannot half-run or double-run side effects. The
rejected reply stays in history as an assistant message without tool calls plus a corrective
user message, so no call is left without a result; `AgentEvent::ToolRepair` announces it.
Repairs are per run and spend the run's iterations; an exhausted budget ends the run with
`FinishReason::Error` and `InvalidToolCall`. `MaxTokens` replies are never repaired. See
`docs/guide/4-agents/02-tool-call-repair.md`.

**Context management (M2.5, implemented).** `runtime::ContextPolicy` (default off;
`AgentBuilder::context_policy`) = `ContextBudget` (effective window, default
32,768 tokens, generation reserve,
protocol overhead) + injectable `TokenEstimator` (default `CharTokenEstimator`, weighted by
character kind and checked against the Qwen3.5 tokenizer) + `SlidingWindow`. Each model call is built from a *projection* of the history
(`runtime/projection.rs`, pure): it counts system prompt, tool schemas and response format,
shortens oversized tool results (keeps call id, tool name, error flag; marks the cut), always
keeps the run's task, and keeps the newest groups that fit, where an assistant call message
and its results are one group. Canonical `Context::messages` is never trimmed. A protected
payload over the budget fails before any request with `ModelError::ContextBudgetExceeded {
required, available }`; on `ModelError::ContextOverflow` the same call is retried with a
smaller projection only if it shrank, up to `max_overflow_retries`; both end with
`FinishReason::ContextWindowExceeded`. `AgentEvent::ContextTrimmed` reports trims. Opt-in
summaries (`ContextPolicy::with_summarizer`, `runtime/summary.rs`): above a threshold the turns
before the run's task are summarised once by a second model, stored in `Context::summary`
(serde default, saved by `FileSessionStore`, snapshot version unchanged) and sent as a labelled
user message in place of the messages it covers (`summary.covers`); a run's own turns are left to
trimming; the call counts in usage and run limits and is not a loop iteration; failure falls back
to trimming. `AgentEvent::{ContextSummarized, ContextSummaryFailed, RequestSized}`. Hand-written;
`rust-anything` is not required. See `docs/guide/3-context/01-context-management.md`.

**Small-model readiness (M2.7, implemented).** Tati targets Qwen3.5 4B and 9B served by
Ollama or llama.cpp. Context policies are opt-in and accept configurable windows with a
nonempty request budget; the default remains 32,768 tokens with a 4,096-token reserve.
The qualification harness accepts a window and generation reserve for repeatable runs at
different context sizes. `OutputConstraint` schemas add
`minimum`/`maximum` to integer types whose schemars `format` is `uint8`..`uint64` or
`int8`..`int64` (the true bounds, 64-bit included), unless the schema already bounds them or composes
it with `allOf`/`anyOf`/`oneOf`/`not`, so a grammar cannot emit an endless number. The live
baseline is `examples/small_model_eval.rs`. See `docs/guide/6-quality/02-small-model-readiness.md`.

**Constrained output (M2.2).** `output::OutputConstraint` (JSON schema first, or
`json_object`) maps onto `ChatRequest::response_format`; `AgentBuilder::output` applies it
to a run and `AgentResponse::decode_output` / `OutputConstraint::decode` validate the
completed text against the schema (the tool validator) before deserializing into typed data
(`OutputError`). `model::ModelCapabilities` (`json_object`, `json_schema`, `strict_schema`)
is declared per client on the builder; a request that needs an undeclared capability fails
with `ModelError::InvalidRequest` before any network call. Precedence: typed fields own
their wire keys, and an `extra` key colliding with one is an `InvalidRequest` error, never a
silent overwrite. The module sits above `tool` (it reuses `validate_args`).
`AgentBuilder::output_checked(constraint, retries)` also decodes the completed answer inside the
loop: a rejected reply stays in history with a corrective user message (`AgentEvent::OutputRepair`),
and with no retry or iteration left the run ends `Error` with `ModelError::InvalidOutput`. See
`docs/guide/2-models/04-constrained-output.md`.

**Errors** are a `thiserror` enum from the start, covering the cases agentbyte only
documents: `RateLimit { retry_after, message }`, `ContextOverflow`, `OutOfMemory`, `Auth`, `InvalidRequest`,
`Api { status, body, retry_after }`, `Transport`, `Decode`, `InvalidToolCall { message, reply }`, `InvalidOutput { message, reply }`. `ModelError::classify` (pure) and
`ModelError::from_http` (reads the `{"error": {..}}` envelope) do the classification;
`tati::Error::Model` wraps `ModelError`. Implemented.

**Stream types** (implemented in `model/`): `StreamEvent` (`MessageStart`, `ContentStart`,
`ContentDelta`, `ContentStop`, `Usage`, `MessageStop`) with `BlockStart`/`BlockDelta` for
text, reasoning and tool-call blocks; `ChannelStream` (channel-to-`Stream`, no
`tokio-stream`); `StreamAccumulator` (events back to a `ChatResponse`).

**Tool middleware and plugins (implemented).** `tool::ToolMiddleware` (`call(call, ctx, next)`,
`Next::run`) wraps the execution of a tool call; `agent::Plugin` bundles tools, hooks, middleware
and instructions behind `AgentBuilder::plugin`. Order of one call: before-call hooks, approval,
middleware (first registered outermost), the tool (the one a hook chose), after-call hooks, so
middleware cannot get around a denial or an approval. It runs on the tool's task (one execution at
a time, including retries and direct calls, not the wait for an answer). A plugin is static: its
tools, hooks, middleware and instructions are added in call order; a bad name is
`AgentBuildError::Plugin`. Guide: `docs/guide/4-agents/08-extension-points.md`.

**Background tasks (G9).** `AgentBuilder::background(BackgroundPolicy)` names tools (the application's
choice) that run on the run's own `JoinSet`. The batch gets an acknowledgement at once; a finished
task is added to the history as an assistant message with `task_result` calls plus their results, in
completion order, at the start of each model turn and when the model would end or a batch would
pause (both wait). A run with a turn left never ends with tasks out; without one, the tasks are
aborted. Dropping the run aborts them. Cap: `max_concurrent`. Guide: `docs/guide/4-agents/10-background-tasks.md`.

**Declarative configuration (#11).** `tati::config::AgentConfig` reads a JSON document (serde, no new
dependency) for the name, instructions, model connection, tool names and limits. Tools and an optional
model client come from code; the environment (`TATI_MODEL`, `TATI_BASE_URL`, `TATI_MAX_ITERATIONS`)
overrides the document; the API key is only ever named by `model.api_key_env`, never stored. Unknown
fields and secrets in the document are errors. Guide: `docs/guide/4-agents/11-declarative-config.md`.

**Routing (G8).** `model::Router` is a `ChatModel` over named `Candidate`s and a
`RoutingStrategy` (`Fallback`, `Classified`, or your own: `order` and `falls_back_on`). A call goes
to the next candidate on transport, rate limit, auth, decode, context overflow, 5xx and 408 errors,
not on `InvalidRequest`. Candidates declared `without_tools` or `without_structured_output` are
skipped for requests that need them. `wire_request` is the largest view among eligible candidates
and `sends_reasoning` is any, so the budget holds whichever answers. A stream falls back only
before its first event. Guide: `docs/guide/2-models/07-routing.md`.

**Offloading.** `offload::Offload` is a `Plugin` built on tool middleware: a successful result
over a threshold is written to an `OffloadStore` (`InMemoryOffloadStore`, `FileOffloadStore`, or
your own) and the history gets a preview and an id; a `read_offloaded` tool returns character
ranges. The history is written once with the preview, never rewritten. Errors, reads and a failed
write are left whole. After-call hooks see the preview. Guide: `docs/guide/3-context/05-offloading.md`.

**Skills (feature `skills`).** `skills::Skills` is a `Plugin`: a directory of `SKILL.md` files
(plain `name` and `description` header, no YAML parser) read once at build time, a listing in the
instructions and a `skill` tool that returns one body; loaded names are kept in
`Context::state["skills_loaded"]`. A `SKILL.md` that is a link out of the directory is refused.
Guide: `docs/guide/4-agents/09-skills.md`.

**Model middleware (implemented).** `model::ModelMiddleware` (`call(ctx, next)`, `Next::run(request)`) is
stream-shaped, because the loop calls `chat_stream`. `AgentBuilder::model_middleware` and
`Plugin::model_middleware` collect it; `build()` wraps the agent's model in an internal `ChatModel`
(`model::Wrapped`) that forwards `wire_request` and `sends_reasoning`, so the executor does not
change and hooks fire once per loop call. The wrapper sits outside `Router` and `Retry`. `Next::run`
puts the request's `RequestObserver` back, so vetoes and token limits survive a rebuilt request.
The downstream stream meters usage as events are read. The wrapper reports the sum on
the returned reply, ignoring replayed usage supplied by middleware. Custom middleware
declares tracked usage only when its model calls all pass through `Next`.
No built-in middleware, no cleanup handle, no mutable plugin; the summarizer's model is not
wrapped. Helpers `map_request`, `map_reply`, `tool::map_output`. Guide:
`docs/guide/4-agents/08-extension-points.md`. Per-model concerns are still `ChatModel` wrappers (for example
`Retry`, `Logged`), not a chain object. `Retry` is implemented (`model/retry.rs`): it
wraps an injected `Arc<dyn ChatModel>`, retries `Transport`, `RateLimit`, 408 and 5xx `Api`
errors with capped exponential backoff and jitter, honors `Retry-After` (integer seconds or HTTP date, `model/retry_after.rs`) within an overall
deadline, and retries a stream only before its first content event. Time (`Clock`) and
randomness (`JitterSource`) are injected; `testing::ManualClock` makes backoff
deterministic. `ConcurrencyLimit` (a shared semaphore) gates attempts per endpoint; the
permit is held per attempt or open stream, never during backoff. Cancellation is the
agent loop dropping the model future. See `docs/guide/2-models/03-retry.md`.

**Embeddings (implemented).** `EmbeddingModel` (`model/embedding.rs`) is async and
object-safe, with one method from texts to an `EmbeddingResponse`. `OpenAiCompatEmbedder` calls
`/embeddings` on Ollama, `llama-server` or a compatible server; it is separate from the chat
client because the model differs. Long lists are batched and sent one after another, since a
local server often has one slot. A call returns every vector or an error: bad input is refused
before any request, and a reply with a wrong count, index, length or value is a decode error.
Vectors are not normalised. There is no retry wrapper for embeddings, and recall in `Memory`
does not use them yet.

**Savings estimate (implemented).** `Usage::cost(&TokenPrice)` prices token counts at rates
the caller gives, so a local run can be compared with a hosted one. There is no price table
(it would go stale), no cost field on responses and no spending limit. Run token limits bound
tokens, not money: they ignore prices, a call can overshoot and unreported usage is not counted.

**Observability (implemented).** `ChatResponse::timing` (`Timing`, `ServerTiming`) is set by
`OpenAiCompatClient` and travels a stream as `StreamEvent::Timing`; equality ignores it.
`AgentResponse::summary` (`RunSummary`) counts this run's model and tool calls and their time.
With feature `tracing`, the loop emits `invoke_agent`, `chat`, `execute_tool` and (with recall) `recall`
spans with `gen_ai.*` fields, and `Logged` gives the `chat` span to direct calls. A mark carried by the
request's `RequestObserver` keeps it to one span a call. No content is recorded, so that a
default subscriber never writes a conversation to a log. `OllamaDialect` refuses `top_k` and
`min_p`, which Ollama's OpenAI-compatible endpoint ignores. See
`docs/guide/6-quality/04-observability.md`.

**Trace export (`otel` feature).** `tati::otel` (`start`, `OtelOptions`, `shutdown`, `OtelError`) sends the
`tracing` spans to an OTLP/HTTP backend. `AgentBuilder::build` calls `init_from_env` once per process:
`TATI_ENABLE_OTEL` truthy starts it with `OTEL_EXPORTER_OTLP_ENDPOINT` and `OTEL_SERVICE_NAME`. Setup
installs a global `tracing` subscriber with the OpenTelemetry layer only when none exists. A custom
`SpanProcessor` hands each ended span to a worker thread that exports it at once (no batch waiting to
fill, so no flush is needed for correctness); `shutdown` drains and stops it. Traces only; no OpenTelemetry
type in the public API; no content. Follows agentbyte's env-var activation. Guide: the same page.

**Local-model caveats to design for:** local models differ in native tool-call support and
in structured-output support. Keep a seam in `OpenAiCompatClient` for a prompt-based JSON
tool-call fallback so a model without native tool calling still works. Use `llama-server`
and Ollama as the two integration targets in tests.

**Configuration.** `config.rs` holds `serde` structs (provider, base URL, model, options)
so a client can be built from a file or environment, replacing agentbyte's `_to_config` /
`_from_config` round trip. Secrets come from environment variables, never from tracked
files.

### Agents

```rust
let agent = Agent::builder("helper", model)
    .instructions("Be concise.")
    .tool(my_tool)
    .max_iterations(10)
    .build()?;                       // Result: validates configuration

let response = agent.run("task", &mut ctx).await?;
```

- `build()` validates up front, as agentbyte does: non-empty name and instructions,
  `max_iterations > 0`, unique tool names, `stop_at_tools` names must be real tools.
- `Agent` is stateless. `Context` (message history, running usage, free-form metadata, tool state) is
  passed in by value and returned in the `AgentResponse` (the loop runs on its own task, so
  a `&mut` borrow is not possible). There is no run id yet.
- **The loop** (in `runtime/`): build the prompt (instructions, then context messages,
  then the task), call the model with the tool specs, and if the reply has tool calls,
  run them and append `Message::Tool` results, then repeat. It ends when the model
  returns no tool calls, a `stop_at_tools` tool succeeds, or `max_iterations` is hit. With
  `finalize_on_exhaustion`, the last iteration is sent without tools so the run ends in an
  answer. Tool calls in one model reply run concurrently by default;
  `ToolExecution::Sequential` runs them one at a time in the model's order, for tools that change
  shared state.
- **Token limits.** `RunLimits { output_tokens, total_tokens }` (`AgentBuilder::limits`, none
  by default) is checked before each model call and ends the run with
  `FinishReason::TokenLimit`; tool calls of the last reply still run. Each run has a
  `UsageSink` holding its limits under the sink of the call that started it, so a child sees
  every limit above it, also while the parent waits for its tools. `Pause` keeps the tokens
  spent. Guide: `docs/guide/4-agents/01-agent-loop.md`.
- **Events.** The loop is written once and emits events (`ModelCall`, `ModelResponse`,
  `ToolCall`, `ToolSelected`, `BackgroundStarted`, `ToolProgress`, `ToolResult`, `Error`, `Done`)
  through a `tokio::sync::mpsc` channel.
  `run()` consumes them and returns the final `AgentResponse`; `run_stream()` hands the
  receiver to the caller as an `AgentStream` (the last event is `Done`, or `HookFailed` when a hook failed). This mirrors agentbyte, where `run` drains `run_stream`.
- **`AgentResponse`** holds the updated context, final message, `finish_reason`, this run's
  `Usage`, the iteration count and an optional `ModelError`. A failed model call is reported
  there (finish reason `FinishReason::Error`), not as `Err`, so the context survives; `Err` means
  the run itself died.
- **Cancellation** is a `tokio_util::sync::CancellationToken` passed through
  `run_with_cancel` / `run_stream_with_cancel`. It races the pending model call and every
  stream item, and is checked before tool dispatch. A kept tool-call turn always gets exactly
  one result per call id in call order (finished results kept, the rest error results), so the
  returned context is reusable. `CancelPolicy::Immediate` aborts running tools;
  `AfterToolBatch` lets the batch finish. Dropping the stream aborts the run and in-flight
  tools; the loop also stops when its event receiver closes.
- **Streaming inside the loop.** The loop always calls `chat_stream` and folds the events
  with `StreamAccumulator`, forwarding each as `AgentEvent::Model`. No tool is dispatched
  until the turn completed.
- **Implemented as** `agent::{Agent, AgentBuilder, AgentBuildError}` and
  `runtime::{Context, AgentEvent, AgentResponse, AgentStream, CancelPolicy}`; the loop is
  `runtime/executor.rs`. Guide: `docs/guide/4-agents/01-agent-loop.md`.
- **Hooks (M3.1).** `Hook` (async, object-safe) is registered with `AgentBuilder::hook` and runs
  in registration order inside the executor, so `run` and `run_stream` fire the same events.
  `HookEvent { run_id, agent, turn, attempt, position, kind }`; kinds: run start/end,
  prepare-request, before/after model call (the request exactly as sent, after projection;
  finish reason, usage), `Retry`, `ContextOverflow`, `ToolRepair`, `OutputRepair`, before/after tool call.
  A hook answers `HookOutcome::{Continue, DenyTool, ReplaceCall, RunTool, ReplaceResult,
  RetryTool, AddToRequest}`. The changes follow Strands Rust (edit the call, select a tool,
  replace the result, retry from the before-call hooks; history keeps the model's call). Unlike
  Strands, retries are bounded per run and hooks run in registration order on both sides. A denial
  is data: the tool never runs and the model sees a paired error result. A hook `Err` is a
  framework error (`Error::Hook`, `AgentEvent::HookFailed`). Cancellation still fires `RunEnd`;
  dropping the stream aborts at once with no further hooks. Backoff observation comes from
  `Retry` itself: an async `RetryObserver` carried on the request (`ChatRequest::observer`),
  awaited before the backoff with the permit released, answering `Continue` or `GiveUp`, so
  `Retry`'s partial-output and permit rules are untouched and the observer follows the call
  through wrappers and spawns. `ChatModel::wire_request` exposes the client's on-the-wire view
  (PromptJson), which hooks see and the context budget counts.
  Added request text joins the system prompt before budget validation and is capped at
  `MAX_CONTRIBUTION_CHARS`. Guide: `docs/guide/4-agents/03-hooks.md`.
- **Session lifecycle (G7).** `SessionStore` gained `list`, `delete`, `revisions` and
  `load_revision`, all defaulted to `SessionError::Unsupported`; `FileSessionStore::with_history(n)`
  keeps earlier snapshots; `Session::{run_stream, restore, revisions, delete}` and
  `SaveStrategy::AfterEachBatch` (needs `AgentBuilder::checkpoints`, which sends
  `AgentEvent::Checkpoint` after each tool batch). Restore saves the old snapshot as a new
  revision; every write keeps the revision check.
- **Sessions (M3.2).** `session::{SessionStore, Session, FileSessionStore, SessionId,
  SessionSnapshot, SessionError}`. `SessionStore` is an injected, object-safe async trait
  (`load(id)`, `save(id, &Context, expected_revision) -> revision`). A snapshot is the
  `Context` (canonical messages, cumulative usage, metadata, tool state) as versioned JSON; the agent is
  not stored and is supplied again on resume. `Session` binds store, id and context and commits
  only `Agent::run`s that end in `EndTurn` (other outcomes keep the prior context). Saves are atomic for readers (unique exclusive sibling temp file, `sync_all`,
  rename; crash durability is weaker: best-effort Unix directory sync), run in a lock-owning
  spawned task so cancellation cannot half-commit, are serialized across processes by a per-session OS file lock
  (`File::try_lock`, polled; the reason for Rust 1.89), and rejected with
  `StaleRevision` when the revision is not the stored one (0 means create). `NotFound`,
  `Corrupt` and `UnsupportedVersion` are distinct; an unreadable file is never overwritten.
  Resumed history is reprojected by `ContextPolicy` as usual. `Error::Session` wraps the
  errors. Guide: `docs/guide/3-context/02-sessions.md`.
- **Tool sources and live changes.** `ToolSource` is a trait (Strands uses an enum of tool, list
  and MCP client) so tool packs and, later, MCP sit behind one seam. `LiveTools` swaps an
  immutable `ToolSet` snapshot; a run takes one per model call and uses it for that reply's batch.
- **Empty replies.** A final reply without text or tool call is never reported as success: one
  retry with thinking off, then `ModelError::EmptyReply`. The reasoning text is not promoted to
  the answer, since it is the model's working, not what it chose to say. A turn where thinking
  used the whole reply limit gets the same retry; if that cannot run or is cut again, the run
  stays `MaxTokens`.
- **Out of memory.** `ModelError::OutOfMemory` is read from the server's error text and is never
  retried or routed to the next candidate by default. The agent loop alone recovers, once per
  run and only before any output: `ChatModel::smaller_window` offers half the window (floor
  2,048; only `OllamaClient` sets one), the request carries it in `ChatRequest::context_window`,
  and it holds for the rest of the run, so one run never changes another on a shared client. No
  summary is made after it, and the reply limit takes at most half the window. With a
  `ContextPolicy` the history is trimmed to the new window. Without one nothing is trimmed,
  since the agent was told to send the whole history, and the call is retried only if the
  estimate says it fits. Limit: Ollama 0.40.16 does not enforce
  the window of an MLX model, not even on a fresh load, so there only a trimmed history makes
  the retry smaller. TaTi unloads no model, which would not help and could disturb other runs.
  For the same reason `OllamaClient` refuses, as `ContextOverflow`, a reply whose reported
  prompt tokens are more than the window it asked for. A run that cannot recover ends with the first `OutOfMemory`.
  `AgentEvent::WindowShrunk` reports the change.
- **Approval and interrupts.** Tools (`Approval::Always`, `ToolContext::interrupt`) and
  before-call hooks (`HookOutcome::Interrupt`) pause a run, as Strands interrupts do. The paused
  batch is a versioned record in `Context::pause`, outside the history, holding finished sibling
  results, answers, effective calls, counters and delegation turns used, and for a delegated
  agent its whole context. `Agent::resume` checks every answer against a waiting question, never
  redispatches a finished call and runs waiting calls from the start. An approval is bound to
  the exact call shown, each round of questions has its own ids, and the record keeps the retry
  attempt and the delegation limits. `Session::answer` claims the pause with a revision-checked
  save before dispatch (at most once within one store; `FileSessionStore` does not lock across
  processes); `Agent::resume` on a copied `Context` is at least once.
  Guide: `docs/guide/4-agents/04-interrupts.md`.
- **Memory (M3.3).** `Memory` is an injected async, object-safe trait: `write(scope, text)`
  and `recall(scope, query, limit)`, with `MemoryScope`, `MemoryEntry` and `MemoryError`.
  `InMemoryStore` is the scoped in-process implementation; ranking is deterministic term
  overlap (ties to the newer entry), no model or embedding. Recall is opt-in through
  `AgentBuilder::recall(memory, RecallPolicy)`; the executor recalls once per run with the task as
  query and renders the entries as a `<recalled_memory>` block appended to the system
  prompt of every request (request projection only, never `Context.messages`; hooks see it in
  `BeforeModelCall`). The block is capped by `RecallPolicy::max_tokens` and, with a
  `ContextPolicy`, by the room left after the protected payload: the request is fitted
  without recall first and recall gets only the leftover, so it never evicts history or
  protected content (the adapter's wire view is re-checked; recall is raced against
  cancellation). Entries are single JSON-string records. `InMemoryStore` is bounded (entry size,
  entries per scope, oldest evicted). `FileStore` is the same store kept in a JSONL file
  (`{scope,id,text}` per line, appended and synced per write, loaded once on open into
  `InMemoryStore`'s structure; damaged lines skipped and counted; one store per path per process, a new file is synced into its directory). A failing store emits `AgentEvent::MemoryFailed` and the run continues. Guide:
  `docs/guide/3-context/03-memory.md`.
- **`Agent::as_tool` (M3.4).** `AgentTool` (in `agent/as_tool.rs`) wraps an agent's `LoopConfig`
  as a `Tool` with one required `task` string. Each call spawns a child run on a fresh
  `Context` and returns its final text capped at `max_result_chars` (default 4,000) with a
  truncation note. Only `EndTurn` is an answer; every other ending, a hook fault included, is an
  error `ToolOutput` (failure is data). The child's cancellation token is a child of the call's
  token: `CancelPolicy::Immediate` drops the call and the child with it. Usage travels through
  the call context, not `ToolOutput`: each batch has a `UsageSink` (`tool/usage.rs`) whose
  ancestor is the sink of the call that started the run. A run records usage where it receives
  it, before hooks, and each increment is forwarded once up the chain, so cancellation or a hook
  fault cannot lose it. The batch sink is closed (frozen) after the batch and folded into the
  parent's `usage` and `Context::usage`; `Immediate` does not wait for aborted tools. Usage
  sums saturate. Results are a hard `max_result_chars` ceiling including the truncation note and
  apply to errors too; an iteration- or token-limited child's text is kept in a labelled error.
  Identity: `ToolContext` carries `run_id`, `turn` and batch `position`; the child's events
  carry `HookEvent::parent: Option<ParentRef { run_id, agent, turn, call_id, position }>`. No new
  admission code: `Retry`
  holds a `ConcurrencyLimit` permit only for the request and its stream, so the parent has
  released it before tools run and a shared one-permit endpoint cannot deadlock. Guide:
  `docs/guide/5-multi-agent/01-agent-as-a-tool.md`.
- **History inheritance.** `agent::HistoryInheritance` (default `None`) on `AgentTool`, each
  delegate specialist and `SubagentTool` seeds the child's context with the parent history from
  before the calling reply, cleaned to a valid view; `HistorySelector` chooses by run metadata.
  The loop copies the history only when a tool of the batch `wants_history`. A paused child
  resumes from its saved context.
- **`DelegateTool` (M3.5).** `agent/delegate.rs` builds one `delegate` tool over a named roster
  of `AgentTool`s (`DelegateTool::builder(budget).specialist(role, description, &agent)`). The
  schema is hand-written: `role` is an `enum` of the roster, `task` a string, both required;
  `Tool::check_args` (new, default accepts) adds unknown-role and blank-task checks to
  `ToolSet::check`. With tool repair on, the whole-batch preflight rejects such a batch before any
  sibling runs; with it off (the default) only the failing call gets an error result.
  `DelegateBudget` is only limits (`max_depth`, `max_turns`). The accounting is private run
  state in `tool/tree.rs`: each root run (`spawn_child` without a reservation) owns a `Tree` of
  per-run accounts, bound at start from `ToolSet::delegation_limits()` (hidden
  `Tool::delegation_limits`, forwarded by `AgentTool`; late binding by a delegate is only
  accepted when no other run is alive, otherwise the call is refused). Every child spawn,
  delegate or plain `as_tool` hop, receives a `Reservation` that the spawned run task owns, so
  the grant settles once when the task is truly dropped (a caller that times out or is cancelled
  does not settle it early); a `TreeLink` (slot, depth) rides in `ToolContext`, never in
  `Context::metadata`. The executor claims each model turn with `TreeLink::claim_turn`, atomically
  against `grant - turns - lent - spent`: `Last` (one left) forces a tool-free turn (reason
  `IterationLimit` only if the model still asked for tools), `Denied` ends the run, and
  `can_repair` requires `remaining() >= 2`. A child's grant is
  `min(its max_iterations, parent.free() - 1)`; zero is a paired error, depth >= `max_depth` and
  a closed parent are others. Settlement keeps used turns spent, returns the rest, and hands
  live grandchildren's grants to the nearest live ancestor. The specialist runs on a cloned
  `LoopConfig` whose `max_iterations` is the grant. `Tool::result_cap` lets `ToolSet::execute`
  bound its own validation errors; `DelegateTool::call` caps every result. Cancellation and usage
  come from `AgentTool`. Guide: `docs/guide/5-multi-agent/02-delegation.md`.

### Sandbox (feature `tools`)

`Sandbox` (`execute`, `read_file`, `write_file`, `list_files`) is what shell and file tools run
through. It sits beside the tool layer and depends on none of it. Unlike Strands there is no
default and no separate code-execution method: a program with arguments and standard input
covers both. `LocalSandbox` is the host: no isolation, a short environment allow-list so secrets
are not passed to model-written commands, and a process group per program, killed through
`/bin/sh` because the crate has no `unsafe` and no `libc` dependency. Guide:
`docs/guide/1-tools/02-sandbox.md`.

### Ready-made tools (feature `tools`)

`tati::vended_tools` holds `read`, `write`, `edit`, `shell`, `python_repl` and `bash`, each a
`FunctionTool`, so approval and annotations work as for any tool. Defaults are sized for 32k,
far below Strands' (2,000 lines and 1 MiB). Paths may be relative, resolved by the sandbox;
confinement is the sandbox's job, not a path check in each tool. `bash` keeps a host process and
therefore takes a `LocalSandbox`. `base64` is used only here. Guide:
`docs/guide/1-tools/03-ready-made-tools.md`.

### Agent tools (feature `tools`)

`sleep`, `stop`, `handoff_to_user`, `notebook`, `SubagentTool` and `mcp_router` in
`tati::vended_tools`, written by hand after the behaviour of the Strands tools of the same names.
They need no sandbox. `stop` is `ToolContext::stop_run` with a bounded message, so the existing
"end after the batch" rule applies; `handoff_to_user` is `ToolContext::interrupt`, so it pauses
and resumes like any question, also from inside a subagent. `notebook` keeps its notes in
`ToolState`, which is already part of `Context` and sessions, and updates them inside
`ToolState::update` so concurrent writes are not lost. Notebooks default to 64 KiB, not 1 MiB.

`SubagentTool` reuses `AgentTool` and the run-tree reservation `DelegateTool` uses, so depth and
turns are bounded the same way and a subagent's pause reaches the parent. The child agent is
built per call from the model's `task`, `instructions` and tool names, drawn only from a pool
the application gave; on resume the same arguments rebuild the same child. It lives in
`agent/` (it needs `AgentTool` internals) and is re-exported from `vended_tools`.

`mcp_router` holds `McpClient`s itself: the model names a server of the allowlist and nothing
else, so it can never choose a command or address. The connection limit is enforced under the
lock that also connects. Calls go through the target `McpTool` directly, which skips the agent's
own argument and approval checks, so the router repeats both. Strands' version is per-agent
state with garbage collection; here the router owns its connections and drops them with it.
Guide: `docs/guide/4-agents/06-agent-tools.md`.

### Web tools (feature `web`)

`web_fetch` and `http_request` in `tati::vended_tools`, written by hand. `web` implies `tools`
and `tls` and adds `htmd` (HTML to markdown; its parser comes with it), so users without web tools do not
compile an HTML parser. The `reqwest::Client` is injected: `reqwest` is already approved, and
proxies, TLS and credentials stay the application's. Redirects are followed by the tool, one
hop at a time, because the limit and the checks must hold for every hop: only `http` and
`https`, an optional host allowlist, and no loopback, private, link-local or metadata addresses
unless `allow_private(true)`. The URL check reads the address; the client's own resolver (`PublicOnly`) refuses names that
resolve to such addresses at connect time, which covers rebinding. `web_client_allowing_private`
opts out, and behind a proxy `allow_hosts` is the guard. Bodies are read in chunks up to
`response_bytes`, the whole request has one deadline and stops on cancellation, and HTML is
converted on a blocking thread. Model-set headers are dropped on a cross-origin hop and error
text never carries the address, which can hold a token in its query. Guide:
`docs/guide/1-tools/05-web-tools.md`.

### Deferred tool loading (core)

Tools added with `AgentBuilder::deferred_tool` are offered by name and first description line,
in the instructions, until the model calls `load_tools`. `ToolSet` entries carry a `deferred`
flag; the executor offers `specs_loaded(loaded)` and appends the "Not loaded" list when it builds
a request, so token budgeting counts exactly what is sent. The loaded set is `ToolState`
(`Context::state["deferred_tools"]`), which is already saved with sessions and pauses, so
nothing new has to be persisted and a resumed run offers the same tools. `load_tools` belongs to
`ToolSet`: offered by `specs_loaded` and handled by `execute` over the deferred names of the
snapshot in use, so `LiveTools` changes need no upkeep; its name is reserved. Names loaded in a
batch go to a pending key and join the loaded ones when the batch is done, so a tool never
runs in the reply that loads it, and a resumed batch sees what the paused one saw. A call to an unloaded tool is not run: it is loaded and the error carries the schema,
because a small model that names a tool from the list should get one more try, not a dead end.
No feature or crate: it is a flag and a small tool. Guide: `docs/guide/4-agents/07-deferred-loading.md`.

### The `#[tool]` macro (feature `macros`, crate `tati-macros`)

Rust requires a proc macro in its own crate, so the repository is a Cargo workspace: the `tati`
package at the root and `tati-macros/` as a member. `tati` depends on it only through the
optional `macros` feature and re-exports `tati::tool`; `tati-macros` holds no dependency on `tati`,
so the two cannot form a cycle. The only new crates are `syn`, `quote` and `proc-macro2`; Strands
also uses `darling` for attribute parsing, which tati skips since the options are four keys.

The expansion keeps the function and adds a unit struct that implements `Tool`, built on the same
parts as `FunctionTool` by hand: a private `__Args` struct derives `Deserialize` and `JsonSchema`
(doc comments of parameters become property descriptions), `schema_for` normalizes it once into a
`OnceLock`, and `call` deserializes then runs the function. Generated code names only
`::tati::__private`, which re-exports `serde`, `schemars`, `serde_json`, `async_trait` and the
return-value traits, so a user crate needs no dependency of its own for plain parameter types.
The return value goes through `IntoToolResult`, which accepts `T` and `Result<T, E: Into<ToolError>>`,
so `?` on `ctx.interrupt(..)` keeps pausing. `expand` works on `proc_macro2` types, which lets
the misuse errors (no description, not async, generic, `self`, pattern parameters, bad name,
unknown option, two contexts) be unit-tested without a compile-fail harness crate such as
`trybuild`. Guide: `docs/guide/1-tools/06-tool-macro.md`.

### Direct tool calls

`Agent::call_tool` is a run whose only step is one tool batch holding the application's call, so
name lookup, validation, hooks, approval and pause behave exactly as for a model's call. Strands
runs the tool alone (no hooks, interrupts become errors); that would let a direct call skip a
safety check. The pause record carries a `direct` flag so a resumed direct call also ends
without a model call. Guide: `docs/guide/4-agents/05-direct-tool-calls.md`.

### MCP client

`tati::mcp` (feature `mcp`, library `rmcp` without default features) is a client only. An
`McpClient` is a `ToolSource`; each remote tool is a `Tool` whose schema is the server's,
normalized like any other, so argument checks, hooks and approval apply unchanged. The code
reads rmcp's types as JSON, not by field, so a change in their layout cannot break the mapping.
Schema normalization is bounded (nodes and `$ref` depth) because a server controls the schema.

Choices: a started program gets the sandbox's short environment list plus its own settings, and
`${NAME}` is expanded from the environment only at connect time, so `McpConfig` never holds a
secret and refuses a literal one under a secret-looking name. Server tool names are cleaned to
the 64-character provider rule and a clash is skipped and reported, never an error that hides
the rest. Progress goes through a bounded per-call subscription that also keeps reports that arrive
before the call subscribes (rmcp handles notifications on separate tasks, so ordering with the
reply is best effort); cancel, timeout and a dropped call send `notifications/cancelled`, and
every wait on a server has a deadline. A watcher remembers which tools it installed in a
`LiveTools`, so a refused swap never removes anything else. Elicitation is a
callback, not an interrupt: the server is waiting on a live request, which a pause cannot hold.
Not supported: OAuth, sampling, roots, subscriptions. Tests run against a server written by hand
in `tests/mcp_server`, over a duplex stream, a real child process and a local HTTP socket.
Guide: `docs/guide/1-tools/04-mcp.md`.

### Workflow (Milestone 3.6, with ticket #12)

Nodes run in order. `Step` is an object-safe async trait over `serde_json::Value`
(`run(input, &StepContext) -> Result<Value, StepError>`); `function_step` wraps an async
closure and `AgentStep` adapts an `Arc<Agent>` (fresh `Context` per run, optional
`OutputConstraint` decoding). `Workflow::builder` takes ordered steps, optionally with
`StepSchemas` (input and output JSON schemas checked with the tool validator, so a
structured handoff is valid before the next step starts). `run(input, cancel)` returns a
`WorkflowOutcome` of named `StepOutcome`s (`Completed`, `Failed`, `Cancelled`, `NotRun`), one per node; the
first non-completed node stops the run and earlier outcomes are kept. An observer receives
`WorkflowEvent`s tagged with workflow and step name, including every `AgentEvent` of an agent
step. `workflow` imports `agent`; `agent` never imports `workflow`. Nodes are steps, `parallel` groups (same input, output keyed by child name, a failing child cancels its siblings and fails the group) and `branch` nodes (a selector picks one arm); there are no cycles. `run_resumable` saves a `Checkpoint` through an injected `CheckpointStore` after each completed node, keyed by a validated `RunId`, and resumes from it: completed nodes are not rerun, and a different workflow, input or node list is refused. Delivery is at least once; a running marker and attempt are saved before each node, and `StepContext` exposes optional run identity and a stable node idempotency key. A persisted cancellation prevents implicit resume. The file store uses an exclusive OS run claim, revision-checked atomic saves, and inspection; workflow version and node structure are checked on resume. Legacy checkpoints lack node structure. Schemas are used as written (open objects stay open, `false` rejects) and
unenforceable ones (`$ref`, `pattern`, ...) fail `build()`. Workflow validation accepts `format` as
an annotation. Step panics become `Failed`
outcomes, observer panics are ignored, cancellation also races an agent run so a hung hook
cannot block it. Migration: the draft synchronous `Step`/`Workflow::new/then/run(&str)` is
replaced (crate unreleased, no shim). Guide: `docs/guide/5-multi-agent/03-workflow.md`.

Workflow execution can opt into per-step timeouts, an absolute deadline and a maximum
number of active children per parallel group. Agent steps and their delegates share an
invocation-level `RunLimits` meter. The measured entry points report usage, elapsed
wall time and incomplete accounting independently of the existing workflow outcome.
Resumption can skip earlier work, so checkpoint history is excluded from metered
totals and previous progress marks the result incomplete. Timeouts fail the step and
keep the checkpoint eligible for retry. `check_checkpoint_store` verifies claims,
revision fencing, round trips and inspection for custom stores.

### Typed workflows (#39)

`tati::workflow` exposes the core `Runnable<I, O>`, `TypedOutcome<O>`, and `FailureKind`
contracts. A `TypedWorkflow<I, O>` wraps the JSON executor and takes an injected
`CheckpointStore` per invocation, matching the storage boundary of `Workflow::run_resumable`.
A repeated call with the original input resumes the run. Each adjacent `TypedStep` agrees at
compile time on the edge type. A typed branch checks the input schema before calling its
selector and gives each arm the same typed input and output contract. The executor checks
derived schemas as it passes JSON across an edge, and the typed entry point decodes the final
value. Classification distinguishes data and model output errors, model failures, incomplete
runs, and operations that require explicit recovery.

Checkpoints store input and output schema identities for all steps, including branch arms.
The identities use the schemas supplied to the engine and are compared before any dispatch.
This field was added to the existing checkpoint format. Checkpoints written before schema
identity resume using their existing compatibility checks and record current identities
for future invocations. Application versions still track behavior changes that keep the same
schema.
Guide: `docs/guide/5-multi-agent/05-typed-workflow.md`.

### Typed agents (#40)

`AgentBuilder::submit::<T>` registers one terminal tool with a normalized object parameter
schema. The existing tool path validates and deserializes arguments, and the handler keeps the
validated argument JSON as the tool result. Invalid calls get tool errors and may retry within the
iteration budget. In a mixed batch the first successful submission supplies the final answer.
The runtime checks the successful result against the validated handler payload. Pause data and
the durable tool journal carry its provenance until a result is selected. The response summary
then records the selected call ID for `AgentResponse::submitted::<T>` across session reloads.

`TypedAgentStep<I, M, O>` maps input `I` into an agent task and merges submission `M` with the
input to get `O`. It shares the agent stream, workflow events and cancellation handling of
`AgentStep`. `TypedAgent<I, O>` runs the same step as a one-step `TypedWorkflow`. Both surfaces
use the usual checkpoint store and outcome mapping, including distinguishing missing or invalid
model output from a valid business rejection. The step can also decode checked response text
under the same constraint as its agent. The checked-output correction template substitutes
`{problem}` and defaults to the existing correction message.
Guide: `docs/guide/5-multi-agent/06-typed-agent.md`.

### Orchestration design (#13)

The [release spec](https://github.com/kritrim-intel/tati/issues/13) adds an opt-in layer
over the existing workflow executor using the current dependency set. The first release
covers typed agent-to-agent handoffs, deterministic and human review, and
validated plans that can run sequential steps, fan out over items, and synthesize the
joined results. Ordinary workflows and delegation retain their existing defaults and
behavior. Legacy checkpoints must continue to load.

- **Handoffs ([#34](https://github.com/kritrim-intel/tati/issues/34)).** Resolve typed
  targets through a host registry and bound the number of hops. Use explicit `Keep`,
  `AsNotes`, or `Drop` policies for complete tool exchanges. Strip private reasoning,
  system messages, incomplete exchanges, and handoff mechanics from transferred history.
  When a recipient lacks a referenced tool, downgrade that exchange to notes and emit a
  content-free event. Existing delegation tools can opt into the new transfer behavior. The default responder (`LastAgent`) returns the last agent's response
  verbatim with no additional model call. Named forwarding also returns byte-identical output with zero additional model calls.
  Explicit synthesis adds one model call.
  The optional `orchestration` feature implements these as ordinary workflow nodes. The
  registry and transfer policies are versioned by the caller through the workflow version.
  Recovery checkpoints completed hops; tools within an interrupted hop are at-least-once.
  [Typed teams (#41)](https://github.com/kritrim-intel/tati/issues/41) use
  `HandoffTeam::build_typed::<O>` to install a shared submission tool in each
  specialist's scoped tools. The typed `LastAgent` responder reads the submitted
  JSON from the terminal hop. The result is a `TypedWorkflow<String, O>`, and
  its final node schema participates in checkpoint compatibility. Typed agents
  and teams share terminal submission validation and failure mapping.
- **Review ([#35](https://github.com/kritrim-intel/tati/issues/35)).** The optional
  `Review` combinator appends generator and reviewer nodes to an ordinary workflow. Each
  saved node makes the candidate or verdict reusable on restart. Reviewers can accept,
  request revision, reject, or pause for a typed human verdict. Stalls and round limits
  use the configured exhaustion policy. Review errors and exhausted token budgets fail
  closed. A review-local token limit counts saved generations after resume.
  Guide: `docs/guide/5-multi-agent/07-human-review.md`.
- **Plans and fan-out ([#36](https://github.com/kritrim-intel/tati/issues/36),
  [#37](https://github.com/kritrim-intel/tati/issues/37)).** Validate versioned plans
  against a host registry before dispatch, including stage structure, item limits and
  synthesis configuration. Persist the plan and registry identity, and reject changes to
  input, registry bindings or item lists on resume. Persist repair and replan counts and
  checkpoint completed steps and individual items so they are reused on resume. Bound
  repairs and replans and reject replans that make no progress.
  Sequential planning uses bounded workflow slots for proposed plans and work. A
  checkpoint stores accepted proposals, repair and replacement position, completed
  work and usage. Registry names and caller-supplied binding version are checked
  on resume. A worker explicitly asks for a replacement with
  `StepError::RequestReplan`. A `PlanReport` retains completed work on policy failures.
  Guide: `docs/guide/5-multi-agent/08-sequential-plans.md`.
  Registered fan-out stages validate item identities and quotas with the rest of the
  plan. A dedicated checkpoint store holds an ordered manifest and separate item
  results. The default is one active item for local inference. `AllOrFail` cancels
  siblings on failure, while `Quorum` and `BestEffort` settle the batch and preserve
  typed outcomes in proposal order. `Synthesize` checks the complete wire-request
  estimate and sends one model request when it fits. Overflow retains the evidence
  in `PlanReport`. Guide: `docs/guide/5-multi-agent/09-fan-out.md`.
- **Workflow foundation ([#33](https://github.com/kritrim-intel/tati/issues/33)).**
  Use per-step timeouts, an optional absolute deadline, and opt-in parallel limits.
  Use the workflow's shared token budget and report elapsed time, usage, and accounting
  completeness. Run the checkpoint-store conformance checks against custom stores.
- **Release verification ([#38](https://github.com/kritrim-intel/tati/issues/38)).**
  The offline example plans, pauses after a completed item, and reopens its
  stores in a second process to finish fan-out and synthesis. Workflow events
  correlate resumable runs and attempts. Lifecycle kinds carry metadata only,
  including dedicated recovery and synthesis overflow signals. Consumers
  allowlist these kinds separately from agent events, which may contain model
  and tool payloads. Guide: `docs/guide/5-multi-agent/10-orchestration.md`.

**Recovery spike ([#32](https://github.com/kritrim-intel/tati/issues/32)).** Real
subprocess kills with file-backed stores verified that a step can derive and reopen a
child workflow. Completed nodes are reused, the interrupted node's attempt increments
with the same idempotency key, and changed inputs are refused. A nested durable
`AgentStep` can surface its pause and consume the host's answers on resume. A
completed durable session supplies its saved result even when a fresh workflow
checkpoint forces the agent step to run again, with zero new model calls. An
uncertain tool returns its original operation ID and requires an explicit recovery
decision after process loss. Retrying preserves the operation ID and dispatches the
tool again. Recording a failure lets execution proceed without a second dispatch.

The spike required no checkpoint schema change. Its sample child name uses a short
validated `RunId`. Production derivation needs a length and collision policy for
arbitrary parent IDs and node paths. The parent's biased cancellation race drops an
inline child future before it can settle. A caller-owned and joined child task can
receive cancellation and save its own status. The production integration must
explicitly own child tasks and their cancellation and cleanup, including when a
parent future is dropped. Execution remains at least once with cooperative
cancellation. A returned pause has no live child task to signal. Cancelling an
active nested run does not establish a cancellation protocol for stored paused runs.

A workflow step can raise a named, versioned question with `StepContext::request`. An
additive checkpoint field stores pending requests and accepted answers for the current
node. Older serialized checkpoints default missing metadata. Use `Checkpoint::new` to construct
new records with those defaults. External Rust struct literals that enumerate every field must
supply any added fields. `resume` checks IDs and schemas under the run claim and saves the new attempt
with the schema-valid answers before dispatch. A retry through `run` reuses the saved answers.
If a step's Rust deserializer rejects an answer, the runner removes only that answer, saves
the question as pending again, and returns `CheckpointError::InvalidAnswers`. Replaying an
interrupted attempt performs the same check when the step reaches the question. Checkpoints
without a saved reason reopen the question with a null reason. Durable agent tool and hook pauses
continue to store their questions in the agent session.

**Outside the first orchestration release.** A second executor, hosted scheduling,
arbitrary model-written DAGs, live plan mutation, exactly-once side effects,
deterministic replay, distributed cancellation, compensation, and orchestration eval
trajectories. Model reviewers, summary condensation, batched reduction, and higher
default GPU concurrency are deferred. Measure local planner and reviewer reliability,
history compatibility, and fan-out cost before changing those defaults.

### Out of scope for the original core milestone

Context providers, multimodal messages, orchestration patterns
(round-robin, plan-based), agent-to-agent protocol, pricing tables (a caller's own prices are supported),
and the web UI. Workflow arrived after the agent loop (Milestone 3.6). Lightweight evaluation is available under the `eval` feature.

## 3. Build order

1. `message`, `error`, `Usage`, and `ChatModel` with request/response types (async). Done.
2. `OpenAiCompatClient` against Ollama and `llama-server`; tests against a local stub
   HTTP server, plus opt-in live tests behind an environment variable. Done.
3. `Tool`, `ToolSet`, parameter validation. Done.
4. `Agent` builder, the loop, events, `run`. Done.
5. `config.rs`, memory, retry wrapper (done), streaming, approval, `as_tool()`.
6. Workflow.

Each step has tests; live-model tests are skipped unless an endpoint is configured.

### Milestone 1 (first goal)

Steps 1 to 4 plus streaming: the complete tool module, the client module in both
non-streaming and streaming form, and the agent module features (loop, events, builder,
`run` and `run_stream`). Retry, memory, config and workflow follow after it.

### North star

Tati grows toward the level of the Strands Agents Rust SDK (a small core crate plus a
harness crate on top), built for local models. Take its architecture, not its cloud
features: Bedrock, Cedar and heavy telemetry stay out of the core and arrive only as
optional features or separate crates. Local models change the priorities: tool-call
fallback and repair, grammar or JSON-schema constrained output, context-window management,
single-GPU request limits and on-disk sessions come early.

| Milestone | Scope |
| --- | --- |
| 1 | Message, client (stream and non-stream), tool module, agent loop, events |
| 2 | Local-model robustness: retry, tool-call fallback and repair, constrained output, context management |
| 3 | Harness layer: hooks, sessions, memory, `as_tool`, multi-agent; then workflow |

Strands is a read-only reference clone outside this repo (see `AGENTS.md`). Milestone 1 keeps
the event enum non-exhaustive, `ChatModel` and `Tool` object-safe, usage and history on the
run context, and `response_format` plus an `extra` map on `ChatRequest`, so 2 and 3 need no
rewrite. Live tests use the local Ollama and `llama-server`, driven by environment
variables and skipped when unset.

### Lessons from Strands and agentbyte's gaps (Milestone 1)

Read from the Strands Rust SDK (read-only reference) and checked against agentbyte; the
agentbyte side is recorded in agentbyte's `docs/gaps/`.

- **`FinishReason`** is a non-exhaustive enum with an `Other(String)` fallback. Framework
  reasons (end of turn, tool use, max tokens, cancelled, iteration limit, context window
  exceeded, error) stay separate from raw provider values. Agentbyte mixes both in one string.
- **`ModelError::ContextOverflow`** next to `RateLimit`. Errors are classified from HTTP
  status, error code and message text, verified against real Ollama and `llama-server` output.
- **Tool isolation:** each call runs on its own task; a panic or error becomes an error
  `ToolOutput`, and dropping the stream aborts calls in flight. `ToolError` converts from any
  `std::error::Error`, and the model sees `Error: <message>`.
- **Cancellation** ends the run with `FinishReason::Cancelled` and an optional final message;
  an option lets the current tool batch finish first.
- **Schema normalization** (no `$schema`, handled `$defs`, `additionalProperties: false`) in
  one shared function, so strict local servers accept derived schemas.
- **Streaming** uses granular events (message start, content start, delta, stop, usage
  metadata, message stop with finish reason), including reasoning deltas. `Message::Assistant`
  gains an optional `reasoning` field for thinking models.
- **`testing::MockModel`** is a public scripted `ChatModel` that replays turns, tool calls,
  reasoning, usage and errors and records every request. It is a helper for users and for
  fast loop tests, not a test seam; seam 1 stays the stub HTTP server. Shipped as
  `Turn` (`text`, `tool_calls`, `error`, `with_reasoning/usage/finish_reason`) and
  `MockModel` (`new`, `from_texts`, `requests`, `call_count`, `remaining`); `chat_stream`
  replays the turn (`Turn::fail_mid_stream` cuts it with an error) and an exhausted script
  returns `InvalidRequest`. Gap fixes (spec M1.2b): token-limit truncation keeps
  `MaxTokens` and drops tool calls, `stream_usage(false)` omits `stream_options`, dropped
  streams abort stalled requests, and `ToolSet::add` rejects blank names and empty
  descriptions. Guide:
  `docs/guide/6-quality/01-testing-with-the-mock-model.md`.

### Educational docs

Like agentbyte, each part ships with a guide that explains its internals for readers of the
library, written in the same change as the code: `docs/guide/<NN>-<topic>.md` (messages,
tools, model client, streaming, agent loop). Each guide covers the concept, the public API,
how it works inside and why, and links to a runnable example in `examples/`.

### Repo skill

`.agents/skills/tati/SKILL.md` is maintained with the code: each milestone updates its
topic row and `references/<topic>.md` alongside the guide (modeled on agentbyte's skill).

### Delegating work

Independent slices (for example the tool module and the client module) can be handed to
Codex or another agent. Each slice gets a brief that names the files it may touch and its
done criteria, and `AGENTS.md` is the shared rulebook.

## 4. Decisions

Approved dependency set (in `Cargo.toml`):

| Crate | Purpose |
| --- | --- |
| `tokio` | async runtime (`rt-multi-thread`, `macros`, `sync`, `time`; dev-only `net`, `io-util` for the test stub server; `process` and `io-util` with the `tools` feature) |
| `reqwest` | HTTP client (`json`, no default features; `rustls` with the `tls` feature, which `web` implies) |
| `serde`, `serde_json` | serialization and JSON |
| `thiserror` | structured errors |
| `async-trait` | lets `Tool` and `ChatModel` be used as `dyn` trait objects |
| `schemars` | derives tool parameter JSON Schema from typed argument structs |
| `rusqlite` | SQLite evaluation snapshot storage (feature `eval-sqlite` only, bundled SQLite) |
| `tokio-util` | `CancellationToken` for cancelling runs |
| `futures-core` | the `Stream` trait for streaming responses and agent events |
| `base64` | encodes the images and documents `read` returns (feature `tools` only) |
| `tracing` | Spans and events (feature `tracing` only, no default features beyond `std`). The application brings the subscriber and any exporter |
| `rmcp` | MCP client transports and handshake (feature `mcp` only, no default features: `client`, child-process stdio, streamable HTTP over `reqwest`, elicitation). Everything it returns goes through `serde_json::Value`, so tati does not depend on its type layout. It brings `tokio-stream` into the `mcp` build only; tati's own streams stay hand-written (decision 0) |
| `jsonschema` | full JSON Schema validation (feature `jsonschema` only, no default features). A feature and not core because it adds about 40 crates; the built-in checks cover what small models get wrong |

Resolved:

0. **Streaming type:** `futures-core` (`Stream` only, runtime-neutral); the
   channel-to-stream wrapper is hand-written, with no `tokio-stream`.

1. **Async traits:** use `async-trait`.
2. **Cancellation:** `tokio-util`'s `CancellationToken`.
3. **Tool schemas:** `schemars` derives the schema from typed argument structs; hand-written
   JSON Schema stays available for tools without a struct.

Deferred (not added until needed):

4. **Reusing agentbyte code:** only pure functions are realistic candidates for a
   `rust-anything` port: retry backoff, pricing math, parameter validation, message
   conversion. The interfaces above are written by hand. The port runs in a scratch copy
   of agentbyte so the original stays intact.

### Evaluation (feature `eval`)

A sequential suite runs named cases with fresh contexts. Deterministic checks cover answers, tool call order and tool errors. An injected model may judge a recorded trajectory against a rubric. Agent failures, incomplete responses and invalid judge replies fail the case. Detailed reports provide serializable trajectories, per-check results, judge verdicts and distinct execution errors. The event subset includes model responses, tool calls, results and repairs, including partial evidence when a run fails. Reports remain in memory until saved.

Deterministic checks include exact ordered tool names and JSON arguments and successful named tool-result text. Named deterministic checks and model rubrics can also evaluate a saved trajectory independently of execution. Each criterion produces its own verdict or error; callers separately consider execution errors. Partial evidence is available to judges, while checks requiring missing evidence return an error.

Background-start and tool-selection events identify acknowledgments and redirected calls
independently of their text. Detailed tool checks require the provenance events and recorded
counts produced by current runs; older or manually built trajectories without that evidence
return an error rather than a guessed verdict. Detailed check results retain an explicit error
when evidence is insufficient; such cases have no failure entry and do not count as passes.
Snapshot validation rejects reports containing unevaluable detailed checks, so older snapshots
with those checks must be recaptured for comparison.

The local importer maps JSON arrays, JSON Lines, CSV and application-owned records to a serializable imported dataset. Stable IDs become case names, while metadata and source coordinates live alongside cases in the imported representation. A projection feeds the existing evaluator without modifying its dataset or snapshot schema.

Serializable named datasets hold suite cases. Repeated evaluation runs them sequentially with a fresh context per case and retains a detailed report per repeat. Reports expose overall attempt and positional per-case pass rates, while callers own state isolation of models and tools.

A `DatasetBundle` stores an imported dataset with named ordered selections of stable case IDs. `EvalDatasetStore` replaces a complete bundle atomically and validates references on save and load. JSON files use atomic rename. The optional SQLite store uses JSONB in a separate table from snapshots, preserving structured metadata and permitting SQLite JSON queries.

Seeded dataset splits assign stable case IDs to holdout partitions or nested folds. Optional grouping keeps related records together and stratification targets a balanced class distribution. Persist generated memberships and configuration as named eval sets.

A `ConversationSuite` executes scripted turns in the same agent context, with a fresh context per case and repeat. The shared trajectory collector records one turn at a time, including messages appended during that turn. A pause or execution failure halts the case and records skipped turns. A completed script can be judged against a rubric during the run or later using its serialized evidence. Existing single-turn datasets and reports retain their schema.

Evaluation snapshots pair a repeated report with its full dataset definition. Comparison checks definitions and report consistency before computing overall and positional case pass counts and directions; callers remain responsible for model, judge, tool and environment provenance. Legacy repeated reports lack the definition and cannot independently establish comparability.

Pairwise judgment aligns saved single-turn snapshot answers by case ID and repeat, with a matching case definition and one rubric for both answers. Scoreable pairs alternate blinded labels. A serialized `PairwiseComparison` retains the compact input projection and presentation mappings for replay, and separates judge errors and missing evidence from ties.

A `BenchmarkPlan` freezes an ordered selection of single-turn and conversation cases alongside repeats, variant registration names, and judge settings. `BenchmarkRegistry` resolves those names to application-owned factories. Variants run sequentially by default, with an explicit worker cap. The serializable benchmark result retains the effective configuration IDs and the existing snapshot and conversation report formats. Optional pairwise judgments use saved single-turn evidence without rerunning the agents.

`EvalSnapshotStore` is an object-safe async interface for saving, loading and listing named snapshots. Applications can inject implementations and report backend errors through `SnapshotStoreError::Io`. The existing `SnapshotStore` uses JSON files and temporary-file replacement. Feature `eval-sqlite` adds `SqliteSnapshotStore`, using a file-backed SQLite database and transactional SQL upserts; its blocking database operations run on Tokio blocking workers. Comparison validates loaded reports independently. Feature `eval-ui` embeds a compiled React UI and uses an optional Axum loopback service to list, inspect and compare snapshots through an injected store. The default UI is read-only; `serve_with_suites` additionally runs application-registered suites sequentially, reports in-memory per-case progress, supports cancellation and saves snapshots after each completed repeat. State-changing requests require the exact same Origin. Run status is not durable and only one run is active per server.

The opt-in small-model example also has a `challenge` suite for multi-step tool calls,
delegation with arithmetic, and fact use with a longer synthetic note. Its five-seed
screen is preliminary and does not replace the 20-seed qualification gate.

Token-limit evaluation checks use the run's reported input, output or total usage. The
stream records incomplete token metadata explicitly, and run usage sinks propagate
incompleteness through delegated agents. Retries or failed calls with uncertain usage
are conservatively incomplete. Old trajectories lack this evidence and fail the check.

### Durable agent runs

Opt-in session runs use revisioned run records separate from the conversation snapshot.
A file-backed session claim excludes other durable runs for that session across processes
and releases on process exit. Ordinary session saves still use their revision check.
Custom stores must implement claims and revision-checked run record operations.
The executor records complete model replies and per-tool intents and outcomes with
stable session/run/operation identities. A recovered run can reuse completed
operations and requires an explicit decision before dispatching an uncertain tool.
A durable workflow agent step stores its pause in the associated session run record
and resumes against the same node. Commit the session before reducing the run journal
to its completion receipt.
