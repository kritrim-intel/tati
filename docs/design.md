# Tati design: models, tools and agents

Status: draft. Nothing in this document is implemented yet beyond the skeleton in `src/`.

Tati (তাঁতি) is the Bengali word for a weaver. The library weaves models, tools, agents
and workflows into intelligent systems. Goals: lightweight, local-first, modular,
developer-friendly.

Primary inference targets are Ollama and llama.cpp (`llama-server`). Both expose
OpenAI-compatible HTTP endpoints, so Tati has one shared OpenAI-compatible client, not
one implementation per provider.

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
  workflow/        # Step and Workflow (later)
  runtime/         # Context, events, cancellation, the agent loop executor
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
    Assistant { content: String, tool_calls: Vec<ToolCall>, usage: Option<Usage> },
    Tool { call_id: String, tool_name: String, content: String, is_error: bool },
}

pub struct ToolCall { pub id: String, pub name: String, pub arguments: serde_json::Value }
```

`source` and `timestamp` are dropped from the first cut; add them if tracing needs them.
Multimodal content is out of scope for the first version.

### Tools

```rust
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> serde_json::Value;          // JSON Schema
    fn approval(&self) -> Approval { Approval::Never }
    async fn call(&self, args: serde_json::Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError>;
}

pub struct ToolOutput { pub content: String, pub is_error: bool }
```

Differences from agentbyte:

- **A failed tool call is data, not a Rust error.** The model must see "the tool failed:
  ..." and can retry, so a tool returns `ToolOutput { is_error: true, .. }`. `Err` is for
  framework faults (unknown tool, malformed arguments) and the agent turns those into an
  error `ToolOutput` too.
- **One `call` method that always receives context.** `execute`, `execute_stream` and
  `accepts_context` collapse into one. Streaming tool output is added later.
- **No version in the tool name.** The version suffix and `split("_v")` resolution are
  dropped. Tools are looked up by exact name; duplicates are rejected when the `ToolSet`
  is built.
- **Validation** is a small check of required fields and JSON types against the schema,
  done before `call`. Failures are reported to the model as an error `ToolOutput`.
- **Schema.** Derived with `schemars` from a typed argument struct (`#[derive(JsonSchema,
  Deserialize)]`), which also deserializes the arguments. A tool may still return a
  hand-written JSON Schema.

### Models

```rust
#[async_trait]
pub trait ChatModel: Send + Sync {
    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError>;
    // chat_stream added with streaming support
}

pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub response_format: Option<ResponseFormat>,   // JSON schema for structured output
    pub options: GenerationOptions,                // temperature, max_tokens, top_p, ...
}

pub struct ChatResponse {
    pub message: Message,            // always Message::Assistant
    pub usage: Usage,
    pub model: String,
    pub finish_reason: Option<String>,
}
```

`ChatRequest` replaces agentbyte's `**kwargs` plus `config` dict with typed fields.
Unknown provider-specific options go in a `extra: serde_json::Map` passed through.

**One OpenAI-compatible client.**

```rust
pub struct OpenAiCompatClient { /* base_url, api_key: Option<String>, model, reqwest::Client, timeout */ }

impl OpenAiCompatClient {
    pub fn builder(base_url: &str, model: &str) -> OpenAiCompatBuilder;
    pub fn ollama(model: &str) -> OpenAiCompatBuilder;        // http://localhost:11434/v1
    pub fn llama_server(model: &str) -> OpenAiCompatBuilder;  // http://localhost:8080/v1
}
```

Presets only set the default `base_url` and any provider quirks; there is no
provider-specific client type. The builder accepts a caller-supplied `reqwest::Client`
(agentbyte's dependency injection, translated). It posts to `/chat/completions` and
converts `Message` to and from the wire format in one place.

**Errors** are a `thiserror` enum from the start, covering the cases agentbyte only
documents: `RateLimit`, `Auth`, `InvalidRequest`, `Api { status, body }`, `Transport`,
`Decode`.

**Middleware** becomes wrapper types that implement `ChatModel` (for example
`Retry<M>`, `Logged<M>`), not a chain object. Retry policy (attempts, backoff, which
errors retry) is a follow-up wrapper.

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
- `Agent` is stateless. `Context` (message history plus metadata such as a run id) is
  passed in and updated.
- **The loop** (in `runtime/`): build the prompt (instructions, then context messages,
  then the task), call the model with the tool specs, and if the reply has tool calls,
  run them and append `Message::Tool` results, then repeat. It ends when the model
  returns no tool calls, a `stop_at_tools` tool succeeds, or `max_iterations` is hit. With
  `finalize_on_exhaustion`, the last iteration is sent without tools so the run ends in an
  answer. Tool calls in one model reply run concurrently.
- **Events.** The loop is written once and emits events (`ModelCall`, `ModelResponse`,
  `ToolCall`, `ToolResult`, `Error`, `Done`) through a `tokio::sync::mpsc` channel.
  `run()` consumes them and returns the final `AgentResponse`; `run_stream()` hands the
  receiver to the caller. This mirrors agentbyte, where `run` drains `run_stream`.
- **`AgentResponse`** holds the updated context, final message, `finish_reason`, aggregate
  `Usage` and an optional error detail.
- **Cancellation** is a `tokio_util::sync::CancellationToken`, checked between model calls
  and tool calls.
- **Approval.** `Approval::Always` tools pause the run and return a pending-approval
  finish reason; resuming passes the decision back through the context. Deferred past the
  first version, but the `Tool::approval()` hook exists from day one.
- **Memory** is a trait (`add`, `query`, `get_context`, `clear`) with an in-memory
  implementation; the agent folds retrieved context into the system prompt.
- **`as_tool()`** wraps an agent as a tool, added once the base loop is stable.

### Out of scope for the first version

Middleware chain object, context providers, multimodal messages, orchestration patterns
(round-robin, plan-based), agent-to-agent protocol, embeddings, pricing tables,
evaluation, and the web UI. Workflow arrives after the agent loop works.

## 3. Build order

1. `message`, `error`, `Usage`, and `ChatModel` with request/response types (async).
2. `OpenAiCompatClient` against Ollama and `llama-server`; tests against a local stub
   HTTP server, plus opt-in live tests behind an environment variable.
3. `Tool`, `ToolSet`, parameter validation.
4. `Agent` builder, the loop, events, `run`.
5. `config.rs`, memory, retry wrapper, streaming, approval, `as_tool()`.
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
  exceeded) stay separate from raw provider values. Agentbyte mixes both in one string.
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
  fast loop tests, not a test seam; seam 1 stays the stub HTTP server.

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
| `tokio` | async runtime (`rt-multi-thread`, `macros`, `sync`, `time`) |
| `reqwest` | HTTP client (`json`, `rustls`, no default features) |
| `serde`, `serde_json` | serialization and JSON |
| `thiserror` | structured errors |
| `async-trait` | lets `Tool` and `ChatModel` be used as `dyn` trait objects |
| `schemars` | derives tool parameter JSON Schema from typed argument structs |
| `tokio-util` | `CancellationToken` for cancelling runs |
| `futures-core` | the `Stream` trait for streaming responses and agent events |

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
