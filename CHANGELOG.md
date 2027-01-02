# Changelog

## 0.6.0

- On `ModelError::OutOfMemory` before any output, the agent shrinks the context window to half
  (never below 2,048 tokens) and tries the call once more. Only `OllamaClient` can shrink; the
  smaller window lasts for that run. Without a context policy nothing is trimmed, so only a
  history that fits the smaller window is retried.
- `OllamaClient` returns `ContextOverflow` when the server reports more prompt tokens than the
  window asked for. Ollama's MLX runner reads such a prompt instead of refusing it (seen on
  0.40.16), so runs that answered before can now fail or be trimmed.
- `ChatModel::smaller_window`, `ChatRequest::context_window`, `AgentEvent::WindowShrunk`.

### Upgrade notes

- **Breaking:** code that builds `ChatRequest` as a struct literal must set `context_window`,
  or use `ChatRequest::new`.
- Forward `smaller_window` in your own `ChatModel` wrapper, or it hides the recovery.

## 0.5.0

- One client per server: `OllamaClient` (Ollama's own API, with the window set by the client),
  `LlamaServerClient` (exact token counts and model facts) and `OpenAiCompatClient`.
- Ollama's `/v1` (`ollama_openai`) can still cut an oversized prompt without an error: seen on
  0.40.16, and on 0.40.26 for long histories and, with Qwen3.5 9B, one long message. Qwen3.5 4B
  refused one long message on 0.40.26. `OllamaClient` returns `ContextOverflow`.
- `ChatModel::count_tokens` and `ChatModel::model_info`.
- `ModelError::OutOfMemory`, not retried. A turn where thinking used the whole reply limit is
  asked again without thinking.

### Upgrade notes

- **Breaking:** implement `count_tokens` and `model_info` on your own `ChatModel`.
- **Breaking:** `provider: "ollama"` in `AgentConfig` uses Ollama's own API. Set
  `model.context_size`, and use an address without `/v1`.
- **Breaking:** `AgentConfig::model_client` returns `ConfiguredClient`.
- `OpenAiCompatClient::ollama` and `::llama_server` are deprecated and unchanged; they go in
  0.6.0. See the model client guide.

## 0.4.0

- **Breaking:** `https://` endpoints now need the `tls` feature, which is off by default. A default
  build no longer compiles rustls or `aws-lc-sys`. The `web` feature enables `tls`; add `tls`
  yourself for remote model, embedding, MCP or trace endpoints.

## 0.3.0

- Build typed agent and workflow harnesses with shared `Runnable` outcomes and checkpoint schema identity.
- Pause and resume workflows with typed human answers. Use the optional `orchestration` feature for resumable handoffs, bounded review, validated plans, bounded fan-out and synthesis. The offline example demonstrates restart and recovery.
- Import and split datasets, persist datasets and named evaluation sets using JSON or optional `eval-sqlite` SQLite storage, evaluate multi-turn conversations, compare answers with pairwise judges, and run repeatable benchmark variants.
- Configure workflow limits and collect correlated lifecycle events and usage.

### Upgrade notes

This pre-1.0 minor release changes public workflow types and APIs. In particular, construct
checkpoints with `Checkpoint::new` rather than struct literals; checkpoint validation now
includes schema identity. Existing serialized checkpoints without schema metadata remain
readable. See the workflow and orchestration guides for the current APIs.

## 0.2.0

- Recover durable agent runs and paused agent steps in resumable workflows after a process restart.
  Completed model replies and tool results are reused. Uncertain tool calls need an
  explicit decision, and deliberate retries keep the operation ID. Custom session
  stores need run records and claims to support durable execution.
- Run parallel workflow groups and branches with resumable checkpoints, exclusive
  run claims, and persisted cancellation. Custom checkpoint stores must support claims
  and revision-checked saves. Use `Workflow::new_checkpoint` to prepare a record.
- Configure agents from JSON and tune context for local models, including qualified
  4K and 8K Ollama windows. Opaque reasoning replay is limited to matching providers
  and models.
- Evaluate repeated datasets with structured trajectories, exact tool evidence,
  token checks, saved snapshots, comparisons, and an embedded local UI for registered suites.

## 0.1.1

Validate the GitHub Actions trusted publishing workflow for both crates.

## 0.1.0

Initial Rust SDK for local models with streaming, tool calls, memory, sessions,
delegation and sequential workflows. Optional features include MCP, OpenTelemetry
and the `#[tool]` macro from `tati-macros`.
