---
name: tati
description: Tati is a Rust library for local-first AI agents (Ollama, llama-server). Use it to build an app on tati (agents, tools, model clients), to add or change a tati module, to test agent code with the mock model, or to choose a model setting or cargo feature.
---

# tati

Tati (তাঁতি, "weaver") weaves models, tools, agents and workflows. One OpenAI-compatible client
serves Ollama and `llama-server`. Everything is `async` on tokio.

## Quickstart

```rust
use std::sync::Arc;
use tati::agent::{Agent, Context};
use tati::model::OllamaClient;
use tati::tool::{FunctionTool, ToolContext, ToolOutput};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct AddArgs { a: i64, b: i64 }

# async fn run() -> Result<(), Box<dyn std::error::Error>> {
let model = Arc::new(OllamaClient::builder("qwen3.5:4b").context_size(8_192).build()?);
let add = FunctionTool::new("add", "Add two integers.", |args: AddArgs, _: ToolContext| async move {
    Ok(ToolOutput::new((args.a + args.b).to_string()))
});
let agent = Agent::builder("calc", model).instructions("Use the tools.").tool(add).build()?;
println!("{}", agent.run("What is 17 + 25?", Context::new()).await?.text());
# Ok(()) }
```

Dependencies of a binary: `tati`, `tokio` (features `macros`, `rt-multi-thread`), `serde` (`derive`)
and `schemars`; add `serde_json` for `json!`. Wrap the body in `#[tokio::main] async fn main()`.

For a test, pass `Arc::new(MockModel::new([Turn::tool_calls(..), Turn::text("42")]))` as the model
([testing](references/testing.md)). `LlamaServerClient::builder(name)` targets `llama-server`;
`.base_url(..)` points elsewhere.

## Cargo features

Core has none on by default. `tls` (required for any `https://` endpoint; local http servers do not need it), `eval-ui` serves the embedded evaluation browser, `tools` (sandbox, ready-made and agent tools), `web` (implies
`tools` and `tls`), `orchestration` (handoffs, review, plans, fan-out and synthesis), `mcp`, `macros` (`#[tool]`), `skills`, `tracing`, `otel` (trace export), `jsonschema` (every schema keyword).
Add with `cargo add tati --features tools,mcp`.

## Core rules

- Read endpoints and keys from environment variables (`api_key_env`, `base_url`).
- Return a failed tool call as data the model sees (`ToolOutput { is_error: true, .. }`); keep
  `Err` for framework faults.
- Define errors as `thiserror` enums and handle external input with `Result`.
- Test against `MockModel` or a stub HTTP server; run live-model tests only when opted in.
- Pass tools and sandboxes through [security](references/security.md) before giving them to a model.

## Reading the references

Open only the row your task needs; paths are relative to this folder. In a tati checkout,
`docs/design.md` is the design reference, `docs/guide/` (indexed in `docs/guide/README.md`) holds
the internals guides, and `AGENTS.md` holds the repository rules.

| Reference | Read when you |
| --- | --- |
| [message-model-types](references/message-model-types.md) | `Message`, `ToolCall`, `Usage`, `TokenPrice`, `ModelError`, `ChatModel`, `ChatRequest`/`ChatResponse`, stream events |
| [model-client](references/model-client.md) | Talk to Ollama or `llama-server`: presets, chat, streaming, stub-server tests |
| [generation-options](references/generation-options.md) | Set temperature, `top_k`, thinking or token caps; a request fails with `InvalidRequest` |
| [tool](references/tool.md) | Write a tool: `Tool`, `FunctionTool`, `ToolSet`, `ToolOutput`, schemas and argument validation |
| [tool-macro](references/tool-macro.md) | Write a tool as an `async fn` with `#[tool]` (feature `macros`) |
| [agent](references/agent.md) | Build and run an agent: builder, loop, events, streaming, cancellation, `RunLimits` |
| [testing](references/testing.md) | Test without a model: `MockModel` and `Turn` |
| [router](references/router.md) | Several models behind one `ChatModel`: `Router`, `Candidate`, `Fallback`, `Classified`, `RoutingStrategy`, `RouteEvent` |
| [retry](references/retry.md) | Retry and rate-limit a model: `Retry`, `RetryPolicy`, `ConcurrencyLimit` |
| [constrained-output](references/constrained-output.md) | Submit typed output through a tool or configure checked response text |
| [prompt-tools](references/prompt-tools.md) | Tool calling for models without native tools (`ToolCallMode::PromptJson`) |
| [tool-repair](references/tool-repair.md) | Recover from malformed tool calls with `ToolRepairPolicy` |
| [context-management](references/context-management.md) | Fit a run into the context window: `ContextPolicy`, `ContextBudget` |
| [small-model-readiness](references/small-model-readiness.md) | Context sizing for Qwen3.5 4B/9B, schemas, `small_model_eval` |
| [qualification](references/qualification.md) | Pick a model or backend, decide thinking on or off, start `llama-server` |
| [extension-points](references/extension-points.md) | Wrap tools and model calls, account for middleware usage, or bundle extensions: `ToolMiddleware`, `ModelMiddleware`, `Plugin` |
| [offload](references/offload.md) | Keep big tool results out of the context: `Offload`, `OffloadStore`, `read_offloaded` |
| [background](references/background.md) | Slow tools in the background: `BackgroundPolicy`, `AgentBuilder::background`, `task_result` delivery |
| [config](references/config.md) | An agent from a JSON document: `AgentConfig`, env overrides (`TATI_MODEL`, `TATI_BASE_URL`, `TATI_MAX_ITERATIONS`), `api_key_env` |
| [skills](references/skills.md) | Feature `skills`: a directory of `SKILL.md` files as a plugin the model loads by name: `Skills`, `Skill` |
| [hooks](references/hooks.md) | Observe or deny model and tool events: `Hook`, `HookOutcome` |
| [security](references/security.md) | Decide what an agent may do before adding shell, file, web or MCP tools |
| [interrupts](references/interrupts.md) | Pause a run for approval or input and resume it |
| [sessions](references/sessions.md) | Persist conversations and recover journaled model replies, tool results and pauses |
| [memory](references/memory.md) | Remember facts across runs: `Memory`, `InMemoryStore`, `FileStore`, `RecallPolicy` |
| [embeddings](references/embeddings.md) | Turn text into vectors: `EmbeddingModel`, `OpenAiCompatEmbedder` |
| [agent-as-tool](references/agent-as-tool.md) | Expose an agent as a tool of another agent (`Agent::as_tool`) |
| [delegation](references/delegation.md) | One `delegate` tool over a roster of specialist agents, with a budget |
| [workflow](references/workflow.md) | Run typed agents or workflows, resume with checkpoint stores, and use validated edges and branches |
| [review](references/review.md) | Pause a workflow step for typed answers or bound deterministic generation and review |
| [handoff](references/handoff.md) | Bounded agent handoffs, history transfer, and text or typed results (feature `orchestration`) |
| [plan](references/plan.md) | Bounded proposals, resumable workers, fan-out joins, synthesis, and content-free lifecycle events (feature `orchestration`) |
| [direct-calls](references/direct-calls.md) | Run a tool from your code with the same checks (`Agent::call_tool`) |
| [deferred-loading](references/deferred-loading.md) | Many tools: list names first, load schemas on demand |
| [sandbox](references/sandbox.md) | Run programs and keep files for shell and file tools (feature `tools`) |
| [ready-made-tools](references/ready-made-tools.md) | `read`, `write`, `edit`, `shell`, `python_repl`, `bash` (feature `tools`) |
| [agent-tools](references/agent-tools.md) | `sleep`, `stop`, `handoff_to_user`, `notebook`, `SubagentTool`, `mcp_router` (feature `tools`) |
| [web-tools](references/web-tools.md) | `web_fetch` and `http_request` (feature `web`) |
| [mcp](references/mcp.md) | Use MCP servers: `McpClient`, `mcp.json` (feature `mcp`) |
| [evaluation](references/evaluation.md) | Import, split, save and run datasets and eval sets, use pluggable snapshot storage, run scripted conversations, compare, pairwise judge and re-evaluate saved evidence, benchmark registered variants; run registered suites in the UI (`eval`, optional `eval-sqlite` and `eval-ui`) |
| [observability](references/observability.md) | Time model calls, summarize runs, emit `tracing` spans (feature `tracing`) |

## Maintenance

- A new module adds `references/<topic>.md` and a row here, in the same change as the code, its
  `docs/guide/` page and `docs/design.md`.
- A reference holds operational guidance: when to use the topic, a contents list, the public API
  and short examples. Link to it from other topics instead of repeating it.
- Keep everything inside this folder, with no absolute or machine-specific paths.
