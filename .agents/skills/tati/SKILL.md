---
name: tati
description: Build local-first AI agents in Rust with the tati crate, covering model clients for Ollama and llama-server, tools, agents and workflows. Use for tati API usage, agent construction and tati library development.
---

# tati

Tati (তাঁতি, "weaver") is a lightweight Rust library that weaves models, tools, agents and
workflows. It targets local inference: Ollama and llama.cpp `llama-server`, through one shared
OpenAI-compatible client.

## How to use this skill

1. Match the task to the topic directory below.
2. Read only the relevant reference files. Paths are relative to this skill directory; do not
   load every topic by default.
3. For tasks spanning modules, read the smallest set of references. Follow further links only
   when needed.
4. Check the crate's public API when versions differ. In a tati checkout, `docs/design.md` is
   the design reference, `docs/guide/` holds the internals guides (indexed in
   `docs/guide/README.md`, grouped tools, models, context, agents, multi-agent, quality) and
   `AGENTS.md` holds the repository rules.

## Core rules

- Run on tokio; every I/O call is `async`.
- Read endpoints and keys from environment variables; never hardcode them.
- Local presets: Ollama `http://localhost:11434/v1`, llama-server `http://localhost:8080/v1`;
  both are overridable.
- A failed tool call is data the model sees (`ToolOutput { is_error: true, .. }`), not a Rust
  `Err`. `Err` is for framework faults.
- Errors are `thiserror` enums; no `unwrap` on external input.
- Test against a stub HTTP server; live-model tests are opt-in.

## Topic directory

A topic gets a row and a reference file in the same change that ships its module. Until then
it is listed as planned, with no link.

| Topic | When to read it | Reference path |
| --- | --- | --- |
| message, error, model types | `Message`, `ToolCall`, `Usage`, `TokenPrice` and `Usage::cost` (cost estimates), `ModelError` and its classifier, the `ChatModel` trait, `ChatRequest`/`ChatResponse`, `FinishReason`, stream events. Status: shipped (Milestone 1, core types). | [references/message-model-types.md](references/message-model-types.md) |
| model-client | `OpenAiCompatClient`, Ollama and llama-server presets, non-streaming and streaming, the stub-server test helper. Status: shipped (Milestone 1). | [references/model-client.md](references/model-client.md) |
| tool | `Tool`, `FunctionTool` (closure tools), `ToolSet` (portable names only), `ToolOutput` (text plus JSON, image and document blocks), `ToolError`, schema derivation, normalization and argument validation. Status: shipped (Milestone 1). | [references/tool.md](references/tool.md) |
| testing | `MockModel` and `Turn`: scripted `ChatModel` that replays text, tool-call, reasoning, usage and error turns and records requests. Status: shipped (Milestone 1). | [references/testing.md](references/testing.md) |
| agent | `Agent` builder, the tool loop, `Context`, events, `run`, `run_stream`, cancellation, `stop_at_tools`, finalization, `ToolExecution` (concurrent or sequential), `RunLimits` (token caps per run). Status: shipped (Milestone 1; limits since). | [references/agent.md](references/agent.md) |
| retry | `Retry` wrapper, `RetryPolicy`, `ConcurrencyLimit`, injected `Clock` and jitter, stream-retry rules. Status: shipped (Milestone 2.1). | [references/retry.md](references/retry.md) |
| constrained-output | `OutputConstraint`, `OutputError`, `ModelCapabilities`, `AgentBuilder::output` and `output_checked`, `decode_output`, `extra` precedence. Status: shipped (Milestone 2.2). | [references/constrained-output.md](references/constrained-output.md) |
| prompt-tools | `ToolCallMode::PromptJson`: tool calling for models without native tools via a JSON envelope in the prompt; history projection, decoding, malformed outcomes. Status: shipped (Milestone 2.3). | [references/prompt-tools.md](references/prompt-tools.md) |
| tool-repair | `ToolRepairPolicy`, `ModelError::InvalidToolCall`, `AgentEvent::ToolRepair`: bounded corrective turns for malformed tool calls, whole-batch validation, zero dispatch from a rejected batch. Status: shipped (Milestone 2.4). | [references/tool-repair.md](references/tool-repair.md) |
| context-management | `ContextPolicy`, `ContextBudget`, `TokenEstimator`, `SlidingWindow`: trim each request to the context window, shorten oversized tool results, preflight error, bounded overflow recovery. Status: shipped (Milestone 2.5). | [references/context-management.md](references/context-management.md) |
| small-model-readiness | Target models Qwen3.5 4B/9B, the 32k `ContextBudget` floor and `below_floor` opt-out, bounded sized-integer output schemas, the `small_model_eval` harness. Status: shipped (Milestone 2.7). | [references/small-model-readiness.md](references/small-model-readiness.md) |
| hooks | `Hook`, `HookEvent`/`HookKind`, `HookOutcome`, `ToolDenial`, `HookError`, `RetryObserver`: ordered run/model/tool events, deny a tool call, observe retry/overflow/repair, add bounded request text. Status: shipped (Milestone 3.1). | [references/hooks.md](references/hooks.md) |
| extension-points | `ToolMiddleware`, `Next`, `Plugin`, `AgentBuilder::tool_middleware` and `plugin`: wrap tool execution, ship tools, hooks, middleware and instructions as one unit; order is hooks, approval, middleware, tool, hooks. | [references/extension-points.md](references/extension-points.md) |
| interrupts | `Approval::Always`, `ToolContext::interrupt`, `HookOutcome::Interrupt`, `Agent::resume`, `Session::answer`: pause a run for approval or input and resume it, also after a restart and from inside delegated agents. | [references/interrupts.md](references/interrupts.md) |
| sessions | `SessionStore`, `Session`, `FileSessionStore`, `SessionId`, `SessionError`: versioned snapshots saved after each run and resumed by id, atomic writes, stale-revision rejection, agent supplied again on resume. Status: shipped (Milestone 3.2). | [references/sessions.md](references/sessions.md) |
| agent-as-tool | `Agent::as_tool`, `AgentTool`, `ParentRef`, `ToolContext::report_usage`: expose an agent as a one-field `task` tool; fresh context per call (opt-in `HistoryInheritance`), capped result, failure as data, cancellation, once-counted usage, parent link in hooks, shared `ConcurrencyLimit`. Status: shipped (Milestone 3.4). | [references/agent-as-tool.md](references/agent-as-tool.md) |
| delegation | `DelegateTool`, `DelegateBudget`, `DelegateBuildError`: one `delegate` tool over a named roster of specialist agents, role enum in the schema, depth and model-turn budget per root run tree (lead turns included), reserved atomically and refunded by RAII, paired errors, inherited cancellation, lead owns the answer. Status: shipped (Milestone 3.5). | [references/delegation.md](references/delegation.md) |
| memory | `Memory`, `InMemoryStore`, `MemoryScope`, `RecallPolicy`, `AgentBuilder::recall`: scoped explicit writes, deterministic bounded recall into the request as delimited data, never in history. Status: shipped (Milestone 3.3). | [references/memory.md](references/memory.md) |
| sandbox | Feature `tools`. `Sandbox`, `LocalSandbox`, `ExecRequest`, `ExecResult`: run programs and keep files for shell and file tools; no default sandbox, no isolation on the host. | [references/sandbox.md](references/sandbox.md) |
| ready-made-tools | Feature `tools`. `read`, `write`, `edit`, `shell`, `python_repl`, `bash` and `Limits` in `tati::vended_tools`, working through a sandbox you pass in. | [references/ready-made-tools.md](references/ready-made-tools.md) |
| mcp | Feature `mcp`: `McpClient`, `McpConfig` (`mcp.json`), prefixes and filters, list-changed, progress, elicitation, prompts and resources. | [references/mcp.md](references/mcp.md) |
| tool-macro | Feature `macros`. `#[tool]` on an async fn: doc comments become descriptions, parameters the schema, `#[tool(context)]` the call context. | [references/tool-macro.md](references/tool-macro.md) |
| deferred-loading | Core. `deferred_tool`, `deferred_tools`, `load_tools`: tools listed by name until the model loads their schema; saves schema tokens with many tools. | [references/deferred-loading.md](references/deferred-loading.md) |
| web-tools | Feature `web`. `web_fetch` (page to markdown, read in windows) and `http_request`; injected `reqwest::Client` (`web_client()`), bounded size, redirects and time, private addresses refused. | [references/web-tools.md](references/web-tools.md) |
| agent-tools | Feature `tools` (`mcp_router` also `mcp`). `sleep`, `stop`, `handoff_to_user`, `notebook`, `SubagentTool` (model-chosen instructions and tools within the run-tree budget) and `mcp_router` (allowlisted MCP servers at runtime). | [references/agent-tools.md](references/agent-tools.md) |
| direct-calls | `Agent::call_tool`: your code runs a tool with no model call, through the same checks, hooks and approval, and records it in the history. | [references/direct-calls.md](references/direct-calls.md) |
| observability | `Timing`, `RunSummary`, `Logged` and `tracing` spans (feature `tracing`): how fast a call was, what a run did. Status: shipped. | [references/observability.md](references/observability.md) |
| embeddings | `EmbeddingModel`, `OpenAiCompatEmbedder`: text to vectors with Ollama or llama-server. Status: shipped. | [references/embeddings.md](references/embeddings.md) |
| config | Later milestone. | planned |
| workflow | `Step`, `function_step`, `AgentStep`, `Workflow`, `StepSchemas`, `WorkflowOutcome`: sequential JSON steps with validated handoffs, named per-step outcomes, cancellation and tagged events. Status: shipped (Milestone 3.6). | [references/workflow.md](references/workflow.md) |

## Maintenance

- Each new module adds `references/<topic>.md` and a row here, in the same change as the code,
  its `docs/guide/` page and `docs/design.md`.
- A reference holds operational guidance: when to use the topic, a contents list, the public API
  and short examples. Link to it from other topics instead of repeating it.
- Keep everything inside this folder, with no absolute or machine-specific paths, so the skill
  distributes as one unit.
