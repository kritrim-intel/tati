# Tati guide

How to use tati and how it works, grouped by topic. The numbered folders follow the layers of
the library: each one builds only on the folders with a lower number, so reading in order never
needs something you have not met yet. Inside a folder the guides are numbered from 01.

New here? Start with [Your first agent](0-start/01-first-agent.md).

## 0. Start

| Guide | What it covers |
| --- | --- |
| [Your first agent](0-start/01-first-agent.md) | Install, one agent with one tool, a real local model |
| [Choosing features](0-start/02-features.md) | What each cargo feature adds and when to turn it on |

## 1. Tools

Nothing here needs a model.

| Guide | What it covers | Feature |
| --- | --- | --- |
| [Tools](1-tools/01-tools.md) | The `Tool` trait, `ToolSet`, schemas, argument checks | |
| [Sandbox](1-tools/02-sandbox.md) | Where shell and file tools run | `tools` |
| [Ready-made tools](1-tools/03-ready-made-tools.md) | `read`, `write`, `edit`, `shell`, `python_repl`, `bash` | `tools` |
| [MCP](1-tools/04-mcp.md) | Use the tools, prompts and resources of MCP servers | `mcp` |
| [Web tools](1-tools/05-web-tools.md) | `web_fetch` (page as markdown) and `http_request` | `web` |
| [The `#[tool]` macro](1-tools/06-tool-macro.md) | A tool from a plain async function | `macros` |

## 2. Models

Messages and the model client; tools do not depend on them, everything below does.

| Guide | What it covers |
| --- | --- |
| [Core types](2-models/01-core-types.md) | Messages, errors, the `ChatModel` trait |
| [The OpenAI-compatible client](2-models/02-model-client.md) | Ollama and llama-server |
| [Retry and admission](2-models/03-retry.md) | Retry policy and endpoint concurrency limits |
| [Constrained output](2-models/04-constrained-output.md) | JSON-schema output and model capabilities |
| [The prompt tool protocol](2-models/05-prompt-tool-protocol.md) | Tool calling for models without it |
| [Routing and fallback](2-models/07-routing.md) | Several models behind one: fallback on errors, pick by request, capability skipping |
| [Embeddings](2-models/06-embeddings.md) | Text to vectors with a local model |

## 3. Context

What the model is shown, and what is kept between runs.

| Guide | What it covers |
| --- | --- |
| [Context management](3-context/01-context-management.md) | Budgeting and overflow recovery |
| [Sessions](3-context/02-sessions.md) | Save and resume a conversation |
| [Memory](3-context/03-memory.md) | Bounded recall of stored facts |
| [Offloading](3-context/05-offloading.md) | Keep large tool results out of the context; the model reads ranges by id |
| [Token counts](3-context/04-token-counts.md) | What usage numbers mean, a context gauge, Ollama and `llama-server` differences |

## 4. Agents

One agent: the loop that joins tools, a model and context.

| Guide | What it covers |
| --- | --- |
| [The agent loop](4-agents/01-agent-loop.md) | Builder, events, cancellation |
| [Tool-call repair](4-agents/02-tool-call-repair.md) | Bounded corrective turns for malformed calls |
| [Hooks](4-agents/03-hooks.md) | Observe and deny at run, model and tool events |
| [Approval and interrupts](4-agents/04-interrupts.md) | Pause for a human, resume after a restart |
| [Direct tool calls](4-agents/05-direct-tool-calls.md) | Your code calls a tool the model then sees |
| [Agent tools](4-agents/06-agent-tools.md) | `sleep`, `stop`, `handoff_to_user`, `notebook`, `subagent`, `mcp_router` |
| [Deferred tool loading](4-agents/07-deferred-loading.md) | Offer tools by name; the model loads a schema when it needs it |
| [Extension points](4-agents/08-extension-points.md) | Hooks, tool middleware and plugins: which to use, and the order of one tool call |
| [Skills](4-agents/09-skills.md) | Instruction files the model loads by name when it needs them (feature `skills`) |
| [Background tasks](4-agents/10-background-tasks.md) | Slow tools acknowledged at once, result delivered before a later model call |
| [Declarative configuration](4-agents/11-declarative-config.md) | An agent described by JSON, with tools and secrets supplied by code and environment |

## 5. Multi-agent

More than one agent, or a fixed sequence of steps.

| Guide | What it covers |
| --- | --- |
| [Agent as a tool](5-multi-agent/01-agent-as-a-tool.md) | Expose an agent to another |
| [Delegation](5-multi-agent/02-delegation.md) | A lead agent and a roster of specialists, with budgets |
| [Workflow](5-multi-agent/03-workflow.md) | Steps with validated hand-offs, parallel groups, branches and resumable runs |
| [Handoffs](5-multi-agent/04-handoff.md) | Route between specialists, resume between hops, and return a typed decision |
| [Typed workflows](5-multi-agent/05-typed-workflow.md) | Connect Rust types, classify outcomes and detect checkpoint schema changes |
| [Typed agents](5-multi-agent/06-typed-agent.md) | Submit Rust values through tools and call an agent as a typed workflow step |
| [Human answers and bounded review](5-multi-agent/07-human-review.md) | Pause a step, resume with typed answers, and review within round and token limits |
| [Resumable sequential plans](5-multi-agent/08-sequential-plans.md) | Validate plans, checkpoint ordered work, and bound repair and replanning |
| [Resumable fan-out and synthesis](5-multi-agent/09-fan-out.md) | Checkpoint item evidence, apply bounded join policies, and check synthesis context |
| [Orchestration quickstart](5-multi-agent/10-orchestration.md) | Run an offline restart and correlate content-free lifecycle events |

## 6. Quality

Proving it works.

| Guide | What it covers |
| --- | --- |
| [Testing with the mock model](6-quality/01-testing-with-the-mock-model.md) | Scripted turns, no server |
| [Small-model readiness](6-quality/02-small-model-readiness.md) | Context sizing and the eval harness |
| [32k qualification](6-quality/03-qualification.md) | Running models against the qualification suite |
| [Observability](6-quality/04-observability.md) | Call timing, run summary, savings estimate, `tracing` spans |

## Security

[Security overview](security/01-overview.md): what protects what, what is not a boundary, how
secrets are handled. It cuts across the layers, so it has no number.

## Related

- Design record (`docs/design.md` in the repository): decisions, dependencies and rationale.
- [Examples](../../examples): a runnable program for each topic.
- Roadmap (`docs/roadmap/` in the repository): milestone plans.

Evaluation suites are described in [Evaluating an agent](6-quality/05-evaluation.md).
