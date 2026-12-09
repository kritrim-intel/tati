# tati (তাঁতি)

*Tati* is the Bengali word for a weaver. The library weaves **models**, **tools**,
**agents** and **workflows** together into intelligent systems.

A lightweight, local-first, modular, developer-friendly AI agent library in Rust.

## Layers

```text
workflow  ->  agent  ->  tool  ->  model  ->  message
```

| Module | Purpose |
| --- | --- |
| `message` | `Message`, `ToolCall`, `Usage`, shared by every layer |
| `error` | `Error` and `ModelError` with an HTTP error classifier |
| `model` | Async `ChatModel` trait, request/response types, stream events |
| `tool` | `Tool` trait and `ToolSet` |
| `agent` | `Agent` and its builder: the tool loop, `run` and `run_stream` |
| `runtime` | `Context`, `AgentEvent`, `AgentResponse`, cancellation |
| `workflow` | `Step`, `AgentStep` and a sequential `Workflow` with validated JSON handoffs |

## Target models

Tati targets small local models: **Qwen3.5 4B and 9B** on Ollama or llama.cpp, with a
**32k minimum context window**. Context management is opt-in: the floor applies to agents that
configure a policy, and `.context_policy(ContextPolicy::default())` is the small-model setup
(`ContextBudget` refuses a smaller window). See
[small-model readiness](docs/guide/11-small-model-readiness.md) and the live baseline
`examples/small_model_eval.rs`.

## Status

Milestone 1 is in progress. Done: the core types (`message`, `error`, `ChatModel` and its
stream events), the OpenAI-compatible client (Ollama / llama.cpp, with tool choice for providers that enforce it), the tool module (typed closure tools, portable
names, JSON, image and document results, progress reports, conversation state, stop requests, near-miss tool names, tool groups and live changes, tool annotations and output schemas, concurrent or sequential execution),
`testing::MockModel`, and the agent: builder, tool loop, events, `run`, `run_stream` and
cancellation, a retry wrapper with endpoint concurrency limits, constrained output (JSON-schema
`OutputConstraint`, typed decoding, per-server `ModelCapabilities`) and a prompt tool protocol
(`ToolCallMode::PromptJson`) for models without native tool calling, and bounded tool-call
repair (`ToolRepairPolicy`), and context budgeting with overflow recovery
(`ContextPolicy`), and small-model readiness (32k floor, bounded integer schemas, eval harness), and runtime hooks
(`Hook`: ordered run, model-call and tool-call events, tool denial, changed calls and results, bounded tool retry, retry and overflow
observation; see [hooks](docs/guide/12-hooks.md)), agents as tools (`Agent::as_tool`; see
[agent as a tool](docs/guide/15-agent-as-tool.md)), bounded delegation (`DelegateTool`: one
`delegate` tool over named specialists with a depth and turn budget per run tree; see
[delegation](docs/guide/16-delegation.md)), versioned local sessions
(`Session`, `SessionStore`, `FileSessionStore`: atomic snapshots resumed by id; see
[sessions](docs/guide/13-sessions.md)), and bounded memory recall (`Memory`, `InMemoryStore`,
`AgentBuilder::recall`; see [memory](docs/guide/14-memory.md)), and sequential workflows (`Workflow`, `Step`,
`AgentStep`; see [workflow](docs/guide/17-workflow.md)). Runs can pause for approval or input and resume, also after a
restart (see [approval and interrupts](docs/guide/18-interrupts.md)). Your code can also
[call a tool itself](docs/guide/21-direct-tool-calls.md). Config comes later.

## Features

The default build has no optional parts.

| Feature | Adds |
| --- | --- |
| `jsonschema` | Tool arguments are checked against [every JSON Schema keyword](docs/guide/03-tools.md#every-keyword), `pattern` and `format` included. |
| `mcp` | An [MCP client](docs/guide/22-mcp.md): use the tools, prompts and resources of Model Context Protocol servers over stdio or streamable HTTP, configured with an `mcp.json` file. |
| `tools` | [Ready-made tools](docs/guide/20-ready-made-tools.md) for files and code (`read`, `write`, `edit`, `shell`, `python_repl`, `bash`) and the [sandbox](docs/guide/19-sandbox.md) they run through. |

## License

MIT. Free to use, modify and distribute. See [LICENSE](LICENSE).

## Develop

```bash
cargo test
cargo clippy --all-targets
```
