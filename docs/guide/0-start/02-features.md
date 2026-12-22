# Choosing features

The default build of tati has no optional parts and few dependencies. Turn a feature on only
when you need it.

| Feature | Turn it on to | Adds | Read |
| --- | --- | --- | --- |
| *(none)* | Build agents, tools, sessions, memory, workflows and use Ollama or llama-server | The core | everything else |
| `tls` | Call `https://` endpoints; local servers use plain http and do not need it | rustls and `aws-lc-sys` (compiles C) | [Model client](../2-models/02-model-client.md) |
| `tracing` | See runs, model calls and tool calls as `tracing` spans and events | `tracing` | [Observability](../6-quality/04-observability.md) |
| `tools` | Give a model file and shell tools, a sandbox, and agent tools (`stop`, `notebook`, `subagent`, `handoff_to_user`) | `base64`, tokio process support | [Sandbox](../1-tools/02-sandbox.md), [Ready-made tools](../1-tools/03-ready-made-tools.md), [Agent tools](../4-agents/06-agent-tools.md) |
| `mcp` | Use the tools, prompts and resources of MCP servers | `rmcp` (and `tokio-stream` with it) | [MCP](../1-tools/04-mcp.md) |
| `macros` | Write a tool as a plain `async fn` with `#[tool]` | `tati-macros` (`syn`, `quote`, `proc-macro2`) | [The `#[tool]` macro](../1-tools/06-tool-macro.md) |
| `web` | Let a model read web pages as markdown and call HTTP APIs (turns on `tools` and `tls`) | `htmd` and its HTML parser | [Web tools](../1-tools/05-web-tools.md) |
| `jsonschema` | Check tool arguments against every JSON Schema keyword, `pattern` and `format` included | `jsonschema` and its dependencies (a sizeable tree) | [Tools](../1-tools/01-tools.md#every-keyword) |

```bash
cargo add tati --features tools,mcp
```

Features add to each other without conflict, and `--all-features` builds all of them.

## What you can do without any feature

Everything in the [guide index](../README.md) that is not marked with a feature: the agent loop,
hooks, approval and pause, sessions and memory, delegation, workflows, constrained output,
embeddings, savings estimates, retry, context management and the mock model for tests.

## When a feature is off

Using a type from a feature that is not enabled is a compile error that names the missing
module. Optional parts never change what the default build does.
