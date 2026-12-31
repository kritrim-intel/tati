# TaTi (তাঁতি)

<p align="center">
  <img src="assets/tati-logo.png" alt="TaTi logo" width="400">
</p>

TaTi (তাঁতি, Bengali for “weaver”) is a lightweight, local-first Rust library for
building your own agent harness around local LLMs. It brings together model
streaming, tool execution, memory, and context management, and runs with Ollama
or llama.cpp. TaTi also powers the Kritrim OS agent harness.

## Build a local agent

This example connects to a running Ollama server with Qwen3.5 4B. Set the server's
context window to 8,192 tokens to match the agent's context policy.

```rust
use std::sync::Arc;
use tati::{
    agent::{Agent, Context, ContextBudget, ContextPolicy, RunLimits},
    model::OllamaClient,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(OllamaClient::builder("qwen3.5:4b").context_size(8_192).build()?);
    let agent = Agent::builder("notes", model)
        .instructions("Summarize notes in one sentence and preserve deadlines.")
        .context_policy(ContextPolicy::new(
            ContextBudget::new(8_192, 1_024).with_protocol_overhead(256),
        ))
        .limits(RunLimits::default().output_tokens(512))
        .build()?;

    let reply = agent
        .run("Send the draft on Tuesday. Review it with Priya first.", Context::new())
        .await?;
    println!("{}", reply.text());
    Ok(())
}
```

The context policy reserves room for the reply and model protocol. The output
limit budgets generation across model calls in a run. See the [run limits guide](docs/guide/4-agents/01-agent-loop.md#token-limits)
for how enforcement works when a provider reports usage.

From a checkout, try these examples without a model server. Leave `TATI_MODEL` unset for the first command:

```sh
cargo run --example agent
cargo run --example run_limits
cargo run --features eval --example support_eval
```

The [agent example](examples/agent.rs) registers an addition tool and streams
tool calls and results. Set `TATI_MODEL=qwen3.5:4b` to run it against Ollama.
The [run limits example](examples/run_limits.rs) shows the token limit stopping
a repeated tool loop. The [support evaluation](examples/support_eval.rs) checks
tool input and output and compares two versions of an agent on the same dataset.

### See a regression in the trace

The support agent looks up order B200 and receives `processing`. The baseline
still tells the customer it shipped. The candidate reports the tool result
correctly. The same two orders run twice against each agent:

```text
Overall: 2/4 -> 4/4 (Some(Improved))
  processing order: 0/2 -> 2/2 (Some(Improved))
```

For runs you retain, open the [evaluation UI](docs/guide/6-quality/05-evaluation.md#browse-saved-snapshots)
to inspect the answer, tool arguments, tool result and token usage for each case.

## Target models

TaTi is designed for small local language models, such as **Qwen3.5 4B and 9B** running
on Ollama or llama.cpp, where context windows are limited and must be managed carefully.
Context management is opt-in. The default policy uses a 32k window; configure
`ContextPolicy::new(ContextBudget::new(8_192, 1_024).with_protocol_overhead(256))` for an 8k server window, or
choose another window and reply reserve. Match the server configuration and allow room for
tool schemas and template overhead. Estimates are approximate. See
[small-model readiness](docs/guide/6-quality/02-small-model-readiness.md) and the
[qualification guide](docs/guide/6-quality/03-qualification.md) for the baseline and the
optional harder multi-step, delegation and long-context screening cases.

Provider integrations can preserve opaque reasoning tagged to its provider and model; replay
is limited to that origin. See the [model client guide](docs/guide/2-models/02-model-client.md).

## Status

TaTi is available on crates.io as [`tati`](https://crates.io/crates/tati). The repository includes core types, the OpenAI-compatible client for Ollama and
llama.cpp, tools, the agent loop, retry, constrained output, context management, hooks,
approval and resume, sessions, memory (in RAM or in a file), agents as tools, delegation, [typed agents](docs/guide/5-multi-agent/06-typed-agent.md), [typed workflows](docs/guide/5-multi-agent/05-typed-workflow.md) with
resumable checkpoints, [typed human answers](docs/guide/5-multi-agent/07-human-review.md),
optional workflow time and token limits, and optional
sandboxed tools and an MCP client. An agent can also be described by a [JSON document](docs/guide/4-agents/11-declarative-config.md), with tools and secrets supplied by code and environment. The guides cover each topic.

## Documentation

Start with the [guide index](docs/guide/README.md): [your first agent](docs/guide/0-start/01-first-agent.md),
then topics grouped by layer (tools, models, context, agents, multi-agent, quality) and a
[security overview](docs/guide/security/01-overview.md). `docs/design.md` in the repository
records the decisions and dependencies; `examples/` has a runnable program per topic.

For current priorities and open work, see the [development roadmap](docs/roadmap/status.md).

## Features

The default build has no optional parts.

| Feature | Adds |
| --- | --- |
| `tls` | `https://` endpoints, for model and embedding servers, remote MCP servers and trace export. Local Ollama and llama-server use plain http and do not need it. It pulls in rustls and `aws-lc-sys`, which compiles C. |
| `eval` | [Import labeled records](examples/eval_import.rs), split and run evaluation datasets repeatedly, evaluate scripted conversations, store and compare snapshots, judge saved answers side by side, benchmark named variants, and re-evaluate saved trajectories; token checks account for calls through model middleware and report incomplete usage. |
| `eval-ui` | Serve an embedded evaluation UI on localhost for browsing and comparing snapshots or running registered suites. |
| `eval-sqlite` | Store datasets, named eval sets, and evaluation snapshots in SQLite. Also enables `eval`. |
| `orchestration` | [Offline orchestration quickstart](docs/guide/5-multi-agent/10-orchestration.md), [agent handoffs](docs/guide/5-multi-agent/04-handoff.md) with bounded routing, resumable hops, verbatim forwarding, optional typed submissions, [bounded review](docs/guide/5-multi-agent/07-human-review.md), [resumable sequential planning](docs/guide/5-multi-agent/08-sequential-plans.md), and [fan-out with synthesis](docs/guide/5-multi-agent/09-fan-out.md). |
| `tracing` | Runs, model calls, tool calls and recall are reported as [`tracing` spans and events](docs/guide/6-quality/04-observability.md), without content. |
| `otel` | [Export traces to Jaeger or any OTLP backend](docs/guide/6-quality/04-observability.md#export-to-jaeger-or-another-otlp-backend): set `TATI_ENABLE_OTEL=true`, no telemetry code. Implies `tracing`; no content is exported. |
| `jsonschema` | Tool arguments are checked against [every JSON Schema keyword](docs/guide/1-tools/01-tools.md#every-keyword), `pattern` and `format` included. |
| `mcp` | An [MCP client](docs/guide/1-tools/04-mcp.md): use the tools, prompts and resources of Model Context Protocol servers over stdio or streamable HTTP, configured with an `mcp.json` file. |
| `skills` | [Skills](docs/guide/4-agents/09-skills.md): a directory of `SKILL.md` instruction files as a plugin; the prompt lists names and descriptions and the model loads a body by name. |
| `macros` | The [`#[tool]` macro](docs/guide/1-tools/06-tool-macro.md): a tool from a plain `async fn`, with doc comments as descriptions and readable compile errors. Lives in the `tati-macros` crate of this workspace. |
| *(core)* | [Deferred tool loading](docs/guide/4-agents/07-deferred-loading.md): list tools by name and let the model load a schema when it needs it, saving most of the schema tokens when many tools are offered. |
| *(core)* | [Savings estimate](docs/guide/6-quality/04-observability.md#savings-estimate): `Usage::cost` prices a run's tokens at a hosted model's `TokenPrice`, so you can see what running locally saves. |
| `web` | Implies `tools` and `tls`. [Web tools](docs/guide/1-tools/05-web-tools.md): `web_fetch` reads a page as markdown, `http_request` calls an API; redirects, size and time are bounded and private addresses are refused. |
| `tools` | [Ready-made tools](docs/guide/1-tools/03-ready-made-tools.md) for files and code (`read`, `write`, `edit`, `shell`, `python_repl`, `bash`) and the [sandbox](docs/guide/1-tools/02-sandbox.md) they run through, plus [agent tools](docs/guide/4-agents/06-agent-tools.md) (`sleep`, `stop`, `handoff_to_user`, `notebook`, `subagent`, and `mcp_router` with `mcp`). |

## License

MIT. Free to use, modify and distribute. See [LICENSE](LICENSE).

## Develop

```bash
cargo test --workspace
cargo clippy --workspace --all-targets
```
