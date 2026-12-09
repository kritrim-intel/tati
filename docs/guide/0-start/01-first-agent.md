# Your first agent

Tati weaves a model, tools and an agent loop. This page gets one agent running in a few
minutes, with no server and then with a local model.

## Add tati

Tati is not on crates.io yet. Depend on it from the repository, or from a checkout:

```toml
[dependencies]
tati = { git = "https://gitlab.com/kritrim-intelligence/core-libs/tati.git" }
# or, from a checkout:
# tati = { path = "../tati" }
```

It needs Rust 1.89 or newer. Optional parts are cargo features, off by default; see
[Choosing features](02-features.md).

## An agent with one tool

```rust
use std::sync::Arc;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::ToolCall;
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolContext, ToolOutput};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct AddArgs {
    a: i64,
    b: i64,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A scripted model: it asks for the tool, then answers.
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 17, "b": 25}))]),
        Turn::text("17 + 25 = 42"),
    ]));
    let add = FunctionTool::new("add", "Add two integers.", |args: AddArgs, _: ToolContext| async move {
        Ok(ToolOutput::new((args.a + args.b).to_string()))
    });
    let agent = Agent::builder("calc", model)
        .instructions("Use the tools to answer.")
        .tool(add)
        .build()?;

    println!("{}", agent.run("What is 17 + 25?", Context::new()).await?.text());
    Ok(())
}
```

The tool's argument type gives the model its parameter schema, and the arguments are checked
against it before your code runs. The agent loop calls the model, runs the tools it asks for,
and calls the model again until it answers.

Run the full version of this with `cargo run --example agent`.

## Use a real model

Replace the `MockModel` with the OpenAI-compatible client, which talks to Ollama or
llama-server:

```rust
use tati::model::OpenAiCompatClient;

let model = Arc::new(OpenAiCompatClient::ollama("qwen3.5:4b").build()?);
```

`OpenAiCompatClient::llama_server("name")` is the llama-server equivalent, and `.base_url(..)`
points at another address. Tati targets small local models (Qwen3.5 4B and 9B) with at least a
32k context window; see [Small-model readiness](../6-quality/02-small-model-readiness.md).

## Where next

| You want to | Read |
| --- | --- |
| Give the agent more tools, or tools from other programs | [Tools](../1-tools/01-tools.md), [MCP](../1-tools/04-mcp.md) |
| Understand messages and the model client | [Models](../2-models/01-core-types.md) |
| Keep a conversation between runs | [Sessions](../3-context/02-sessions.md) |
| Control what the agent may do | [Security](../security/01-overview.md), [Hooks](../4-agents/03-hooks.md) |
| Several agents, or a fixed sequence of steps | [Multi-agent](../5-multi-agent/01-agent-as-a-tool.md) |
| Test without a model | [Testing](../6-quality/01-testing-with-the-mock-model.md) |

The [guide index](../README.md) lists everything.
