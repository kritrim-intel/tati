//! Use the tools of an MCP server from an agent.
//!
//! Run with `cargo run --example mcp_client --features mcp -- mcp.json "your question"`, or
//! `-- --help`. The file is in `mcp.json` format (see docs/guide/1-tools/04-mcp.md); every server in it
//! that is not disabled is connected. Set `TATI_MODEL` (and optionally `TATI_URL`) to use an
//! Ollama model; without it a scripted model answers, so the example runs with no model.

use std::sync::Arc;

use tati::agent::{Agent, Context};
use tati::mcp::{McpClient, McpConfig, McpOptions};
use tati::model::{ChatModel, OpenAiCompatClient};
use tati::testing::{MockModel, Turn};

const HELP: &str = "usage: mcp_client <mcp.json> [question]\n\
\n\
Connects to every enabled server in the file, lists its tools, and asks the question.\n\
Values like ${NAME} in the file come from the environment.\n\
Set TATI_MODEL (and optionally TATI_URL) to use an Ollama model.";

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first().filter(|a| *a != "--help" && *a != "-h") else {
        println!("{HELP}");
        return Ok(());
    };
    let question = args
        .get(1)
        .map_or("What can you do with these tools?", String::as_str);

    let config = McpConfig::from_file(path).await?;
    let mut clients = Vec::new();
    for (name, server) in &config.servers {
        if server.disabled {
            continue;
        }
        let client = McpClient::connect(name, server, McpOptions::new()).await?;
        println!("{name}: {:?}", client);
        clients.push(client);
    }

    let model: Arc<dyn ChatModel> = match std::env::var("TATI_MODEL") {
        Ok(name) if !name.is_empty() => {
            let mut builder = OpenAiCompatClient::ollama(&name);
            if let Ok(url) = std::env::var("TATI_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        _ => Arc::new(MockModel::new([Turn::text(
            "(scripted) I can use the tools above.",
        )])),
    };
    let mut builder = Agent::builder("helper", model).instructions("Use the tools to answer.");
    for client in &clients {
        builder = builder.tools(client);
    }
    let agent = builder.build()?;
    println!("{}", agent.run(question, Context::new()).await?.text());

    for client in &clients {
        client.close().await;
    }
    Ok(())
}
