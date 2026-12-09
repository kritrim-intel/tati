//! An agent that reads, fixes and runs a small program with the ready-made tools, in a
//! temporary directory.
//!
//! Run with `cargo run --example coding_tools --features tools`. It uses a scripted
//! `MockModel`; set `TATI_MODEL` (and optionally `TATI_URL`) to use an Ollama model, which will
//! then run commands **on your machine with no isolation**.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::{Message, ToolCall};
use tati::model::{ChatModel, OpenAiCompatClient};
#[cfg(unix)]
use tati::sandbox::{LocalSandbox, Sandbox};
use tati::testing::{MockModel, Turn};
use tati::vended_tools::{Limits, edit, read, shell};

fn scripted() -> MockModel {
    let turn = |id: &str, name: &str, args| Turn::tool_calls(vec![ToolCall::new(id, name, args)]);
    MockModel::new([
        turn("1", "read", json!({"path": "total.py"})),
        turn(
            "2",
            "edit",
            json!({"path": "total.py", "old_str": "a - b", "new_str": "a + b"}),
        ),
        turn("3", "shell", json!({"command": "python3 total.py"})),
        Turn::text("The sum was subtracting. Fixed; it prints 42."),
    ])
}

#[cfg(not(unix))]
fn main() {
    println!("this example needs a Unix host");
}

#[cfg(unix)]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!("tati-coding-{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    std::fs::write(
        dir.join("total.py"),
        "def total(a, b):\n    return a - b\n\nprint(total(17, 25))\n",
    )?;
    let model: Arc<dyn ChatModel> = match std::env::var("TATI_MODEL") {
        Ok(name) if !name.is_empty() => {
            let mut builder = OpenAiCompatClient::ollama(&name);
            if let Ok(url) = std::env::var("TATI_URL") {
                builder = builder.base_url(url);
            }
            Arc::new(builder.build()?)
        }
        _ => Arc::new(scripted()),
    };
    let sandbox: Arc<dyn Sandbox> = Arc::new(LocalSandbox::new(&dir));
    let agent = Agent::builder("coder", model)
        .instructions("You fix small programs. Use the tools; check your fix by running it.")
        .tool(read(sandbox.clone(), Limits::new()))
        .tool(edit(sandbox.clone(), Limits::new()))
        .tool(shell(sandbox, Limits::new()))
        .build()?;

    let response = agent
        .run(
            "total.py should print the sum of its two numbers. Fix it and run it.",
            Context::new(),
        )
        .await?;
    for message in &response.context.messages {
        match message {
            Message::Assistant { tool_calls, .. } => {
                for call in tool_calls {
                    println!("-> {} {}", call.name, call.arguments);
                }
            }
            Message::Tool { content, .. } => println!("<- {}", content.trim_end()),
            _ => {}
        }
    }
    println!("{}", response.text());
    println!(
        "file now:\n{}",
        std::fs::read_to_string(dir.join("total.py"))?
    );
    std::fs::remove_dir_all(&dir)?;
    Ok(())
}
