//! Seam: the MCP client starts a real program and talks to it over standard input and output.
//!
//! This file has its own `main` (`harness = false`). Run by `cargo test` it is the test; started
//! by the test with `TATI_MCP_TEST_SERVER` set, it is the server, so nothing but JSON-RPC
//! reaches the client on standard output (a test harness would print its own header there).
#![cfg(feature = "mcp")]

#[cfg(unix)]
mod mcp_server;

#[cfg(not(unix))]
fn main() {
    println!("mcp_stdio: skipped, needs a Unix host");
}

#[cfg(unix)]
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use serde_json::json;
#[cfg(unix)]
use tati::mcp::{McpClient, McpOptions, ServerConfig};
#[cfg(unix)]
use tati::message::ToolCall;
#[cfg(unix)]
use tati::tool::{ToolContext, ToolSet};

#[cfg(unix)]
fn main() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    if std::env::var_os("TATI_MCP_TEST_SERVER").is_some() {
        let state = Arc::new(Mutex::new(mcp_server::Seen::default()));
        runtime.block_on(mcp_server::serve(
            tokio::io::stdin(),
            tokio::io::stdout(),
            state,
        ));
        return;
    }
    runtime.block_on(test());
    println!("mcp_stdio: ok");
}

#[cfg(unix)]
async fn run(tools: &ToolSet, name: &str, args: serde_json::Value) -> String {
    let call = ToolCall::new("c", name, args);
    let output = tools.execute(&call, &ToolContext::default()).await;
    assert!(!output.is_error, "{name}: {output:?}");
    output.content
}

#[cfg(unix)]
async fn test() {
    let exe = std::env::current_exe().unwrap();
    let config = ServerConfig::stdio(exe.to_string_lossy())
        .setting("TATI_MCP_TEST_SERVER", "1")
        .setting("API_KEY", "${TEST_SECRET}");
    let options = McpOptions::new().environment(|name| match name {
        "TEST_SECRET" => Some("s3cret".to_owned()),
        _ => None,
    });

    let client = McpClient::connect("stdio", &config, options).await.unwrap();
    let mut tools = ToolSet::new();
    tools.add_source(&client).unwrap();

    assert_eq!(
        run(&tools, "echo", json!({"text": "over a pipe"})).await,
        "over a pipe"
    );
    assert_eq!(
        run(&tools, "env", json!({"name": "API_KEY"})).await,
        "s3cret"
    );
    assert_ne!(run(&tools, "env", json!({"name": "PATH"})).await, "<unset>");
    // Only a short list of variables passes from this process to the program.
    // Cargo sets this for a test it runs; it must not reach the program.
    assert!(
        std::env::var_os("CARGO_MANIFEST_DIR").is_some(),
        "run this test with `cargo test`"
    );
    assert_eq!(
        run(&tools, "env", json!({"name": "CARGO_MANIFEST_DIR"})).await,
        "<unset>"
    );

    let pid = run(&tools, "pid", json!({})).await;
    client.close().await;
    // `kill -0` succeeds while the process exists.
    for _ in 0..100 {
        let alive = std::process::Command::new("kill")
            .args(["-0", &pid])
            .stderr(std::process::Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        if !alive {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("the server program {pid} is still running after close");
}
