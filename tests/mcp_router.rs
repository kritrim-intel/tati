//! Seam: the `mcp_router` tool against real MCP server programs started over standard input
//! and output, through the same `ToolSet` an agent uses.
//!
//! Own `main` (`harness = false`): run by `cargo test` it is the test; started with
//! `TATI_MCP_TEST_SERVER` set it is the server.
#![cfg(all(feature = "tools", feature = "mcp"))]

#[cfg(unix)]
mod mcp_server;

#[cfg(not(unix))]
fn main() {
    println!("mcp_router: skipped, needs a Unix host");
}

#[cfg(unix)]
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
use serde_json::{Value, json};
#[cfg(unix)]
use tati::mcp::{McpConfig, McpOptions, ServerConfig};
#[cfg(unix)]
use tati::message::ToolCall;
#[cfg(unix)]
use tati::tool::{Approval, ToolContext, ToolSet};
#[cfg(unix)]
use tati::vended_tools::{McpRouter, mcp_router};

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
    println!("mcp_router: ok");
}

#[cfg(unix)]
fn allowlist() -> McpConfig {
    let exe = std::env::current_exe().unwrap();
    let server = || ServerConfig::stdio(exe.to_string_lossy()).setting("TATI_MCP_TEST_SERVER", "1");
    let mut config = McpConfig::default();
    config.servers.insert("alpha".into(), server());
    config.servers.insert("beta".into(), server());
    let mut off = server();
    off.disabled = true;
    config.servers.insert("off".into(), off);
    config
}

#[cfg(unix)]
async fn call(tools: &ToolSet, ctx: &ToolContext, args: Value) -> (String, bool) {
    let out = tools
        .execute(&ToolCall::new("c", "mcp_router", args), ctx)
        .await;
    (out.content, out.is_error)
}

#[cfg(unix)]
fn alive(pid: &str) -> bool {
    std::process::Command::new("kill")
        .args(["-0", pid])
        .stderr(std::process::Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(unix)]
async fn gone(pid: &str) -> bool {
    for _ in 0..100 {
        if !alive(pid) {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    false
}

#[cfg(unix)]
fn set(router: McpRouter) -> ToolSet {
    let mut tools = ToolSet::new();
    tools.add(router).unwrap();
    tools
}

#[cfg(unix)]
async fn test() {
    let ctx = ToolContext::default();

    // Only allowlisted, enabled servers exist for the model.
    let router = mcp_router(allowlist(), McpOptions::new()).max_connections(1);
    let schema = tati::tool::Tool::parameters(&router);
    assert_eq!(
        schema["properties"]["server"]["enum"],
        json!(["alpha", "beta"])
    );
    let tools = set(router);
    assert_eq!(
        call(&tools, &ctx, json!({"action": "list_servers"}))
            .await
            .0,
        "alpha (not connected)\nbeta (not connected)"
    );
    for bad in [
        json!({"action": "connect", "server": "evil"}),
        json!({"action": "connect", "server": "off"}),
        json!({"action": "connect", "server": "evil", "command": "rm"}),
        json!({"action": "list_tools", "server": "alpha"}),
        json!({"action": "call_tool", "server": "alpha", "tool": "echo"}),
    ] {
        assert!(call(&tools, &ctx, bad.clone()).await.1, "{bad}");
    }

    // Connect, look, call.
    let (text, error) = call(
        &tools,
        &ctx,
        json!({"action": "connect", "server": "alpha"}),
    )
    .await;
    assert!(!error && text.contains("Connected"), "{text}");
    let listed = call(
        &tools,
        &ctx,
        json!({"action": "list_tools", "server": "alpha"}),
    )
    .await
    .0;
    assert!(listed.contains("echo:"), "{listed}");
    let described = call(
        &tools,
        &ctx,
        json!({"action": "describe_tool", "server": "alpha", "tool": "echo"}),
    )
    .await
    .0;
    assert!(described.contains("\"text\""), "{described}");
    let echoed = call(
        &tools,
        &ctx,
        json!({"action": "call_tool", "server": "alpha", "tool": "echo", "arguments": {"text": "via router"}}),
    )
    .await;
    assert_eq!(echoed, ("via router".to_owned(), false));
    // A tool the server does not have, and arguments the tool refuses.
    assert!(
        call(
            &tools,
            &ctx,
            json!({"action": "call_tool", "server": "alpha", "tool": "nope"})
        )
        .await
        .1
    );
    assert!(
        call(&tools, &ctx, json!({"action": "call_tool", "server": "alpha", "tool": "echo", "arguments": {"text": 5}}))
            .await
            .1
    );

    // The connection limit holds, and disconnecting makes room and ends the program.
    let pid = call(
        &tools,
        &ctx,
        json!({"action": "call_tool", "server": "alpha", "tool": "pid"}),
    )
    .await
    .0;
    let (text, error) = call(&tools, &ctx, json!({"action": "connect", "server": "beta"})).await;
    assert!(error && text.contains("disconnect"), "{text}");
    call(
        &tools,
        &ctx,
        json!({"action": "disconnect", "server": "alpha"}),
    )
    .await;
    assert!(
        gone(&pid).await,
        "program {pid} still runs after disconnect"
    );
    assert!(
        !call(&tools, &ctx, json!({"action": "connect", "server": "beta"}))
            .await
            .1
    );

    // Dropping the router ends what it started.
    let pid = call(
        &tools,
        &ctx,
        json!({"action": "call_tool", "server": "beta", "tool": "pid"}),
    )
    .await
    .0;
    drop(tools);
    assert!(
        gone(&pid).await,
        "program {pid} still runs after the router was dropped"
    );

    approval().await;
}

#[cfg(unix)]
async fn approval() {
    let options = McpOptions::new().approval(Approval::Always);
    let tools = set(mcp_router(allowlist(), options));
    let plain = ToolContext::default();
    call(
        &tools,
        &plain,
        json!({"action": "connect", "server": "alpha"}),
    )
    .await;
    let args = json!({"action": "call_tool", "server": "alpha", "tool": "echo", "arguments": {"text": "hi"}});

    // Not answered: the call waits and runs nothing.
    assert!(call(&tools, &plain, args.clone()).await.1);
    // Approved, and refused with a reason.
    let yes = ToolContext::default().with_answer("approve_alpha_echo#0", true);
    assert_eq!(
        call(&tools, &yes, args.clone()).await,
        ("hi".to_owned(), false)
    );
    let no = ToolContext::default().with_answer(
        "approve_alpha_echo#0",
        json!({"approved": false, "reason": "no thanks"}),
    );
    let (text, error) = call(&tools, &no, args.clone()).await;
    assert!(error && text.contains("no thanks"), "{text}");

    // After a reconnect the old answer no longer counts: the question is asked again.
    for action in ["disconnect", "connect"] {
        call(&tools, &plain, json!({"action": action, "server": "alpha"})).await;
    }
    let (_, waiting) = call(&tools, &yes, args.clone()).await;
    assert!(
        waiting,
        "an answer for the old connection approved the new one"
    );
    let renewed = ToolContext::default().with_answer("approve_alpha_echo#1", true);
    assert_eq!(call(&tools, &renewed, args).await, ("hi".to_owned(), false));
}
