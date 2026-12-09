//! The web tools: `web_fetch` (a page as markdown) and `http_request`.
//!
//! Run with `cargo run --example web_tools --features web`. With no argument it starts a tiny
//! server on this machine and reads a page from it, so no network is needed. Give an address
//! (`-- https://example.com`) to read a real page. Pass `--help` for this text.

use serde_json::json;
use tati::message::ToolCall;
use tati::tool::{ToolContext, ToolSet};
use tati::vended_tools::{WebLimits, http_request, web_client, web_fetch};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

const PAGE: &str = "<html><body><h1>Hello</h1><p>A page with a <a href=\"/more\">link</a>.</p>\
                    <script>ignored()</script></body></html>";

/// Answer every request with `PAGE`, until the program ends.
async fn serve() -> std::io::Result<String> {
    let listener = TcpListener::bind("127.0.0.1:0").await?;
    let address = format!("http://{}/", listener.local_addr()?);
    tokio::spawn(async move {
        while let Ok((mut socket, _)) = listener.accept().await {
            tokio::spawn(async move {
                let mut buffer = [0u8; 2048];
                let _ = socket.read(&mut buffer).await;
                let reply = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n{PAGE}",
                    PAGE.len()
                );
                let _ = socket.write_all(reply.as_bytes()).await;
            });
        }
    });
    Ok(address)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let argument = std::env::args().nth(1);
    if matches!(argument.as_deref(), Some("--help" | "-h")) {
        println!(
            "{}",
            include_str!("web_tools.rs")
                .lines()
                .take(5)
                .collect::<Vec<_>>()
                .join("\n")
        );
        return Ok(());
    }
    // A real address is fetched as it is. The local server needs `allow_private`, which a
    // program that lets a model choose addresses should leave off.
    let (address, limits) = match argument {
        Some(address) => (address, WebLimits::new()),
        None => (serve().await?, WebLimits::new().allow_private(true)),
    };

    // `web_client()` does not follow redirects itself: the tools do, and check every hop.
    let client = web_client();
    let mut tools = ToolSet::new();
    tools.add(web_fetch(client.clone(), limits.clone()))?;
    tools.add(http_request(client, limits))?;

    // An agent would pick these calls; here they are made directly.
    let ctx = ToolContext::default();
    for (name, args) in [
        ("web_fetch", json!({"url": address})),
        ("http_request", json!({"method": "HEAD", "url": address})),
    ] {
        let out = tools.execute(&ToolCall::new("1", name, args), &ctx).await;
        println!("--- {name}\n{}\n", out.content);
    }
    Ok(())
}
