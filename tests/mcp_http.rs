//! Seam: the MCP client over streamable HTTP, against a small server written for the test.
#![cfg(feature = "mcp")]

mod mcp_server;

use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tati::mcp::{McpClient, McpOptions, ServerConfig};
use tati::message::ToolCall;
use tati::tool::{ToolContext, ToolSet};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

type Headers = Arc<Mutex<Vec<Vec<(String, String)>>>>;

async fn answer(mut stream: TcpStream, state: mcp_server::State, seen: Headers) {
    let mut reader = BufReader::new(&mut stream);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).await.unwrap_or(0) == 0 {
        return;
    }
    let mut headers = Vec::new();
    let mut length = 0;
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        let line = line.trim_end().to_owned();
        if line.is_empty() {
            break;
        }
        if let Some((k, v)) = line.split_once(':') {
            let (k, v) = (k.trim().to_ascii_lowercase(), v.trim().to_owned());
            if k == "content-length" {
                length = v.parse().unwrap();
            }
            headers.push((k, v));
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).await.unwrap();
    let method = request_line
        .split(' ')
        .next()
        .unwrap_or_default()
        .to_owned();
    let (status, content_type, payload) = if method == "POST" {
        seen.lock().unwrap().push(headers);
        let message: Value = serde_json::from_slice(&body).unwrap();
        // The answer to a request is the last message the server would send for it.
        match mcp_server::handle(&state, &message).pop() {
            Some(reply) => ("200 OK", "application/json", reply.to_string()),
            None => ("202 Accepted", "text/plain", String::new()),
        }
    } else if method == "DELETE" {
        ("200 OK", "text/plain", String::new())
    } else {
        ("405 Method Not Allowed", "text/plain", String::new())
    };
    let response = format!(
        "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\nmcp-session-id: s1\r\n\
         content-length: {}\r\nconnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(response.as_bytes()).await;
    let _ = stream.shutdown().await;
}

async fn server() -> (String, Headers) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    let state = Arc::new(Mutex::new(mcp_server::Seen::default()));
    let seen: Headers = Arc::default();
    let log = seen.clone();
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            tokio::spawn(answer(stream, state.clone(), log.clone()));
        }
    });
    (url, seen)
}

#[tokio::test]
async fn tools_are_listed_and_called_over_http_with_headers_from_the_environment() {
    let (url, seen) = server().await;
    let config = ServerConfig::http(url)
        .setting("Authorization", "Bearer ${TEST_TOKEN}")
        .setting("X-Team", "red");
    let options =
        McpOptions::new().environment(|name| (name == "TEST_TOKEN").then(|| "tok-1".to_owned()));

    let client = McpClient::connect("web", &config, options).await.unwrap();
    let mut tools = ToolSet::new();
    tools.add_source(&client).unwrap();
    let call = ToolCall::new("c", "echo", json!({"text": "over http"}));
    let out = tools.execute(&call, &ToolContext::default()).await;

    assert_eq!((out.content.as_str(), out.is_error), ("over http", false));
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty());
    for headers in seen.iter() {
        let get = |k: &str| {
            headers
                .iter()
                .find(|(n, _)| n == k)
                .map(|(_, v)| v.as_str())
        };
        assert_eq!(get("authorization"), Some("Bearer tok-1"), "{headers:?}");
        assert_eq!(get("x-team"), Some("red"), "{headers:?}");
    }
}

#[tokio::test]
async fn an_address_that_nobody_serves_is_a_connect_error() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}/mcp", listener.local_addr().unwrap());
    drop(listener);

    let err = McpClient::connect("gone", &ServerConfig::http(url), McpOptions::new())
        .await
        .unwrap_err();

    assert!(
        matches!(err, tati::mcp::McpError::Connect { .. }),
        "{err:?}"
    );
}
