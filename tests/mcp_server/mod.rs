//! A small MCP server for tests, written by hand against the protocol (JSON-RPC, one message
//! per line), so the client is tested against something other than its own library.
#![allow(dead_code, reason = "each test file uses a part of it")]

use std::sync::{Arc, Mutex};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};

/// What the server saw, for assertions.
#[derive(Default)]
pub struct Seen {
    pub cancelled: bool,
    pub list_calls: usize,
    pub elicit_answers: Vec<Value>,
    /// The `tools/call` arguments by tool name.
    pub calls: Vec<(String, Value)>,
    /// Tools added at run time with `add_tool`.
    pub late: bool,
    pub environment: Vec<(String, String)>,
    /// Never answer `tools/list`.
    pub stall_list: bool,
}

pub type State = Arc<Mutex<Seen>>;

pub fn tools(state: &State) -> Vec<Value> {
    let object = |props: Value, required: Vec<&str>| json!({"type": "object", "properties": props, "required": required});
    let mut list = vec![
        json!({"name": "echo", "description": "Repeat the text.",
               "inputSchema": object(json!({"text": {"type": "string"}}), vec!["text"]),
               "annotations": {"readOnlyHint": true, "title": "Echo"}}),
        json!({"name": "add", "description": "Add two numbers.",
               "inputSchema": object(json!({"a": {"type": "number"}, "b": {"type": "number"}}), vec!["a", "b"])}),
        json!({"name": "count", "description": "Count to n, reporting progress.",
               "inputSchema": object(json!({"n": {"type": "integer"}}), vec!["n"])}),
        json!({"name": "ask", "description": "Ask the user a question.",
               "inputSchema": object(json!({}), vec![])}),
        json!({"name": "picture", "description": "A tiny picture.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "fail", "description": "Always fails.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "refuse", "description": "Answers every call with a protocol error.",
               "inputSchema": object(json!({}), vec![])}),
        json!({"name": "blank", "description": "  ", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "Echo", "description": "Differs from echo only by case.",
               "inputSchema": object(json!({}), vec![])}),
        json!({"name": "hang", "description": "Never answers.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "env", "description": "Read an environment variable.",
               "inputSchema": object(json!({"name": {"type": "string"}}), vec!["name"])}),
        json!({"name": "pid", "description": "The server's process id.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "add_tool", "description": "Add a tool and say so.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "dotted.name", "description": "Has a dot.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "dotted_name", "description": "Clashes after cleaning.", "inputSchema": object(json!({}), vec![])}),
        json!({"name": "x".repeat(70), "description": "Name too long.", "inputSchema": object(json!({}), vec![])}),
    ];
    if state.lock().unwrap().late {
        list.push(json!({"name": "late", "description": "Added later.", "inputSchema": object(json!({}), vec![])}));
    }
    list
}

fn text(t: impl Into<String>) -> Value {
    json!({"content": [{"type": "text", "text": t.into()}]})
}

fn reply(id: &Value, result: Value) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "result": result})
}

fn failure(id: &Value, code: i64, message: &str) -> Value {
    json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}})
}

/// The messages a request is answered with, last one first-in-line to be the reply.
/// `ask` and `hang` need the connection and are handled by [`serve`].
pub fn handle(state: &State, message: &Value) -> Vec<Value> {
    let (Some(method), id) = (
        message.get("method").and_then(Value::as_str),
        message.get("id"),
    ) else {
        return Vec::new();
    };
    let Some(id) = id else { return Vec::new() }; // a notification
    let params = message.get("params").cloned().unwrap_or(Value::Null);
    match method {
        "initialize" => vec![reply(
            id,
            json!({
                "protocolVersion": params.get("protocolVersion").cloned().unwrap_or(json!("2025-06-18")),
                "capabilities": {"tools": {"listChanged": true}, "prompts": {}, "resources": {}},
                "serverInfo": {"name": "test-server", "version": "1"}
            }),
        )],
        "ping" => vec![reply(id, json!({}))],
        "tools/list" => {
            state.lock().unwrap().list_calls += 1;
            vec![reply(id, json!({"tools": tools(state)}))]
        }
        "tools/call" => call(state, id, &params),
        "prompts/list" => vec![reply(
            id,
            json!({"prompts": [{"name": "greet", "description": "Greet someone.",
                     "arguments": [{"name": "who", "description": "Whom.", "required": true}]}]}),
        )],
        "prompts/get" => {
            let who = params["arguments"]["who"].as_str().unwrap_or("nobody");
            vec![reply(
                id,
                json!({"description": "A greeting", "messages": [
                    {"role": "user", "content": {"type": "text", "text": format!("Say hello to {who}.")}},
                    {"role": "assistant", "content": {"type": "text", "text": "Hello!"}}]}),
            )]
        }
        "resources/list" => vec![reply(
            id,
            json!({"resources": [{"uri": "mem://notes/1", "name": "notes", "mimeType": "text/plain",
                     "description": "Some notes"}]}),
        )],
        "resources/templates/list" => vec![reply(
            id,
            json!({"resourceTemplates": [{"uriTemplate": "mem://notes/{n}", "name": "note"}]}),
        )],
        "resources/read" => match params["uri"].as_str() {
            Some("mem://notes/1") => vec![reply(
                id,
                json!({"contents": [{"uri": "mem://notes/1", "mimeType": "text/plain", "text": "buy milk"}]}),
            )],
            _ => vec![failure(id, -32002, "no such resource")],
        },
        _ => vec![failure(id, -32601, "method not found")],
    }
}

fn call(state: &State, id: &Value, params: &Value) -> Vec<Value> {
    let name = params["name"].as_str().unwrap_or_default();
    let args = params.get("arguments").cloned().unwrap_or(Value::Null);
    state
        .lock()
        .unwrap()
        .calls
        .push((name.to_owned(), args.clone()));
    match name {
        "echo" => vec![reply(id, text(args["text"].as_str().unwrap_or_default()))],
        "add" => {
            let sum = args["a"].as_f64().unwrap_or(0.0) + args["b"].as_f64().unwrap_or(0.0);
            let mut result = text(sum.to_string());
            result["structuredContent"] = json!({"sum": sum});
            vec![reply(id, result)]
        }
        "count" => {
            let n = args["n"].as_u64().unwrap_or(0);
            let token = params["_meta"]["progressToken"].clone();
            let mut out = Vec::new();
            for step in 1..=n {
                out.push(json!({"jsonrpc": "2.0", "method": "notifications/progress",
                    "params": {"progressToken": token, "progress": step, "total": n,
                               "message": format!("step {step}")}}));
            }
            out.push(reply(id, text(format!("counted {n}"))));
            out
        }
        "picture" => vec![reply(
            id,
            json!({"content": [{"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/png"}]}),
        )],
        "fail" => {
            let mut r = text("it broke");
            r["isError"] = json!(true);
            vec![reply(id, r)]
        }
        "add_tool" => {
            state.lock().unwrap().late = true;
            vec![
                reply(id, text("added")),
                json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}),
            ]
        }
        "late" => vec![reply(id, text("late tool"))],
        "refuse" => vec![failure(id, -32602, "bad things happened")],
        "pid" => vec![reply(id, text(std::process::id().to_string()))],
        "env" => {
            let wanted = args["name"].as_str().unwrap_or_default();
            let value = std::env::var(wanted).unwrap_or_else(|_| "<unset>".to_owned());
            vec![reply(id, text(value))]
        }
        _ => vec![failure(id, -32602, &format!("unknown tool {name}"))],
    }
}

async fn send(out: &mut (impl AsyncWrite + Unpin), message: &Value) {
    let mut line = serde_json::to_vec(message).unwrap();
    line.push(b'\n');
    out.write_all(&line).await.unwrap();
    out.flush().await.unwrap();
}

/// Serve one connection until the client closes it.
pub async fn serve(
    reader: impl AsyncRead + Unpin,
    mut writer: impl AsyncWrite + Unpin,
    state: State,
) {
    let mut lines = BufReader::new(reader).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let Ok(message) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if message["method"] == "notifications/cancelled" {
            state.lock().unwrap().cancelled = true;
            continue;
        }
        let tool = message["params"]["name"].as_str().unwrap_or_default();
        if message["method"] == "tools/list" && state.lock().unwrap().stall_list {
            continue;
        }
        if message["method"] == "tools/call" && tool == "ask" {
            let id = message["id"].clone();
            send(
                &mut writer,
                &json!({"jsonrpc": "2.0", "id": "ask-1", "method": "elicitation/create",
                    "params": {"mode": "form", "message": "Which color?",
                        "requestedSchema": {"type": "object",
                            "properties": {"color": {"type": "string"}}, "required": ["color"]}}}),
            )
            .await;
            // Read until the client answers the question.
            let answer = loop {
                let Ok(Some(next)) = lines.next_line().await else {
                    return;
                };
                let Ok(next) = serde_json::from_str::<Value>(&next) else {
                    continue;
                };
                if next["id"] == "ask-1" {
                    break next;
                }
            };
            let result = answer.get("result").cloned().unwrap_or(Value::Null);
            state.lock().unwrap().elicit_answers.push(result.clone());
            send(&mut writer, &reply(&id, text(format!("answer: {result}")))).await;
            continue;
        }
        if message["method"] == "tools/call" && tool == "hang" {
            // Wait for the cancellation, and never answer.
            while let Ok(Some(next)) = lines.next_line().await {
                if next.contains("notifications/cancelled") {
                    state.lock().unwrap().cancelled = true;
                    break;
                }
            }
            continue;
        }
        for out in handle(&state, &message) {
            send(&mut writer, &out).await;
            if tool == "count" {
                // A server does its work between reports.
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            }
        }
    }
}
