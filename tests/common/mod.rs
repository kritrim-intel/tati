//! Shared local stub for an OpenAI-compatible HTTP server.
//!
//! `StubServer::start(replies)` binds `127.0.0.1:0` and answers each incoming request with
//! the next queued [`StubReply`], in order; once the queue is empty it answers 500. Every
//! request is recorded and available through [`StubServer::requests`].
//!
//! ```ignore
//! let stub = StubServer::start(vec![StubReply::json(json!({ /* chat completion */ }))]).await;
//! let client = OpenAiCompatClient::builder(&stub.base_url(), "m").build()?;
//! // ... drive the client or an agent ...
//! assert_eq!(stub.requests()[0].body["model"], "m");
//! ```
//!
//! Each integration-test file that uses it declares `mod common;` and may not use every
//! item, hence the `dead_code` allowance (an `expect` is fulfilled on some Rust versions and
//! not on others).
#![allow(
    dead_code,
    reason = "shared by several test files, each using a subset"
)]

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{Value, json};
use tati::{
    error::ModelError,
    model::{
        ChatModel, GenerationOptions, LlamaServerBuilder, LlamaServerClient, OllamaBuilder,
        OllamaClient, OpenAiCompatBuilder, OpenAiCompatClient,
    },
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

/// Live backends run in sequential phases, never together (GPU contention).
/// Call after the calling test's own skip check, with its model variable:
/// panics when the other backend is also configured.
pub fn assert_only_live_backend(model_var: &str) {
    let other_var = match model_var {
        "TATI_LIVE_OLLAMA_MODEL" => "TATI_LIVE_LLAMA_SERVER_MODEL",
        _ => "TATI_LIVE_OLLAMA_MODEL",
    };
    assert!(
        !std::env::var(other_var).is_ok_and(|v| !v.is_empty()),
        "set only one of {model_var} and {other_var} at a time; run backend phases sequentially"
    );
}

/// The builder of a live test's client: each server has its own client type.
pub enum LiveBuilder {
    Compat(OpenAiCompatBuilder),
    LlamaServer(LlamaServerBuilder),
    Ollama(OllamaBuilder),
}

macro_rules! each {
    ($self:ident, $builder:ident => $call:expr) => {
        match $self {
            LiveBuilder::Compat($builder) => LiveBuilder::Compat($call),
            LiveBuilder::LlamaServer($builder) => LiveBuilder::LlamaServer($call),
            LiveBuilder::Ollama($builder) => LiveBuilder::Ollama($call),
        }
    };
}

impl LiveBuilder {
    pub fn base_url(self, url: String) -> Self {
        each!(self, b => b.base_url(url))
    }

    pub fn timeout(self, timeout: Duration) -> Self {
        each!(self, b => b.timeout(timeout))
    }

    pub fn default_options(self, options: GenerationOptions) -> Self {
        each!(self, b => b.default_options(options))
    }

    pub fn build(self) -> Result<Arc<dyn ChatModel>, ModelError> {
        Ok(match self {
            Self::Compat(b) => Arc::new(b.build()?),
            Self::LlamaServer(b) => Arc::new(b.build()?),
            Self::Ollama(b) => Arc::new(b.build()?),
        })
    }
}

/// The Ollama client of a live test: the OpenAI-compatible address, or Ollama's own API when
/// `TATI_LIVE_OLLAMA_API=native`, with the window from `TATI_CTX` (default 8192).
/// `TATI_LIVE_OLLAMA_URL` then has no `/v1`.
pub fn live_ollama(model: &str) -> LiveBuilder {
    if std::env::var("TATI_LIVE_OLLAMA_API").as_deref() != Ok("native") {
        return LiveBuilder::Compat(OpenAiCompatClient::ollama_openai(model));
    }
    let window = std::env::var("TATI_CTX").map_or(8_192, |v| v.parse().expect("TATI_CTX"));
    LiveBuilder::Ollama(OllamaClient::builder(model).context_size(window))
}

/// The `llama-server` client of a live test.
pub fn live_llama_server(model: &str) -> LiveBuilder {
    LiveBuilder::LlamaServer(LlamaServerClient::builder(model))
}

/// A request the stub received.
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    /// HTTP method, for example `POST`.
    pub method: String,
    /// Request path, for example `/v1/chat/completions`.
    pub path: String,
    /// Header names lowercased.
    pub headers: HashMap<String, String>,
    /// Body parsed as JSON (`Value::Null` when empty or not JSON).
    pub body: Value,
}

/// What the stub sends back for one request.
#[derive(Debug, Clone)]
pub enum StubReply {
    /// A complete response with a body, sent with a content length.
    Body {
        status: u16,
        headers: Vec<(String, String)>,
        body: String,
    },
    /// A `text/event-stream` response written as the given raw packets, flushed one by one
    /// with `gap` between them so the client sees each as a separate read.
    Sse {
        packets: Vec<Vec<u8>>,
        gap: Duration,
    },
    /// Accept the request, then wait `delay` before replying with `then`.
    Delayed {
        delay: Duration,
        then: Box<StubReply>,
    },
}

impl StubReply {
    /// 200 with a JSON body.
    pub fn json(body: Value) -> Self {
        Self::status(200, body)
    }

    /// An arbitrary status with a JSON body.
    pub fn status(status: u16, body: Value) -> Self {
        StubReply::Body {
            status,
            headers: vec![("content-type".into(), "application/json".into())],
            body: body.to_string(),
        }
    }

    /// An arbitrary status with a plain text body.
    pub fn text(status: u16, body: &str) -> Self {
        StubReply::Body {
            status,
            headers: vec![("content-type".into(), "text/plain".into())],
            body: body.to_owned(),
        }
    }

    /// Add a response header (only for `Body` replies).
    pub fn with_header(mut self, name: &str, value: &str) -> Self {
        if let StubReply::Body { headers, .. } = &mut self {
            headers.push((name.to_owned(), value.to_owned()));
        }
        self
    }

    /// An SSE reply with one `data:` event per JSON value, then `data: [DONE]`.
    pub fn sse(events: Vec<Value>) -> Self {
        let mut packets: Vec<Vec<u8>> = events
            .iter()
            .map(|e| format!("data: {e}\n\n").into_bytes())
            .collect();
        packets.push(b"data: [DONE]\n\n".to_vec());
        StubReply::Sse {
            packets,
            gap: Duration::from_millis(5),
        }
    }

    /// An SSE reply from raw packets, to test lines split across network reads.
    pub fn sse_raw(packets: Vec<Vec<u8>>) -> Self {
        StubReply::Sse {
            packets,
            gap: Duration::from_millis(15),
        }
    }

    /// An SSE reply that sends `packets`, then stalls for `stall` before ending, to test
    /// cancellation while the server is silent.
    pub fn sse_stalled(packets: Vec<Vec<u8>>, stall: Duration) -> Self {
        StubReply::Sse {
            packets,
            gap: stall,
        }
    }

    /// Wait before replying.
    pub fn delayed(self, delay: Duration) -> Self {
        StubReply::Delayed {
            delay,
            then: Box::new(self),
        }
    }
}

/// A running stub server. Dropping it stops the accept loop.
pub struct StubServer {
    addr: std::net::SocketAddr,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    disconnects: Arc<AtomicUsize>,
    task: JoinHandle<()>,
}

impl StubServer {
    /// Bind a free local port and serve `replies` in order.
    pub async fn start(replies: Vec<StubReply>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind stub");
        let addr = listener.local_addr().expect("stub addr");
        let queue = Arc::new(Mutex::new(VecDeque::from(replies)));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let disconnects = Arc::new(AtomicUsize::new(0));
        let gone = disconnects.clone();
        let task = tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    return;
                };
                let queue = queue.clone();
                let recorded = recorded.clone();
                let gone = gone.clone();
                tokio::spawn(async move {
                    let mut socket = socket;
                    let Some(request) = read_request(&mut socket).await else {
                        return;
                    };
                    recorded.lock().expect("lock").push(request);
                    let reply = queue.lock().expect("lock").pop_front();
                    let reply = reply.unwrap_or_else(|| {
                        StubReply::status(500, json!({"error": {"message": "stub exhausted"}}))
                    });
                    write_reply(&mut socket, reply, &gone).await;
                });
            }
        });
        StubServer {
            addr,
            requests,
            disconnects,
            task,
        }
    }

    /// `http://127.0.0.1:<port>/v1`, the value to pass as the client's base URL.
    pub fn base_url(&self) -> String {
        format!("http://{}/v1", self.addr)
    }

    /// How many connections the client closed while the stub was still waiting or
    /// streaming, that is, requests the client cancelled.
    pub fn disconnects(&self) -> usize {
        self.disconnects.load(Ordering::SeqCst)
    }

    /// Every request received so far, oldest first.
    pub fn requests(&self) -> Vec<RecordedRequest> {
        self.requests.lock().expect("lock").clone()
    }
}

impl Drop for StubServer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

/// A chat completion body with one assistant text choice, for building replies.
pub fn completion(model: &str, content: &str, finish_reason: &str, usage: (u64, u64)) -> Value {
    json!({
        "id": "chatcmpl-stub",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": finish_reason,
        }],
        "usage": {
            "prompt_tokens": usage.0,
            "completion_tokens": usage.1,
            "total_tokens": usage.0 + usage.1,
        },
    })
}

/// A streamed chunk (`chat.completion.chunk`) with one delta and an optional finish reason.
pub fn chunk(model: &str, delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": "chatcmpl-stub",
        "object": "chat.completion.chunk",
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

async fn read_request(socket: &mut TcpStream) -> Option<RecordedRequest> {
    let mut buf = Vec::new();
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            break pos;
        }
        let n = socket.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next()?.split_whitespace();
    let method = first.next()?.to_owned();
    let path = first.next()?.to_owned();
    let headers: HashMap<String, String> = lines
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.trim().to_lowercase(), v.trim().to_owned()))
        .collect();
    let length: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let body_start = header_end + 4;
    while buf.len() < body_start + length {
        let n = socket.read(&mut tmp).await.ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = serde_json::from_slice(&buf[body_start..body_start + length]).unwrap_or(Value::Null);
    Some(RecordedRequest {
        method,
        path,
        headers,
        body,
    })
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Sleep for `dur`, but return `false` early if the client closes the connection.
async fn sleep_unless_closed(socket: &mut TcpStream, dur: Duration, gone: &AtomicUsize) -> bool {
    let mut tmp = [0u8; 64];
    tokio::select! {
        () = tokio::time::sleep(dur) => true,
        read = socket.read(&mut tmp) => {
            if matches!(read, Ok(0) | Err(_)) {
                gone.fetch_add(1, Ordering::SeqCst);
                false
            } else {
                true
            }
        }
    }
}

async fn write_reply(socket: &mut TcpStream, reply: StubReply, gone: &AtomicUsize) {
    let mut reply = reply;
    while let StubReply::Delayed { delay, then } = reply {
        if !sleep_unless_closed(socket, delay, gone).await {
            return;
        }
        reply = *then;
    }
    match reply {
        StubReply::Body {
            status,
            headers,
            body,
        } => {
            let mut head = format!(
                "HTTP/1.1 {status} Stub\r\ncontent-length: {}\r\nconnection: close\r\n",
                body.len()
            );
            for (k, v) in headers {
                head.push_str(&format!("{k}: {v}\r\n"));
            }
            head.push_str("\r\n");
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.write_all(body.as_bytes()).await;
        }
        StubReply::Sse { packets, gap } => {
            let head =
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n";
            let _ = socket.write_all(head.as_bytes()).await;
            let _ = socket.flush().await;
            for packet in packets {
                if socket.write_all(&packet).await.is_err() || socket.flush().await.is_err() {
                    return;
                }
                if !sleep_unless_closed(socket, gap, gone).await {
                    return;
                }
            }
        }
        StubReply::Delayed { .. } => {}
    }
    let _ = socket.shutdown().await;
}
