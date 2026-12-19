//! `OpenAiCompatClient`: one client for every OpenAI-compatible server (Ollama,
//! `llama-server`, hosted APIs). Presets only set the default base URL.

use std::fmt;
use std::future::poll_fn;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use reqwest::header::RETRY_AFTER;
use serde_json::Value;

use super::ChatModel;
use super::capabilities::ModelCapabilities;
use super::dialect::{Dialect, GenericDialect, LlamaServerDialect, OllamaDialect};
use super::openai_wire::{
    ChunkTranslator, SseDecoder, opaque_reasoning_survives_projection, parse_response,
    parse_server_timing, request_body,
};
use super::prompt_tools;
use super::stream::{
    BlockDelta, BlockStart, ChannelStream, ChatStream, EventSender, StreamAccumulator, StreamEvent,
    response_to_events,
};
use super::types::{ChatRequest, ChatResponse, GenerationOptions, Timing};
use crate::error::ModelError;
use crate::message::Usage;

/// Default base URL of a local Ollama server.
pub const OLLAMA_URL: &str = "http://localhost:11434/v1";
/// Default base URL of a local `llama-server` (llama.cpp).
pub const LLAMA_SERVER_URL: &str = "http://localhost:8080/v1";

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
const STREAM_BUFFER: usize = 64;

/// How tool specs reach the model. Choose it per model: it is a property of the model's
/// chat template, not of the server.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolCallMode {
    /// Send tools in the OpenAI `tools` field and read native `tool_calls`.
    #[default]
    Native,
    /// For models without native tool calling: describe the tools in the system prompt,
    /// ask for a small text-or-call JSON envelope, and decode it into canonical
    /// [`ToolCall`](crate::message::ToolCall)s. Prior calls and results are sent as
    /// ordinary messages. Streaming buffers the reply until the envelope is complete.
    PromptJson,
}

/// Builds an [`OpenAiCompatClient`].
#[derive(Clone)]
pub struct OpenAiCompatBuilder {
    base_url: String,
    model: String,
    api_key: Option<String>,
    api_key_env: Option<String>,
    timeout: Duration,
    http: Option<reqwest::Client>,
    tool_call_mode: ToolCallMode,
    stream_usage: bool,
    capabilities: ModelCapabilities,
    dialect: Arc<dyn Dialect>,
    defaults: GenerationOptions,
}

impl OpenAiCompatBuilder {
    fn new(base_url: &str, model: &str) -> Self {
        Self {
            base_url: base_url.to_owned(),
            model: model.to_owned(),
            api_key: None,
            api_key_env: None,
            timeout: DEFAULT_TIMEOUT,
            http: None,
            tool_call_mode: ToolCallMode::default(),
            stream_usage: true,
            capabilities: ModelCapabilities::default(),
            dialect: Arc::new(GenericDialect),
            defaults: GenerationOptions::default(),
        }
    }

    /// Override the base URL (everything before `/chat/completions`).
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Send `Authorization: Bearer <key>`. Local servers need no key.
    pub fn api_key(mut self, key: impl Into<String>) -> Self {
        self.api_key = Some(key.into());
        self
    }

    /// Read the API key from this environment variable when `build` runs. An unset or
    /// empty variable means no key. An explicit [`api_key`](Self::api_key) wins.
    pub fn api_key_env(mut self, var: impl Into<String>) -> Self {
        self.api_key_env = Some(var.into());
        self
    }

    /// Time limit for a non-streaming call, for response headers, and for the gap between
    /// two chunks of a stream. Default 300 seconds (a cold local model can load slowly).
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Use your own `reqwest::Client` (proxies, TLS, pooling).
    pub fn http_client(mut self, client: reqwest::Client) -> Self {
        self.http = Some(client);
        self
    }

    /// Choose how tools are sent (default [`ToolCallMode::Native`]).
    pub fn tool_call_mode(mut self, mode: ToolCallMode) -> Self {
        self.tool_call_mode = mode;
        self
    }

    /// Whether streaming requests send `stream_options.include_usage` (default `true`) so
    /// the server reports token usage. Turn it off for a server that rejects the field;
    /// usage is then zero unless the server sends it anyway.
    pub fn stream_usage(mut self, enabled: bool) -> Self {
        self.stream_usage = enabled;
        self
    }

    /// Declare what this server supports. A request that needs more (a JSON-schema
    /// constraint on a server declared without it) fails with `ModelError::InvalidRequest`
    /// before any network call. Default: [`ModelCapabilities::default`].
    pub fn capabilities(mut self, capabilities: ModelCapabilities) -> Self {
        self.capabilities = capabilities;
        self
    }

    /// Default sampling and thinking options for every request. A field set on a request's
    /// own options wins; unset fields use these. Default: none (server defaults).
    pub fn default_options(mut self, options: GenerationOptions) -> Self {
        self.defaults = options;
        self
    }

    /// Choose how provider-specific fields such as thinking are spelled. The Ollama and
    /// llama-server presets set this; default [`GenericDialect`]. Pass your own
    /// [`Dialect`] for another compatible provider.
    pub fn dialect(mut self, dialect: impl Dialect + 'static) -> Self {
        self.dialect = Arc::new(dialect);
        self
    }

    /// Validate and build the client.
    pub fn build(self) -> Result<OpenAiCompatClient, ModelError> {
        if self.base_url.trim().is_empty() {
            return Err(ModelError::InvalidRequest("base URL is empty".into()));
        }
        if self.model.trim().is_empty() {
            return Err(ModelError::InvalidRequest("model name is empty".into()));
        }
        let api_key = self.api_key.or_else(|| {
            let var = self.api_key_env?;
            std::env::var(var).ok().filter(|k| !k.is_empty())
        });
        let http = match self.http {
            Some(client) => client,
            None => reqwest::Client::builder()
                .build()
                .map_err(|e| ModelError::Transport(format!("cannot build HTTP client: {e}")))?,
        };
        Ok(OpenAiCompatClient {
            http,
            base_url: self.base_url.trim_end_matches('/').to_owned(),
            model: self.model,
            api_key,
            timeout: self.timeout,
            tool_call_mode: self.tool_call_mode,
            stream_usage: self.stream_usage,
            capabilities: self.capabilities,
            dialect: self.dialect,
            defaults: self.defaults,
        })
    }
}

/// A [`ChatModel`] for any OpenAI-compatible `/chat/completions` server.
#[derive(Clone)]
pub struct OpenAiCompatClient {
    http: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    timeout: Duration,
    tool_call_mode: ToolCallMode,
    stream_usage: bool,
    capabilities: ModelCapabilities,
    dialect: Arc<dyn Dialect>,
    defaults: GenerationOptions,
}

impl fmt::Debug for OpenAiCompatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatClient")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .finish_non_exhaustive()
    }
}

impl OpenAiCompatClient {
    /// A builder for any server at `base_url`.
    pub fn builder(base_url: &str, model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(base_url, model)
    }

    /// Preset for Ollama at [`OLLAMA_URL`].
    pub fn ollama(model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(OLLAMA_URL, model).dialect(OllamaDialect)
    }

    /// Preset for `llama-server` at [`LLAMA_SERVER_URL`].
    pub fn llama_server(model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(LLAMA_SERVER_URL, model).dialect(LlamaServerDialect)
    }

    /// The base URL requests go to, without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The model name sent in every request.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// The capabilities declared for this server.
    pub fn capabilities(&self) -> ModelCapabilities {
        self.capabilities
    }

    fn body(&self, request: &ChatRequest, stream: bool) -> Result<Value, ModelError> {
        self.capabilities.check(request)?;
        request_body(
            &self.model,
            request,
            stream,
            stream && self.stream_usage,
            self.dialect.as_ref(),
        )
    }

    /// The request as it goes on the wire, and whether the reply is a prompt-JSON envelope
    /// that must be decoded (only when tools were offered).
    fn prepare(&self, mut request: ChatRequest) -> Result<(ChatRequest, bool), ModelError> {
        // The client's defaults are part of the request as sent, so hooks see them too.
        request.options = request.options.over(&self.defaults);
        match self.tool_call_mode {
            ToolCallMode::PromptJson => {
                let decode = !request.tools.is_empty();
                Ok((prompt_tools::project(&request)?, decode))
            }
            _ => Ok((request, false)),
        }
    }

    async fn raw_chat(&self, request: &ChatRequest) -> Result<ChatResponse, ModelError> {
        let body = self.body(request, false)?;
        let started = Instant::now();
        let response = self.post(&body).await?;
        let text = tokio::time::timeout(self.timeout, response.text())
            .await
            .map_err(|_| ModelError::Transport("timed out reading the response".into()))?
            .map_err(|e| ModelError::Transport(e.to_string()))?;
        let mut timing = Timing::new(started.elapsed());
        let mut reply = parse_response(&text, &self.model, self.dialect.as_ref())?;
        timing.server = serde_json::from_str(&text)
            .ok()
            .and_then(|v| parse_server_timing(&v));
        reply.timing = Some(timing);
        Ok(reply)
    }

    async fn raw_stream(&self, request: &ChatRequest) -> Result<ChatStream, ModelError> {
        let body = self.body(request, true)?;
        let started = Instant::now();
        let response = self.post(&body).await?;
        let (tx, stream) = ChannelStream::channel(STREAM_BUFFER);
        tokio::spawn(pump(
            response,
            tx,
            self.timeout,
            started,
            self.model.clone(),
            self.dialect.clone(),
        ));
        Ok(stream.boxed())
    }

    async fn post(&self, body: &Value) -> Result<reqwest::Response, ModelError> {
        let mut req = self
            .http
            .post(format!("{}/chat/completions", self.base_url))
            .json(body);
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let response = tokio::time::timeout(self.timeout, req.send())
            .await
            .map_err(|_| ModelError::Transport("timed out waiting for the response".into()))?
            .map_err(|e| ModelError::Transport(e.to_string()))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let retry_after = response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| super::retry_after::parse(v, SystemTime::now()));
        let text = response
            .text()
            .await
            .map_err(|e| ModelError::Transport(e.to_string()))?;
        Err(ModelError::from_http(status.as_u16(), &text, retry_after))
    }
}

#[async_trait]
impl ChatModel for OpenAiCompatClient {
    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        let (mut wire, _) = self.prepare(request.clone())?;
        let provider = self.dialect.provider_id();
        for message in &mut wire.messages {
            let keep_reasoning =
                opaque_reasoning_survives_projection(message, self.dialect.as_ref());
            if let crate::message::Message::Assistant {
                reasoning,
                opaque_reasoning,
                ..
            } = message
            {
                if !keep_reasoning {
                    *reasoning = None;
                    *opaque_reasoning = None;
                }
                if opaque_reasoning.as_ref().is_some_and(|opaque| {
                    provider
                        .is_none_or(|provider| opaque.for_origin(provider, &self.model).is_none())
                }) {
                    *opaque_reasoning = None;
                }
            }
        }
        Ok(wire)
    }

    fn sends_reasoning(&self) -> bool {
        // The prompt protocol rewrites the history without it.
        if matches!(self.tool_call_mode, ToolCallMode::PromptJson) {
            return false;
        }
        let mut probe = serde_json::Map::new();
        self.dialect.reasoning("probe", &mut probe);
        !probe.is_empty() || self.dialect.provider_id().is_some()
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let (request, decode) = self.prepare(request)?;
        let response = self.raw_chat(&request).await?;
        if decode {
            prompt_tools::decode(response)
        } else {
            Ok(response)
        }
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let (request, decode) = self.prepare(request)?;
        let mut stream = self.raw_stream(&request).await?;
        if !decode {
            return Ok(stream);
        }
        // The envelope is only meaningful whole: buffer the reply, decode it with the same
        // codec as `chat`, and replay the canonical response as events. A failure here is
        // reported before any generated output is forwarded.
        let mut acc = StreamAccumulator::new();
        let mut failed = None;
        while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            match event {
                Ok(event) => acc.push(&event),
                Err(error) => {
                    failed = Some(error);
                    break;
                }
            }
        }
        let usage = acc.usage();
        let decoded = match failed {
            Some(error) => Err(error),
            None => acc.finish().and_then(prompt_tools::decode),
        };
        let mut response = match decoded {
            Ok(response) => response,
            Err(error) if usage == Usage::default() => return Err(error),
            // The server charged for this reply: report its usage ahead of the error.
            Err(error) => {
                let (tx, replay) = ChannelStream::channel(2);
                let _ = tx.try_send(Ok(StreamEvent::Usage(usage)));
                let _ = tx.try_send(Err(error));
                return Ok(replay.boxed());
            }
        };
        if response.model.is_empty() {
            // Same fallback as the non-streaming parser.
            response.model.clone_from(&self.model);
        }
        let mut events = response_to_events(&response);
        // A provider that sent no usage gets no usage event, as in the original stream.
        if matches!(
            &response.message,
            crate::message::Message::Assistant { usage: None, .. }
        ) {
            events.retain(|e| !matches!(e, StreamEvent::Usage(u) if *u == Usage::default()));
        }
        let (tx, replay) = ChannelStream::channel(events.len().max(1));
        for event in events {
            // The channel holds every event, so this cannot block or fail.
            let _ = tx.try_send(Ok(event));
        }
        Ok(replay.boxed())
    }
}

/// Whether this event carries something the model generated.
fn is_output(event: &StreamEvent) -> bool {
    matches!(
        event,
        StreamEvent::ContentDelta {
            delta: BlockDelta::Text(_) | BlockDelta::Reasoning(_) | BlockDelta::ToolArguments(_),
            ..
        } | StreamEvent::ContentStart {
            block: BlockStart::ToolCall { .. },
            ..
        }
    )
}

/// Send events; `false` means the consumer dropped the stream and the pump should stop.
async fn emit(tx: &EventSender, events: Vec<StreamEvent>) -> bool {
    for event in events {
        if tx.send(Ok(event)).await.is_err() {
            return false;
        }
    }
    true
}

/// Read the SSE body and feed translated events into the channel until the stream ends,
/// fails, stalls past `idle`, or the consumer drops it.
async fn pump(
    mut response: reqwest::Response,
    tx: EventSender,
    idle: Duration,
    started: Instant,
    model: String,
    dialect: Arc<dyn Dialect>,
) {
    let mut first_token = None;
    let mut decoder = SseDecoder::default();
    let mut translator = ChunkTranslator::default();
    let mut done = false;
    while !done {
        // Select against the receiver closing, so a consumer that drops the stream aborts
        // a request stalled between chunks instead of waiting out the idle timeout.
        let next = tokio::select! {
            () = tx.closed() => return,
            next = tokio::time::timeout(idle, response.chunk()) => next,
        };
        let bytes = match next {
            Err(_) => {
                let _ = tx
                    .send(Err(ModelError::Transport("stream stalled".into())))
                    .await;
                return;
            }
            Ok(Err(e)) => {
                let _ = tx.send(Err(ModelError::Transport(e.to_string()))).await;
                return;
            }
            Ok(Ok(None)) => break,
            Ok(Ok(Some(bytes))) => bytes,
        };
        for payload in decoder.feed(&bytes) {
            if payload == "[DONE]" {
                done = true;
                break;
            }
            match translator.push_with_dialect(&payload, &model, dialect.as_ref()) {
                Ok(events) => {
                    if first_token.is_none() && events.iter().any(is_output) {
                        first_token = Some(started.elapsed());
                    }
                    if !emit(&tx, events).await {
                        return;
                    }
                }
                Err(e) => {
                    if emit(&tx, translator.take_usage_events()).await {
                        let _ = tx.send(Err(e)).await;
                    }
                    return;
                }
            }
        }
    }
    if !done
        && let Some(payload) = decoder.finish()
        && payload != "[DONE]"
    {
        match translator.push_with_dialect(&payload, &model, dialect.as_ref()) {
            Ok(events) => {
                if first_token.is_none() && events.iter().any(is_output) {
                    first_token = Some(started.elapsed());
                }
                if !emit(&tx, events).await {
                    return;
                }
            }
            Err(e) => {
                if emit(&tx, translator.take_usage_events()).await {
                    let _ = tx.send(Err(e)).await;
                }
                return;
            }
        }
    }
    let mut timing = Timing::new(started.elapsed());
    timing.time_to_first_token = first_token;
    timing.server = translator.server_timing();
    match translator.finish() {
        Ok(mut events) => {
            // Before the message stop, which ends the reply.
            let end = events.len().saturating_sub(1);
            events.insert(end, StreamEvent::Timing(timing));
            emit(&tx, events).await;
        }
        Err(e) => {
            let _ = tx.send(Err(e)).await;
        }
    }
}
