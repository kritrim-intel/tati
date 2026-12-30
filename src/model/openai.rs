//! `OpenAiCompatClient`: one client for every OpenAI-compatible server (Ollama,
//! `llama-server`, hosted APIs). Presets only set the default base URL.

use std::fmt;
use std::future::poll_fn;
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;

use super::ChatModel;
use super::capabilities::ModelCapabilities;
use super::correction::Correction;
use super::dialect::{Dialect, GenericDialect, LlamaServerDialect, OllamaDialect};
use super::estimate::{CharTokenEstimator, request_tokens};
use super::ollama_wire::OllamaWire;
use super::openai_wire::OpenAiWire;
use super::prompt_tools;
use super::stream::{
    ChannelStream, ChatStream, StreamAccumulator, StreamEvent, response_to_events,
};
use super::transport::{Transport, pump};
use super::types::{ChatRequest, ChatResponse, GenerationOptions, ModelInfo, Timing, TokenCount};
use super::wire::{Facts, Wire};
use crate::error::ModelError;
use crate::message::{ContentBlock, Usage};

/// Default base URL of a local Ollama server.
pub const OLLAMA_URL: &str = "http://localhost:11434/v1";
/// Default base URL of a local Ollama server's own API ([`OpenAiCompatClient::ollama_native`]).
pub const OLLAMA_NATIVE_URL: &str = "http://localhost:11434";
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
    stream_usage: Option<bool>,
    capabilities: ModelCapabilities,
    dialect: Option<Arc<dyn Dialect>>,
    /// Speak Ollama's `/api/chat` instead of the OpenAI format.
    native: bool,
    context_size: Option<u32>,
    keep_alive: Option<Duration>,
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
            stream_usage: None,
            capabilities: ModelCapabilities::default(),
            dialect: None,
            native: false,
            context_size: None,
            keep_alive: None,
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
        self.stream_usage = Some(enabled);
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
        self.dialect = Some(Arc::new(dialect));
        self
    }

    /// The window, in tokens, Ollama loads the model with (`num_ctx`). Required by
    /// [`ollama_native`](OpenAiCompatClient::ollama_native) and refused by every other preset,
    /// whose servers cannot obey it. It belongs to the client: a different size makes Ollama
    /// load the model again.
    pub fn context_size(mut self, tokens: u32) -> Self {
        self.context_size = Some(tokens);
        self
    }

    /// How long Ollama keeps the model loaded after a call (`keep_alive`, whole seconds).
    /// Only for [`ollama_native`](OpenAiCompatClient::ollama_native); default: the server's.
    pub fn keep_alive(mut self, duration: Duration) -> Self {
        self.keep_alive = Some(duration);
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
        let base_url = self.base_url.trim_end_matches('/').to_owned();
        let wire: Arc<dyn Wire> = if self.native {
            if let Some(root) = base_url.strip_suffix("/v1") {
                return Err(ModelError::InvalidRequest(format!(
                    "native Ollama takes the server's address without `/v1`: use `{root}`"
                )));
            }
            if self.dialect.is_some() || self.stream_usage.is_some() {
                return Err(ModelError::InvalidRequest(
                    "`dialect` and `stream_usage` belong to the OpenAI format, not to native Ollama"
                        .into(),
                ));
            }
            let context_size = self.context_size.filter(|n| *n > 0).ok_or_else(|| {
                ModelError::InvalidRequest(
                    "native Ollama needs a window: set `context_size(tokens)`".into(),
                )
            })?;
            Arc::new(OllamaWire {
                context_size,
                keep_alive: self.keep_alive,
            })
        } else {
            if self.context_size.is_some() || self.keep_alive.is_some() {
                return Err(ModelError::InvalidRequest(
                    "`context_size` and `keep_alive` need `ollama_native`: this server cannot \
                     obey them"
                        .into(),
                ));
            }
            Arc::new(OpenAiWire {
                dialect: self.dialect.unwrap_or_else(|| Arc::new(GenericDialect)),
                stream_usage: self.stream_usage.unwrap_or(true),
            })
        };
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
            transport: Transport {
                client: http,
                base_url,
                api_key,
                timeout: self.timeout,
            },
            model: self.model,
            tool_call_mode: self.tool_call_mode,
            capabilities: self.capabilities,
            wire,
            defaults: self.defaults,
            correction: Correction::default(),
        })
    }
}

/// A [`ChatModel`] for any OpenAI-compatible `/chat/completions` server.
#[derive(Clone)]
pub struct OpenAiCompatClient {
    transport: Transport,
    model: String,
    tool_call_mode: ToolCallMode,
    capabilities: ModelCapabilities,
    wire: Arc<dyn Wire>,
    defaults: GenerationOptions,
    correction: Correction,
}

impl fmt::Debug for OpenAiCompatClient {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatClient")
            .field("base_url", &self.transport.base_url)
            .field("model", &self.model)
            .field(
                "api_key",
                &self.transport.api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("timeout", &self.transport.timeout)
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

    /// Preset for Ollama's own API (`/api/chat`) at [`OLLAMA_NATIVE_URL`]. Set
    /// [`context_size`](OpenAiCompatBuilder::context_size). A prompt that does not fit is
    /// [`ModelError::ContextOverflow`]; it is never cut to fit.
    pub fn ollama_native(model: &str) -> OpenAiCompatBuilder {
        let mut builder = OpenAiCompatBuilder::new(OLLAMA_NATIVE_URL, model);
        builder.native = true;
        builder
    }

    /// Preset for `llama-server` at [`LLAMA_SERVER_URL`].
    pub fn llama_server(model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(LLAMA_SERVER_URL, model).dialect(LlamaServerDialect)
    }

    /// The base URL requests go to, without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.transport.base_url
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
        self.wire.body(&self.model, request, stream)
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

    async fn json(&self, response: reqwest::Response) -> Result<Value, ModelError> {
        let text = self.transport.text(response).await?;
        serde_json::from_str(&text).map_err(|e| ModelError::Decode(format!("not JSON: {e}")))
    }

    /// The raw estimate of a request as it goes on the wire.
    fn estimate(&self, request: &ChatRequest) -> Result<usize, ModelError> {
        let wire = self.wire_request(request)?;
        Ok(request_tokens(
            &CharTokenEstimator::default(),
            &wire,
            self.sends_reasoning(),
        ))
    }

    /// The estimate a reply to `request` can be compared with: none where the server counts
    /// for itself, or for images, whose cost the estimate only guesses.
    fn learnable(&self, request: &ChatRequest) -> Option<usize> {
        let images = request.messages.iter().any(|m| {
            m.blocks()
                .iter()
                .any(|b| matches!(b, ContentBlock::Image { .. }))
        });
        if self.wire.count_path().is_some() || images {
            return None;
        }
        self.estimate(request).ok()
    }

    async fn raw_chat(&self, request: &ChatRequest) -> Result<ChatResponse, ModelError> {
        let body = self.body(request, false)?;
        let started = Instant::now();
        let response = self.transport.post(self.wire.path(), &body).await?;
        let text = self.transport.text(response).await?;
        let mut timing = Timing::new(started.elapsed());
        let mut reply = self.wire.reply(&text, &self.model)?;
        timing.server = self.wire.reply_timing(&text);
        reply.timing = Some(timing);
        Ok(reply)
    }

    async fn raw_stream(&self, request: &ChatRequest) -> Result<ChatStream, ModelError> {
        let body = self.body(request, true)?;
        let started = Instant::now();
        let response = self.transport.post(self.wire.path(), &body).await?;
        let (tx, stream) = ChannelStream::channel(STREAM_BUFFER);
        tokio::spawn(pump(
            response,
            tx,
            self.transport.timeout,
            started,
            self.wire.decoder(&self.model),
        ));
        Ok(stream.boxed())
    }
}

#[async_trait]
impl ChatModel for OpenAiCompatClient {
    /// `Exact` where the server counts (`llama-server`), else the client's estimate,
    /// corrected by what the server reported for earlier requests.
    async fn count_tokens(&self, request: &ChatRequest) -> Result<TokenCount, ModelError> {
        // What cannot be sent has no cost: refuse it as `chat` would.
        let (prepared, _) = self.prepare(request.clone())?;
        let body = self.body(&prepared, false)?;
        let Some(path) = self.wire.count_path() else {
            let estimate = self.estimate(request)?;
            return Ok(TokenCount::Estimated(self.correction.apply(estimate)));
        };
        let response = self.transport.post(path, &body).await?;
        let reply = self.json(response).await?;
        self.wire
            .read_count(&reply)
            .map(TokenCount::Exact)
            .ok_or_else(|| ModelError::Decode("the count reply holds no count".into()))
    }

    /// Asks the server where it can (`llama-server`'s `/props`, Ollama's `/api/show`), else
    /// knows nothing.
    async fn model_info(&self) -> Result<ModelInfo, ModelError> {
        let response = match self.wire.facts_request(&self.model) {
            None => return Ok(ModelInfo::default()),
            Some(Facts::Get(path)) => self.transport.get_root(path, &self.model).await?,
            Some(Facts::Post(path, body)) => self.transport.post(path, &body).await?,
        };
        Ok(self.wire.read_facts(&self.json(response).await?))
    }

    fn wire_request(&self, request: &ChatRequest) -> Result<ChatRequest, ModelError> {
        let (mut wire, _) = self.prepare(request.clone())?;
        self.wire.project(&self.model, &mut wire);
        Ok(wire)
    }

    fn sends_reasoning(&self) -> bool {
        // The prompt protocol rewrites the history without it.
        !matches!(self.tool_call_mode, ToolCallMode::PromptJson) && self.wire.sends_reasoning()
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let estimated = self.learnable(&request);
        let (request, decode) = self.prepare(request)?;
        let response = self.raw_chat(&request).await?;
        if let Some(estimated) = estimated
            && matches!(
                &response.message,
                crate::message::Message::Assistant { usage: Some(_), .. }
            )
        {
            self.correction
                .observe(estimated, response.usage.input_tokens);
        }
        if decode {
            prompt_tools::decode(response)
        } else {
            Ok(response)
        }
    }

    async fn chat_stream(&self, request: ChatRequest) -> Result<ChatStream, ModelError> {
        let estimated = self.learnable(&request);
        let (request, decode) = self.prepare(request)?;
        let mut stream = self.raw_stream(&request).await?;
        if let Some(estimated) = estimated {
            stream = self.correction.watch(stream, estimated);
        }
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
