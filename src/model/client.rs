//! What every HTTP model client shares: settings, the call path and the [`ChatModel`]
//! behaviour. The public clients wrap [`Core`] and differ only in their [`Wire`] and in the
//! settings their builders offer.

use super::types::WindowShrink;
use std::fmt;
use std::future::poll_fn;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures_core::Stream;
use serde_json::Value;

use super::ChatModel;
use super::capabilities::ModelCapabilities;
use super::correction::Correction;
use super::estimate::{CharTokenEstimator, request_tokens};
use super::prompt_tools;
use super::stream::{
    ChannelStream, ChatStream, StreamAccumulator, StreamEvent, response_to_events,
};
use super::transport::{Transport, pump};
use super::types::{ChatRequest, ChatResponse, GenerationOptions, ModelInfo, Timing, TokenCount};
use super::wire::{Facts, Wire};
use crate::error::ModelError;
use crate::message::{ContentBlock, Message, Usage, result_text};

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

/// The settings every client's builder takes.
#[derive(Clone)]
pub(super) struct Settings {
    pub(super) base_url: String,
    model: String,
    api_key: Option<String>,
    api_key_env: Option<String>,
    timeout: Duration,
    http: Option<reqwest::Client>,
    tool_call_mode: ToolCallMode,
    capabilities: ModelCapabilities,
    defaults: GenerationOptions,
}

impl Settings {
    pub(super) fn new(base_url: &str, model: &str) -> Self {
        Self {
            base_url: base_url.to_owned(),
            model: model.to_owned(),
            api_key: None,
            api_key_env: None,
            timeout: DEFAULT_TIMEOUT,
            http: None,
            tool_call_mode: ToolCallMode::default(),
            capabilities: ModelCapabilities::default(),
            defaults: GenerationOptions::default(),
        }
    }

    /// Check what every client needs, and put the client together around `wire`.
    pub(super) fn build(self, wire: Arc<dyn Wire>) -> Result<Core, ModelError> {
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
        Ok(Core {
            transport: Transport {
                client: http,
                base_url: self.base_url.trim_end_matches('/').to_owned(),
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

/// The setters every builder has, for a builder with a `settings: Settings` field.
macro_rules! builder_settings {
    ($builder:ident) => {
        impl $builder {
            /// Override the server's base URL.
            pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
                self.settings.base_url = base_url.into();
                self
            }

            /// Send `Authorization: Bearer <key>`. Local servers need no key.
            pub fn api_key(mut self, key: impl Into<String>) -> Self {
                self.settings.set_api_key(key.into());
                self
            }

            /// Read the API key from this environment variable when `build` runs. An unset or
            /// empty variable means no key. An explicit [`api_key`](Self::api_key) wins.
            pub fn api_key_env(mut self, var: impl Into<String>) -> Self {
                self.settings.set_api_key_env(var.into());
                self
            }

            /// Time limit for a non-streaming call, for response headers, and for the gap
            /// between two chunks of a stream. Default 300 seconds (a cold local model can
            /// load slowly).
            pub fn timeout(mut self, timeout: std::time::Duration) -> Self {
                self.settings.set_timeout(timeout);
                self
            }

            /// Use your own `reqwest::Client` (proxies, TLS, pooling).
            pub fn http_client(mut self, client: reqwest::Client) -> Self {
                self.settings.set_http(client);
                self
            }

            /// Choose how tools are sent (default [`ToolCallMode::Native`](crate::model::ToolCallMode)).
            pub fn tool_call_mode(mut self, mode: crate::model::ToolCallMode) -> Self {
                self.settings.set_tool_call_mode(mode);
                self
            }

            /// Declare what this server supports. A request that needs more (a JSON-schema
            /// constraint on a server declared without it) fails with
            /// `ModelError::InvalidRequest` before any network call.
            pub fn capabilities(mut self, capabilities: crate::model::ModelCapabilities) -> Self {
                self.settings.set_capabilities(capabilities);
                self
            }

            /// Default sampling and thinking options for every request. A field set on a
            /// request's own options wins; unset fields use these. Default: none.
            pub fn default_options(mut self, options: crate::model::GenerationOptions) -> Self {
                self.settings.set_defaults(options);
                self
            }
        }
    };
}
pub(super) use builder_settings;

/// The accessors, `Debug` and [`ChatModel`] of a client with a `core: Core` field.
macro_rules! model_client {
    ($client:ident) => {
        impl $client {
            /// The base URL requests go to, without a trailing slash.
            pub fn base_url(&self) -> &str {
                self.core.base_url()
            }

            /// The model name sent in every request.
            pub fn model(&self) -> &str {
                self.core.model()
            }

            /// The capabilities declared for this server.
            pub fn capabilities(&self) -> crate::model::ModelCapabilities {
                self.core.capabilities()
            }
        }

        impl std::fmt::Debug for $client {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                self.core.debug(stringify!($client), f)
            }
        }

        #[async_trait::async_trait]
        impl crate::model::ChatModel for $client {
            async fn count_tokens(
                &self,
                request: &crate::model::ChatRequest,
            ) -> Result<crate::model::TokenCount, crate::error::ModelError> {
                self.core.count_tokens(request).await
            }

            async fn model_info(
                &self,
            ) -> Result<crate::model::ModelInfo, crate::error::ModelError> {
                self.core.model_info().await
            }

            fn wire_request(
                &self,
                request: &crate::model::ChatRequest,
            ) -> Result<crate::model::ChatRequest, crate::error::ModelError> {
                self.core.wire_request(request)
            }

            fn sends_reasoning(&self) -> bool {
                self.core.sends_reasoning()
            }

            fn smaller_window(
                &self,
                request: &crate::model::ChatRequest,
            ) -> Option<crate::model::WindowShrink> {
                self.core.smaller_window(request)
            }

            async fn chat(
                &self,
                request: crate::model::ChatRequest,
            ) -> Result<crate::model::ChatResponse, crate::error::ModelError> {
                self.core.chat(request).await
            }

            async fn chat_stream(
                &self,
                request: crate::model::ChatRequest,
            ) -> Result<crate::model::ChatStream, crate::error::ModelError> {
                self.core.chat_stream(request).await
            }
        }
    };
}
pub(super) use model_client;

/// The client a configuration document describes: whichever of the three clients its
/// `provider` names, so a program does not have to know which.
#[derive(Clone)]
pub struct ConfiguredClient {
    core: Core,
}

model_client!(ConfiguredClient);

impl ConfiguredClient {
    pub(super) fn new(core: Core) -> Self {
        Self { core }
    }
}

/// One connection to one model: the call path under every public client.
#[derive(Clone)]
pub(super) struct Core {
    transport: Transport,
    model: String,
    tool_call_mode: ToolCallMode,
    capabilities: ModelCapabilities,
    wire: Arc<dyn Wire>,
    defaults: GenerationOptions,
    correction: Correction,
}

impl Settings {
    pub(super) fn set_api_key(&mut self, key: String) {
        self.api_key = Some(key);
    }
    pub(super) fn set_api_key_env(&mut self, var: String) {
        self.api_key_env = Some(var);
    }
    pub(super) fn set_timeout(&mut self, timeout: Duration) {
        self.timeout = timeout;
    }
    pub(super) fn set_http(&mut self, client: reqwest::Client) {
        self.http = Some(client);
    }
    pub(super) fn set_tool_call_mode(&mut self, mode: ToolCallMode) {
        self.tool_call_mode = mode;
    }
    pub(super) fn set_capabilities(&mut self, capabilities: ModelCapabilities) {
        self.capabilities = capabilities;
    }
    pub(super) fn set_defaults(&mut self, options: GenerationOptions) {
        self.defaults = options;
    }
}

impl Core {
    pub(super) fn base_url(&self) -> &str {
        &self.transport.base_url
    }

    pub(super) fn model(&self) -> &str {
        &self.model
    }

    pub(super) fn capabilities(&self) -> ModelCapabilities {
        self.capabilities
    }

    pub(super) fn debug(&self, name: &str, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(name)
            .field("base_url", &self.transport.base_url)
            .field("model", &self.model)
            .field(
                "api_key",
                &self.transport.api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("timeout", &self.transport.timeout)
            .finish_non_exhaustive()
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
        let mut wire = self.wire_request(request)?;
        note_unsent_documents(&mut wire);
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
impl ChatModel for Core {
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

    fn smaller_window(&self, request: &ChatRequest) -> Option<WindowShrink> {
        self.wire.smaller_window(request.context_window)
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        let estimated = self.learnable(&request);
        let (request, decode) = self.prepare(request)?;
        let limit = self.wire.prompt_limit(&request);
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
        if let Some(limit) = limit
            && response.usage.input_tokens > limit
        {
            return Err(over_window(response.usage.input_tokens, limit));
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
        let limit = self.wire.prompt_limit(&request);
        let mut stream = self.raw_stream(&request).await?;
        if let Some(estimated) = estimated {
            stream = self.correction.watch(stream, estimated);
        }
        // Outside the correction, which learns from a refused reply too.
        if let Some(limit) = limit {
            stream = Box::pin(Bounded {
                stream,
                limit,
                over: None,
                done: false,
            });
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

fn over_window(tokens: u64, limit: u64) -> ModelError {
    ModelError::ContextOverflow(format!(
        "the server read a prompt of {tokens} tokens, more than the window of {limit} asked for"
    ))
}

/// A stream whose end is an overflow if its usage reports more prompt tokens than `limit`.
/// The usage passes through first, since the server spent it.
struct Bounded {
    stream: ChatStream,
    limit: u64,
    over: Option<u64>,
    done: bool,
}

impl Stream for Bounded {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        let next = self.stream.as_mut().poll_next(cx);
        match &next {
            Poll::Ready(Some(Ok(StreamEvent::Usage(usage)))) if usage.input_tokens > self.limit => {
                self.over = Some(usage.input_tokens);
            }
            Poll::Ready(Some(Ok(StreamEvent::MessageStop { .. }))) => {
                if let Some(tokens) = self.over {
                    self.done = true;
                    return Poll::Ready(Some(Err(over_window(tokens, self.limit))));
                }
            }
            _ => {}
        }
        next
    }
}

/// No built-in wire sends a binary document: the model gets a note in its place. The estimate
/// charges for that note, not for the file.
fn note_unsent_documents(request: &mut ChatRequest) {
    for message in &mut request.messages {
        if let Message::Tool { blocks, .. } = message {
            for block in blocks {
                if matches!(block, ContentBlock::Document { .. }) && block.as_text().is_none() {
                    // The same words the wire sends.
                    let note = result_text("", std::slice::from_ref(block), |_| true);
                    *block = ContentBlock::text(note);
                }
            }
        }
    }
}
