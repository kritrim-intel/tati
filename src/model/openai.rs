//! [`OpenAiCompatClient`]: the client for any OpenAI-compatible server (a hosted API, vLLM,
//! or Ollama's `/v1`). `llama-server` and Ollama's own API have their own clients.

use std::sync::Arc;

use super::client::{ConfiguredClient, Core, Settings, builder_settings, model_client};
use super::dialect::{Dialect, GenericDialect, LlamaServerDialect, OllamaDialect};
use super::openai_wire::OpenAiWire;
use crate::error::ModelError;

/// Default base URL of a local Ollama server's OpenAI-compatible API.
pub const OLLAMA_URL: &str = "http://localhost:11434/v1";
/// Default base URL of a local `llama-server` (llama.cpp).
pub const LLAMA_SERVER_URL: &str = "http://localhost:8080/v1";

/// Builds an [`OpenAiCompatClient`].
#[derive(Clone)]
pub struct OpenAiCompatBuilder {
    settings: Settings,
    stream_usage: bool,
    dialect: Arc<dyn Dialect>,
}

builder_settings!(OpenAiCompatBuilder);

impl OpenAiCompatBuilder {
    fn new(base_url: &str, model: &str) -> Self {
        Self {
            settings: Settings::new(base_url, model),
            stream_usage: true,
            dialect: Arc::new(GenericDialect),
        }
    }

    /// Whether streaming requests send `stream_options.include_usage` (default `true`) so
    /// the server reports token usage. Turn it off for a server that rejects the field;
    /// usage is then zero unless the server sends it anyway.
    pub fn stream_usage(mut self, enabled: bool) -> Self {
        self.stream_usage = enabled;
        self
    }

    /// Choose how provider-specific fields such as thinking are spelled. Default
    /// [`GenericDialect`], which refuses `thinking`. Pass your own [`Dialect`] for another
    /// compatible provider.
    pub fn dialect(mut self, dialect: impl Dialect + 'static) -> Self {
        self.dialect = Arc::new(dialect);
        self
    }

    /// Validate and build the client.
    pub fn build(self) -> Result<OpenAiCompatClient, ModelError> {
        let wire = Arc::new(OpenAiWire {
            dialect: self.dialect,
            stream_usage: self.stream_usage,
        });
        Ok(OpenAiCompatClient {
            core: self.settings.build(wire)?,
        })
    }
}

/// A [`ChatModel`](crate::model::ChatModel) for any OpenAI-compatible `/chat/completions`
/// server.
#[derive(Clone)]
pub struct OpenAiCompatClient {
    core: Core,
}

model_client!(OpenAiCompatClient);

impl OpenAiCompatClient {
    /// A builder for any server at `base_url`.
    pub fn builder(base_url: &str, model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(base_url, model)
    }

    /// Preset for Ollama's OpenAI-compatible API at [`OLLAMA_URL`]. Ollama cannot be given a
    /// window there, and it can cut a long prompt without an error: seen on 0.40.16, and on
    /// 0.40.26 for long histories and for one long message to some models (others are
    /// refused). Prefer [`OllamaClient`](crate::model::OllamaClient).
    pub fn ollama_openai(model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(OLLAMA_URL, model).dialect(OllamaDialect)
    }

    /// The old name of [`ollama_openai`](Self::ollama_openai).
    #[deprecated(
        since = "0.5.0",
        note = "use `OllamaClient`, or `OpenAiCompatClient::ollama_openai` to stay on `/v1`"
    )]
    pub fn ollama(model: &str) -> OpenAiCompatBuilder {
        Self::ollama_openai(model)
    }

    /// `llama-server` through this client. Use [`LlamaServerClient`](crate::model::LlamaServerClient).
    #[deprecated(since = "0.5.0", note = "use `LlamaServerClient::builder`")]
    pub fn llama_server(model: &str) -> OpenAiCompatBuilder {
        OpenAiCompatBuilder::new(LLAMA_SERVER_URL, model).dialect(LlamaServerDialect)
    }
}

impl From<OpenAiCompatClient> for ConfiguredClient {
    fn from(client: OpenAiCompatClient) -> Self {
        Self::new(client.core)
    }
}
