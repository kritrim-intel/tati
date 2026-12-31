//! How the examples pick a model client. Each server has its own client type; this wraps the
//! three builders so an example can choose one at run time.
#![allow(dead_code)] // Each example uses only some of this.

use std::{sync::Arc, time::Duration};

use tati::{
    error::ModelError,
    model::{
        ChatModel, GenerationOptions, LlamaServerBuilder, LlamaServerClient, ModelCapabilities,
        OllamaBuilder, OllamaClient, OpenAiCompatBuilder, OpenAiCompatClient, ToolCallMode,
    },
};

/// One of the three builders.
pub enum Builder {
    Compat(OpenAiCompatBuilder),
    LlamaServer(LlamaServerBuilder),
    Ollama(OllamaBuilder),
}

/// Ollama's own API. The window comes from `TATI_CTX` (default 32768, the default the agent
/// budgets of these examples assume).
pub fn ollama(model: &str) -> Builder {
    let window = std::env::var("TATI_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32_768);
    Builder::Ollama(OllamaClient::builder(model).context_size(window))
}

/// `llama-server`.
pub fn llama_server(model: &str) -> Builder {
    Builder::LlamaServer(LlamaServerClient::builder(model))
}

/// Any other OpenAI-compatible server, here Ollama's `/v1`.
pub fn ollama_openai(model: &str) -> Builder {
    Builder::Compat(OpenAiCompatClient::ollama_openai(model))
}

macro_rules! each {
    ($self:ident, $builder:ident => $call:expr) => {
        match $self {
            Builder::Compat($builder) => Builder::Compat($call),
            Builder::LlamaServer($builder) => Builder::LlamaServer($call),
            Builder::Ollama($builder) => Builder::Ollama($call),
        }
    };
}

impl Builder {
    pub fn base_url(self, url: impl Into<String>) -> Self {
        let mut url = url.into();
        // Ollama's own API takes the address without the `/v1` of its compatible one.
        if matches!(self, Builder::Ollama(_)) {
            url = url.trim_end_matches('/').trim_end_matches("/v1").to_owned();
        }
        each!(self, b => b.base_url(url))
    }

    pub fn api_key_env(self, var: &str) -> Self {
        each!(self, b => b.api_key_env(var))
    }

    pub fn timeout(self, timeout: Duration) -> Self {
        each!(self, b => b.timeout(timeout))
    }

    pub fn tool_call_mode(self, mode: ToolCallMode) -> Self {
        each!(self, b => b.tool_call_mode(mode))
    }

    pub fn capabilities(self, capabilities: ModelCapabilities) -> Self {
        each!(self, b => b.capabilities(capabilities))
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
