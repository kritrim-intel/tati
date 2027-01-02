//! [`OllamaClient`]: the client for Ollama's own API (`/api/chat`).

use std::sync::Arc;
use std::time::Duration;

use super::client::{ConfiguredClient, Core, Settings, builder_settings, model_client};
use super::ollama_wire::OllamaWire;
use crate::error::ModelError;

/// Default base URL of a local Ollama server's own API.
pub const OLLAMA_NATIVE_URL: &str = "http://localhost:11434";

/// Builds an [`OllamaClient`].
#[derive(Clone)]
pub struct OllamaBuilder {
    settings: Settings,
    context_size: Option<u32>,
    keep_alive: Option<Duration>,
}

builder_settings!(OllamaBuilder);

impl OllamaBuilder {
    /// The window, in tokens, Ollama loads the model with (`num_ctx`). Required. It belongs to
    /// the client: a different size makes Ollama load a llama.cpp model again. Ollama's MLX runner does not
    /// enforce it, so a reply whose prompt count is past it is `ContextOverflow`.
    pub fn context_size(mut self, tokens: u32) -> Self {
        self.context_size = Some(tokens);
        self
    }

    /// How long Ollama keeps the model loaded after a call (`keep_alive`, whole seconds).
    /// Default: the server's.
    pub fn keep_alive(mut self, duration: Duration) -> Self {
        self.keep_alive = Some(duration);
        self
    }

    /// Validate and build the client.
    pub fn build(self) -> Result<OllamaClient, ModelError> {
        if let Some(root) = self
            .settings
            .base_url
            .trim_end_matches('/')
            .strip_suffix("/v1")
        {
            return Err(ModelError::InvalidRequest(format!(
                "Ollama's own API takes the server's address without `/v1`: use `{root}`"
            )));
        }
        let context_size = self.context_size.filter(|n| *n > 0).ok_or_else(|| {
            ModelError::InvalidRequest("Ollama needs a window: set `context_size(tokens)`".into())
        })?;
        let wire = Arc::new(OllamaWire {
            context_size,
            keep_alive: self.keep_alive,
        });
        Ok(OllamaClient {
            core: self.settings.build(wire)?,
        })
    }
}

/// A [`ChatModel`](crate::model::ChatModel) for Ollama's own API. The client sets the window,
/// and a prompt that does not fit is [`ModelError::ContextOverflow`]; it is never cut to fit.
#[derive(Clone)]
pub struct OllamaClient {
    core: Core,
}

model_client!(OllamaClient);

impl OllamaClient {
    /// A builder for the server at [`OLLAMA_NATIVE_URL`]. Set
    /// [`context_size`](OllamaBuilder::context_size).
    pub fn builder(model: &str) -> OllamaBuilder {
        OllamaBuilder {
            settings: Settings::new(OLLAMA_NATIVE_URL, model),
            context_size: None,
            keep_alive: None,
        }
    }
}

impl From<OllamaClient> for ConfiguredClient {
    fn from(client: OllamaClient) -> Self {
        Self::new(client.core)
    }
}
