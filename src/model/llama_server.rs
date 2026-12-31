//! [`LlamaServerClient`]: the client for llama.cpp's `llama-server`.

use std::sync::Arc;

use super::client::{ConfiguredClient, Core, Settings, builder_settings, model_client};
use super::dialect::LlamaServerDialect;
use super::openai::LLAMA_SERVER_URL;
use super::openai_wire::OpenAiWire;
use crate::error::ModelError;

/// Builds a [`LlamaServerClient`].
#[derive(Clone)]
pub struct LlamaServerBuilder {
    settings: Settings,
}

builder_settings!(LlamaServerBuilder);

impl LlamaServerBuilder {
    /// Validate and build the client.
    pub fn build(self) -> Result<LlamaServerClient, ModelError> {
        let wire = Arc::new(OpenAiWire {
            dialect: Arc::new(LlamaServerDialect),
            stream_usage: true,
        });
        Ok(LlamaServerClient {
            core: self.settings.build(wire)?,
        })
    }
}

/// A [`ChatModel`](crate::model::ChatModel) for `llama-server`. It counts tokens exactly,
/// reads the model's facts, and switches thinking on and off. The window is set when the
/// server starts, not here.
#[derive(Clone)]
pub struct LlamaServerClient {
    core: Core,
}

model_client!(LlamaServerClient);

impl LlamaServerClient {
    /// A builder for the server at [`LLAMA_SERVER_URL`].
    pub fn builder(model: &str) -> LlamaServerBuilder {
        LlamaServerBuilder {
            settings: Settings::new(LLAMA_SERVER_URL, model),
        }
    }
}

impl From<LlamaServerClient> for ConfiguredClient {
    fn from(client: LlamaServerClient) -> Self {
        Self::new(client.core)
    }
}
