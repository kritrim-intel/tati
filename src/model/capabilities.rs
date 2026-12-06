//! [`ModelCapabilities`]: what one server and model can do, declared by the caller.

use super::types::{ChatRequest, ResponseFormat};
use crate::error::ModelError;

/// Which output constraints a server and model support.
///
/// Servers differ: `llama-server` and Ollama accept `json_schema`, an older or proxied
/// endpoint may not. Tati cannot probe this reliably, so the caller declares it, and a
/// request that needs more is refused with [`ModelError::InvalidRequest`] before any
/// network call, instead of the server silently ignoring the constraint.
///
/// The default declares everything supported (the common case for the local servers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    /// `response_format: {"type": "json_object"}`.
    pub json_object: bool,
    /// `response_format: {"type": "json_schema"}`.
    pub json_schema: bool,
    /// `strict: true` inside a JSON schema constraint.
    pub strict_schema: bool,
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self {
            json_object: true,
            json_schema: true,
            strict_schema: true,
        }
    }
}

impl ModelCapabilities {
    /// A server with no constrained output at all: only free text.
    pub fn text_only() -> Self {
        Self {
            json_object: false,
            json_schema: false,
            strict_schema: false,
        }
    }

    /// Refuse a request whose `response_format` this server cannot honor.
    pub fn check(&self, request: &ChatRequest) -> Result<(), ModelError> {
        let unsupported = |what: &str| {
            Err(ModelError::InvalidRequest(format!(
                "this server is not declared to support {what}; \
                 see ModelCapabilities on the client builder"
            )))
        };
        match &request.response_format {
            None | Some(ResponseFormat::Text) => Ok(()),
            Some(ResponseFormat::JsonObject) if !self.json_object => {
                unsupported("json_object output")
            }
            Some(ResponseFormat::JsonSchema { .. }) if !self.json_schema => {
                unsupported("json_schema output")
            }
            Some(ResponseFormat::JsonSchema { strict: true, .. }) if !self.strict_schema => {
                unsupported("strict json_schema output")
            }
            Some(_) => Ok(()),
        }
    }
}
