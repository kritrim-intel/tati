//! Constrained output: ask the model for JSON of a known shape, then validate and decode
//! what came back into typed data.
//!
//! An [`OutputConstraint`] has two halves. [`response_format`](OutputConstraint::response_format)
//! is the request half: it becomes the `response_format` the server enforces. `decode` is the
//! result half: a server constraint is a strong hint, not a proof (and a truncated or
//! non-conforming reply is possible), so the completed text is parsed and checked against
//! the schema again before it becomes your type.

use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};
use thiserror::Error;

use crate::error::ModelError;
use crate::model::{ChatResponse, FinishReason, ResponseFormat};
use crate::tool::{ValidationError, normalize_output_schema, schema_for_output, validate_args};

/// The JSON shape a model's final answer must take.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputConstraint {
    name: String,
    /// `None` means any JSON object.
    schema: Option<Value>,
    strict: bool,
}

impl OutputConstraint {
    /// Any JSON object (`response_format: json_object`). Decoding checks only that the text
    /// is a JSON object and fits the target type.
    pub fn json_object() -> Self {
        Self {
            name: "object".into(),
            schema: None,
            strict: false,
        }
    }

    /// JSON matching `schema`, enforced strictly by the server. The schema is normalized
    /// the same way tool schemas are (inlined `$ref`s, closed objects).
    ///
    /// Fails with [`OutputError::UnsupportedKeyword`] when the schema uses `pattern`
    /// anywhere: it cannot be enforced locally, so it is rejected instead of ignored.
    pub fn json_schema(name: impl Into<String>, schema: Value) -> Result<Self, OutputError> {
        let schema = normalize_output_schema(&schema);
        reject_unsupported(&schema)?;
        Ok(Self {
            name: name.into(),
            schema: Some(schema),
            strict: true,
        })
    }

    /// JSON matching the schema derived from `T`.
    ///
    /// Fails like [`json_schema`](Self::json_schema) when the derived schema uses `pattern`.
    pub fn for_type<T: JsonSchema>(name: impl Into<String>) -> Result<Self, OutputError> {
        let schema = schema_for_output::<T>();
        reject_unsupported(&schema)?;
        Ok(Self {
            name: name.into(),
            schema: Some(schema),
            strict: true,
        })
    }

    /// Whether to ask the server to enforce the schema strictly (default `true`). Turn it
    /// off for a server that rejects `strict`; decoding still validates.
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// The request half, for [`ChatRequest::response_format`](crate::model::ChatRequest).
    pub fn response_format(&self) -> ResponseFormat {
        match &self.schema {
            None => ResponseFormat::JsonObject,
            Some(schema) => ResponseFormat::JsonSchema {
                name: self.name.clone(),
                schema: schema.clone(),
                strict: self.strict,
            },
        }
    }

    /// Validate `text` against the schema and decode it into `T`.
    ///
    /// A single markdown code fence around the JSON is tolerated, since local models add
    /// one even when constrained.
    pub fn decode<T: DeserializeOwned>(&self, text: &str) -> Result<T, OutputError> {
        let body = strip_fence(text.trim());
        if body.is_empty() {
            return Err(OutputError::Empty);
        }
        let value: Value =
            serde_json::from_str(body).map_err(|e| OutputError::NotJson(e.to_string()))?;
        let fallback = json!({"type": "object"});
        validate_args(self.schema.as_ref().unwrap_or(&fallback), &value)?;
        serde_json::from_value(value).map_err(|e| OutputError::Decode(e.to_string()))
    }

    /// Decode the text of a completed model reply. A reply that stopped at the token limit
    /// is [`OutputError::Truncated`] without looking at its (partial) text.
    pub fn decode_chat<T: DeserializeOwned>(
        &self,
        response: &ChatResponse,
    ) -> Result<T, OutputError> {
        if response.finish_reason == FinishReason::MaxTokens {
            return Err(OutputError::Truncated);
        }
        self.decode(response.message.content())
    }
}

/// Schema keywords the local validator cannot enforce and so refuses to accept.
const UNSUPPORTED_KEYWORDS: [&str; 1] = ["pattern"];

/// Reject a schema that uses an unsupported keyword as a keyword. Property names are
/// data: only the schema positions are walked.
fn reject_unsupported(schema: &Value) -> Result<(), OutputError> {
    let Some(map) = schema.as_object() else {
        return Ok(());
    };
    for keyword in UNSUPPORTED_KEYWORDS {
        if map.contains_key(keyword) {
            return Err(OutputError::UnsupportedKeyword(keyword.to_owned()));
        }
    }
    if let Some(props) = map.get("properties").and_then(Value::as_object) {
        props.values().try_for_each(reject_unsupported)?;
    }
    for key in ["items", "additionalProperties", "not", "if", "then", "else"] {
        if let Some(sub) = map.get(key) {
            reject_unsupported(sub)?;
        }
    }
    for key in ["anyOf", "oneOf", "allOf", "prefixItems"] {
        if let Some(subs) = map.get(key).and_then(Value::as_array) {
            subs.iter().try_for_each(reject_unsupported)?;
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(defs) = map.get(key).and_then(Value::as_object) {
            defs.values().try_for_each(reject_unsupported)?;
        }
    }
    Ok(())
}

/// Remove one surrounding ```` ``` ```` fence (with an optional language tag).
fn strip_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let Some(rest) = rest.strip_suffix("```") else {
        return text;
    };
    // Drop the language tag line.
    match rest.split_once('\n') {
        Some((_tag, body)) => body.trim(),
        None => rest.trim(),
    }
}

/// Why a completed reply did not become typed data.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum OutputError {
    /// The model call itself failed.
    #[error("model call failed: {0}")]
    Model(ModelError),
    /// The reply stopped at the token limit, so the JSON is incomplete.
    #[error("output was truncated at the token limit")]
    Truncated,
    /// The run did not end with a completed answer (cancelled, out of iterations), so its
    /// final text is not an answer even if it looks like JSON.
    #[error("the run did not finish with a complete answer: {0}")]
    Incomplete(FinishReason),
    /// The run ended without the terminal submit tool.
    #[error("the run ended without a submission")]
    MissingSubmission,
    /// There was no text to decode.
    #[error("the model produced no output")]
    Empty,
    /// The text is not valid JSON.
    #[error("output is not valid JSON: {0}")]
    NotJson(String),
    /// The JSON does not match the schema.
    #[error("output does not match the schema: {0}")]
    Schema(#[from] ValidationError),
    /// The schema uses a keyword the local validator cannot enforce.
    #[error("the schema uses `{0}`, which cannot be enforced; remove it")]
    UnsupportedKeyword(String),
    /// The JSON matches the schema but does not fit the target Rust type.
    #[error("output does not fit the target type: {0}")]
    Decode(String),
}
