//! Error types: the crate-wide [`enum@Error`] and the model-layer [`ModelError`].

use std::time::Duration;

use serde_json::Value;
use thiserror::Error;

use crate::tool::ToolSetError;

/// Errors from a model backend, converted at the client boundary so no HTTP library error
/// reaches agent code.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum ModelError {
    /// The server throttled the request.
    #[error("rate limited{}: {message}", fmt_retry(*.retry_after))]
    RateLimit {
        /// How long the server asked the caller to wait, when it said.
        retry_after: Option<Duration>,
        /// Server message.
        message: String,
    },
    /// The prompt does not fit the model's context window. Trim history and retry.
    #[error("context window exceeded: {0}")]
    ContextOverflow(String),
    /// The part of a request that can never be trimmed (system prompt, tool schemas,
    /// response format, the current task) does not fit the configured context budget.
    /// Found before anything is sent; see `ContextPolicy`. Counts are estimated tokens.
    #[error(
        "context budget exceeded: the request needs about {required} tokens, {available} are available"
    )]
    ContextBudgetExceeded {
        /// Estimated tokens the protected payload needs.
        required: usize,
        /// Tokens the budget allows for a request.
        available: usize,
    },
    /// The server could not get the memory to load or run the model. It is not retried: the
    /// same request needs the same memory. Use a smaller model or window, or free memory.
    #[error("out of memory: {0}")]
    OutOfMemory(String),
    /// Missing or rejected credentials.
    #[error("authentication failed: {0}")]
    Auth(String),
    /// The server rejected the request as malformed or unsupported.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// Any other non-success HTTP status.
    #[error("api error {status}: {body}")]
    Api {
        /// HTTP status code.
        status: u16,
        /// Response body or message.
        body: String,
        /// How long the server asked the caller to wait (a `Retry-After` header), when it
        /// said.
        retry_after: Option<Duration>,
    },
    /// The request never completed: connection, TLS, timeout or a dropped stream.
    #[error("transport error: {0}")]
    Transport(String),
    /// The response arrived but could not be parsed.
    #[error("decode error: {0}")]
    Decode(String),
    /// The model ended its turn with no answer text and no tool call (found by the agent
    /// loop). Thinking models sometimes leave the answer in their reasoning.
    #[error("empty reply: the model gave no answer text{}", if *.reasoned { ", only reasoning" } else { "" })]
    EmptyReply {
        /// The reply did hold reasoning text.
        reasoned: bool,
    },
    /// A completed reply asked for a tool call that is malformed: the arguments or the
    /// prompt-JSON envelope are not valid JSON, or (found by the agent loop) the call names
    /// no tool or its arguments fail the schema. Unlike [`ModelError::Decode`] this is
    /// repairable: the agent can show the model what was wrong (see `ToolRepairPolicy`).
    /// Nothing was dispatched.
    #[error("invalid tool call: {message}")]
    InvalidToolCall {
        /// What was wrong, written for the model to read.
        message: String,
        /// The offending reply as text: the envelope, or the reply's text followed by a
        /// note per tool call. It goes back into the history so the model sees its mistake.
        reply: String,
    },
    /// The final answer did not have the shape asked for with `output_checked`, and no
    /// corrective turn was left (found by the agent loop).
    #[error("invalid output: {message}")]
    InvalidOutput {
        /// What was wrong, as told to the model.
        message: String,
        /// The last reply's text.
        reply: String,
    },
}

fn fmt_retry(retry_after: Option<Duration>) -> String {
    match retry_after {
        Some(d) => format!(" (retry after {}s)", d.as_secs()),
        None => String::new(),
    }
}

/// Message fragments that mean the prompt overflowed the context window. Collected from
/// OpenAI, Ollama and llama-server error text.
const OVERFLOW_TEXT: &[&str] = &[
    "context length",
    "context_length_exceeded",
    "maximum context",
    "context window",
    "exceeds the available context size",
    "exceed_context_size",
    "prompt too long",
    "too many tokens",
    "input is too long",
    // llama-server, for an embedding input over its batch size.
    "is too large to process",
];

/// Message fragments that mean the server had no memory for the model. Collected from Ollama
/// and llama-server error text.
const OUT_OF_MEMORY_TEXT: &[&str] = &[
    "requires more system memory",
    "out of memory",
    "unable to allocate",
    "failed to allocate",
    "resource limitations",
];

impl ModelError {
    /// Classify a failed HTTP response. Pure: it looks only at the status, the provider
    /// error code (or type), the message text and an optional retry-after hint.
    ///
    /// Order matters: overflow is checked before the generic 400 bucket because servers
    /// report it as a 400 (or 413).
    pub fn classify(
        status: u16,
        code: Option<&str>,
        message: &str,
        retry_after: Option<Duration>,
    ) -> ModelError {
        let text = message.to_lowercase();
        let code = code.map(str::to_lowercase);
        let code = code.as_deref().unwrap_or("");

        // A 408 is a transient timeout whatever its body says, so it stays retryable.
        if status == 408 {
            return ModelError::Api {
                status,
                body: message.to_owned(),
                retry_after,
            };
        }
        // Before overflow and rate limits: a failed load can name the context size.
        // A throttled server stays retryable, whatever it says it ran short of.
        if status != 429 && OUT_OF_MEMORY_TEXT.iter().any(|p| text.contains(p)) {
            return ModelError::OutOfMemory(message.to_owned());
        }
        if status == 413
            || OVERFLOW_TEXT
                .iter()
                .any(|p| text.contains(p) || code.contains(p))
        {
            return ModelError::ContextOverflow(message.to_owned());
        }
        if status == 429 || code.contains("rate_limit") || text.contains("rate limit") {
            return ModelError::RateLimit {
                retry_after,
                message: message.to_owned(),
            };
        }
        match status {
            401 | 403 => ModelError::Auth(message.to_owned()),
            400 | 404 | 422 => ModelError::InvalidRequest(message.to_owned()),
            _ => ModelError::Api {
                status,
                body: message.to_owned(),
                retry_after,
            },
        }
    }

    /// Classify from a raw response body. Reads the OpenAI-style `{"error": {"message",
    /// "code", "type"}}` envelope when present, otherwise uses the body as the message.
    /// An unclassified error keeps the raw body in [`ModelError::Api`].
    pub fn from_http(status: u16, body: &str, retry_after: Option<Duration>) -> ModelError {
        let parsed: Option<Value> = serde_json::from_str(body).ok();
        let error = parsed.as_ref().and_then(|v| v.get("error"));
        let message = error
            .and_then(|e| e.get("message"))
            .and_then(Value::as_str)
            .or_else(|| error.and_then(Value::as_str))
            .unwrap_or(body);
        let code = error
            .and_then(|e| e.get("code"))
            .and_then(Value::as_str)
            .or_else(|| error.and_then(|e| e.get("type")).and_then(Value::as_str));

        match Self::classify(status, code, message, retry_after) {
            ModelError::Api {
                status,
                retry_after,
                ..
            } => ModelError::Api {
                status,
                body: body.to_owned(),
                retry_after,
            },
            other => other,
        }
    }
}

/// Errors produced by Tati.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum Error {
    /// A model backend failed or returned something unusable.
    #[error("model error: {0}")]
    Model(#[from] ModelError),
    /// A tool was missing, got bad arguments, or failed.
    #[error("tool error: {0}")]
    Tool(#[from] ToolSetError),
    /// An agent run failed.
    #[error("agent error: {0}")]
    Agent(String),
    /// A hook failed; the run was stopped.
    #[error(transparent)]
    Hook(#[from] crate::runtime::HookError),
    /// A paused conversation could not be resumed or run.
    #[error(transparent)]
    Resume(#[from] crate::runtime::ResumeError),
    /// A session could not be loaded or saved.
    #[error(transparent)]
    Session(#[from] crate::session::SessionError),
    /// A workflow was malformed or a step failed.
    #[error("workflow error: {0}")]
    Workflow(String),
}

/// Convenience result alias.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests {
    use super::*;

    const WAIT: Option<Duration> = Some(Duration::from_secs(7));

    #[test]
    fn a_throttled_reply_that_names_memory_stays_a_rate_limit() {
        let error = ModelError::classify(429, None, "rate limited: resource limitations", None);
        assert!(matches!(error, ModelError::RateLimit { .. }), "{error}");
    }

    #[test]
    fn out_of_memory_is_read_from_the_server_text() {
        for body in [
            r#"{"error":"model requires more system memory (5.1 GiB) than is available (2.0 GiB)"}"#,
            r#"{"error":"llama runner process has terminated: cudaMalloc failed: out of memory"}"#,
            r#"{"error":{"message":"unable to allocate CUDA0 buffer"}}"#,
            r#"{"error":{"message":"failed to allocate compute buffers"}}"#,
            r#"{"error":"model failed to load, this may be due to resource limitations"}"#,
        ] {
            assert!(
                matches!(
                    ModelError::from_http(500, body, None),
                    ModelError::OutOfMemory(_)
                ),
                "{body}"
            );
        }
    }

    #[test]
    fn classify_table() {
        // (status, code, message, expected)
        let cases: Vec<(u16, Option<&str>, &str, ModelError)> = vec![
            (
                429,
                None,
                "slow down",
                ModelError::RateLimit {
                    retry_after: WAIT,
                    message: "slow down".into(),
                },
            ),
            (
                200,
                Some("rate_limit_exceeded"),
                "Rate limit reached for requests",
                ModelError::RateLimit {
                    retry_after: WAIT,
                    message: "Rate limit reached for requests".into(),
                },
            ),
            // OpenAI
            (
                400,
                Some("context_length_exceeded"),
                "This model's maximum context length is 8192 tokens.",
                ModelError::ContextOverflow(
                    "This model's maximum context length is 8192 tokens.".into(),
                ),
            ),
            // llama-server
            (
                400,
                Some("exceed_context_size_error"),
                "the request exceeds the available context size, try increasing it",
                ModelError::ContextOverflow(
                    "the request exceeds the available context size, try increasing it".into(),
                ),
            ),
            // Ollama truncation message
            (
                400,
                None,
                "prompt too long; exceeded max context length by 120 tokens",
                ModelError::ContextOverflow(
                    "prompt too long; exceeded max context length by 120 tokens".into(),
                ),
            ),
            (413, None, "", ModelError::ContextOverflow(String::new())),
            (
                401,
                Some("invalid_api_key"),
                "bad key",
                ModelError::Auth("bad key".into()),
            ),
            (403, None, "forbidden", ModelError::Auth("forbidden".into())),
            // Ollama unknown model
            (
                404,
                Some("not_found_error"),
                "model 'nope' not found",
                ModelError::InvalidRequest("model 'nope' not found".into()),
            ),
            // llama-server malformed body
            (
                400,
                Some("invalid_request_error"),
                "Expected 'messages' to be an array",
                ModelError::InvalidRequest("Expected 'messages' to be an array".into()),
            ),
            (
                503,
                None,
                "loading model",
                ModelError::Api {
                    status: 503,
                    body: "loading model".into(),
                    retry_after: WAIT,
                },
            ),
        ];
        for (status, code, message, expected) in cases {
            let got = ModelError::classify(status, code, message, WAIT);
            // Only rate limits carry the hint; normalize the others for comparison.
            assert_eq!(got, expected, "status {status} message {message:?}");
        }
    }

    #[test]
    fn a_408_stays_a_retryable_api_error_whatever_the_body_says() {
        let err = ModelError::classify(408, None, "request exceeds the context length", None);
        assert!(
            matches!(err, ModelError::Api { status: 408, .. }),
            "{err:?}"
        );
    }

    #[test]
    fn rate_limit_keeps_retry_after() {
        let err = ModelError::classify(429, None, "x", Some(Duration::from_secs(3)));
        assert_eq!(
            err,
            ModelError::RateLimit {
                retry_after: Some(Duration::from_secs(3)),
                message: "x".into()
            }
        );
        assert!(err.to_string().contains("retry after 3s"));
    }

    #[test]
    fn from_http_reads_real_ollama_not_found_body() {
        let body = r#"{"error":{"message":"model 'nope' not found","type":"not_found_error","param":null,"code":null}}"#;
        assert_eq!(
            ModelError::from_http(404, body, None),
            ModelError::InvalidRequest("model 'nope' not found".into())
        );
    }

    #[test]
    fn from_http_reads_real_ollama_decode_failure_body() {
        let body = r#"{"error":{"message":"json: cannot unmarshal string into Go struct field ChatCompletionRequest.messages of type []openai.Message","type":"invalid_request_error","param":null,"code":null}}"#;
        let err = ModelError::from_http(400, body, None);
        assert!(matches!(err, ModelError::InvalidRequest(m) if m.starts_with("json: cannot")));
    }

    #[test]
    fn from_http_reads_real_llama_server_bodies() {
        let bad = r#"{"error":{"code":400,"message":"Expected 'messages' to be an array","type":"invalid_request_error"}}"#;
        assert_eq!(
            ModelError::from_http(400, bad, None),
            ModelError::InvalidRequest("Expected 'messages' to be an array".into())
        );
        let overflow = r#"{"error":{"code":400,"message":"the request exceeds the available context size, try increasing it","type":"exceed_context_size_error","n_prompt_tokens":9000,"n_ctx":4096}}"#;
        assert!(matches!(
            ModelError::from_http(400, overflow, None),
            ModelError::ContextOverflow(_)
        ));
    }

    #[test]
    fn from_http_keeps_raw_body_for_unclassified_status() {
        let err = ModelError::from_http(502, "<html>bad gateway</html>", None);
        assert_eq!(
            err,
            ModelError::Api {
                status: 502,
                body: "<html>bad gateway</html>".into(),
                retry_after: None,
            }
        );
    }

    #[test]
    fn crate_error_wraps_model_error() {
        let err: Error = ModelError::Auth("no".into()).into();
        assert_eq!(err.to_string(), "model error: authentication failed: no");
    }
}
