//! Embeddings: the [`EmbeddingModel`] trait and [`OpenAiCompatEmbedder`] for the
//! `/embeddings` endpoint of Ollama, `llama-server` and other OpenAI-compatible servers.

use std::fmt;
use std::time::{Duration, Instant, SystemTime};

use async_trait::async_trait;
use reqwest::header::RETRY_AFTER;
use serde_json::{Value, json};

use super::{LLAMA_SERVER_URL, OLLAMA_URL};
use crate::error::ModelError;
use crate::telemetry::Span;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(300);
const DEFAULT_BATCH_SIZE: usize = 64;

/// What one [`EmbeddingModel::embed`] call returned.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EmbeddingResponse {
    /// One vector per text, in the order of the texts, all of the same length. As the server
    /// sent them: tati does not normalise.
    pub vectors: Vec<Vec<f32>>,
    /// The model the server named, or the requested one.
    pub model: String,
    /// Input tokens over all requests; zero when the server does not report them.
    pub input_tokens: u64,
    /// Wall time of the whole call.
    pub duration: Duration,
}

impl EmbeddingResponse {
    /// A response with these vectors and nothing else known, for your own implementations
    /// and fakes.
    pub fn new(vectors: Vec<Vec<f32>>) -> Self {
        Self {
            vectors,
            model: String::new(),
            input_tokens: 0,
            duration: Duration::ZERO,
        }
    }
}

/// A text embedding backend. Object-safe: hold it as `Arc<dyn EmbeddingModel>`.
#[async_trait]
pub trait EmbeddingModel: Send + Sync {
    /// One vector per text, in order. The whole call succeeds or fails; there is no partial
    /// result. An empty list or a blank text is [`ModelError::InvalidRequest`].
    async fn embed(&self, texts: Vec<String>) -> Result<EmbeddingResponse, ModelError>;
}

/// What one request returned.
struct Batch {
    vectors: Vec<Vec<f32>>,
    model: Option<String>,
    input_tokens: u64,
}

/// Builds an [`OpenAiCompatEmbedder`].
#[derive(Clone)]
pub struct OpenAiCompatEmbedderBuilder {
    base_url: String,
    model: String,
    api_key: Option<String>,
    api_key_env: Option<String>,
    timeout: Duration,
    batch_size: usize,
    http: Option<reqwest::Client>,
}

impl OpenAiCompatEmbedderBuilder {
    fn new(base_url: &str, model: &str) -> Self {
        Self {
            base_url: base_url.to_owned(),
            model: model.to_owned(),
            api_key: None,
            api_key_env: None,
            timeout: DEFAULT_TIMEOUT,
            batch_size: DEFAULT_BATCH_SIZE,
            http: None,
        }
    }

    /// Override the base URL (everything before `/embeddings`).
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

    /// Time limit for each request. Default 300 seconds (a cold local model loads slowly).
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Most texts sent in one request (default 64). Requests go one after another.
    pub fn batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    /// Use your own `reqwest::Client` (proxies, TLS, pooling).
    pub fn http_client(mut self, client: reqwest::Client) -> Self {
        self.http = Some(client);
        self
    }

    /// Validate and build the client.
    pub fn build(self) -> Result<OpenAiCompatEmbedder, ModelError> {
        if self.base_url.trim().is_empty() {
            return Err(ModelError::InvalidRequest("base URL is empty".into()));
        }
        if self.model.trim().is_empty() {
            return Err(ModelError::InvalidRequest("model name is empty".into()));
        }
        if self.batch_size == 0 {
            return Err(ModelError::InvalidRequest("batch size is zero".into()));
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
        Ok(OpenAiCompatEmbedder {
            http,
            base_url: self.base_url.trim_end_matches('/').to_owned(),
            model: self.model,
            api_key,
            timeout: self.timeout,
            batch_size: self.batch_size,
        })
    }
}

/// An [`EmbeddingModel`] for any OpenAI-compatible `/embeddings` server.
///
/// `llama-server` serves embeddings only when started with `--embeddings` and an embedding
/// model, so it is usually a second instance on its own port.
///
/// ```
/// use tati::model::OpenAiCompatEmbedder;
///
/// let embedder = OpenAiCompatEmbedder::ollama("nomic-embed-text").build()?;
/// # Ok::<(), tati::error::ModelError>(())
/// ```
#[derive(Clone)]
pub struct OpenAiCompatEmbedder {
    http: reqwest::Client,
    base_url: String,
    model: String,
    api_key: Option<String>,
    timeout: Duration,
    batch_size: usize,
}

impl fmt::Debug for OpenAiCompatEmbedder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenAiCompatEmbedder")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("batch_size", &self.batch_size)
            .finish_non_exhaustive()
    }
}

impl OpenAiCompatEmbedder {
    /// A builder for any server at `base_url`.
    pub fn builder(base_url: &str, model: &str) -> OpenAiCompatEmbedderBuilder {
        OpenAiCompatEmbedderBuilder::new(base_url, model)
    }

    /// Preset for Ollama at [`OLLAMA_URL`].
    pub fn ollama(model: &str) -> OpenAiCompatEmbedderBuilder {
        OpenAiCompatEmbedderBuilder::new(OLLAMA_URL, model)
    }

    /// Preset for `llama-server` at [`LLAMA_SERVER_URL`].
    pub fn llama_server(model: &str) -> OpenAiCompatEmbedderBuilder {
        OpenAiCompatEmbedderBuilder::new(LLAMA_SERVER_URL, model)
    }

    /// The base URL requests go to, without a trailing slash.
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// The model name sent in every request.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// Embed one batch, its vectors in input order.
    async fn batch(&self, texts: &[String]) -> Result<Batch, ModelError> {
        let mut request = self
            .http
            .post(format!("{}/embeddings", self.base_url))
            .json(&json!({"model": self.model, "input": texts, "encoding_format": "float"}));
        if let Some(key) = &self.api_key {
            request = request.bearer_auth(key);
        }
        let exchange = async {
            let response = request
                .send()
                .await
                .map_err(|e| ModelError::Transport(e.to_string()))?;
            let status = response.status();
            let retry_after = response
                .headers()
                .get(RETRY_AFTER)
                .and_then(|v| v.to_str().ok())
                .and_then(|v| super::retry_after::parse(v, SystemTime::now()));
            let body = response
                .text()
                .await
                .map_err(|e| ModelError::Transport(e.to_string()))?;
            if status.is_success() {
                Ok(body)
            } else {
                Err(ModelError::from_http(status.as_u16(), &body, retry_after))
            }
        };
        let body = tokio::time::timeout(self.timeout, exchange)
            .await
            .map_err(|_| ModelError::Transport("timed out waiting for the response".into()))??;
        parse(&body, texts.len())
    }

    async fn all(&self, texts: &[String]) -> Result<EmbeddingResponse, ModelError> {
        let started = Instant::now();
        let mut response = EmbeddingResponse::new(Vec::with_capacity(texts.len()));
        for batch in texts.chunks(self.batch_size) {
            let batch = self.batch(batch).await?;
            response.vectors.extend(batch.vectors);
            response.input_tokens = response.input_tokens.saturating_add(batch.input_tokens);
            if response.model.is_empty() {
                response.model = batch.model.unwrap_or_default();
            }
        }
        let size = response.vectors.first().map_or(0, Vec::len);
        if response.vectors.iter().any(|v| v.len() != size) {
            return Err(decode("vectors differ in length"));
        }
        if response.model.is_empty() {
            response.model.clone_from(&self.model);
        }
        response.duration = started.elapsed();
        Ok(response)
    }
}

#[async_trait]
impl EmbeddingModel for OpenAiCompatEmbedder {
    async fn embed(&self, texts: Vec<String>) -> Result<EmbeddingResponse, ModelError> {
        if texts.is_empty() {
            return Err(ModelError::InvalidRequest("no texts to embed".into()));
        }
        if let Some(at) = texts.iter().position(|t| t.trim().is_empty()) {
            return Err(ModelError::InvalidRequest(format!("text {at} is blank")));
        }
        let span = Span::embeddings();
        let response = span.instrument(self.all(&texts)).await;
        match &response {
            Ok(r) => span.embedded(&r.model, r.input_tokens, r.duration),
            Err(error) => span.failed(error),
        }
        response
    }
}

fn decode(message: &str) -> ModelError {
    ModelError::Decode(format!("embeddings reply: {message}"))
}

/// Read an `/embeddings` reply that should hold `count` vectors.
fn parse(body: &str, count: usize) -> Result<Batch, ModelError> {
    let reply: Value = serde_json::from_str(body).map_err(|_| decode("not JSON"))?;
    let data = reply["data"]
        .as_array()
        .ok_or_else(|| decode("no data array"))?;
    if data.len() != count {
        return Err(decode("wrong number of vectors"));
    }
    let mut vectors = vec![Vec::new(); count];
    for item in data {
        let slot = item["index"]
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| vectors.get_mut(i))
            .filter(|slot| slot.is_empty())
            .ok_or_else(|| decode("missing, repeated or out of range index"))?;
        *slot = item["embedding"]
            .as_array()
            .filter(|values| !values.is_empty())
            .and_then(|values| {
                values
                    .iter()
                    .map(|v| {
                        #[expect(clippy::cast_possible_truncation, reason = "vectors are f32")]
                        let x = v.as_f64()? as f32;
                        x.is_finite().then_some(x)
                    })
                    .collect()
            })
            .ok_or_else(|| decode("a vector is empty or holds a non-number"))?;
    }
    let model = reply["model"].as_str().map(str::to_owned);
    let input_tokens = reply["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
    Ok(Batch {
        vectors,
        model,
        input_tokens,
    })
}
