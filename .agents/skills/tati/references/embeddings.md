# Embeddings

Text to vectors with a local model. Contents: use, servers, behavior.

## Use

```rust
use tati::model::{EmbeddingModel, OpenAiCompatEmbedder};

let embedder = OpenAiCompatEmbedder::ollama("nomic-embed-text").build()?;
let response = embedder.embed(texts).await?; // texts: Vec<String>
```

`EmbeddingResponse` has `vectors` (`Vec<Vec<f32>>`, input order), `model`, `input_tokens` and
`duration`. `EmbeddingModel` is object-safe; a fake builds a reply with
`EmbeddingResponse::new(vectors)`.

Builder: `base_url`, `api_key`, `api_key_env`, `timeout`, `batch_size` (64), `http_client`.
Other servers: `OpenAiCompatEmbedder::builder(base_url, model)`. An `https` URL needs the `tls` feature.

## Servers

- Ollama: `ollama pull nomic-embed-text`.
- llama-server: a separate instance with `--embeddings` and an embedding model; set `-ub` as
  large as the longest text. The preset URL is port 8080, so override it.

## Behavior

- All vectors or a `ModelError`. Blank input is refused before any request.
- Too long an input is `ContextOverflow` on llama-server; Ollama cuts it silently (2048 tokens
  for `nomic-embed-text`). Chunk long documents.
- No normalisation, no task prefixes, no retry wrapper, no vector search.
- Feature `tracing`: one `embeddings` span per call, without content.
