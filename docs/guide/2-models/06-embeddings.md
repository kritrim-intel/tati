# Embeddings

Turn texts into vectors with a local model, to find text by meaning.

```rust
use tati::model::{EmbeddingModel, OpenAiCompatEmbedder};

let embedder = OpenAiCompatEmbedder::ollama("nomic-embed-text").build()?;
let response = embedder
    .embed(vec!["A cat sleeps.".into(), "A kitten naps.".into()])
    .await?;
assert_eq!(response.vectors.len(), 2);
```

`response` holds one vector per text, in the order of the texts, with the model, the input
tokens and the wall time. Vectors are as the server sent them; normalise them yourself if your
store needs it. Searching them is up to you: tati has no vector store, and
[memory recall](../3-context/03-memory.md) still matches words.

## Start an embedding model

**Ollama** serves one after `ollama pull nomic-embed-text`.

**llama-server** needs `--embeddings` and an embedding model, so it is a second instance next
to your chat server:

```bash
llama-server -hf nomic-ai/nomic-embed-text-v1.5-GGUF:F16 --embeddings \
  -c 8192 -b 8192 -ub 8192 -np 1 --port 8081
```

```rust
let embedder = OpenAiCompatEmbedder::llama_server("nomic-embed-text")
    .base_url("http://localhost:8081/v1") // an https URL needs feature `tls`
    .build()?;
```

The whole of one text must fit the server's batch size (`-ub`), which is why the command above
raises it.

## Batches, errors and limits

- A long list goes in requests of `batch_size` texts (64), one after another.
- The call returns every vector or an error. An empty list or a blank text is
  `InvalidRequest` before anything is sent; a reply with the wrong number of vectors, indexes or
  lengths is `Decode`.
- Errors are `ModelError`, as for chat. A text too long for llama-server is `ContextOverflow`.
  Ollama instead cuts it short without saying so (a 9000-word text with `nomic-embed-text` was
  cut to 2048 tokens), so split long documents yourself.
- There is no retry wrapper for embeddings.

Some models expect a task prefix on each text (`nomic-embed-text` documents
`search_document: ` and `search_query: `). tati adds none.

With the `tracing` feature each call has an `embeddings` span; see
[Observability](../6-quality/04-observability.md).

Live checks are opt-in: set `TATI_LIVE_OLLAMA_EMBED_MODEL` or
`TATI_LIVE_LLAMA_SERVER_EMBED_MODEL` (each with an optional `_URL`) and run
`cargo test --test embedding live -- --nocapture`. A runnable program is
[`examples/embeddings.rs`](../../../examples/embeddings.rs).
