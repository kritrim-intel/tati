//! `OpenAiCompatEmbedder` through the public `EmbeddingModel` trait, against the stub server,
//! plus opt-in live checks.

mod common;

use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use tati::error::ModelError;
use tati::model::{EmbeddingModel, OpenAiCompatEmbedder, OpenAiCompatEmbedderBuilder};

use common::{StubReply, StubServer};

/// A reply holding these vectors, in the given order of `(index, vector)`.
fn reply(data: &[(u64, Value)], tokens: u64) -> StubReply {
    let data: Vec<Value> = data
        .iter()
        .map(|(index, vector)| json!({"object": "embedding", "index": index, "embedding": vector}))
        .collect();
    StubReply::json(json!({
        "object": "list", "model": "served", "data": data,
        "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
    }))
}

fn embedder(stub: &StubServer) -> OpenAiCompatEmbedderBuilder {
    OpenAiCompatEmbedder::llama_server("m").base_url(stub.base_url())
}

fn texts(texts: &[&str]) -> Vec<String> {
    texts.iter().map(|t| (*t).to_owned()).collect()
}

async fn embed_one(answer: StubReply) -> ModelError {
    let stub = StubServer::start(vec![answer]).await;
    let model = embedder(&stub).build().unwrap();
    model.embed(texts(&["a"])).await.unwrap_err()
}

#[tokio::test]
async fn vectors_come_back_in_the_order_of_the_texts() {
    let stub = StubServer::start(vec![reply(
        &[(1, json!([0.0, 2.0])), (0, json!([1.0, 0.0]))],
        7,
    )])
    .await;
    let model: Arc<dyn EmbeddingModel> =
        Arc::new(embedder(&stub).api_key("SECRET-KEY").build().unwrap());

    let response = model.embed(texts(&["first", "second"])).await.unwrap();

    assert_eq!(response.vectors, [vec![1.0, 0.0], vec![0.0, 2.0]]);
    assert_eq!(response.model, "served");
    assert_eq!(response.input_tokens, 7);
    assert!(response.duration > Duration::ZERO);
    let request = &stub.requests()[0];
    assert_eq!(request.path, "/v1/embeddings");
    assert_eq!(request.body["model"], "m");
    assert_eq!(request.body["input"], json!(["first", "second"]));
    assert_eq!(request.headers["authorization"], "Bearer SECRET-KEY");
}

#[test]
fn debug_output_hides_the_key() {
    let model = OpenAiCompatEmbedder::ollama("m")
        .api_key("SECRET-KEY")
        .build()
        .unwrap();
    assert!(!format!("{model:?}").contains("SECRET"));
}

#[tokio::test]
async fn long_lists_are_split_and_the_tokens_added_up() {
    let stub = StubServer::start(vec![
        reply(&[(0, json!([1.0])), (1, json!([2.0]))], 4),
        reply(&[(0, json!([3.0]))], 2),
    ])
    .await;
    let model = embedder(&stub).batch_size(2).build().unwrap();

    let response = model.embed(texts(&["a", "b", "c"])).await.unwrap();

    assert_eq!(response.vectors, [vec![1.0], vec![2.0], vec![3.0]]);
    assert_eq!(response.input_tokens, 6);
    let sent: Vec<Value> = stub
        .requests()
        .iter()
        .map(|r| r.body["input"].clone())
        .collect();
    assert_eq!(sent, [json!(["a", "b"]), json!(["c"])]);
}

#[tokio::test]
async fn a_failed_batch_fails_the_whole_call() {
    let stub = StubServer::start(vec![
        reply(&[(0, json!([1.0]))], 1),
        StubReply::text(503, "loading"),
    ])
    .await;
    let model = embedder(&stub).batch_size(1).build().unwrap();

    let error = model.embed(texts(&["a", "b"])).await.unwrap_err();

    assert!(
        matches!(error, ModelError::Api { status: 503, .. }),
        "{error:?}"
    );
}

#[tokio::test]
async fn bad_input_is_refused_before_any_request() {
    let stub = StubServer::start(vec![]).await;
    let model = embedder(&stub).build().unwrap();

    for input in [texts(&[]), texts(&["a", "  "])] {
        let error = model.embed(input).await.unwrap_err();
        assert!(matches!(error, ModelError::InvalidRequest(_)), "{error:?}");
    }
    assert!(stub.requests().is_empty());
    assert!(embedder(&stub).batch_size(0).build().is_err());
}

#[tokio::test]
async fn bad_replies_are_decode_errors() {
    let answers = [
        StubReply::text(200, "not json"),
        StubReply::json(json!({"object": "list"})),
        reply(&[], 0),
        reply(&[(0, json!([1.0])), (1, json!([1.0]))], 0),
        reply(&[(1, json!([1.0]))], 0),
        reply(&[(0, json!([]))], 0),
        reply(&[(0, json!(["x"]))], 0),
        reply(&[(0, json!([1e300]))], 0),
        reply(&[(0, json!("AAAA"))], 0),
    ];
    for answer in answers {
        let error = embed_one(answer).await;
        assert!(matches!(error, ModelError::Decode(_)), "{error:?}");
    }
}

#[tokio::test]
async fn repeated_indexes_and_unequal_lengths_are_decode_errors() {
    let stub = StubServer::start(vec![
        reply(&[(0, json!([1.0])), (0, json!([1.0]))], 0),
        reply(&[(0, json!([1.0])), (1, json!([1.0, 2.0]))], 0),
        reply(&[(0, json!([1.0]))], 0),
        reply(&[(0, json!([1.0, 2.0]))], 0),
    ])
    .await;
    let whole = embedder(&stub).build().unwrap();
    let single = embedder(&stub).batch_size(1).build().unwrap();

    for model in [&whole, &whole, &single] {
        let error = model.embed(texts(&["a", "b"])).await.unwrap_err();
        assert!(matches!(error, ModelError::Decode(_)), "{error:?}");
    }
}

#[tokio::test]
async fn an_input_too_long_for_the_server_is_a_context_overflow() {
    let message = "input (9002 tokens) is too large to process. increase the physical batch size";
    let error = embed_one(StubReply::status(
        500,
        json!({"error": {"code": 500, "message": message, "type": "server_error"}}),
    ))
    .await;
    assert!(matches!(error, ModelError::ContextOverflow(_)), "{error:?}");
}

#[tokio::test]
async fn a_server_that_does_not_answer_times_out() {
    let stub = StubServer::start(vec![
        reply(&[(0, json!([1.0]))], 1).delayed(Duration::from_secs(5)),
    ])
    .await;
    let model = embedder(&stub)
        .timeout(Duration::from_millis(50))
        .build()
        .unwrap();

    let error = model.embed(texts(&["a"])).await.unwrap_err();

    assert!(matches!(error, ModelError::Transport(_)), "{error:?}");
}

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

// Live checks, opt-in: set TATI_LIVE_<BACKEND>_EMBED_MODEL (and optionally
// TATI_LIVE_<BACKEND>_EMBED_URL).
async fn live(backend: &str, preset: fn(&str) -> OpenAiCompatEmbedderBuilder) {
    let var = |name: &str| {
        std::env::var(format!("TATI_LIVE_{backend}_EMBED_{name}"))
            .ok()
            .filter(|v| !v.is_empty())
    };
    let Some(name) = var("MODEL") else {
        return;
    };
    let mut builder = preset(&name).batch_size(2);
    if let Some(url) = var("URL") {
        builder = builder.base_url(url);
    }
    let response = builder
        .build()
        .unwrap()
        .embed(texts(&[
            "A cat sleeps on the sofa.",
            "A kitten naps on the couch.",
            "The invoice is due at the end of the month.",
        ]))
        .await
        .unwrap();

    let v = &response.vectors;
    let (near, far) = (cosine(&v[0], &v[1]), cosine(&v[0], &v[2]));
    println!(
        "{backend}: {} dimensions, {} tokens, {:?}, related {near:.3}, unrelated {far:.3}",
        v[0].len(),
        response.input_tokens,
        response.duration
    );
    assert!(near > far);
}

#[tokio::test]
async fn live_ollama_embeddings() {
    live("OLLAMA", OpenAiCompatEmbedder::ollama).await;
}

#[tokio::test]
async fn live_llama_server_embeddings() {
    live("LLAMA_SERVER", OpenAiCompatEmbedder::llama_server).await;
}
