//! Embed a few texts with a local model and rank them against a question.
//!
//! Run with `TATI_EMBED_MODEL=<model> cargo run --example embeddings`. Optional variables:
//! `TATI_BACKEND` (`ollama`, the default, or `llama-server`) and `TATI_BASE_URL`.

use tati::model::{EmbeddingModel, OpenAiCompatEmbedder};

fn cosine(a: &[f32], b: &[f32]) -> f32 {
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(x, y)| x * y).sum::<f32>();
    dot(a, b) / (dot(a, a) * dot(b, b)).sqrt()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(model) = std::env::var("TATI_EMBED_MODEL") else {
        eprintln!("set TATI_EMBED_MODEL, for example TATI_EMBED_MODEL=nomic-embed-text");
        return Ok(());
    };
    let mut builder = match std::env::var("TATI_BACKEND").as_deref() {
        Ok("llama-server") => OpenAiCompatEmbedder::llama_server(&model),
        _ => OpenAiCompatEmbedder::ollama(&model),
    };
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    let embedder = builder.build()?;

    let question = "Where does the cat sleep?";
    let notes = [
        "The cat likes to nap on the couch.",
        "Invoices are due at the end of the month.",
        "The build runs every night at two.",
    ];
    let mut texts = vec![question.to_owned()];
    texts.extend(notes.map(String::from));
    let response = embedder.embed(texts).await?;

    let mut ranked: Vec<(f32, &str)> = response.vectors[1..]
        .iter()
        .zip(notes)
        .map(|(v, note)| (cosine(&response.vectors[0], v), note))
        .collect();
    ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("{question}");
    for (score, note) in ranked {
        println!("  {score:.3}  {note}");
    }
    println!(
        "{} tokens in {:?}",
        response.input_tokens, response.duration
    );
    Ok(())
}
