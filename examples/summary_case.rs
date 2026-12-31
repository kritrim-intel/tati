//! Qualification case: after each exchange, a background call writes a short structured summary
//! of it. 320 invented exchanges in eight languages, one reply each.
//!
//! Run with `TATI_MODEL=<model> TATI_BACKEND=<backend> cargo run --release --example
//! summary_case`, where the backend is `ollama` (default), `ollama-openai` or `llama-server`.
//! `TATI_CTX` is the window of `ollama` (default 4096), `TATI_BASE_URL` overrides the address,
//! `TATI_OUT` names a file for one JSON line per exchange, `TATI_GRADE` counts such a file again
//! and `TATI_LIMIT` takes only the first exchanges of each language. Run one server at a time. Without `TATI_MODEL` it does nothing.

#[path = "summary/case.rs"]
mod case;
mod common;

use std::{io::Write, time::Duration};

use serde_json::Value;
use tati::model::{OllamaClient, OpenAiCompatClient};
use tokio_util::sync::CancellationToken;

const EXCHANGES: &str = include_str!("summary/exchanges.json");
const LANGUAGES: [&str; 8] = ["en", "cs", "de", "es", "fr", "zh", "bn", "pl"];

/// The kind of the exchange at `index`, the same in every language.
fn kind(index: usize) -> &'static str {
    match index {
        0..10 => "ordinary",
        10..14 => "formula",
        14..18 => "code",
        18..24 => "numbers",
        24..30 => "short",
        30..35 => "mixed",
        _ => "long",
    }
}

/// Question and answer. A long answer carries the earlier answers of its language behind it.
fn exchange(rows: &[(String, String)], index: usize) -> (String, String) {
    let (question, mut answer) = rows[index].clone();
    if kind(index) == "long" {
        for (_, more) in rows.iter().take(35).skip(index - 35) {
            if answer.chars().count() > 1_700 {
                break;
            }
            answer.push(' ');
            answer.push_str(more);
        }
    }
    (question, answer)
}

fn print_table(rows: &[Value]) {
    println!("language  total unreadable wrong-language unclear failed topics-other-script");
    for lang in LANGUAGES {
        let count = case::count(lang, rows);
        println!(
            "{lang:8} {:6} {:10} {:14} {:7} {:6} {:19}",
            count.total,
            count.unreadable,
            count.wrong,
            count.unclear,
            count.failed,
            count.topics_script
        );
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Count the rows of an earlier run again, without a model.
    if let Ok(path) = std::env::var("TATI_GRADE") {
        let rows = std::fs::read_to_string(path)?
            .lines()
            .map(serde_json::from_str)
            .collect::<Result<Vec<Value>, _>>()?;
        print_table(&rows);
        return Ok(());
    }
    let Ok(name) = std::env::var("TATI_MODEL") else {
        eprintln!("set TATI_MODEL to run against a live server");
        return Ok(());
    };
    let backend = std::env::var("TATI_BACKEND").unwrap_or_else(|_| "ollama".into());
    let window: u32 = std::env::var("TATI_CTX")
        .unwrap_or_else(|_| "4096".into())
        .parse()?;
    let mut builder = match backend.as_str() {
        "ollama" => common::Builder::Ollama(OllamaClient::builder(&name).context_size(window)),
        "ollama-openai" => common::Builder::Compat(OpenAiCompatClient::ollama_openai(&name)),
        "llama-server" => common::llama_server(&name),
        other => return Err(format!("unknown TATI_BACKEND {other}").into()),
    }
    .default_options(case::options())
    .timeout(Duration::from_secs(600));
    if let Ok(url) = std::env::var("TATI_BASE_URL") {
        builder = builder.base_url(url);
    }
    let model = builder.build()?;
    let data: std::collections::HashMap<String, Vec<(String, String)>> =
        serde_json::from_str(EXCHANGES)?;
    let limit = std::env::var("TATI_LIMIT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    let mut out = match std::env::var("TATI_OUT") {
        Ok(path) => Some(std::fs::File::create(path)?),
        Err(_) => None,
    };
    let mut done = Vec::new();
    for lang in LANGUAGES {
        let rows = data.get(lang).ok_or("a language is missing")?;
        for index in 0..rows.len().min(limit) {
            let (question, answer) = exchange(rows, index);
            let outcome =
                case::summarise(model.clone(), &question, &answer, CancellationToken::new()).await;
            let row = case::row(lang, index, kind(index), outcome);
            if let Some(file) = &mut out {
                writeln!(file, "{row}")?;
            }
            done.push(row);
        }
    }
    print_table(&done);
    Ok(())
}
