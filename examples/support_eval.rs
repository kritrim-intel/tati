//! Offline support-agent evaluation: `cargo run --features eval --example support_eval`.
use std::{num::NonZeroUsize, sync::Arc};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::{
    agent::Agent,
    eval::{
        Case, Check, Dataset, EvalSnapshotStore, EvaluationSnapshot, ExpectedToolCall,
        SnapshotStore,
    },
    message::ToolCall,
    testing::{MockModel, Turn},
    tool::{Tool, ToolContext, ToolError, ToolOutput},
};

struct OrderLookup;

#[async_trait]
impl Tool for OrderLookup {
    fn name(&self) -> &str {
        "lookup_order"
    }
    fn description(&self) -> &str {
        "Look up a synthetic order by ID."
    }
    fn parameters(&self) -> Value {
        json!({"type":"object", "properties":{"id":{"type":"string"}}, "required":["id"]})
    }
    async fn call(&self, args: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
        let status = match args["id"].as_str() {
            Some("A100") => "shipped",
            Some("B200") => "processing",
            _ => return Err(ToolError::msg("unknown order")),
        };
        Ok(ToolOutput::new(status))
    }
}

fn agent(candidate: bool) -> Result<Agent, tati::agent::AgentBuildError> {
    let mut turns = Vec::new();
    for _ in 0..2 {
        for (id, answer) in [
            ("A100", "Order A100 is shipped."),
            (
                "B200",
                if candidate {
                    "Order B200 is processing."
                } else {
                    "Order B200 is shipped."
                },
            ),
        ] {
            turns.push(Turn::tool_calls(vec![ToolCall::new(
                "lookup",
                "lookup_order",
                json!({"id": id}),
            )]));
            turns.push(Turn::text(answer));
        }
    }
    Agent::builder("support", Arc::new(MockModel::new(turns)))
        .instructions("Look up each order before reporting its status.")
        .tool(OrderLookup)
        .build()
}

fn dataset() -> Dataset {
    Dataset {
        name: "synthetic order support".into(),
        cases: [
            ("shipped order", "A100", "Order A100 is shipped.", "shipped"),
            (
                "processing order",
                "B200",
                "Order B200 is processing.",
                "processing",
            ),
        ]
        .into_iter()
        .map(|(name, id, answer, status)| Case {
            name: name.into(),
            task: format!("What is the status of order {id}?"),
            checks: vec![
                Check::AnswerEquals(answer.into()),
                Check::ToolCallsWithArguments(vec![ExpectedToolCall {
                    name: "lookup_order".into(),
                    arguments: json!({"id": id}),
                }]),
                Check::ToolResultEquals {
                    tool_name: "lookup_order".into(),
                    content: status.into(),
                },
                Check::NoToolErrors,
            ],
            rubric: None,
        })
        .collect(),
    }
}

fn show(label: &str, snapshot: &EvaluationSnapshot) {
    println!("{label}: {:?} pass rate", snapshot.report.pass_rate());
    for (index, run) in snapshot.report.runs.iter().enumerate() {
        for case in &run.cases {
            println!(
                "  run {} {}: {}",
                index + 1,
                case.name,
                if case.failures.is_empty() {
                    "PASS".into()
                } else {
                    format!("FAIL: {}", case.failures.join("; "))
                }
            );
        }
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dataset = dataset();
    let repeats = NonZeroUsize::new(2).ok_or("invalid repeat count")?;
    let baseline = dataset.run_snapshot(&agent(false)?, None, repeats).await;
    let candidate = dataset.run_snapshot(&agent(true)?, None, repeats).await;
    let path = std::env::temp_dir().join(format!(
        "tati-support-eval-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    tokio::fs::create_dir(&path).await?;
    let result = run_with_store(&path, &baseline, &candidate).await;
    let cleanup = tokio::fs::remove_dir_all(&path).await;
    result?;
    cleanup?;
    Ok(())
}

async fn run_with_store(
    path: &std::path::Path,
    baseline: &EvaluationSnapshot,
    candidate: &EvaluationSnapshot,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = SnapshotStore::new(path);
    let backend: &dyn EvalSnapshotStore = &store;
    backend.save("baseline", baseline).await?;
    backend.save("candidate", candidate).await?;
    let baseline = backend.load("baseline").await?;
    let candidate = backend.load("candidate").await?;
    println!("Saved and reloaded: {:?}", backend.list().await?);
    show("Baseline", &baseline);
    show("Candidate", &candidate);
    let comparison = baseline.compare(&candidate)?;
    println!(
        "Overall: {}/{} -> {}/{} ({:?})",
        comparison.overall.baseline_passed,
        comparison.overall.baseline_total,
        comparison.overall.candidate_passed,
        comparison.overall.candidate_total,
        comparison.overall.direction()
    );
    for case in &comparison.cases {
        println!(
            "  {}: {}/{} -> {}/{} ({:?})",
            case.name,
            case.rate.baseline_passed,
            case.rate.baseline_total,
            case.rate.candidate_passed,
            case.rate.candidate_total,
            case.rate.direction()
        );
    }
    Ok(())
}
