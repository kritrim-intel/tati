//! A workflow with a parallel group and a branch that resumes after a failure.
//!
//! No model is needed. The first run fails at `charge`; the second run with the same run id
//! skips the finished nodes and reruns only `charge`. Run with:
//!
//! ```bash
//! cargo run --example durable_workflow
//! ```

use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::{Value, json};
use tati::workflow::{
    CheckpointStore, FileCheckpointStore, RunId, Step, StepError, Workflow, function_step,
};
use tokio_util::sync::CancellationToken;

fn boxed(step: impl Step + 'static) -> Box<dyn Step> {
    Box::new(step)
}

fn build(charge_fails: &'static AtomicBool) -> Result<Workflow, Box<dyn std::error::Error>> {
    let workflow = Workflow::builder("order")
        .version("1")
        // Both checks read the same order and run at the same time.
        .parallel(
            "checks",
            vec![
                boxed(function_step("stock", |order: Value, _| async move {
                    Ok(json!({"in_stock": order["qty"].as_u64().unwrap_or(0) <= 10}))
                })),
                boxed(function_step("address", |order: Value, _| async move {
                    Ok(json!({"valid": order["address"].is_string()}))
                })),
            ],
        )
        // Pick the shipping method from the input (the group's output is the next input).
        .branch(
            "ship",
            |checks: &Value| {
                let ok = checks["stock"]["in_stock"] == json!(true)
                    && checks["address"]["valid"] == json!(true);
                Some(if ok { "courier" } else { "hold" }.to_owned())
            },
            vec![
                boxed(function_step("courier", |_: Value, _| async move {
                    Ok(json!({"status": "shipping"}))
                })),
                boxed(function_step("hold", |_: Value, _| async move {
                    Ok(json!({"status": "held for review"}))
                })),
            ],
        )
        .step(function_step(
            "charge",
            move |result: Value, ctx| async move {
                println!(
                    "charge attempt {:?}, idempotency key {:?}",
                    ctx.attempt(),
                    ctx.idempotency_key()
                );
                if charge_fails.swap(false, Ordering::SeqCst) {
                    return Err(StepError::Failed("payment gateway timed out".into()));
                }
                Ok(json!({"charged": true, "shipping": result["status"]}))
            },
        ))
        .build()?;
    Ok(workflow)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    static CHARGE_FAILS: AtomicBool = AtomicBool::new(true);

    let dir = std::env::temp_dir().join("tati-durable-workflow-example");
    let store = FileCheckpointStore::new(&dir);
    let run = RunId::new("order-1001")?;
    let order = json!({"qty": 2, "address": "12 Mill Lane"});

    let workflow = build(&CHARGE_FAILS)?;
    let first = workflow
        .run_resumable(&run, &store, order.clone(), CancellationToken::new())
        .await?;
    println!("first run completed: {}", first.is_completed());
    if let Some(outcome) = first.step("charge") {
        println!("charge: {outcome:?}");
    }

    println!("checkpoint: {:?}", store.inspect(&run).await?);

    // The same run id resumes: checks and ship are reported from the checkpoint, only charge runs.
    let resumed = workflow
        .run_resumable(&run, &store, order, CancellationToken::new())
        .await?;
    println!("resumed run completed: {}", resumed.is_completed());
    println!("result: {}", resumed.value().unwrap_or(&Value::Null));

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
