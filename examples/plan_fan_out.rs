//! Run with: cargo run --features orchestration --example plan_fan_out

use std::{
    num::{NonZeroU8, NonZeroUsize},
    path::Path,
    sync::{Arc, mpsc},
    time::{SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use tati::{
    orchestration::{FanOut, JoinPolicy, PlanReport, SequentialPlanner, Synthesize},
    runtime::ContextBudget,
    testing::{MockModel, Turn},
    workflow::{
        CheckpointStore, FileCheckpointStore, RunId, StepError, TypedOutcome, TypedWorkflow,
        WorkflowEvent, WorkflowEventKind, function_step,
    },
};
use tokio_util::sync::CancellationToken;

fn metadata(event: &WorkflowEvent) -> Option<String> {
    let kind = match &event.kind {
        WorkflowEventKind::StepStarted
        | WorkflowEventKind::StepFinished(_)
        | WorkflowEventKind::FanOut(_)
        | WorkflowEventKind::HistoryTransfer(_)
        | WorkflowEventKind::RecoveryRequired
        | WorkflowEventKind::SynthesisOverflow { .. } => &event.kind,
        _ => return None,
    };
    Some(format!(
        "{:?} {} {:?} {kind:?}",
        event.run_id, event.step, event.attempt
    ))
}

fn workflow(
    dir: &Path,
    model: Arc<MockModel>,
    trace: mpsc::Sender<String>,
) -> Result<TypedWorkflow<Value, PlanReport>, Box<dyn std::error::Error>> {
    let items = Arc::new(FileCheckpointStore::new(dir.join("items")));
    let planner = function_step("planner", |_, _| async {
        Ok(json!({
            "stages": [{
                "worker": "fetch_note",
                "input": [
                    {"id": "delivery", "input": "The parcel arrived."},
                    {"id": "damage", "input": "The box was damaged."},
                    {"id": "signature", "input": null}
                ]
            }],
            "synthesize": "summary"
        }))
    });
    let proof = dir.join("delivery-completed");
    let worker = function_step("fetch_note", move |data, ctx| {
        let proof = proof.clone();
        async move {
            match data["item"].as_str() {
                Some("The parcel arrived.") => {
                    tokio::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(proof)
                        .await
                        .map_err(|error| {
                            StepError::Failed(format!(
                                "delivery item dispatched twice or could not be recorded: {error}"
                            ))
                        })?;
                }
                Some("The box was damaged.") => {
                    let verified: bool =
                        ctx.request("verify-damage", "v1", "Confirm the carrier's damage note.")?;
                    if !verified {
                        return Err(StepError::Failed(
                            "the carrier note could not be verified".into(),
                        ));
                    }
                }
                _ => {
                    return Err(StepError::Failed(
                        "the carrier did not provide this note".into(),
                    ));
                }
            }
            Ok(data["item"].clone())
        }
    });
    let synth = Synthesize::new(
        "summary",
        model,
        "Summarize the carrier notes and account for missing evidence.",
        ContextBudget::new(4096, 256),
    )?;
    let map = FanOut::new(worker, items).join(JoinPolicy::Quorum(
        NonZeroUsize::new(2).unwrap_or(NonZeroUsize::MIN),
    ));
    Ok(SequentialPlanner::new(planner, "parcel-registry-v1")
        .bounds(NonZeroU8::MIN, 0, 0)
        .fan_out(map)
        .synthesizer(synth)
        .observer(move |event| {
            if let Some(line) = metadata(event) {
                let _ = trace.send(line);
            }
        })
        .build("carrier-notes")?)
}

fn synthesis_model() -> Arc<MockModel> {
    Arc::new(MockModel::new([Turn::text(
        "The parcel arrived with damage. No signature was available.",
    )]))
}

async fn pause(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let model = synthesis_model();
    let (trace, lines) = mpsc::channel();
    let flow = workflow(dir, model.clone(), trace)?;
    let outcome = flow
        .run(
            &RunId::new("example")?,
            &FileCheckpointStore::new(dir.join("workflows")),
            &json!("What happened to the parcel?"),
            CancellationToken::new(),
        )
        .await?;
    for line in lines.try_iter() {
        eprintln!("{line}");
    }
    if !matches!(outcome, TypedOutcome::AwaitingAnswers(_)) || model.call_count() != 0 {
        return Err("expected a pause before synthesis".into());
    }
    Ok(())
}

async fn run(dir: &Path) -> Result<PlanReport, Box<dyn std::error::Error>> {
    let executable = std::env::current_exe()?;
    let child_dir = dir.to_owned();
    let status = tokio::task::spawn_blocking(move || {
        std::process::Command::new(executable)
            .arg("--pause")
            .arg(child_dir)
            .status()
    })
    .await??;
    if !status.success() {
        return Err(format!("the first workflow process exited with {status}").into());
    }

    let model = synthesis_model();
    let run = RunId::new("example")?;
    let input = json!("What happened to the parcel?");
    let (trace, lines) = mpsc::channel();
    let flow = workflow(dir, model.clone(), trace)?;
    let store = FileCheckpointStore::new(dir.join("workflows"));
    let pending = flow
        .run(&run, &store, &input, CancellationToken::new())
        .await?;
    let TypedOutcome::AwaitingAnswers(requests) = pending else {
        return Err("expected a saved request after restart".into());
    };
    let answers = [(requests[0].id.clone(), json!(true))]
        .into_iter()
        .collect();
    let result = flow
        .resume(&run, &store, &input, answers, CancellationToken::new())
        .await?;
    for line in lines.try_iter() {
        eprintln!("{line}");
    }
    let TypedOutcome::Completed(report) = result else {
        return Err("expected a completed plan after resume".into());
    };
    assert_eq!(model.call_count(), 1);
    assert!(report.failure.is_none());
    assert!(store.inspect(&run).await?.is_some());
    Ok(report)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    if args.next().is_some_and(|arg| arg == "--pause") {
        let dir = args.next().ok_or("missing checkpoint directory")?;
        return pause(Path::new(&dir)).await;
    }

    let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let dir =
        std::env::temp_dir().join(format!("tati-plan-fan-out-{}-{stamp}", std::process::id()));
    tokio::fs::create_dir(&dir).await?;
    let result = run(&dir).await;
    tokio::fs::remove_dir_all(dir).await?;
    println!("{}", serde_json::to_string_pretty(&result?)?);
    Ok(())
}
