use std::sync::Arc;

use serde_json::json;
use thiserror::Error;

use super::{
    Checkpoint, CheckpointEntry, CheckpointError, CheckpointStatus, CheckpointStore, RunId,
};

/// A checkpoint store did not satisfy an execution contract.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum CheckpointConformanceError {
    /// An operation unexpectedly failed.
    #[error("{check}: {source}")]
    Operation {
        /// Check that failed.
        check: &'static str,
        /// Error returned by the store.
        #[source]
        source: CheckpointError,
    },
    /// An operation succeeded or returned a value contrary to the store contract.
    #[error("{0}")]
    Contract(&'static str),
}

fn operation(check: &'static str, source: CheckpointError) -> CheckpointConformanceError {
    CheckpointConformanceError::Operation { check, source }
}

/// Check claim exclusivity, revision fencing, and checkpoint round trips against a store.
///
/// Run this against a disposable store with an unused run ID. It leaves a completed
/// checkpoint behind. Use a multi-thread Tokio runtime to exercise competing writers
/// on separate workers. Backend-specific crash durability still needs separate tests.
pub async fn check_checkpoint_store(
    store: Arc<dyn CheckpointStore>,
    run: &RunId,
) -> Result<(), CheckpointConformanceError> {
    use CheckpointConformanceError::Contract;

    let claim = store.claim(run).await.map_err(|e| operation("claim", e))?;
    if !matches!(store.claim(run).await, Err(CheckpointError::Busy)) {
        return Err(Contract("a second claim must return Busy"));
    }
    if store
        .load(run)
        .await
        .map_err(|e| operation("load", e))?
        .is_some()
    {
        return Err(Contract("the conformance run ID must be unused"));
    }

    if store
        .inspect(run)
        .await
        .map_err(|e| operation("inspect absent", e))?
        .is_some()
    {
        return Err(Contract("inspection must report a missing checkpoint"));
    }

    let mut initial = Checkpoint::new("conformance", json!({"input": 1}), vec!["work".into()]);
    initial.structure = Some(vec![vec!["step".into(), "work".into()]]);
    initial.legacy_structure = false;
    store
        .save(run, &initial)
        .await
        .map_err(|e| operation("initial save", e))?;
    let Some(mut loaded) = store
        .load(run)
        .await
        .map_err(|e| operation("initial reload", e))?
    else {
        return Err(Contract("successful save must be visible to load"));
    };
    initial.revision = 1;
    if loaded != initial {
        return Err(Contract(
            "the first save must preserve the record at revision one",
        ));
    }

    let ready = store
        .inspect(run)
        .await
        .map_err(|e| operation("inspect ready", e))?;
    if !ready.is_some_and(|entry| {
        entry.status == CheckpointStatus::Ready
            && entry.next_node.as_deref() == Some("work")
            && entry.attempts == [0]
    }) {
        return Err(Contract(
            "inspection must report initial readiness and no attempts",
        ));
    }

    loaded.completed.push(CheckpointEntry {
        name: "work".into(),
        output: json!({"value": 2}),
    });
    loaded.attempts = vec![1];
    loaded.status = CheckpointStatus::Completed;
    let mut competing = loaded.clone();
    competing.completed[0].output = json!({"value": 3});
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let mut writers = tokio::task::JoinSet::new();
    for checkpoint in [loaded.clone(), competing] {
        let store = store.clone();
        let run = run.clone();
        let barrier = barrier.clone();
        writers.spawn(async move {
            barrier.wait().await;
            let result = store.save(&run, &checkpoint).await;
            (checkpoint, result)
        });
    }
    let mut winner = None;
    let mut stale = 0;
    while let Some(joined) = writers.join_next().await {
        let (checkpoint, result) = joined.map_err(|_| Contract("save task did not finish"))?;
        match result {
            Ok(()) if winner.is_none() => winner = Some(checkpoint),
            Err(CheckpointError::StaleRevision {
                expected: 1,
                actual: 2,
            }) => stale += 1,
            _ => return Err(Contract("same-revision saves must have exactly one winner")),
        }
    }
    let Some(mut loaded) = winner.filter(|_| stale == 1) else {
        return Err(Contract("same-revision saves must have exactly one winner"));
    };
    loaded.revision = 2;
    if store
        .load(run)
        .await
        .map_err(|e| operation("final reload", e))?
        .as_ref()
        != Some(&loaded)
    {
        return Err(Contract(
            "a fenced save must preserve the winning record and revision",
        ));
    }
    let inspection = store
        .inspect(run)
        .await
        .map_err(|e| operation("inspect", e))?;
    if !inspection.is_some_and(|entry| {
        entry.status == CheckpointStatus::Completed
            && entry.next_node.is_none()
            && entry.attempts == [1]
    }) {
        return Err(Contract(
            "inspection must report the recorded completion and attempts",
        ));
    }

    drop(claim);
    let _released = store
        .claim(run)
        .await
        .map_err(|e| operation("reclaim", e))?;
    Ok(())
}
