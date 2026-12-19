//! Durable session runs require exclusive ownership across independent store handles.
use tati::session::{FileSessionStore, SessionError, SessionId, SessionStore};

#[tokio::test]
async fn session_run_claim_excludes_other_runs_until_released() {
    let dir = std::env::temp_dir().join(format!("tati-run-claim-{}", std::process::id()));
    let first = FileSessionStore::new(&dir);
    let second = FileSessionStore::new(&dir);
    let session = SessionId::new("case-sensitive").unwrap();
    let other = SessionId::new("other").unwrap();
    let run = SessionId::new("run-1").unwrap();
    let next = SessionId::new("run-2").unwrap();
    let claim = first.claim_run(&session, &run).await.unwrap();
    assert!(matches!(
        second.claim_run(&session, &next).await,
        Err(SessionError::Busy { .. })
    ));
    let independent = second.claim_run(&other, &run).await.unwrap();
    drop(independent);
    drop(claim);
    let released = second.claim_run(&session, &next).await.unwrap();
    drop(released);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn claim_in_child() {
    let Some(dir) = std::env::var_os("TATI_CLAIM_CHILD_DIR") else {
        return;
    };
    let store = FileSessionStore::new(dir);
    let id = SessionId::new("shared").unwrap();
    let run = SessionId::new("child").unwrap();
    assert!(matches!(
        store.claim_run(&id, &run).await,
        Err(SessionError::Busy { .. })
    ));
}

#[tokio::test]
async fn claim_excludes_a_separate_process() {
    let dir = std::env::temp_dir().join(format!("tati-run-claim-process-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let id = SessionId::new("shared").unwrap();
    let run = SessionId::new("parent").unwrap();
    let claim = store.claim_run(&id, &run).await.unwrap();
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "claim_in_child"])
        .env("TATI_CLAIM_CHILD_DIR", &dir)
        .status()
        .unwrap();
    assert!(status.success());
    drop(claim);
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn claim_handles_long_and_case_distinct_session_ids() {
    let dir = std::env::temp_dir().join(format!("tati-run-claim-long-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let upper = SessionId::new("A".repeat(128)).unwrap();
    let lower = SessionId::new("a".repeat(128)).unwrap();
    let run = SessionId::new("run").unwrap();
    let upper_claim = store.claim_run(&upper, &run).await.unwrap();
    let lower_claim = store.claim_run(&lower, &run).await.unwrap();
    drop((upper_claim, lower_claim));
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn claim_paths_distinguish_dot_and_device_name_chunks() {
    let dir = std::env::temp_dir().join(format!("tati-run-claim-dots-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let prefix = "a".repeat(118);
    let ids = [
        prefix.clone(),
        format!("{prefix}."),
        format!("{prefix}.."),
        format!("{prefix}CON"),
    ];
    let run = SessionId::new("run").unwrap();
    let mut claims = Vec::new();
    for id in ids {
        claims.push(
            store
                .claim_run(&SessionId::new(id).unwrap(), &run)
                .await
                .unwrap(),
        );
    }
    drop(claims);
    std::fs::remove_dir_all(dir).unwrap();
}
