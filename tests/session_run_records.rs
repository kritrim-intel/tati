//! Separate run records use session-store CAS and survive a store restart.
use serde_json::json;
use tati::session::{FileSessionStore, SessionError, SessionId, SessionStore};

#[tokio::test]
async fn run_records_are_independent_revision_checked_and_survive_restart() {
    let dir = std::env::temp_dir().join(format!("tati-run-record-{}", std::process::id()));
    let session = SessionId::new("session").unwrap();
    let run = SessionId::new("run").unwrap();
    let other = SessionId::new("other").unwrap();
    let store = FileSessionStore::new(&dir);
    assert!(matches!(
        store.load_run(&session, &run).await,
        Err(SessionError::NotFound(_))
    ));
    assert_eq!(
        store
            .save_run(&session, &run, &json!({"value": 1}), 0)
            .await
            .unwrap(),
        1
    );
    assert_eq!(
        store
            .save_run(&session, &other, &json!({"value": 2}), 0)
            .await
            .unwrap(),
        1
    );
    let reopened = FileSessionStore::new(&dir);
    let loaded = reopened.load_run(&session, &run).await.unwrap();
    assert_eq!(loaded.revision, 1);
    assert_eq!(loaded.data, json!({"value": 1}));
    assert!(matches!(
        reopened.save_run(&session, &run, &json!({}), 0).await,
        Err(SessionError::StaleRevision { .. })
    ));
    assert_eq!(
        reopened
            .save_run(&session, &run, &json!({"value": 3}), 1)
            .await
            .unwrap(),
        2
    );
    reopened.delete_run(&session, &run, 2).await.unwrap();
    assert!(matches!(
        reopened.load_run(&session, &run).await,
        Err(SessionError::NotFound(_))
    ));
    assert_eq!(
        reopened
            .save_run(&session, &run, &json!({"value": 4}), 0)
            .await
            .unwrap(),
        3
    );
    assert!(matches!(
        reopened.delete_run(&session, &run, 2).await,
        Err(SessionError::StaleRevision { id, .. }) if id == "session/run"
    ));
    assert!(matches!(
        reopened.save_run(&session, &run, &json!({"stale":true}), 2).await,
        Err(SessionError::StaleRevision { id, .. }) if id == "session/run"
    ));
    assert_eq!(
        reopened.load_run(&session, &other).await.unwrap().data,
        json!({"value": 2})
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn run_records_do_not_create_or_change_session_snapshots() {
    let dir = std::env::temp_dir().join(format!("tati-run-isolation-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let session = SessionId::new("session").unwrap();
    let run = SessionId::new("run").unwrap();
    let mut context = tati::runtime::Context::new();
    context.metadata.insert("owner".into(), json!("original"));
    store.save(&session, &context, 0).await.unwrap();
    store
        .save_run(&session, &run, &json!({"entry": "record"}), 0)
        .await
        .unwrap();
    let saved = store.load(&session).await.unwrap();
    assert_eq!(saved.revision, 1);
    assert_eq!(saved.context, context);
    assert_eq!(store.list().await.unwrap(), vec![session]);
    std::fs::remove_dir_all(dir).unwrap();
}

struct LegacyStore;

#[async_trait::async_trait]
impl SessionStore for LegacyStore {
    async fn load(&self, _: &SessionId) -> Result<tati::session::SessionSnapshot, SessionError> {
        Err(SessionError::Unsupported("load"))
    }
    async fn save(
        &self,
        _: &SessionId,
        _: &tati::runtime::Context,
        _: u64,
    ) -> Result<u64, SessionError> {
        Err(SessionError::Unsupported("save"))
    }
}

#[tokio::test]
async fn legacy_stores_fail_closed_for_run_records() {
    let id = SessionId::new("id").unwrap();
    assert!(matches!(
        LegacyStore.load_run(&id, &id).await,
        Err(SessionError::Unsupported("load_run"))
    ));
    assert!(matches!(
        LegacyStore.save_run(&id, &id, &json!({}), 0).await,
        Err(SessionError::Unsupported("save_run"))
    ));
    assert!(matches!(
        LegacyStore.delete_run(&id, &id, 0).await,
        Err(SessionError::Unsupported("delete_run"))
    ));
}

#[tokio::test]
async fn longest_run_id_can_be_saved_and_loaded() {
    let dir = std::env::temp_dir().join(format!("tati-run-long-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let session = SessionId::new("session").unwrap();
    let run = SessionId::new("A".repeat(128)).unwrap();
    store
        .save_run(&session, &run, &json!({"value": 1}), 0)
        .await
        .unwrap();
    assert_eq!(
        store.load_run(&session, &run).await.unwrap().data,
        json!({"value": 1})
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn concurrent_run_record_writers_cannot_both_create() {
    let dir = std::env::temp_dir().join(format!("tati-run-cas-{}", std::process::id()));
    let first = FileSessionStore::new(&dir);
    let second = FileSessionStore::new(&dir);
    let session = SessionId::new("session").unwrap();
    let run = SessionId::new("run").unwrap();
    let a = json!({"value": "a"});
    let b = json!({"value": "b"});
    let (a, b) = tokio::join!(
        first.save_run(&session, &run, &a, 0),
        second.save_run(&session, &run, &b, 0)
    );
    assert!(matches!(
        (&a, &b),
        (Ok(1), Err(SessionError::StaleRevision { .. }))
            | (Err(SessionError::StaleRevision { .. }), Ok(1))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}
