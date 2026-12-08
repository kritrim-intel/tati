//! The [`SessionStore`] trait and the [`Session`] handle.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::{SessionError, SessionId};
use crate::agent::Agent;
use crate::error::Result;
use crate::model::FinishReason;
use crate::runtime::{AgentResponse, Context, INTERRUPTED, ResumeError};

/// The snapshot version [`FileSessionStore`](super::FileSessionStore) writes and reads.
pub const SNAPSHOT_VERSION: u32 = 1;

/// A stored session: the context as of the last save and the revision that produced it.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionSnapshot {
    /// Revision of this snapshot, counting from 1. Pass it to the next
    /// [`save`](SessionStore::save).
    pub revision: u64,
    /// Canonical messages, cumulative usage and metadata.
    pub context: Context,
}

/// Where sessions live. Inject your own to keep them in a database or object store.
///
/// Object-safe, like `ChatModel` and `Tool`. Implementations must make `save` atomic (a
/// failure leaves the previous snapshot readable) and reject a save whose
/// `expected_revision` is not the stored one.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Read the snapshot for `id`. [`SessionError::NotFound`] when there is none.
    async fn load(&self, id: &SessionId) -> std::result::Result<SessionSnapshot, SessionError>;

    /// Replace the snapshot for `id` and return the new revision. `expected_revision` is the
    /// revision the caller loaded, or 0 to create a session that must not exist yet;
    /// anything else than the stored revision is [`SessionError::StaleRevision`].
    async fn save(
        &self,
        id: &SessionId,
        context: &Context,
        expected_revision: u64,
    ) -> std::result::Result<u64, SessionError>;
}

/// A conversation bound to a store and an id: it loads the saved context, runs an agent on
/// it and saves the result.
///
/// Only a run that ends with `FinishReason::EndTurn`, or pauses with `Interrupt`, is committed. For any other outcome (a
/// model error, cancellation, the iteration limit, a context overflow, a pending tool stop)
/// and for a run that died with `Err`, the session keeps its prior context, nothing is saved,
/// and the response is still returned so the caller can inspect it; retrying the same task
/// then does not duplicate the prompt. If the save of a committed run fails, the new context
/// is kept in memory ([`is_saved`](Session::is_saved) is `false`) and
/// [`save`](Session::save) retries it.
pub struct Session {
    store: Arc<dyn SessionStore>,
    id: SessionId,
    context: Context,
    revision: u64,
    saved: bool,
}

impl Session {
    /// Open `id`: resume the stored snapshot, or start empty when there is none.
    pub async fn open(
        store: Arc<dyn SessionStore>,
        id: SessionId,
    ) -> std::result::Result<Self, SessionError> {
        match Self::resume(store.clone(), id.clone()).await {
            Err(SessionError::NotFound(_)) => Ok(Self::fresh(store, id)),
            other => other,
        }
    }

    /// Resume `id`; [`SessionError::NotFound`] when there is no snapshot.
    pub async fn resume(
        store: Arc<dyn SessionStore>,
        id: SessionId,
    ) -> std::result::Result<Self, SessionError> {
        let snapshot = store.load(&id).await?;
        Ok(Self {
            store,
            id,
            context: snapshot.context,
            revision: snapshot.revision,
            saved: true,
        })
    }

    /// Start an empty session; nothing is stored until the first save. Saving fails with
    /// `StaleRevision` if the id already exists.
    pub fn fresh(store: Arc<dyn SessionStore>, id: SessionId) -> Self {
        Self {
            store,
            id,
            context: Context::new(),
            revision: 0,
            saved: false,
        }
    }

    /// The session id.
    pub fn id(&self) -> &SessionId {
        &self.id
    }

    /// The revision last loaded or saved (0 before the first save).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// The current context.
    pub fn context(&self) -> &Context {
        &self.context
    }

    /// Edit the context (for example its metadata). Marks the session unsaved.
    pub fn context_mut(&mut self) -> &mut Context {
        self.saved = false;
        &mut self.context
    }

    /// Whether the in-memory context matches the stored snapshot.
    pub fn is_saved(&self) -> bool {
        self.saved
    }

    /// Answer the questions of a paused session and carry on (see `Agent::resume`), then save
    /// the result, however the resumed run ends.
    ///
    /// The pause is used up in the store before anything runs, so the waiting calls run at
    /// most once: a second handle answering the same pause gets `StaleRevision`. This is as
    /// strong as the store's revision check, and
    /// [`FileSessionStore`](super::FileSessionStore) holds it within one store value only, not
    /// across processes. If the run
    /// then fails, is dropped or the process dies, the stored conversation shows the waiting
    /// calls as unfinished. Answers that do not fit are refused before anything is written.
    pub async fn answer(
        &mut self,
        agent: &Agent,
        answers: impl IntoIterator<Item = (String, Value)>,
    ) -> Result<AgentResponse> {
        let answers: Vec<(String, Value)> = answers.into_iter().collect();
        let pause = self.context.pause.clone();
        let mut checked = pause.clone().ok_or(ResumeError::NotPaused)?;
        checked.answer(answers.clone())?;

        let paused = self.context.clone();
        let mut claimed = paused.clone();
        claimed.pause = None;
        if let Some(pause) = pause {
            claimed.messages.extend(pause.close(INTERRUPTED));
        }
        self.revision = self.store.save(&self.id, &claimed, self.revision).await?;
        self.context = claimed;
        self.saved = true;

        let response = agent.resume(paused, answers).await?;
        self.context = response.context.clone();
        self.saved = false;
        self.save().await?;
        Ok(response)
    }

    /// Run `agent` on `task` with the session's context, then save the result. The agent is
    /// supplied by the caller each time: snapshots carry no agent configuration. Commits only
    /// a run that ends with `EndTurn` or pauses with `Interrupt` (see the type docs).
    pub async fn run(&mut self, agent: &Agent, task: impl Into<String>) -> Result<AgentResponse> {
        let response = agent.run(task, self.context.clone()).await?;
        if !matches!(
            response.finish_reason,
            FinishReason::EndTurn | FinishReason::Interrupt
        ) {
            return Ok(response);
        }
        self.context = response.context.clone();
        self.saved = false;
        self.save().await?;
        Ok(response)
    }

    /// Save the current context. A no-op when it is already saved.
    pub async fn save(&mut self) -> std::result::Result<(), SessionError> {
        if self.saved {
            return Ok(());
        }
        self.revision = self
            .store
            .save(&self.id, &self.context, self.revision)
            .await?;
        self.saved = true;
        Ok(())
    }
}
