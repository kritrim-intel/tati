//! The [`SessionStore`] trait and the [`Session`] handle.

use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use super::{SessionError, SessionId};
use crate::agent::Agent;
use crate::error::{Error, Result};
use crate::model::FinishReason;
use crate::runtime::{AgentEvent, AgentResponse, AgentStream, Context, INTERRUPTED, ResumeError};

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

/// A separate revisioned run record. The runtime validates the data it stores here.
#[derive(Debug, Clone, PartialEq)]
pub struct SessionRunSnapshot {
    /// Revision to pass to the next save or delete.
    pub revision: u64,
    /// Versioned runtime-owned run data.
    pub data: Value,
}

/// Exclusive ownership of a session while a durable run is active.
/// Dropping the guard releases ownership, including after process exit.
pub trait SessionRunClaim: Send + Sync {}

/// Where sessions live. Inject your own to keep them in a database or object store.
///
/// Object-safe, like `ChatModel` and `Tool`. Implementations must make `save` atomic (a
/// failure leaves the previous snapshot readable) and reject a save whose
/// `expected_revision` is not the stored one.
#[async_trait]
pub trait SessionStore: Send + Sync {
    /// Load a run record, independently of the session snapshot.
    async fn load_run(
        &self,
        _session: &SessionId,
        _run: &SessionId,
    ) -> std::result::Result<SessionRunSnapshot, SessionError> {
        Err(SessionError::Unsupported("load_run"))
    }
    /// Atomically replace a run record if its revision matches, returning the new revision.
    async fn save_run(
        &self,
        _session: &SessionId,
        _run: &SessionId,
        _data: &Value,
        _expected_revision: u64,
    ) -> std::result::Result<u64, SessionError> {
        Err(SessionError::Unsupported("save_run"))
    }
    /// Remove a run record if its revision matches.
    async fn delete_run(
        &self,
        _session: &SessionId,
        _run: &SessionId,
        _expected_revision: u64,
    ) -> std::result::Result<(), SessionError> {
        Err(SessionError::Unsupported("delete_run"))
    }
    /// Exclusively claim a session for a durable run. Different runs of the same session
    /// must exclude each other. Stores that do not implement claims fail closed.
    async fn claim_run(
        &self,
        _session: &SessionId,
        _run: &SessionId,
    ) -> std::result::Result<Box<dyn SessionRunClaim>, SessionError> {
        Err(SessionError::Unsupported("claim_run"))
    }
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

    /// The ids of the stored sessions, in order. A store that cannot list returns
    /// [`SessionError::Unsupported`], which is what the default does.
    async fn list(&self) -> std::result::Result<Vec<SessionId>, SessionError> {
        Err(SessionError::Unsupported("list"))
    }

    /// Remove a session. `expected_revision` must be the stored one
    /// ([`SessionError::StaleRevision`] otherwise); a session that does not exist is
    /// [`SessionError::NotFound`]. The default is [`SessionError::Unsupported`].
    async fn delete(
        &self,
        _id: &SessionId,
        _expected_revision: u64,
    ) -> std::result::Result<(), SessionError> {
        Err(SessionError::Unsupported("delete"))
    }

    /// The revisions that can be loaded with [`load_revision`](SessionStore::load_revision),
    /// oldest first, the current one last. The default is [`SessionError::Unsupported`].
    async fn revisions(&self, _id: &SessionId) -> std::result::Result<Vec<u64>, SessionError> {
        Err(SessionError::Unsupported("revisions"))
    }

    /// An earlier snapshot of `id`. [`SessionError::NotFound`] when it is not kept. The
    /// default is [`SessionError::Unsupported`].
    async fn load_revision(
        &self,
        _id: &SessionId,
        _revision: u64,
    ) -> std::result::Result<SessionSnapshot, SessionError> {
        Err(SessionError::Unsupported("load_revision"))
    }
}

/// When a [`Session`] saves.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SaveStrategy {
    /// After a run that ends with `EndTurn` or pauses (the default).
    #[default]
    AfterRun,
    /// Also after each batch of tool calls, so a crash or a dropped run loses less. It needs an
    /// agent built with [`checkpoints`](crate::agent::AgentBuilder::checkpoints); with any
    /// other agent it saves as `AfterRun` does. Each save is a new revision. A run that then
    /// fails leaves the session at its last completed batch, not at the start of the run.
    AfterEachBatch,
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
    strategy: SaveStrategy,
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
            strategy: SaveStrategy::default(),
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
            strategy: SaveStrategy::default(),
        }
    }

    /// Choose when the session saves (see [`SaveStrategy`]).
    pub fn with_save_strategy(mut self, strategy: SaveStrategy) -> Self {
        self.strategy = strategy;
        self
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
    /// strong as the store's revision check, which
    /// [`FileSessionStore`](super::FileSessionStore) makes atomic across processes with a file
    /// lock. If the run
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
            pause.close(&mut claimed, INTERRUPTED);
        }
        self.revision = self.store.save(&self.id, &claimed, self.revision).await?;
        self.context = claimed;
        self.saved = true;

        let response = if self.strategy == SaveStrategy::AfterEachBatch {
            let inner = agent.resume_stream(paused, answers)?;
            // Checkpoints are saved on the way; the end is saved below, once, as for any answer.
            SessionStream {
                session: &mut *self,
                inner,
                save_error: None,
                commit_done: false,
            }
            .drain()
            .await?
        } else {
            agent.resume(paused, answers).await?
        };
        self.context = response.context.clone();
        self.saved = false;
        self.save().await?;
        Ok(response)
    }

    /// Run `agent` on `task` with the session's context, then save the result. The agent is
    /// supplied by the caller each time: snapshots carry no agent configuration. Commits only
    /// a run that ends with `EndTurn` or pauses with `Interrupt` (see the type docs).
    pub async fn run(&mut self, agent: &Agent, task: impl Into<String>) -> Result<AgentResponse> {
        if self.strategy == SaveStrategy::AfterEachBatch {
            return self.run_stream(agent, task)?.finish().await;
        }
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

    /// Execute or recover a durable run by its stable ID.
    ///
    /// Reopen the session and use the same task and compatible agent after a restart.
    /// Use a fresh run ID for each new turn. An uncertain tool requires an explicit
    /// decision keyed by its operation ID. Completed journals are removed after the
    /// session commit unless `keep_journal` is set.
    pub async fn run_durable(
        &mut self,
        agent: &Agent,
        run: &SessionId,
        task: impl Into<String>,
        decisions: std::collections::BTreeMap<String, super::ToolRecovery>,
        keep_journal: bool,
    ) -> Result<AgentResponse> {
        self.run_durable_inner(
            agent,
            run,
            task.into(),
            decisions,
            keep_journal,
            None,
            tokio_util::sync::CancellationToken::new(),
            None,
            |_| {},
        )
        .await
    }

    /// Answer a durable pause and resume the same run. Answers are saved before dispatch.
    pub async fn answer_durable(
        &mut self,
        agent: &Agent,
        run: &SessionId,
        task: impl Into<String>,
        answers: Vec<(String, Value)>,
        decisions: std::collections::BTreeMap<String, super::ToolRecovery>,
        keep_journal: bool,
    ) -> Result<AgentResponse> {
        self.run_durable_inner(
            agent,
            run,
            task.into(),
            decisions,
            keep_journal,
            Some(answers),
            tokio_util::sync::CancellationToken::new(),
            None,
            |_| {},
        )
        .await
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "shared session and workflow run entry point"
    )]
    pub(crate) async fn run_durable_inner(
        &mut self,
        agent: &Agent,
        run: &SessionId,
        task: String,
        decisions: std::collections::BTreeMap<String, super::ToolRecovery>,
        keep_journal: bool,
        answers: Option<Vec<(String, Value)>>,
        cancel: tokio_util::sync::CancellationToken,
        meter: Option<crate::tool::UsageSink>,
        mut on_event: impl FnMut(AgentEvent) + Send,
    ) -> Result<AgentResponse> {
        use super::{
            durable::{Completed, Durable, Paused, Record},
            journal::Journal,
        };

        if !agent.supports_durable_run() {
            return Err(SessionError::Unsupported("background tools in a durable run").into());
        }
        let handle = Durable::open(
            self.store.clone(),
            self.id.clone(),
            run.clone(),
            Record {
                task,
                agent: agent.name().into(),
                base: self.revision,
                initial: self.context.clone(),
                journal: Journal::new(&self.id, run),
                accounting_id: None,
                paused: None,
                completed: None,
                cancelled: false,
                tool_state: Default::default(),
            },
            decisions,
        )
        .await?;

        #[cfg(feature = "orchestration")]
        let meter = if let Some(meter) = meter
            .as_ref()
            .filter(|meter| meter.in_checkpointed_attempt())
        {
            let mut durable = handle.lock().await;
            let source = if let Some(id) = &durable.record.accounting_id {
                id.clone()
            } else {
                let timestamp = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos();
                let id = format!(
                    "{}-{timestamp}-{}",
                    std::process::id(),
                    crate::runtime::next_run_id()
                );
                durable.record.accounting_id = Some(id.clone());
                durable.save().await?;
                id
            };
            Some(meter.journal_source(source))
        } else {
            meter
        };

        let (context, start) = {
            let mut durable = handle.lock().await;
            if let Some(completed) = durable.record.completed.clone() {
                let response = completed.response(&self.context);
                if self.revision == durable.record.base {
                    self.context = response.context.clone();
                    self.saved = false;
                    self.save().await?;
                }
                durable.finalize(self.revision, keep_journal).await?;
                if let Some(meter) = &meter {
                    meter.recover_cached(response.usage);
                }
                return Ok(response);
            }
            if let Some(mut paused) = durable.record.paused.clone() {
                let mut context = paused.context.clone();
                let supplied = answers.is_some();
                let Some(answers) = answers.or_else(|| paused.answers.clone()) else {
                    return Ok(AgentResponse {
                        context,
                        message: None,
                        finish_reason: FinishReason::Interrupt,
                        usage: paused.usage,
                        iterations: paused.iterations,
                        error: None,
                        summary: paused.summary,
                    });
                };
                if paused
                    .answers
                    .as_ref()
                    .is_some_and(|saved| *saved != answers)
                {
                    return Err(SessionError::Refused {
                        id: run.to_string(),
                        reason: "answers already recorded",
                    }
                    .into());
                }
                let start = crate::runtime::answered(&mut context, answers.clone())?;
                if supplied && paused.answers.is_none() {
                    paused.answers = Some(answers);
                    durable.record.paused = Some(paused.clone());
                    durable.save().await?;
                }
                durable.model = paused.model;
                if let Some(meter) = &meter {
                    meter.recover_cached(paused.usage);
                }
                (context, start)
            } else {
                if answers.is_some() {
                    return Err(ResumeError::NotPaused.into());
                }
                (
                    durable.record.initial.clone(),
                    crate::runtime::Start::Task(durable.record.task.clone()),
                )
            }
        };

        let mut stream = agent.durable_stream(context, start, cancel, handle.clone(), meter);
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::HookFailed(error) => {
                    on_event(AgentEvent::HookFailed(error.clone()));
                    return Err(error.into());
                }
                AgentEvent::Done(response) => {
                    let mut durable = handle.lock().await;
                    match response.finish_reason {
                        FinishReason::Interrupt => {
                            durable.mark_waiting(&response.context)?;
                            durable.record.paused = Some(Paused {
                                context: response.context.clone(),
                                model: durable.model,
                                answers: None,
                                usage: response.usage,
                                iterations: response.iterations,
                                summary: response.summary.clone(),
                            });
                            durable.save().await?;
                        }
                        FinishReason::EndTurn => {
                            durable.record.completed = Some(Completed::from(response.as_ref()));
                            durable.record.paused = None;
                            durable.save().await?;
                            self.context = response.context.clone();
                            self.saved = false;
                            self.save().await?;
                            durable.finalize(self.revision, keep_journal).await?;
                        }
                        FinishReason::Cancelled => {
                            durable.record.cancelled = true;
                            durable.save().await?;
                        }
                        _ => {}
                    }
                    on_event(AgentEvent::Done(response.clone()));
                    return Ok(*response);
                }
                event => on_event(event),
            }
        }
        let failure = handle.lock().await.failure.take();
        match failure {
            Some(error) => Err(error.into()),
            None => Err(crate::Error::Agent(
                "durable run ended without a final response".into(),
            )),
        }
    }

    /// Like [`run`](Session::run), streaming the events. The session is updated and saved as
    /// the run goes, by its [`SaveStrategy`]: when `Done` arrives for a run that ends with
    /// `EndTurn` or `Interrupt` (and, with `AfterEachBatch`, at each checkpoint). Dropping the
    /// stream aborts the run and leaves the session as it was last saved; a save that failed
    /// is kept in [`SessionStream::take_save_error`] and the context stays in memory, so
    /// [`save`](Session::save) can retry it.
    ///
    /// A session that is waiting for answers is refused with `ResumeError::Paused`, as `run`
    /// refuses it: answer it with [`answer`](Session::answer) first.
    pub fn run_stream<'a>(
        &'a mut self,
        agent: &Agent,
        task: impl Into<String>,
    ) -> std::result::Result<SessionStream<'a>, ResumeError> {
        if self.context.pause.is_some() {
            return Err(ResumeError::Paused);
        }
        let inner = agent.run_stream(task, self.context.clone());
        Ok(SessionStream {
            session: self,
            inner,
            save_error: None,
            commit_done: true,
        })
    }

    /// The revisions the store can still load, oldest first, the current one last.
    /// [`SessionError::Unsupported`] with a store that keeps no history.
    pub async fn revisions(&self) -> std::result::Result<Vec<u64>, SessionError> {
        self.store.revisions(&self.id).await
    }

    /// Go back to an earlier snapshot: its context becomes the current one and is saved as a
    /// new revision (history is not rewritten), so a later `restore` can undo this one. Fails
    /// with `StaleRevision` if another writer saved since this session loaded, and leaves the
    /// session as it was.
    pub async fn restore(&mut self, revision: u64) -> std::result::Result<(), SessionError> {
        // A handle that never loaded or saved the session would restore against revision 0,
        // which a session deleted meanwhile also has.
        if self.revision == 0 {
            return Err(SessionError::Refused {
                id: self.id.to_string(),
                reason: "this handle has not loaded or saved the session",
            });
        }
        let snapshot = self.store.load_revision(&self.id, revision).await?;
        // A snapshot that is waiting for answers may be one whose calls already ran after it:
        // bringing it back would let them run a second time.
        if snapshot.context.pause.is_some() {
            return Err(SessionError::Refused {
                id: self.id.to_string(),
                reason: "that snapshot is waiting for answers; restoring it could run its calls again",
            });
        }
        let new = self
            .store
            .save(&self.id, &snapshot.context, self.revision)
            .await?;
        self.context = snapshot.context;
        self.revision = new;
        self.saved = true;
        Ok(())
    }

    /// Remove the session from the store. Fails with `StaleRevision` if another writer saved
    /// since this session loaded, and with `NotFound` if it was never saved.
    pub async fn delete(self) -> std::result::Result<(), SessionError> {
        self.store.delete(&self.id, self.revision).await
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

/// The events of a streamed run on a [`Session`]. Get one from [`Session::run_stream`].
pub struct SessionStream<'a> {
    session: &'a mut Session,
    inner: AgentStream,
    save_error: Option<SessionError>,
    /// Whether `Done` is saved here (a run) or left to the caller (an answer).
    commit_done: bool,
}

impl SessionStream<'_> {
    /// The next event, or `None` once the run is over. The save for an event happens before
    /// it is returned.
    ///
    /// Do not drop this future part way (for example by racing it with a timeout) while a
    /// save is in progress: the store may commit the save while the session never learns the
    /// new revision, and the next save then fails with `StaleRevision`. Drop the whole stream
    /// instead, and open the session again.
    pub async fn next(&mut self) -> Option<AgentEvent> {
        let event = self.inner.next().await?;
        match &event {
            AgentEvent::Checkpoint(context)
                if self.session.strategy == SaveStrategy::AfterEachBatch =>
            {
                self.session.context = (**context).clone();
                self.session.saved = false;
                let saved = self.session.save().await;
                self.record(saved);
            }
            AgentEvent::Done(response)
                if self.commit_done
                    && matches!(
                        response.finish_reason,
                        FinishReason::EndTurn | FinishReason::Interrupt
                    ) =>
            {
                self.session.context = response.context.clone();
                self.session.saved = false;
                let saved = self.session.save().await;
                self.record(saved);
            }
            _ => {}
        }
        Some(event)
    }

    /// Read the stream to its end and return the response. A save that failed on the way is
    /// an error only if the session ended up unsaved: a later save that went through has
    /// stored everything.
    pub async fn finish(mut self) -> Result<AgentResponse> {
        let done = self.read_to_end().await?;
        if let Some(error) = self.take_save_error().filter(|_| !self.session.saved) {
            return Err(error.into());
        }
        done.ok_or_else(|| Error::Agent("the run ended without a final response".into()))
    }

    /// Read to the end for a caller that saves the end itself. Failed checkpoint saves are
    /// left for that save to settle.
    async fn drain(mut self) -> Result<AgentResponse> {
        self.read_to_end()
            .await?
            .ok_or_else(|| Error::Agent("the run ended without a final response".into()))
    }

    async fn read_to_end(&mut self) -> Result<Option<AgentResponse>> {
        let mut done = None;
        while let Some(event) = self.next().await {
            match event {
                AgentEvent::Done(response) => done = Some(*response),
                AgentEvent::HookFailed(error) => return Err(Error::Hook(error)),
                _ => {}
            }
        }
        Ok(done)
    }

    /// The first failure to save during this run, if any. The context stays in memory
    /// ([`Session::is_saved`] is `false`) so [`Session::save`] can try again.
    pub fn take_save_error(&mut self) -> Option<SessionError> {
        self.save_error.take()
    }

    fn record(&mut self, result: std::result::Result<(), SessionError>) {
        if let Err(error) = result {
            self.save_error.get_or_insert(error);
        }
    }
}
