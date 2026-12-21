//! Private operation journal; persistence and executor integration are separate work.

use serde::{Deserialize, Serialize};

use super::SessionId;
use crate::message::{Message, ToolCall};
use crate::model::ChatResponse;
use crate::tool::ToolOutput;

const VERSION: u32 = 1;

// The journal is introduced ahead of its executor integration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct Journal {
    version: u32,
    session_id: String,
    run_id: String,
    operations: Vec<Operation>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) enum Operation {
    ModelCompleted {
        reply: ChatResponse,
        #[serde(default)]
        calls: Option<Vec<ToolCall>>,
        #[serde(default)]
        context: Option<Box<crate::runtime::Context>>,
    },
    ToolStarted {
        call: ToolCall,
        #[serde(default)]
        waiting: bool,
    },
    ToolCompleted {
        call: ToolCall,
        output: ToolOutput,
        stop: bool,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        submitted: bool,
    },
}

/// An operator decision for a tool whose intent was saved without a result.
pub(crate) enum RecoveryAction {
    Retry,
    Fail(String),
}

#[derive(Debug, PartialEq)]
pub(crate) enum JournalError {
    Identity,
    Transition,
    Message,
    Record,
    UnsupportedVersion(u32),
}

impl Journal {
    pub(crate) fn new(session: &SessionId, run: &SessionId) -> Self {
        Self {
            version: VERSION,
            session_id: session.to_string(),
            run_id: run.to_string(),
            operations: Vec::new(),
        }
    }

    pub(crate) fn tool(&self, model: usize, call: &ToolCall) -> Option<(usize, &Operation)> {
        self.operations.iter().enumerate().skip(model + 1)
            .take_while(|(_, operation)| !matches!(operation, Operation::ModelCompleted { .. }))
            .find(|(_, operation)| matches!(operation,
                Operation::ToolStarted { call: saved, .. } | Operation::ToolCompleted { call: saved, .. }
                    if saved == call))
    }

    pub(crate) fn next_model(
        &self,
        previous: Option<usize>,
    ) -> Option<(usize, &ChatResponse, Option<&crate::runtime::Context>)> {
        self.operations
            .iter()
            .enumerate()
            .skip(previous.map_or(0, |index| index + 1))
            .find_map(|(index, operation)| match operation {
                Operation::ModelCompleted { reply, context, .. } => {
                    Some((index, reply, context.as_deref()))
                }
                _ => None,
            })
    }

    pub(crate) fn operation_id(&self, sequence: usize) -> String {
        format!("{}/{}/{}", self.session_id, self.run_id, sequence)
    }

    pub(crate) fn next_sequence(&self) -> usize {
        self.operations.len()
    }

    #[cfg(test)]
    pub(crate) fn model_completed(
        &mut self,
        sequence: usize,
        reply: ChatResponse,
    ) -> Result<(), JournalError> {
        self.save_model(sequence, reply, None, None)
    }

    pub(crate) fn save_model(
        &mut self,
        sequence: usize,
        reply: ChatResponse,
        calls: Option<Vec<ToolCall>>,
        context: Option<crate::runtime::Context>,
    ) -> Result<(), JournalError> {
        self.check_append(sequence)?;
        if let Some((index, prior)) = self.latest_model()
            && !Self::batch_complete(prior, &self.operations[index + 1..])
        {
            return Err(JournalError::Transition);
        }
        if !matches!(reply.message, Message::Assistant { .. }) {
            return Err(JournalError::Message);
        }
        self.operations.push(Operation::ModelCompleted {
            reply,
            calls,
            context: context.map(Box::new),
        });
        Ok(())
    }

    pub(crate) fn tool_started(
        &mut self,
        sequence: usize,
        call: ToolCall,
    ) -> Result<(), JournalError> {
        self.check_append(sequence)?;
        let Some((reply_index, requested)) = self.latest_model() else {
            return Err(JournalError::Transition);
        };
        let used = self.operations[reply_index + 1..].iter().any(|operation| {
            matches!(operation,
                Operation::ToolStarted { call: prior, .. }
                    | Operation::ToolCompleted { call: prior, .. } if prior.id == call.id)
        });
        if used || !requested.contains(&call) {
            return Err(JournalError::Transition);
        }
        self.operations.push(Operation::ToolStarted {
            call,
            waiting: false,
        });
        Ok(())
    }

    pub(crate) fn set_waiting(&mut self, sequence: usize, value: bool) -> Result<(), JournalError> {
        let Some(Operation::ToolStarted { waiting, .. }) = self.operations.get_mut(sequence) else {
            return Err(JournalError::Transition);
        };
        *waiting = value;
        Ok(())
    }

    pub(crate) fn tool_completed(
        &mut self,
        sequence: usize,
        output: ToolOutput,
        stop: bool,
        submitted: bool,
    ) -> Result<(), JournalError> {
        let Some(Operation::ToolStarted { call, .. }) = self.operations.get(sequence) else {
            return Err(JournalError::Transition);
        };
        self.operations[sequence] = Operation::ToolCompleted {
            call: call.clone(),
            output,
            stop,
            submitted,
        };
        Ok(())
    }

    /// Reuse the saved call on deliberate retry, leaving its intent in place until the
    /// result is durably stored. A second interruption still requires an operator decision.
    pub(crate) fn recover_tool(
        &mut self,
        sequence: usize,
        action: RecoveryAction,
    ) -> Result<Option<ToolCall>, JournalError> {
        let Some(Operation::ToolStarted { call, .. }) = self.operations.get(sequence) else {
            return Err(JournalError::Transition);
        };
        match action {
            RecoveryAction::Retry => Ok(Some(call.clone())),
            RecoveryAction::Fail(message) => {
                self.tool_completed(sequence, ToolOutput::error(message), false, false)?;
                Ok(None)
            }
        }
    }

    #[cfg(feature = "orchestration")]
    pub(crate) fn uncertain_tools(&self) -> impl Iterator<Item = usize> + '_ {
        self.operations
            .iter()
            .enumerate()
            .filter_map(|(index, operation)| {
                matches!(operation, Operation::ToolStarted { waiting: false, .. }).then_some(index)
            })
    }

    #[cfg(test)]
    pub(crate) fn recovery_required(&self) -> Option<usize> {
        self.operations
            .iter()
            .position(|op| matches!(op, Operation::ToolStarted { .. }))
    }

    #[cfg(test)]
    pub(crate) fn pending_tools(&self) -> impl Iterator<Item = usize> + '_ {
        self.operations
            .iter()
            .enumerate()
            .filter_map(|(index, op)| matches!(op, Operation::ToolStarted { .. }).then_some(index))
    }

    pub(crate) fn validate(
        &self,
        session: &SessionId,
        run: &SessionId,
    ) -> Result<(), JournalError> {
        if self.version != VERSION {
            return Err(JournalError::UnsupportedVersion(self.version));
        }
        if self.session_id != session.as_str() || self.run_id != run.as_str() {
            return Err(JournalError::Identity);
        }
        let mut requested = &[][..];
        let mut batch_start = 0;
        let mut tool_ids = std::collections::HashSet::new();
        for (index, operation) in self.operations.iter().enumerate() {
            match operation {
                Operation::ModelCompleted { reply, calls, .. } => {
                    if !Self::batch_complete(requested, &self.operations[batch_start..index])
                        || !matches!(reply.message, Message::Assistant { .. })
                    {
                        return Err(JournalError::Record);
                    }
                    requested = calls
                        .as_deref()
                        .unwrap_or_else(|| reply.message.tool_calls());
                    batch_start = index + 1;
                    tool_ids.clear();
                }
                Operation::ToolStarted { call, .. } | Operation::ToolCompleted { call, .. } => {
                    if !requested.contains(call) || !tool_ids.insert(&call.id) {
                        return Err(JournalError::Record);
                    }
                }
            }
        }
        Ok(())
    }

    fn latest_model(&self) -> Option<(usize, &[ToolCall])> {
        self.operations
            .iter()
            .enumerate()
            .rev()
            .find_map(|(index, operation)| match operation {
                Operation::ModelCompleted { reply, calls, .. } => Some((
                    index,
                    calls
                        .as_deref()
                        .unwrap_or_else(|| reply.message.tool_calls()),
                )),
                _ => None,
            })
    }

    fn batch_complete(calls: &[ToolCall], operations: &[Operation]) -> bool {
        calls.iter().all(|call| operations.iter().any(|operation| {
            matches!(operation, Operation::ToolCompleted { call: completed, .. } if completed == call)
        }))
    }

    fn check_append(&self, sequence: usize) -> Result<(), JournalError> {
        if sequence != self.operations.len() {
            return Err(JournalError::Transition);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    use crate::message::Usage;
    use crate::model::FinishReason;

    fn id(name: &str) -> SessionId {
        SessionId::new(name).unwrap()
    }

    fn response(message: Message) -> ChatResponse {
        ChatResponse {
            message,
            usage: Usage {
                input_tokens: 31,
                output_tokens: 12,
                cached_tokens: 2,
            },
            model: "fixture".into(),
            finish_reason: FinishReason::EndTurn,
            timing: None,
        }
    }

    fn with_calls(calls: &[ToolCall]) -> ChatResponse {
        let mut reply = response(Message::assistant("reply"));
        if let Message::Assistant { tool_calls, .. } = &mut reply.message {
            *tool_calls = calls.to_vec();
        }
        reply.finish_reason = FinishReason::ToolUse;
        reply
    }

    #[test]
    fn completed_operations_round_trip_and_keep_stable_ids() {
        let mut journal = Journal::new(&id("session"), &id("one"));
        let call = ToolCall::new("c1", "lookup", json!({"q": 1}));
        journal
            .model_completed(0, with_calls(std::slice::from_ref(&call)))
            .unwrap();
        journal.tool_started(1, call).unwrap();
        journal
            .tool_completed(1, ToolOutput::new("found"), false, false)
            .unwrap();
        let restored: Journal =
            serde_json::from_str(&serde_json::to_string(&journal).unwrap()).unwrap();
        assert_eq!(restored, journal);
        assert_eq!(restored.operation_id(1), "session/one/1");
        assert_eq!(restored.next_sequence(), 2);
        assert_eq!(restored.recovery_required(), None);
        assert_eq!(restored.validate(&id("session"), &id("one")), Ok(()));
    }

    #[test]
    fn started_tool_requires_recovery_after_reload() {
        let mut journal = Journal::new(&id("session"), &id("run"));
        let call = ToolCall::new("c", "tool", json!({}));
        journal
            .model_completed(0, with_calls(std::slice::from_ref(&call)))
            .unwrap();
        journal.tool_started(1, call).unwrap();
        let mut restored: Journal =
            serde_json::from_str(&serde_json::to_string(&journal).unwrap()).unwrap();
        assert_eq!(restored.recovery_required(), Some(1));

        assert_eq!(
            restored.tool_completed(1, ToolOutput::new("ok"), false, false),
            Ok(())
        );
        assert_eq!(restored.recovery_required(), None);
    }

    #[test]
    fn interrupted_retry_keeps_the_same_identity_until_operator_records_failure() {
        let mut journal = Journal::new(&id("support"), &id("order-run"));
        let call = ToolCall::new("model-call", "create_order", json!({"product":"A"}));
        journal
            .model_completed(0, with_calls(std::slice::from_ref(&call)))
            .unwrap();
        journal.tool_started(1, call.clone()).unwrap();
        let id = journal.operation_id(1);
        assert_eq!(
            journal.recover_tool(1, RecoveryAction::Retry),
            Ok(Some(call))
        );
        let mut reopened: Journal =
            serde_json::from_str(&serde_json::to_string(&journal).unwrap()).unwrap();
        assert_eq!(reopened.operation_id(1), id);
        assert_eq!(reopened.recovery_required(), Some(1));
        assert_eq!(
            reopened.recover_tool(1, RecoveryAction::Fail("operator declined retry".into())),
            Ok(None)
        );
        assert_eq!(reopened.recovery_required(), None);
        assert_eq!(
            reopened.recover_tool(1, RecoveryAction::Retry),
            Err(JournalError::Transition)
        );
    }

    #[test]
    fn rejects_illegal_transitions_and_invalid_replies() {
        let mut journal = Journal::new(&id("session"), &id("run"));
        assert_eq!(
            journal.tool_completed(0, ToolOutput::new("ok"), false, false),
            Err(JournalError::Transition)
        );
        assert_eq!(
            journal.model_completed(1, response(Message::assistant("reply"))),
            Err(JournalError::Transition)
        );
        assert_eq!(
            journal.model_completed(0, response(Message::user("wrong"))),
            Err(JournalError::Message)
        );
        let call = ToolCall::new("c", "tool", json!({}));
        journal
            .model_completed(0, with_calls(std::slice::from_ref(&call)))
            .unwrap();
        journal.tool_started(1, call).unwrap();
        journal
            .tool_completed(1, ToolOutput::error("failed"), true, false)
            .unwrap();
        assert_eq!(
            journal.tool_completed(1, ToolOutput::new("again"), false, false),
            Err(JournalError::Transition)
        );
    }

    #[test]
    fn concurrent_intents_complete_out_of_order() {
        let mut journal = Journal::new(&id("session"), &id("run"));
        let first = ToolCall::new("a", "tool", json!({}));
        let second = ToolCall::new("b", "tool", json!({}));
        journal
            .model_completed(0, with_calls(&[first.clone(), second.clone()]))
            .unwrap();
        journal.tool_started(1, first).unwrap();
        journal.tool_started(2, second).unwrap();
        journal
            .tool_completed(2, ToolOutput::new("done"), false, false)
            .unwrap();
        let restored: Journal =
            serde_json::from_str(&serde_json::to_string(&journal).unwrap()).unwrap();
        assert_eq!(restored.pending_tools().collect::<Vec<_>>(), vec![1]);
        assert_eq!(restored.validate(&id("session"), &id("run")), Ok(()));
        journal
            .tool_completed(1, ToolOutput::new("done"), false, false)
            .unwrap();
        assert_eq!(journal.pending_tools().count(), 0);
    }

    #[tokio::test]
    async fn file_store_preserves_finished_and_uncertain_operations_in_one_record() {
        use crate::session::{FileSessionStore, SessionId, SessionStore};

        let dir = std::env::temp_dir().join(format!(
            "tati-journal-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let session = SessionId::new("support").unwrap();
        let run = SessionId::new("order-run").unwrap();
        let store = FileSessionStore::new(&dir);
        let mut journal = Journal::new(&session, &run);
        let lookup = ToolCall::new("lookup", "lookup", json!({"order": "A"}));
        let notify = ToolCall::new("notify", "notify", json!({"order": "A"}));
        let reply = with_calls(&[lookup.clone(), notify.clone()]);
        journal.model_completed(0, reply.clone()).unwrap();
        journal.tool_started(1, lookup).unwrap();
        journal.tool_started(2, notify).unwrap();
        let output = ToolOutput::new("shipped");
        journal
            .tool_completed(1, output.clone(), true, false)
            .unwrap();
        store
            .save_run(&session, &run, &serde_json::to_value(journal).unwrap(), 0)
            .await
            .unwrap();

        let reopened = FileSessionStore::new(&dir);
        let record = reopened.load_run(&session, &run).await.unwrap();
        let recovered: Journal = serde_json::from_value(record.data).unwrap();
        assert_eq!(recovered.validate(&session, &run), Ok(()));
        assert_eq!(recovered.pending_tools().collect::<Vec<_>>(), vec![2]);
        assert_eq!(recovered.operation_id(2), "support/order-run/2");
        assert!(matches!(
            &recovered.operations[0],
            Operation::ModelCompleted { reply: stored, .. } if stored == &reply
        ));
        assert!(matches!(
            &recovered.operations[1],
            Operation::ToolCompleted { output: stored, stop: true, .. } if stored == &output
        ));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn rejects_advancing_the_model_or_repeating_a_call_while_uncertain() {
        let session = id("session");
        let run = id("run");
        let mut journal = Journal::new(&session, &run);
        let call = ToolCall::new("one", "lookup", json!({}));
        journal
            .model_completed(0, with_calls(std::slice::from_ref(&call)))
            .unwrap();
        journal.tool_started(1, call.clone()).unwrap();
        let reply = response(Message::assistant("done"));
        assert_eq!(
            journal.model_completed(2, reply.clone()),
            Err(JournalError::Transition)
        );
        assert_eq!(journal.tool_started(2, call), Err(JournalError::Transition));
        journal.operations.push(Operation::ModelCompleted {
            reply,
            calls: None,
            context: None,
        });
        assert_eq!(journal.validate(&session, &run), Err(JournalError::Record));
    }

    #[test]
    fn rejects_a_journaled_result_for_a_call_the_model_did_not_request() {
        let session = id("session");
        let run = id("run");
        let mut journal = Journal::new(&session, &run);
        let requested = ToolCall::new("one", "lookup", json!({"order":"A"}));
        let altered = ToolCall::new("one", "lookup", json!({"order":"B"}));
        journal
            .model_completed(0, with_calls(&[requested]))
            .unwrap();
        assert_eq!(
            journal.tool_started(1, altered.clone()),
            Err(JournalError::Transition)
        );
        journal.operations.push(Operation::ToolCompleted {
            call: altered,
            output: ToolOutput::new("wrong order"),
            stop: false,
            submitted: false,
        });
        assert_eq!(journal.validate(&session, &run), Err(JournalError::Record));
    }

    #[test]
    fn rejects_advancing_with_an_unstarted_tool_even_after_a_sibling_finishes() {
        let session = id("session");
        let run = id("run");
        let mut journal = Journal::new(&session, &run);
        let first = ToolCall::new("one", "lookup", json!({"order":"A"}));
        let second = ToolCall::new("two", "lookup", json!({"order":"B"}));
        journal
            .model_completed(0, with_calls(&[first.clone(), second]))
            .unwrap();
        let reply = response(Message::assistant("done"));
        assert_eq!(
            journal.model_completed(1, reply.clone()),
            Err(JournalError::Transition)
        );
        journal.tool_started(1, first).unwrap();
        journal
            .tool_completed(1, ToolOutput::new("shipped"), false, false)
            .unwrap();
        assert_eq!(
            journal.model_completed(2, reply.clone()),
            Err(JournalError::Transition)
        );
        journal.operations.push(Operation::ModelCompleted {
            reply,
            calls: None,
            context: None,
        });
        assert_eq!(journal.validate(&session, &run), Err(JournalError::Record));
    }

    #[test]
    fn rejects_invalid_recovered_records() {
        let mut journal = Journal {
            version: VERSION,
            session_id: "session".into(),
            run_id: "run".into(),
            operations: vec![Operation::ModelCompleted {
                reply: response(Message::user("invalid")),
                calls: None,
                context: None,
            }],
        };
        assert_eq!(
            journal.validate(&id("session"), &id("run")),
            Err(JournalError::Record)
        );
        journal.version = VERSION + 1;
        assert_eq!(
            journal.validate(&id("session"), &id("run")),
            Err(JournalError::UnsupportedVersion(VERSION + 1))
        );
        journal.version = VERSION;
        assert_eq!(
            journal.validate(&id("another-session"), &id("run")),
            Err(JournalError::Identity)
        );
    }
}
