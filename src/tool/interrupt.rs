//! What one tool call knows about pausing: the answers it was given and what it asks for.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde_json::{Map, Value};

use crate::message::ToolCall;

/// A question one call raised.
#[derive(Debug, Clone)]
pub(crate) struct Raised {
    pub name: String,
    pub reason: Value,
    /// The call the question is about, when it is not the raising call itself (a delegated
    /// agent's call).
    pub call: Option<ToolCall>,
    /// The agent that call belongs to, when delegated.
    pub agent: Option<String>,
    /// The name to show, when it is not `name`: a delegated agent's own question name.
    pub shown: Option<String>,
}

#[derive(Debug, Default)]
pub(crate) struct CallState {
    pub answers: Map<String, Value>,
    /// What the call kept when it paused before.
    pub saved: Option<Value>,
    pub raised: Vec<Raised>,
    /// What to hand back as `saved` on resume.
    pub keep: Option<Value>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct CallLink(Arc<Mutex<CallState>>);

impl CallLink {
    pub(crate) fn new(answers: Map<String, Value>, saved: Option<Value>) -> Self {
        Self(Arc::new(Mutex::new(CallState {
            answers,
            saved,
            ..CallState::default()
        })))
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, CallState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
