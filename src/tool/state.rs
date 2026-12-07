//! [`ToolState`]: the conversation state tools read and write.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde_json::{Map, Value};

/// A handle to the conversation's state: named JSON values that tools keep between calls,
/// turns and runs. Reach it with [`ToolContext::state`](super::ToolContext::state).
///
/// An agent run starts it from `Context::state` and writes it back when the tool batch ends,
/// so a session saves it. The model never sees it. Clones share the same values.
#[derive(Debug, Clone, Default)]
pub struct ToolState(Arc<Mutex<Values>>);

#[derive(Debug, Default)]
struct Values {
    map: Map<String, Value>,
    /// The batch is over: later writes would be lost, so they are refused.
    closed: bool,
}

impl ToolState {
    /// State holding `map`, for calling a tool outside an agent run.
    pub fn new(map: Map<String, Value>) -> Self {
        Self(Arc::new(Mutex::new(Values { map, closed: false })))
    }

    /// The value under `key`.
    pub fn get(&self, key: &str) -> Option<Value> {
        self.lock().map.get(key).cloned()
    }

    /// Store `value` under `key`.
    pub fn set(&self, key: impl Into<String>, value: impl Into<Value>) {
        let (key, value) = (key.into(), value.into());
        let mut values = self.lock();
        if !values.closed {
            values.map.insert(key, value);
        }
    }

    /// Remove `key` and return what it held.
    pub fn remove(&self, key: &str) -> Option<Value> {
        let mut values = self.lock();
        if values.closed {
            return None;
        }
        values.map.remove(key)
    }

    /// Read and replace one value without another call getting in between, which `get`
    /// followed by `set` does not promise when calls run concurrently. `change` receives the
    /// current value; returning `None` removes the key. It must not use this state.
    pub fn update(&self, key: &str, change: impl FnOnce(Option<Value>) -> Option<Value>) {
        let mut values = self.lock();
        if values.closed {
            return;
        }
        // A copy goes in, so a `change` that panics leaves the stored value as it was.
        match change(values.map.get(key).cloned()) {
            Some(value) => {
                values.map.insert(key.to_owned(), value);
            }
            None => {
                values.map.remove(key);
            }
        }
    }

    /// A copy of everything stored.
    pub fn snapshot(&self) -> Map<String, Value> {
        self.lock().map.clone()
    }

    /// Refuse further writes and return what is stored.
    pub(crate) fn close(&self) -> Map<String, Value> {
        let mut values = self.lock();
        values.closed = true;
        values.map.clone()
    }

    fn lock(&self) -> MutexGuard<'_, Values> {
        // Every write is a single map operation, so a poisoned lock still holds a whole map.
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
