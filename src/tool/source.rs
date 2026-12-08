//! Groups of tools, and a tool list that can change while agents use it.

use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

use super::{Tool, ToolSet, ToolSetError};

/// Something that provides a group of tools, such as a pack of related tools or a connection to
/// a tool server. Add one with `AgentBuilder::tools`, [`ToolSet::add_source`] or
/// [`LiveTools::add`].
///
/// It is asked once, when it is added; to pick up a change, remove the old tools and add it
/// again (see [`LiveTools::update`]).
pub trait ToolSource {
    /// The tools, in the order the model should see them.
    fn tools(&self) -> Vec<Arc<dyn Tool>>;
}

impl ToolSource for Vec<Arc<dyn Tool>> {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.clone()
    }
}

impl ToolSource for ToolSet {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.shared().collect()
    }
}

/// The tools of a built agent, which can be changed at any time (see `Agent::tools`).
///
/// A change applies from the next model call of a run. The call being made, and the tool batch
/// its reply asks for, keep the tools they were offered. Clones share one list.
#[derive(Clone)]
pub struct LiveTools(Arc<RwLock<Arc<ToolSet>>>);

impl LiveTools {
    /// A list starting with these tools.
    pub fn new(tools: ToolSet) -> Self {
        Self(Arc::new(RwLock::new(Arc::new(tools))))
    }

    /// The tools as they are now.
    pub fn snapshot(&self) -> Arc<ToolSet> {
        self.0
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Change the list in one step: runs see all of the change or none of it. On an error the
    /// list is left as it was. `change` must not use this handle.
    pub fn update<R>(
        &self,
        change: impl FnOnce(&mut ToolSet) -> Result<R, ToolSetError>,
    ) -> Result<R, ToolSetError> {
        let mut current = self.0.write().unwrap_or_else(PoisonError::into_inner);
        let mut next = ToolSet::clone(&current);
        let result = change(&mut next)?;
        *current = Arc::new(next);
        Ok(result)
    }

    /// Add every tool of `source`, or none if one is rejected.
    pub fn add(&self, source: &impl ToolSource) -> Result<(), ToolSetError> {
        // The source and its tools are asked before the list is locked, so they may look at
        // the list themselves.
        let mut new = ToolSet::new();
        new.add_source(source)?;
        self.update(|tools| tools.merge(new))
    }

    /// Add one tool.
    pub fn add_tool(&self, tool: impl Tool + 'static) -> Result<(), ToolSetError> {
        let mut new = ToolSet::new();
        new.add(tool)?;
        self.update(|tools| tools.merge(new))
    }

    /// Remove the tool with exactly this name; `false` when there is none.
    pub fn remove(&self, name: &str) -> bool {
        self.update(|tools| Ok(tools.remove(name))).unwrap_or(false)
    }
}

impl fmt::Debug for LiveTools {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_list().entries(self.snapshot().names()).finish()
    }
}
