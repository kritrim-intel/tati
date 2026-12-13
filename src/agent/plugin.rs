//! Plugins: tools, hooks, tool middleware and instructions shipped as one unit.

use std::sync::Arc;

use crate::model::ModelMiddleware;
use crate::runtime::Hook;
use crate::tool::{Tool, ToolMiddleware};

/// A capability that adds several things to an agent at once. Register it with
/// `AgentBuilder::plugin`.
///
/// A plugin is static: it describes what it adds, and the builder adds it. It does not change
/// the agent when it starts. Everything has a default, so a plugin gives only what it has.
///
/// What a plugin adds goes after what the agent has, in the order the plugins were added:
/// its tools join the agent's tools (a name already taken is a build error that names the
/// plugin), its hooks and middleware run after the agent's own, and its instructions are
/// appended to the agent's, so the context budget counts them.
pub trait Plugin: Send + Sync {
    /// A name that is not empty and not used by another plugin of the agent.
    fn name(&self) -> &str;

    /// Tools to add.
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        Vec::new()
    }

    /// Hooks to add.
    fn hooks(&self) -> Vec<Arc<dyn Hook>> {
        Vec::new()
    }

    /// Tool middleware to add.
    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> {
        Vec::new()
    }

    /// Model middleware to add.
    fn model_middleware(&self) -> Vec<Arc<dyn ModelMiddleware>> {
        Vec::new()
    }

    /// Text for the end of the system prompt.
    fn instructions(&self) -> Option<String> {
        None
    }
}
