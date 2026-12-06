//! Tool layer: named capabilities an agent can call.

use crate::{Error, Result};

/// A callable capability with a name and a text-in, text-out interface.
pub trait Tool {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn call(&self, input: &str) -> Result<String>;
}

/// A set of tools addressable by name.
#[derive(Default)]
pub struct ToolSet {
    tools: Vec<Box<dyn Tool>>,
}

impl ToolSet {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, tool: impl Tool + 'static) -> &mut Self {
        self.tools.push(Box::new(tool));
        self
    }

    pub fn call(&self, name: &str, input: &str) -> Result<String> {
        self.tools
            .iter()
            .find(|t| t.name() == name)
            .ok_or_else(|| Error::Tool(format!("unknown tool `{name}`")))?
            .call(input)
    }
}
