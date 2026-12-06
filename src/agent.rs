//! Agent layer: a model plus tools plus instructions.

use crate::{Result, message::Message, model::Model, tool::ToolSet};

/// An agent weaves a model and a tool set under a system prompt.
pub struct Agent<M: Model> {
    pub name: String,
    pub instructions: String,
    pub model: M,
    pub tools: ToolSet,
}

impl<M: Model> Agent<M> {
    pub fn new(name: impl Into<String>, model: M) -> Self {
        Self {
            name: name.into(),
            instructions: String::new(),
            model,
            tools: ToolSet::new(),
        }
    }

    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = instructions.into();
        self
    }

    /// Run the agent on one user input and return the reply text.
    ///
    /// Tool-calling loop is not implemented yet; this is a single model turn.
    pub fn run(&self, input: &str) -> Result<String> {
        let mut messages = Vec::new();
        if !self.instructions.is_empty() {
            messages.push(Message::system(self.instructions.clone()));
        }
        messages.push(Message::user(input));
        Ok(self.model.complete(&messages)?.content)
    }
}
