//! Workflow layer: ordered steps that pass text from one to the next.

use crate::Result;

/// One step in a workflow.
pub trait Step {
    fn name(&self) -> &str;
    fn run(&self, input: &str) -> Result<String>;
}

/// A linear pipeline of steps.
#[derive(Default)]
pub struct Workflow {
    steps: Vec<Box<dyn Step>>,
}

impl Workflow {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn then(mut self, step: impl Step + 'static) -> Self {
        self.steps.push(Box::new(step));
        self
    }

    /// Feed `input` through every step in order.
    pub fn run(&self, input: &str) -> Result<String> {
        let mut current = input.to_owned();
        for step in &self.steps {
            current = step.run(&current)?;
        }
        Ok(current)
    }
}
