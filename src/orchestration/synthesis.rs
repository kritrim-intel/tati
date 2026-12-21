//! Single-call synthesis with preflight context checking.

use std::sync::{Arc, atomic::Ordering};

use async_trait::async_trait;
use serde_json::Value;

use crate::{
    message::Message,
    model::{ChatModel, ChatRequest, FinishReason, GenerationOptions},
    runtime::{CharTokenEstimator, ContextBudget, TokenEstimator},
    workflow::{Step, StepContext, StepError, WorkflowEventKind},
};

/// Invalid synthesis context configuration.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum SynthesisConfigError {
    /// The output reserve must fit the model request option.
    #[error("synthesis requires a positive u32 generation reserve")]
    InvalidReserve,
    /// Reserve and protocol overhead leave no room for inputs.
    #[error("synthesis requires a positive request budget")]
    EmptyRequestBudget,
}

/// A synthesizer that sends the complete plan evidence in one tool-free model request.
pub struct Synthesize {
    name: String,
    model: Arc<dyn ChatModel>,
    instructions: String,
    budget: ContextBudget,
    reserve: u32,
    estimator: Arc<dyn TokenEstimator>,
}

impl Synthesize {
    /// Configure an injected model, synthesis instructions, and its context budget.
    pub fn new(
        name: impl Into<String>,
        model: Arc<dyn ChatModel>,
        instructions: impl Into<String>,
        budget: ContextBudget,
    ) -> Result<Self, SynthesisConfigError> {
        let reserve = u32::try_from(budget.generation_reserve())
            .ok()
            .filter(|reserve| *reserve != 0)
            .ok_or(SynthesisConfigError::InvalidReserve)?;
        if budget.available() == 0 {
            return Err(SynthesisConfigError::EmptyRequestBudget);
        }
        Ok(Self {
            name: name.into(),
            model,
            instructions: instructions.into(),
            budget,
            reserve,
            estimator: Arc::new(CharTokenEstimator::default()),
        })
    }

    /// Replace the default approximate token counter.
    #[must_use]
    pub fn estimator(mut self, estimator: Arc<dyn TokenEstimator>) -> Self {
        self.estimator = estimator;
        self
    }
}

#[async_trait]
impl Step for Synthesize {
    fn name(&self) -> &str {
        &self.name
    }

    async fn run(&self, input: Value, ctx: &StepContext) -> Result<Value, StepError> {
        let mut request = ChatRequest::new(vec![
            Message::system(self.instructions.clone()),
            Message::user(input.to_string()),
        ])
        .with_options(GenerationOptions {
            max_tokens: Some(self.reserve),
            ..GenerationOptions::default()
        });
        let required = self
            .model
            .max_wire_request_cost(&request, &|wire, reasoning| {
                crate::runtime::request_tokens(&*self.estimator, wire, reasoning)
            })
            .map_err(StepError::Model)?;
        let available = self.budget.available();
        if required > available {
            ctx.emit(WorkflowEventKind::SynthesisOverflow {
                required,
                available,
            });
            return Err(StepError::SynthesisTooLarge {
                required,
                available,
            });
        }
        if ctx.meter.exhausted() {
            return Err(StepError::Incomplete(FinishReason::TokenLimit));
        }
        let gate = Arc::new(crate::model::Gate::new(ctx.meter.clone()));
        request.observer.set_gate(gate.clone());
        let reply = self.model.chat(request).await;
        let metered = gate.middleware_metered.load(Ordering::Relaxed);
        if gate.blocked() || reply.is_err() {
            if !metered {
                ctx.meter.add(gate.noted());
            }
            if gate.blocked() {
                return Err(StepError::Incomplete(FinishReason::TokenLimit));
            }
            ctx.meter.mark_incomplete();
        }
        let response = reply.map_err(StepError::Model)?;
        if !metered {
            ctx.meter.add(response.usage);
        }
        if response.finish_reason != FinishReason::EndTurn {
            return Err(StepError::Incomplete(response.finish_reason));
        }
        Ok(Value::String(response.message.content().to_owned()))
    }
}
