//! What the library reports through `tracing`, with the OpenTelemetry `gen_ai.*` names. Without
//! the `tracing` feature every function here does nothing.
//!
//! Only names, ids, counts, times and error kinds are recorded: never a prompt, a reply,
//! reasoning, tool arguments or results, memory text, an error message or a key.

use std::future::Future;

use crate::error::ModelError;
use crate::memory::MemoryError;
use crate::message::Usage;
use crate::model::{ChatResponse, FinishReason, Timing};
use crate::runtime::{AgentEvent, AgentResponse};

/// How a recall ended.
#[derive(Debug, Clone, Copy)]
pub(crate) enum RecallOutcome {
    Found,
    Empty,
    Failed,
    Cancelled,
}

#[cfg(feature = "tracing")]
impl RecallOutcome {
    fn as_str(self) -> &'static str {
        match self {
            Self::Found => "found",
            Self::Empty => "empty",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// The variant of a memory error, without its message, which may quote stored text.
#[cfg(feature = "tracing")]
fn memory_error_kind(error: &MemoryError) -> &'static str {
    match error {
        MemoryError::EmptyText => "empty_text",
        MemoryError::EntryTooLong { .. } => "entry_too_long",
        MemoryError::Backend(_) => "backend",
    }
}

/// One span: of a run, a model call or a tool call.
#[derive(Debug, Clone)]
pub(crate) struct Span(#[cfg(feature = "tracing")] tracing::Span);

#[cfg(feature = "tracing")]
impl Span {
    /// The span of a run, a child of whatever span is current.
    pub(crate) fn agent(name: &str) -> Self {
        Self(tracing::info_span!(
            target: "tati",
            "invoke_agent",
            gen_ai.operation.name = "invoke_agent",
            gen_ai.agent.name = name,
            gen_ai.usage.input_tokens = tracing::field::Empty,
            gen_ai.usage.output_tokens = tracing::field::Empty,
            tati.finish_reason = tracing::field::Empty,
            tati.iterations = tracing::field::Empty,
            tati.model_calls = tracing::field::Empty,
        ))
    }

    pub(crate) fn chat() -> Self {
        Self(tracing::info_span!(
            target: "tati",
            "chat",
            gen_ai.operation.name = "chat",
            gen_ai.response.model = tracing::field::Empty,
            gen_ai.response.finish_reasons = tracing::field::Empty,
            gen_ai.usage.input_tokens = tracing::field::Empty,
            gen_ai.usage.output_tokens = tracing::field::Empty,
            gen_ai.usage.cache_read.input_tokens = tracing::field::Empty,
            gen_ai.server.time_to_first_token = tracing::field::Empty,
            tati.duration_ms = tracing::field::Empty,
            tati.output_tokens_per_second = tracing::field::Empty,
            error.type = tracing::field::Empty,
        ))
    }

    /// The span of the recall step of a run, a child of the run's span.
    pub(crate) fn recall() -> Self {
        Self(tracing::info_span!(
            target: "tati",
            "recall",
            tati.operation.name = "recall",
            tati.recall.outcome = tracing::field::Empty,
            tati.recall.retrieved = tracing::field::Empty,
            tati.recall.inserted = tracing::field::Empty,
            tati.duration_ms = tracing::field::Empty,
            error.type = tracing::field::Empty,
        ))
    }

    /// How a recall ended and what it cost. `retrieved` is what the store returned.
    pub(crate) fn recall_ended(
        &self,
        outcome: RecallOutcome,
        retrieved: usize,
        duration: std::time::Duration,
    ) {
        self.0.record("tati.recall.outcome", outcome.as_str());
        self.0.record("tati.recall.retrieved", retrieved as u64);
        let millis = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
        self.0.record("tati.duration_ms", millis);
    }

    pub(crate) fn recall_failed(&self, error: &MemoryError) {
        self.0.record("error.type", memory_error_kind(error));
    }

    /// Close the span now, not when the last handle goes out of scope.
    pub(crate) fn end(self) {}

    /// How many recalled entries went into the request after the token cap.
    pub(crate) fn recall_inserted(&self, inserted: usize) {
        self.0.record("tati.recall.inserted", inserted as u64);
    }

    pub(crate) fn embeddings() -> Self {
        Self(tracing::info_span!(
            target: "tati",
            "embeddings",
            gen_ai.operation.name = "embeddings",
            gen_ai.response.model = tracing::field::Empty,
            gen_ai.usage.input_tokens = tracing::field::Empty,
            tati.duration_ms = tracing::field::Empty,
            error.type = tracing::field::Empty,
        ))
    }

    pub(crate) fn embedded(&self, model: &str, input_tokens: u64, duration: std::time::Duration) {
        self.model(model);
        self.0.record("gen_ai.usage.input_tokens", input_tokens);
        let millis = u64::try_from(duration.as_millis()).unwrap_or(u64::MAX);
        self.0.record("tati.duration_ms", millis);
    }

    pub(crate) fn tool(name: &str, call_id: &str) -> Self {
        Self(tracing::info_span!(
            target: "tati",
            "execute_tool",
            gen_ai.operation.name = "execute_tool",
            gen_ai.tool.name = name,
            gen_ai.tool.call.id = call_id,
            tati.tool.is_error = tracing::field::Empty,
        ))
    }

    /// Run `work` inside this span.
    pub(crate) fn instrument<F: Future>(
        &self,
        work: F,
    ) -> impl Future<Output = F::Output> + use<F> {
        tracing::Instrument::instrument(work, self.0.clone())
    }

    pub(crate) fn model(&self, model: &str) {
        self.0.record("gen_ai.response.model", model);
    }

    pub(crate) fn usage(&self, usage: Usage) {
        self.0
            .record("gen_ai.usage.input_tokens", usage.input_tokens);
        self.0
            .record("gen_ai.usage.output_tokens", usage.output_tokens);
        self.0
            .record("gen_ai.usage.cache_read.input_tokens", usage.cached_tokens);
    }

    pub(crate) fn timing(&self, timing: &Timing) {
        let millis = u64::try_from(timing.duration.as_millis()).unwrap_or(u64::MAX);
        self.0.record("tati.duration_ms", millis);
        if let Some(first) = timing.time_to_first_token {
            self.0
                .record("gen_ai.server.time_to_first_token", first.as_secs_f64());
        }
        if let Some(speed) = timing.server.and_then(|s| s.output_tokens_per_second) {
            self.0.record("tati.output_tokens_per_second", speed);
        }
    }

    pub(crate) fn finish_reason(&self, reason: &FinishReason) {
        self.0.record(
            "gen_ai.response.finish_reasons",
            tracing::field::debug(reason),
        );
    }

    pub(crate) fn failed(&self, error: &ModelError) {
        self.0.record("error.type", error_kind(error));
    }

    pub(crate) fn tool_ended(&self, is_error: bool) {
        self.0.record("tati.tool.is_error", is_error);
    }

    pub(crate) fn run_ended(&self, run: &AgentResponse) {
        self.0
            .record("gen_ai.usage.input_tokens", run.usage.input_tokens);
        self.0
            .record("gen_ai.usage.output_tokens", run.usage.output_tokens);
        self.0.record(
            "tati.finish_reason",
            tracing::field::debug(&run.finish_reason),
        );
        self.0.record("tati.iterations", run.iterations);
        self.0.record("tati.model_calls", run.summary.model_calls);
    }
}

#[cfg(not(feature = "tracing"))]
impl Span {
    pub(crate) fn agent(_: &str) -> Self {
        Self()
    }

    pub(crate) fn chat() -> Self {
        Self()
    }

    pub(crate) fn recall() -> Self {
        Self()
    }

    pub(crate) fn recall_ended(&self, _: RecallOutcome, _: usize, _: std::time::Duration) {}
    pub(crate) fn recall_failed(&self, _: &MemoryError) {}
    pub(crate) fn recall_inserted(&self, _: usize) {}
    pub(crate) fn end(self) {}

    pub(crate) fn embeddings() -> Self {
        Self()
    }

    pub(crate) fn embedded(&self, _: &str, _: u64, _: std::time::Duration) {}

    pub(crate) fn tool(_: &str, _: &str) -> Self {
        Self()
    }

    pub(crate) fn instrument<F: Future>(&self, work: F) -> F {
        work
    }

    pub(crate) fn model(&self, _: &str) {}
    pub(crate) fn usage(&self, _: Usage) {}
    pub(crate) fn timing(&self, _: &Timing) {}
    pub(crate) fn finish_reason(&self, _: &FinishReason) {}
    pub(crate) fn failed(&self, _: &ModelError) {}
    pub(crate) fn tool_ended(&self, _: bool) {}
    pub(crate) fn run_ended(&self, _: &AgentResponse) {}
}

impl Span {
    /// Everything a complete reply says about its call.
    pub(crate) fn reply(&self, reply: &ChatResponse) {
        self.model(&reply.model);
        self.usage(reply.usage);
        self.finish_reason(&reply.finish_reason);
        if let Some(timing) = &reply.timing {
            self.timing(timing);
        }
    }
}

/// The variant of an error, without its message, which may quote the conversation.
#[cfg(feature = "tracing")]
pub(crate) fn error_kind(error: &ModelError) -> &'static str {
    match error {
        ModelError::RateLimit { .. } => "rate_limit",
        ModelError::ContextOverflow(_) => "context_overflow",
        ModelError::ContextBudgetExceeded { .. } => "context_budget_exceeded",
        ModelError::OutOfMemory(_) => "out_of_memory",
        ModelError::Auth(_) => "auth",
        ModelError::InvalidRequest(_) => "invalid_request",
        ModelError::Api { .. } => "api",
        ModelError::Transport(_) => "transport",
        ModelError::Decode(_) => "decode",
        ModelError::EmptyReply { .. } => "empty_reply",
        ModelError::InvalidToolCall { .. } => "invalid_tool_call",
        ModelError::InvalidOutput { .. } => "invalid_output",
    }
}

/// Log what happened in a run that no span shows.
#[cfg_attr(not(feature = "tracing"), expect(unused_variables, reason = "no-op"))]
pub(crate) fn run_event(event: &AgentEvent) {
    #[cfg(feature = "tracing")]
    match event {
        AgentEvent::ContextTrimmed {
            iteration,
            dropped_messages,
            shortened_results,
        } => tracing::info!(
            target: "tati",
            iteration,
            dropped_messages,
            shortened_results,
            "context trimmed"
        ),
        AgentEvent::WindowShrunk {
            iteration,
            from,
            to,
        } => tracing::warn!(
            target: "tati",
            iteration,
            from,
            to,
            "out of memory: window shrunk"
        ),
        AgentEvent::ContextSummarized {
            iteration,
            summarised_messages,
            summary_tokens,
        } => tracing::info!(
            target: "tati",
            iteration,
            summarised_messages,
            summary_tokens,
            "context summarised"
        ),
        AgentEvent::ContextSummaryFailed { iteration, error } => tracing::warn!(
            target: "tati",
            iteration,
            error.type = error_kind(error),
            "context summary failed"
        ),
        AgentEvent::ToolRepair { iteration, .. } => {
            tracing::warn!(target: "tati", iteration, "tool call repair");
        }
        AgentEvent::OutputRepair { iteration, .. } => {
            tracing::warn!(target: "tati", iteration, "output repair");
        }
        AgentEvent::EmptyReply { iteration } => {
            tracing::warn!(target: "tati", iteration, "empty reply");
        }
        AgentEvent::Error(error) => {
            tracing::error!(target: "tati", { error.type = error_kind(error) }, "model call failed");
        }
        AgentEvent::MemoryFailed(_) => tracing::warn!(target: "tati", "memory recall failed"),
        AgentEvent::HookFailed(_) => tracing::error!(target: "tati", "hook failed"),
        _ => {}
    }
}

/// Log that a failed attempt is about to be made again.
#[cfg_attr(not(feature = "tracing"), expect(unused_variables, reason = "no-op"))]
pub(crate) fn retry(attempt: u32, delay: std::time::Duration, error: &ModelError) {
    #[cfg(feature = "tracing")]
    tracing::warn!(
        target: "tati",
        attempt,
        delay_ms = u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
        error.type = error_kind(error),
        "retrying the model call"
    );
}
