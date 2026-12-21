//! Bounded generation and deterministic review using ordinary checkpointed workflow nodes.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::Value;

use crate::message::Usage;
use crate::model::FinishReason;
use crate::runtime::RunLimits;
use crate::tool::UsageSink;
use crate::workflow::{Step, StepContext, StepError, WorkflowBuilder, function_step};

/// The result of a deterministic or human review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "verdict", rename_all = "snake_case", deny_unknown_fields)]
#[non_exhaustive]
pub enum Verdict {
    /// Allow the current candidate through.
    Accept,
    /// Ask for another candidate using this feedback.
    Revise {
        /// Correction to give the generator.
        feedback: String,
    },
    /// End the review with a business rejection.
    Reject {
        /// Why the candidate is rejected.
        reason: String,
    },
}

/// Input supplied to the generator in each round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenerationInput {
    /// Original input to the review.
    pub input: Value,
    /// Previous candidate and feedback when generating a revision.
    pub revision: Option<Revision>,
}

/// A candidate and the feedback that asked to revise it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Revision {
    /// The previous candidate, including JSON null when it was the candidate.
    pub candidate: Value,
    /// Feedback from the previous review.
    pub feedback: String,
}

/// What to do when revisions run out or stop making progress.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum OnExhausted {
    /// Fail the workflow.
    #[default]
    Fail,
    /// Return the last candidate with an explicit unaccepted result.
    ReturnLast,
}

/// Why the review stopped without acceptance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Exhaustion {
    /// The reviewer asked for more revisions than configured.
    RoundLimit,
    /// The candidate or the feedback repeated.
    Stalled,
}

/// The review's output when the workflow can continue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ReviewResult {
    /// The reviewer accepted the candidate.
    Accepted {
        /// The accepted candidate.
        candidate: Value,
        /// Number of generated candidates.
        rounds: u32,
    },
    /// The configured policy allowed the last candidate through with an exhaustion flag.
    Unaccepted {
        /// The last candidate.
        candidate: Value,
        /// Number of generated candidates.
        rounds: u32,
        /// Why the review could not reach acceptance.
        cause: Exhaustion,
    },
}

type Reviewer = dyn Fn(&Value, &StepContext) -> Result<Verdict, StepError> + Send + Sync;

/// Add a bounded deterministic review to a workflow. Each generation and verdict becomes a
/// separate workflow node, so a resumable run reuses saved rounds and candidates.
pub struct Review {
    generator: Arc<dyn Step>,
    reviewer: Arc<Reviewer>,
    max_revisions: u16,
    exhaustion: OnExhausted,
    limits: RunLimits,
}

impl Review {
    /// Build a review around a generator that consumes the JSON form of [`GenerationInput`].
    /// The reviewer receives the candidate and can use [`StepContext::request`] to ask a person.
    pub fn new(
        generator: impl Step + 'static,
        reviewer: impl Fn(&Value, &StepContext) -> Result<Verdict, StepError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            generator: Arc::new(generator),
            reviewer: Arc::new(reviewer),
            max_revisions: 2,
            exhaustion: OnExhausted::Fail,
            limits: RunLimits::default(),
        }
    }

    /// Set the maximum number of revisions after the initial generation. Zero reviews once.
    #[must_use]
    pub fn max_revisions(mut self, revisions: u16) -> Self {
        self.max_revisions = revisions;
        self
    }

    /// Choose how to handle a stalled or exhausted review.
    #[must_use]
    pub fn on_exhausted(mut self, exhaustion: OnExhausted) -> Self {
        self.exhaustion = exhaustion;
        self
    }

    /// Set limits for the whole review. Usage from saved generations counts after a restart.
    #[must_use]
    pub fn token_limits(mut self, limits: RunLimits) -> Self {
        self.limits = limits;
        self
    }

    /// Append the review, using the generator's name as the prefix for its workflow nodes.
    /// The next workflow node receives the JSON form of [`ReviewResult`].
    #[must_use]
    pub fn append_to(self, builder: WorkflowBuilder) -> WorkflowBuilder {
        let name = self.generator.name().to_owned();
        let mut builder = builder.step(function_step(format!("{name}.begin"), |input, _| async {
            encode(State {
                input,
                phase: Phase::Generate,
                spent: Usage::default(),
                revisions: Vec::new(),
            })
        }));
        let rounds = u32::from(self.max_revisions) + 1;
        for round in 1..=rounds {
            let generator = Arc::clone(&self.generator);
            let reviewer = Arc::clone(&self.reviewer);
            let exhaustion = self.exhaustion;
            let limits = self.limits;
            builder = builder
                .step(function_step(
                    format!("{name}.generate.{round}"),
                    move |state, ctx| {
                        let generator = Arc::clone(&generator);
                        async move {
                            let state = decode::<State>(state)?
                                .generate(&*generator, ctx, limits)
                                .await?;
                            encode(state)
                        }
                    },
                ))
                .step(function_step(
                    format!("{name}.review.{round}"),
                    move |state, ctx| {
                        let reviewer = Arc::clone(&reviewer);
                        async move {
                            let mut state: State = decode(state)?;
                            if matches!(state.phase, Phase::BudgetExhausted)
                                || matches!(state.phase, Phase::Review { .. })
                                    && (limits.reached(state.spent) || ctx.meter.exhausted())
                            {
                                return Err(StepError::ReviewBudgetExhausted);
                            }
                            if let Phase::Review { candidate } = state.phase {
                                state.phase = review_candidate(
                                    candidate,
                                    &mut state.revisions,
                                    &*reviewer,
                                    &ctx,
                                    round,
                                    rounds,
                                    exhaustion,
                                )?;
                            }
                            encode(state)
                        }
                    },
                ));
        }
        builder.step(function_step(format!("{name}.result"), |state, _| async {
            match decode::<State>(state)?.phase {
                Phase::Done(result) => encode(result),
                _ => Err(StepError::Failed("review ended without a result".into())),
            }
        }))
    }
}

#[derive(Serialize, Deserialize)]
struct State {
    input: Value,
    phase: Phase,
    spent: Usage,
    revisions: Vec<Revision>,
}

impl State {
    async fn generate(
        mut self,
        generator: &dyn Step,
        mut ctx: StepContext,
        limits: RunLimits,
    ) -> Result<Self, StepError> {
        if let Phase::Generate = self.phase {
            let meter = UsageSink::checkpointed(ctx.meter.clone(), limits, self.spent);
            if meter.exhausted() {
                self.phase = Phase::BudgetExhausted;
                return Ok(self);
            }
            ctx.meter = meter.clone();
            let input = encode(GenerationInput {
                input: self.input.clone(),
                revision: self.revisions.last().cloned(),
            })?;
            let result = generator.run(input, &ctx).await;
            self.spent = meter.close();
            self.phase = match result {
                Ok(_) if meter.exhausted() => Phase::BudgetExhausted,
                Ok(candidate) => Phase::Review { candidate },
                Err(StepError::Incomplete(FinishReason::TokenLimit)) => Phase::BudgetExhausted,
                Err(error) => return Err(error),
            };
        }
        Ok(self)
    }
}

#[derive(Serialize, Deserialize)]
enum Phase {
    Generate,
    Review { candidate: Value },
    Done(ReviewResult),
    BudgetExhausted,
}

fn review_candidate(
    candidate: Value,
    revisions: &mut Vec<Revision>,
    reviewer: &Reviewer,
    ctx: &StepContext,
    round: u32,
    rounds: u32,
    policy: OnExhausted,
) -> Result<Phase, StepError> {
    let exhausted = |candidate, cause| match policy {
        OnExhausted::Fail => Err(match cause {
            Exhaustion::RoundLimit => StepError::ReviewRoundLimit,
            Exhaustion::Stalled => StepError::ReviewStalled,
        }),
        OnExhausted::ReturnLast => Ok(Phase::Done(ReviewResult::Unaccepted {
            candidate,
            rounds: round,
            cause,
        })),
    };
    if revisions.iter().any(|prior| prior.candidate == candidate) {
        return exhausted(candidate, Exhaustion::Stalled);
    }
    let verdict = reviewer(&candidate, ctx).map_err(|error| match error {
        StepError::AwaitingAnswers(_) | StepError::AnswerDecode { .. } | StepError::Cancelled => {
            error
        }
        other => StepError::ReviewerFailed(other.to_string()),
    })?;
    match verdict {
        Verdict::Accept => Ok(Phase::Done(ReviewResult::Accepted {
            candidate,
            rounds: round,
        })),
        Verdict::Reject { reason } => Err(StepError::ReviewRejected { reason }),
        Verdict::Revise { feedback } => {
            if revisions.iter().any(|prior| prior.feedback == feedback) {
                exhausted(candidate, Exhaustion::Stalled)
            } else if round == rounds {
                exhausted(candidate, Exhaustion::RoundLimit)
            } else {
                revisions.push(Revision {
                    candidate,
                    feedback,
                });
                Ok(Phase::Generate)
            }
        }
    }
}

fn encode(value: impl Serialize) -> Result<Value, StepError> {
    serde_json::to_value(value).map_err(|error| StepError::Encode(error.to_string()))
}

fn decode<T: DeserializeOwned>(value: Value) -> Result<T, StepError> {
    serde_json::from_value(value).map_err(|error| StepError::Decode(error.to_string()))
}
