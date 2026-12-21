# Human answers and bounded review

Run the offline [support harness](../../../examples/support_harness.rs) with
`cargo run --example support_harness`. Its typed workflow routes a ticket to a specialist,
checks the specialist proposal against refund policy, and pauses for a human verdict before
returning the support decision.

## Request an answer from a step

A `Step` or `TypedStep` can call
`ctx.request::<Verdict>("refund_review", "v1", &proposal)?`, where `Verdict` implements
`JsonSchema` and `Deserialize`. The request reason is any serializable value. Use a
distinct name for each question in a step and update its version when its meaning or answer
contract changes. Question IDs are stable across attempts and distinct across run IDs and steps.
Answer schemas use the same enforced JSON Schema subset as workflow edges. For a custom
`Deserialize` implementation, provide a matching `JsonSchema` contract. Send Rust integer
fields as JSON integers within the type's range.

A resumable run returns `TypedOutcome::AwaitingAnswers(requests)` or, for the JSON runner,
`StepOutcome::AwaitingAnswers(requests)`. Each request contains its ID, name, version, reason
and derived schema. Collect the answers as `Answers` from `(request.id.clone(), json_value)`
pairs and pass them to `Runnable::resume` or `Workflow::resume` with the original input,
store and run ID. Agent tool and hook pauses use their existing agent-session protocol.

The runner checks the entire batch against the checkpoint's current request IDs and schemas
under the run claim. Missing, stale, duplicate or invalid entries leave the pause active and
preserve the attempt count. A schema-valid batch is saved with the next attempt before dispatch.
Calling `run` again returns the saved unanswered requests or continues a previously accepted attempt.
A custom Rust deserializer runs when the step reaches the question. If it rejects an answer and
the step propagates the error, the runner returns `CheckpointError::InvalidAnswers` and reopens that
question. Submit a replacement with the same question ID. Previously accepted answers remain saved.
After an interruption during dispatch, use `run` to replay the step with saved answers. The
deserializer runs again when replay reaches the question. Steps restart from the beginning, so
use the step's idempotency key for external effects. For a parallel group,
the first child that ends the group can surface a request. Siblings can execute again on resume.

## Bound a generation and review loop

Enable the `orchestration` feature and build a `Review` with a generator `Step` and a
deterministic reviewer. The generator receives a JSON `GenerationInput` with the original
input and optional `Revision` containing the preceding candidate and feedback. An
`AgentStep::task_with` can translate that input into a corrective prompt.

```rust
use tati::orchestration::{Review, Verdict};
use tati::workflow::{Workflow, function_step};

let generator = function_step("draft", |input, _| async move {
    Ok(input["input"].clone())
});
let workflow = Review::new(generator, |candidate, _| {
    Ok(if candidate.is_string() {
        Verdict::Accept
    } else {
        Verdict::Reject { reason: "Expected a quote from the source".into() }
    })
})
.max_revisions(0)
.append_to(Workflow::builder("extract"))
.build()
.unwrap();
```

A reviewer can also return `ctx.request::<Verdict>("review", "v1", candidate)` to support a
human revision. The generator and reviewer each occupy a checkpoint node per round. A restart
reuses saved candidates and verdicts and resumes at the first unfinished node. Use
`Workflow::run_resumable_measured` and `Workflow::resume_measured` for invocation usage.

An explicit `Verdict::Reject` fails the review gate with `StepError::ReviewRejected`.
A domain decision such as `SupportDecision::Rejected` can still be the successful result of a
completed support run.

The default allows two revisions after the initial generation. A candidate or feedback that
repeats any prior round stops the review early. `OnExhausted::Fail` fails the workflow on a stall or round cap.
`OnExhausted::ReturnLast` yields `ReviewResult::Unaccepted` with its cause and round count.
Rejecting a candidate, a reviewer error, or running out of token budget fails the workflow.
`Review::token_limits` shares a budget across generations and restores usage from saved
generations and durable agent responses loaded from a completed or paused session. Such
responses count toward the review's budget without adding new invocation usage. Replaying a
model reply from an interrupted session journal also counts toward invocation usage under
the workflow runner's accounting rules. Each invocation respects its enclosing workflow's
current token budget. A model reply can reach or overshoot the limit because usage arrives with the reply.
