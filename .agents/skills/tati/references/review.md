# Human answers and review

- [Pause and resume](#pause-and-resume) for a typed answer from any resumable workflow step.
- [Bounded generation](#bounded-generation) for deterministic or human review with feature
  `orchestration`.

## Pause and resume

Derive `JsonSchema` and `Deserialize` for the answer type. Call
`ctx.request::<Answer>("decision", "v1", &context)?` inside the step. Give distinct names to
distinct questions in the same step. Version a question when its answer contract changes.

Match `TypedOutcome::AwaitingAnswers(requests)` or `StepOutcome::AwaitingAnswers(requests)`.
Present each request's reason and schema. Collect `(request.id.clone(), json_value)` pairs into
`Answers` and call `resume(&run, &store, input, answers, cancel)` on the same runner. The store
checks the schema and saves answers before dispatch. To recover after a crash, call `run` again
with the original input to reuse saved answers. If Rust deserialization rejects an answer,
`InvalidAnswers` reopens that question for a replacement and preserves the other answers.
Keep effects before the request idempotent.

## Bounded generation

Pass a generator `Step` and a deterministic closure to `Review::new`. Decode the generator's
JSON input as `GenerationInput`. Use the original input initially and feed back the previous
candidate and feedback on revision. Return `Verdict::Accept`, `Revise { feedback }`, or
`Reject { reason }`. For a human reviewer return `ctx.request::<Verdict>(name, version, candidate)`.

Call `append_to` on a `WorkflowBuilder` and use a checkpoint store for reusable rounds.
`max_revisions(0)` means one generation and review. Use `token_limits` to share a persistent
review budget. Decode the output as `ReviewResult` and match `Accepted` before relying on
the candidate. `OnExhausted::ReturnLast` permits `Unaccepted` when revising stalls or reaches
the cap. Rejection, reviewer failure and budget exhaustion still fail the node.
