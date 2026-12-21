# Typed workflows

A typed workflow takes a Rust value and returns a Rust value. It uses the same executor and
checkpoint store as a [JSON workflow](03-workflow.md). Run the [refund example](../../../examples/typed_workflow.rs)
with `cargo run --example typed_workflow`. It runs a pure Rust policy step and reads the same
decision back from its checkpoint on the second call.

## Build a workflow

Implement `TypedStep` with `Input` and `Output` types that implement Serde serialization and
deserialization and Schemars `JsonSchema`. `TypedWorkflow::builder(name).then(step)` takes the
new step's output type as its next input type. For example, a step producing `Decision` can only
be followed by a step consuming `Decision`. A `branch(name, select, arms)` passes the typed input
to its selector. The selector returns the name of the chosen arm. Every arm consumes the same
input type and produces the same output type, and just the selected arm runs.

TaTi derives JSON schemas at build time and uses them to validate edges at runtime. It validates
the branch input before invoking the selector. Each checked step decodes its input from JSON,
runs with the decoded value, encodes the output, and checks its schema before the next node
starts. `format` is an annotation, including the integer formats Schemars emits for `u64`.
A schema with an unsupported workflow validation keyword fails at build time.
The builder also exposes step timeouts, an absolute deadline, token limits, and workflow events.

## Run and resume

Call `run(&run_id, &store, &input, cancel)` on the workflow or through a
`&dyn Runnable<Input, Output>`. The caller supplies the store for each invocation, as with
`Workflow::run_resumable`. Call `run` again with the same run ID, store, and input to resume.
For `TypedOutcome::AwaitingAnswers`, send the pending answers through `Runnable::resume`.
See [human answers and bounded review](07-human-review.md).
The stored outputs of completed nodes feed the remaining nodes. A failed or interrupted node
can run again, so use its `StepContext::idempotency_key()` for side effects.

- `Completed(output)` carries the domain value, including any rejection defined by the harness.
- `Failed { step, kind, error }` carries the failed node, a classification for application logic,
  and the underlying `StepError`. Schema and typed data conversion failures are `InvalidInput`.
  Agent output errors are `InvalidModelOutput`. Recovery-required errors carry the operation ID.
- `Paused(interrupts)` carries existing durable agent interrupts. The durable step owns how its
  answers are supplied.
- `Cancelled` also covers a checkpoint that already recorded cancellation.

Store and checkpoint errors come back as `Err(CheckpointError)`. Each new checkpoint records
step schemas, including branch arms, independently of the workflow version. A changed recorded
schema produces `CheckpointError::Mismatch` before dispatch. Legacy records without schema
identity use the other checkpoint checks on their first resume and record the current schemas
for later resumes. Set the workflow version when you need
to distinguish behavior changes that preserve the input and output schemas.

`as_workflow()` gives access to the underlying `Workflow` for JSON callers and existing workflow
APIs.
