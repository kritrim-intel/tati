# Orchestration quickstart

Enable the optional `orchestration` Cargo feature. TaTi runs handoffs, reviews,
and plans on its workflow executor. Keep the candidate models and worker registry
in application code. Start with one active worker when models share a local GPU.

| Pattern | When to use it |
| --- | --- |
| [Typed handoffs](04-handoff.md) | Route a conversation to a registered specialist and preserve its typed final answer |
| [Bounded human review](07-human-review.md) | Apply a deterministic verdict or pause for a typed answer before proceeding |
| [Sequential plans](08-sequential-plans.md) | Validate a model-selected list of work against a worker registry |
| [Fan-out and synthesis](09-fan-out.md) | Run independent items with individual checkpoints, a bounded join, and one synthesis step |

## Run an offline restart

```sh
cargo run --features orchestration --example plan_fan_out
```

The [example](../../../examples/plan_fan_out.rs) uses scripted replies and two
processes. The first accepts a plan, completes the delivery item, and pauses for
verification of a damage note. The second reopens both checkpoint stores and
submits the saved request's answer. The delivery item is reused. The missing
signature remains a typed failure in the ordered evidence. Quorum allows one
synthesis request with that complete evidence.

For an application restart, keep the same run ID, original input, registry
version, parent checkpoint store, and item checkpoint store. Keep the session
store too when workers are durable agents. Use the same model and worker
bindings or bump the registry version. An interrupted attempt can run again.
An uncertain tool call may require an explicit recovery decision.

## Correlate lifecycle events

Use `WorkflowBuilder::observer` or `SequentialPlanner::observer`.
`WorkflowEvent` carries a workflow name and step name. Resumable events also
carry the run ID and attempt. Use opaque run IDs and application-defined step
names if traces leave the application.

For content-free logging, allowlist `StepStarted`, `StepFinished`, `FanOut`,
`HistoryTransfer`, `RecoveryRequired`, and `SynthesisOverflow`. Plan slots, hop
names, and review rounds identify the policy phase. Step events describe slots,
including slots that do no work after a policy settles. Fan-out start events
identify dispatched items by position, including on retries. Step status identifies a pause or
cancellation. `RecoveryRequired` identifies the affected step or item attempt. The operation
ID stays in the returned error.
`SynthesisOverflow` carries the estimated and available token counts. The
`Agent` observer variant can contain messages, tool data, and model output.
The example sends allowlisted events to stderr and its result to stdout.

## Release verification

The deterministic release checks exercise a process kill and replay during
fan-out, handoff and review, uncertain durable tool decisions, ordered synthesis
with zero dispatch on overflow, and loading legacy workflow checkpoints.
The examples require no live model endpoint.

```sh
cargo run --features orchestration --example typed_handoff
cargo run --features orchestration --example sequential_plan
cargo run --features orchestration --example plan_fan_out
cargo run --example support_harness
cargo test --workspace
cargo test --workspace --all-features
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo fmt --all --check
```
