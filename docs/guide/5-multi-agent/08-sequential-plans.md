# Resumable sequential plans

Enable the optional `orchestration` feature when the application needs to choose
its next worker from a fixed registry. Use `SequentialPlanner` with a TaTi
workflow step that returns a `SequentialPlan` as JSON. For model-generated plans,
configure an agent step to return checked JSON with the plan's schema.

Register worker and synthesizer steps by name. A plan supplies ordered stages
with worker names and JSON inputs. Each worker receives the original input, its
item, and the previous successful outputs as `PlanWorkerInput`. Register a
synthesizer when you want a final step to consume those outputs.

TaTi checks the whole proposal before dispatch. Invalid JSON, unknown workers,
duplicate stages, excessive item counts and unknown synthesizers consume the
repair allowance. By default a plan can have up to eight stages, one repair
per proposal, and one replacement plan. Workers can explicitly return `StepError::RequestReplan` to
replace remaining work. Repeating an earlier stage sequence or scheduling an already
completed stage ends with `PlanFailure::NoProgress`.

The typed workflow applies the normal run and resume contract. Persist the
checkpoint store and reuse the original run ID and input. Change the
application-defined registry version when changing a callback's implementation
or configuration. Checkpoint identity also includes registry names, bounds and
token limits. Completed proposals and stages are reused. An interrupted step
can run again, so use durable agent steps for tools with uncertain effects.

A terminal policy decision appears in `PlanReport::failure`. On token exhaustion
the report includes completed stages without starting further model calls.
Infrastructure errors and pauses use the usual `TypedOutcome` variants.
The planner budget includes usage recorded by completed stages. Uncheckpointed
calls can be repeated after loss of the process.

Run the [offline example](../../../examples/sequential_plan.rs).

```sh
cargo run --features orchestration --example sequential_plan
```
