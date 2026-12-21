# Resumable fan-out and synthesis

Register `FanOut` through `SequentialPlanner::fan_out` to apply one worker
to a list of independent items. A proposed stage names the worker and supplies
an array of objects with unique `id` and `input` fields. The entire proposal is
validated before dispatch. The host chooses the item limit, concurrency, timeout,
and join policy. The defaults are eight items, one active worker, and
`JoinPolicy::AllOrFail`. Keep concurrency at one when workers share a small GPU.

- `AllOrFail` cancels active siblings and skips queued work after a failure.
- `Quorum(n)` runs the whole batch and requires at least `n` successes.
- `BestEffort` runs the whole batch and returns every outcome.

Both successful outputs and typed failures appear in proposal order. A failed
join keeps its stage evidence in `PlanReport::completed`, sets
`PlanFailure::FanOutJoin`, and stops the plan before synthesis. An item deadline
produces `ItemFailure::TimedOut`. Connect `SequentialPlanner::observer` to collect
content-free start and finish events using the item position.

Use a dedicated persistent item checkpoint store alongside the parent workflow
store. Keep both stores and reuse the same run ID, original input, and registry
version on restart. A saved manifest binds the ordered item list to the stage.
Each item keeps a stable idempotency key and an attempt count. The planner
counts recorded usage per durable journal when an item resumes. Parent
cancellation waits for active item checkpoint writes. A worker interrupted
before its outcome is saved may run again. For tools with uncertain effects,
use a durable `AgentStep` with its session store. Give the scoped interruption
IDs back unchanged through `AgentStep::with_answers`. A timed-out or
sibling-cancelled worker with an uncertain tool operation requires
`ToolRecovery::Fail` for that operation before the item can settle. This records
the decision without redispatching a tool from a stopped item. If you wrap a
durable step, forward its `Step::settle_interrupted` hook.

Register `Synthesize` to make one tool-free model request with the full evidence
and original input. Set its context window, generation reserve, and optional
token estimator to match the serving model. The step checks the projected messages
before dispatch, including all eligible routes if the model is a `Router`. `PlanFailure::SynthesisTooLarge` leaves the evidence in the report.

Run the [offline example](../../../examples/plan_fan_out.rs). Its two successful
carrier notes meet quorum and its missing note remains visible to synthesis.

```sh
cargo run --features orchestration --example plan_fan_out
```
