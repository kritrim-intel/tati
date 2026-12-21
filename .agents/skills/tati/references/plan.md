# Sequential planning

Enable `orchestration`. Pass a planner step returning `SequentialPlan` JSON
to `SequentialPlanner::new` and register named worker and synthesis steps.
A worker receives `PlanWorkerInput`. Start or resume the resulting
`TypedWorkflow<Value, PlanReport>` using the same run ID, store, input, and
registry version. Bump that version when changing a registered binding.

Each plan is validated before dispatch. Only worker steps that explicitly
return `StepError::RequestReplan` trigger a replacement plan. Scope proposals
to remaining work. Check `PlanReport::failure` even for a completed workflow
outcome. On token exhaustion, `PlanReport::completed` retains successful work.

See `docs/guide/5-multi-agent/08-sequential-plans.md` and
`examples/sequential_plan.rs`.

## Fan-out and synthesis

Register `FanOut::new(worker, item_store)` with `SequentialPlanner::fan_out`.
The plan supplies an ordered list of `FanOutItem` values. Keep the dedicated
item store alongside the parent workflow store. Set `max_items`,
`concurrency`, `join`, and `item_timeout` on the host. A fan-out stage
returns a `FanOutReport` through its `PlanResult::output`.

Use `Synthesize` for one model request with a `ContextBudget` and an
optional `TokenEstimator`. On `PlanFailure::SynthesisTooLarge`, inspect the
retained stage evidence. See `examples/plan_fan_out.rs`.

For release verification, run `cargo run --features orchestration --example
plan_fan_out`. The [orchestration quickstart](../../../../docs/guide/5-multi-agent/10-orchestration.md)
shows how to reopen both stores and correlate run ID, step, and attempt. Allowlist
lifecycle kinds when logging. Raw agent events can include model and tool data.
