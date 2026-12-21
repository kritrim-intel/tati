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
