# Workflow: Step, Workflow, AgentStep

Read this to chain functions and agents into a repeatable sequential task.

## Contents

- Build and run
- Steps
- Validated handoffs
- Agent steps
- Outcomes, events, cancellation
- Rules

## Build and run

```rust
let wf = Workflow::builder("name")
    .step(function_step("a", |input, ctx| async move { Ok(json!(1)) }))
    .step_checked(AgentStep::new("b", Arc::new(agent)).output(constraint),
                  StepSchemas::new().output(schema))
    .observer(|e: &WorkflowEvent| { /* workflow, step, kind */ })
    .build()?;                                   // WorkflowBuildError: no steps, empty or duplicate name
let outcome = wf.run(json!("input"), CancellationToken::new()).await;   // no Result
```

All of it is in `tati::workflow`. Sequential only: no graphs, branches or checkpoints.

## Steps

- `Step` (object-safe, async): `name()` and `run(Value, &StepContext) -> Result<Value, StepError>`.
- `function_step(name, |Value, StepContext| async { .. })` makes one from a closure.
- `StepContext`: `workflow()`, `step()`, `cancel()`.
- `StepError`: `Failed(String)`, `Cancelled`, `InvalidInput`, `InvalidOutput`, `Model`,
  `Incomplete`, `Hook`, `Output`, `Panicked`.

## Validated handoffs

`StepSchemas::new().input(schema).output(schema)` with `step_checked`. Input is checked before
the step runs, output before the next step starts. Same validator as tool arguments, schema used as
written (objects stay open unless `additionalProperties: false`; `false` rejects). `$ref`, `pattern`,
`format`, `minItems`... fail `build()` with `UnsupportedSchema`.

## Agent steps

`AgentStep::new(name, Arc<Agent>)`: fresh `Context` per run; task is the input string, compact
JSON for other values, or `.task_with(|v| ..)`. Output is the final text as a JSON string, or
with `.output(OutputConstraint)` the decoded and validated JSON. Build the agent with the same
constraint too. Delegating agents work unchanged. Failed, hook-faulted, unfinished and
cancelled runs fail or cancel the step.

## Outcomes, events, cancellation

- `WorkflowOutcome { workflow, steps: Vec<StepRecord{name, outcome}> }`; `value()` is the last
  output only when every step completed; `step(name)`, `is_completed()`.
- `StepOutcome`: `Completed(Value)`, `Failed(StepError)`, `Cancelled`, `NotRun`. The first
  non-completed step stops the run; earlier outcomes stay.
- Observer events: `StepStarted`, `Agent(AgentEvent)`, `StepFinished(StepStatus)`, each tagged
  with workflow and step name.
- The token is cooperative; the workflow refuses to start a step once it has fired (rechecked after
  `StepStarted`); a value a step returns stays `Completed`. Agent steps race the token, so a hung
  hook cannot block cancellation.
- Step panics become `Failed(Panicked)`; observer panics are ignored; observers must not block.

## Rules

- Sequential only: no graph, branch or checkpoint layer.
- Orchestration of agents belongs in delegation, not in a workflow.
- Guide: `docs/guide/5-multi-agent/03-workflow.md`; example: `examples/workflow.rs`.
