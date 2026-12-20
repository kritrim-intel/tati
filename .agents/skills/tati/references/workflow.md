# Workflow: Step, Workflow, AgentStep

Read this to chain functions and agents into a repeatable task: steps in order, parallel groups,
branches, and runs that resume from checkpoints.

## Contents

- Build and run
- Steps
- Parallel groups and branches
- Validated handoffs
- Resumable runs
- Agent steps
- Outcomes, events, cancellation
- Rules

## Build and run

```rust
let wf = Workflow::builder("name")
    .step(function_step("a", |input, ctx| async move { Ok(json!(1)) }))
    .step_checked(AgentStep::new("b", Arc::new(agent)).output(constraint),
                  StepSchemas::new().output(schema))
    .parallel("both", vec![Box::new(function_step("x", f)), Box::new(function_step("y", g))])
    .branch("pick", |v| Some("x".into()), vec![Box::new(function_step("x", f))])
    .observer(|e: &WorkflowEvent| { /* workflow, step, kind */ })
    .build()?;                                   // WorkflowBuildError: no nodes, empty or duplicate name, empty group/branch
let outcome = wf.run(json!("input"), CancellationToken::new()).await;   // no Result
// resumable: wf.run_resumable(&RunId::new("id")?, &FileCheckpointStore::new(dir), input, token).await?
```

All of it is in `tati::workflow`. Nodes run once each, top to bottom: no loops or graphs.

## Steps

- `Step` (object-safe, async): `name()` and `run(Value, &StepContext) -> Result<Value, StepError>`.
- `function_step(name, |Value, StepContext| async { .. })` makes one from a closure.
- `StepContext`: `workflow()`, `step()`, `cancel()`, and optional durable `run_id()`, `attempt()`, `idempotency_key()`.
- `StepError`: `Failed(String)`, `Cancelled`, `InvalidInput`, `InvalidOutput`, `Model`,
  `Incomplete`, `Hook`, `Output`, `Panicked`.

## Parallel groups and branches

- `parallel(name, Vec<Box<dyn Step>>)`: children run at once on the same input; output is an object
  keyed by child name. The first child to fail cancels the others (they end `Cancelled`) and the
  group fails with that error. A child that returns `Cancelled` also stops its siblings. Children
  must watch `ctx.cancel()`. Children are not schema-checked.
- `branch(name, select, Vec<Box<dyn Step>>)`: `select(&input) -> Option<String>` picks one arm by name;
  it runs with the same input. No arm or an unknown name fails the branch.

## Validated handoffs

`StepSchemas::new().input(schema).output(schema)` with `step_checked`. Input is checked before
the step runs, output before the next step starts. Same validator as tool arguments, schema used as
written (objects stay open unless `additionalProperties: false`; `false` rejects). `$ref`, `pattern`,
`format`, `minItems`... fail `build()` with `UnsupportedSchema`.

## Resumable runs

`run_resumable(&RunId, &dyn CheckpointStore, input, token)` records a running marker before
each node and saves each completion. Completed nodes do not rerun. An interrupted or failed
node retries with a higher `ctx.attempt()` and stable `ctx.idempotency_key()` (`{run}/{node}`):
side effects are at least once and need external deduplication. Parallel children append their own name to their node key; branch arms share the node key. Set `WorkflowBuilder::version` and change it when behavior changes; changed version,
input or node structure is refused. Legacy records lack child structure and cannot verify it.
`store.inspect(&run)` reports status, next node and attempts. Cancellation is persisted when
observed, and a cancelled run cannot resume implicitly; start a new run id. An OS lock excludes
concurrent file-store runners (`Busy`); saves use atomic revision checks (`StaleRevision`).
Custom stores must implement exclusive `claim` and atomic revision-checked saves. Use
`Workflow::new_checkpoint(input)` to pre-create a record. Attempts count persisted
reservations and may include a reservation interrupted before dispatch. The ordinary
`run` does not persist and its durable context metadata is `None`.

## Agent steps

`AgentStep::new(name, Arc<Agent>)`: fresh `Context` per run; task is the input string, compact
JSON for other values, or `.task_with(|v| ..)`. Output is the final text as a JSON string, or
with `.output(OutputConstraint)` the decoded and validated JSON. Build the agent with the same
constraint too. Delegating agents work unchanged. Failed, hook-faulted, unfinished and
cancelled runs fail or cancel the step.

## Outcomes, events, cancellation

- `WorkflowOutcome { workflow, steps: Vec<StepRecord{name, outcome}> }`, one per node; `value()` is the last
  output only when every node completed; `step(name)`, `is_completed()`.
- `StepOutcome`: `Completed(Value)`, `Failed(StepError)`, `Cancelled`, `NotRun`. The first
  non-completed node stops the run; earlier outcomes stay.
- Observer events: `StepStarted`, `Agent(AgentEvent)`, `StepFinished(StepStatus)`, each tagged
  with workflow and step name.
- In ordinary runs the token is cooperative; the workflow refuses to start a step once it has fired (rechecked after
  `StepStarted`); a value a step returns stays `Completed`. Agent steps race the token, so a hung
  hook cannot block cancellation. Resumable runs race cancellation against every node and drop it.
- Step panics become `Failed(Panicked)`; observer panics are ignored; observers must not block.

## Time limits and accounting

- `step_timeout(Duration)` bounds each dispatched step, parallel child or selected branch arm.
  Supply the same absolute `deadline(SystemTime)` on resume. A timeout returns
  `Failed(StepError::TimedOut)` and leaves the node retryable.
- Use `parallel_limit(NonZeroUsize)` to cap active children per group. Existing groups
  default to unrestricted concurrency.
- `token_limits(RunLimits)` shares one invocation budget among agent steps and delegates.
  `run_measured` and `run_resumable_measured` return the outcome, usage, elapsed time,
  and an incomplete flag. A resumed invocation with prior work marks usage incomplete.
- Run `check_checkpoint_store(store, &run_id)` on a disposable store with a fresh ID.
  The check leaves a completed record.

## Rules

- No loops or graphs: nodes run once, top to bottom.
- Orchestration of agents belongs in delegation, not in a workflow.
- Guide: `docs/guide/5-multi-agent/03-workflow.md`; examples: `examples/workflow.rs`, `examples/durable_workflow.rs`.
