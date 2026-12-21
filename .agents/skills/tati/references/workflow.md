# Workflow: Step, Workflow, TypedWorkflow, AgentStep

Read this to chain functions and agents into a repeatable task: steps in order, parallel groups,
branches, and runs that resume from checkpoints.

## Contents

- Build and run
- Typed workflows
- Typed agents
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

## Typed workflows

- Implement `TypedStep` with associated input and output types that support Serde and
  `JsonSchema`. Build with `TypedWorkflow::builder(name).version(version).then(step)`.
  Each `then` connects the previous output to the next input at compile time. Typed branch
  arms share input and output types. The selector takes `&Input` and returns an arm name.
- Call `run(&RunId, &dyn CheckpointStore, &input, token)` directly or through
  `Runnable<Input, Output>`. Use the same call to retry with the original input. For
  `AwaitingAnswers`, submit answers with `resume`. See [review](review.md).
- Match `TypedOutcome::Completed(output)`, `Paused(interrupts)`, `AwaitingAnswers(requests)`,
  `Cancelled`, or
  `Failed { step, kind, error }`. Business rejections belong in the completed output enum.
  Use `FailureKind` to distinguish invalid model output from schema and typed data conversion
  failures. Checkpoint failures are returned separately as `Err(CheckpointError)`.
- Reach the lower-level JSON workflow through `as_workflow()`. See
  `examples/typed_workflow.rs` for a typed policy and a resumed result.

## Typed agents

- Build `TypedAgentStep::new(name, Arc<Agent>, task, merge)`. The task formatter takes `&I`
  and returns a prompt. The merge takes `(I, M)` and returns the next typed value `O`.
- Configure the agent with `submit::<M>(tool_name)` for the default step mode. The terminal tool
  preserves the validated argument JSON. For checked text,
  configure the agent and step with the same `OutputConstraint`. See
  [constrained output](constrained-output.md).
- Pass the step to `TypedAgent::new(step)` for a standalone `Runnable<I, O>` or append it
  with `TypedWorkflow::builder(name).then(step)`. See `examples/support_harness.rs` for both.

## Steps

- `Step` (object-safe, async): `name()` and `run(Value, &StepContext) -> Result<Value, StepError>`.
- `function_step(name, |Value, StepContext| async { .. })` makes one from a closure.
- `StepContext`: `workflow()`, `step()`, `cancel()`, and optional durable `run_id()`, `attempt()`, `idempotency_key()`.
- `StepError`: `Failed(String)`, `Cancelled`, `InvalidInput`, `InvalidOutput`, `Model`,
  `Decode`, `Encode`, `Incomplete`, `Hook`, `Output`, `Panicked`.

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
`minItems`... fail `build()` with `UnsupportedSchema`. Workflow schemas accept `format` as an
annotation.

## Resumable runs

`run_resumable(&RunId, &dyn CheckpointStore, input, token)` records a running marker before
each node and saves each completion. Completed nodes do not rerun. An interrupted or failed
node retries with a higher `ctx.attempt()` and stable `ctx.idempotency_key()` (`{run}/{node}`):
side effects are at least once and need external deduplication. Parallel children append their own name to their node key; branch arms share the node key. Set `WorkflowBuilder::version` and change it when behavior changes; changed version,
input, node structure or a recorded step schema is refused. Legacy records can lack structure
and schema identity. They skip the corresponding checks on first resume and record the current
identities for later invocations.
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
- Observer events carry workflow and step names, plus optional `run_id` and `attempt`
  for resumable execution. `StepStarted` and `StepFinished(StepStatus)` describe
  lifecycle. `Agent(AgentEvent)` may contain model or tool content. See
  [plan](plan.md) for orchestration lifecycle logging.
- In ordinary runs the token is cooperative; the workflow refuses to start a step once it has fired (rechecked after
  `StepStarted`); a value a step returns stays `Completed`. Agent steps race the token, so a hung
  hook cannot block cancellation. Resumable runs race cancellation against nodes by default.
  Fan-out steps drain active item checkpoint writes before settling parent cancellation.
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
