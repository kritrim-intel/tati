# Workflow

A workflow runs a fixed list of nodes in order. Each step takes a JSON value and returns a
JSON value; the output of one node is the input of the next. A step is a plain async function
or an agent. A node can also be a **parallel group** (steps that run at the same time on the
same input) or a **branch** (one arm, chosen from the input). A run can save a **checkpoint**
after each node and resume from it after a failure. The result names how every node ended, so a
failure leaves you with the earlier outputs. Companion programs: `cargo run --example workflow`
([`examples/workflow.rs`](../../../examples/workflow.rs)), which uses a scripted `MockModel` unless
`TATI_MODEL` names a local model, and `cargo run --example durable_workflow`
([`examples/durable_workflow.rs`](../../../examples/durable_workflow.rs)), which needs no model.

There are no loops or graphs: every node runs at most once, top to bottom, so a run is bounded
by the number of nodes. A workflow imports the agent layer; the agent layer never knows about
workflows.

## Public API

```rust
let workflow = Workflow::builder("trip")
    .step(function_step("brief", |input, _ctx| async move {
        Ok(json!(format!("Plan a trip to {}", input.as_str().unwrap_or(""))))
    }))
    .step_checked(
        AgentStep::new("plan", Arc::new(planner)).output(constraint),
        StepSchemas::new().output(plan_schema),
    )
    .build()?;

let outcome = workflow.run(json!("Lisbon"), CancellationToken::new()).await;
```

- `Step` is an object-safe async trait: `name()` and
  `run(input: Value, ctx: &StepContext) -> Result<Value, StepError>`. Implement it or use
  `function_step(name, closure)`, where the closure takes `(Value, StepContext)`.
- `StepContext` gives the workflow name, the step name and the run's `CancellationToken`.
- `Workflow::builder(name)` takes ordered nodes: `step`, `step_checked`, `parallel` and `branch`.
  `build()` fails with `WorkflowBuildError` for no nodes, an empty name, a duplicate name
  (`DuplicateStep`; steps, groups and arms share one namespace) or an empty group or branch
  (`EmptyGroup`).
- `Workflow::run(input, cancel)` never returns `Err`: every problem is a step outcome.

## Outcomes

`WorkflowOutcome` holds one `StepRecord { name, outcome }` per node, in order. A parallel
group's value maps each child's name to its output; a branch's value is the chosen arm's output.
The arms that were not chosen do not appear:

| `StepOutcome` | Meaning |
| --- | --- |
| `Completed(Value)` | The step produced a valid value. |
| `Failed(StepError)` | The step failed, or its input or output broke its schema. |
| `Cancelled` | The step returned `StepError::Cancelled`, or the token had fired before it started. |
| `NotRun` | An earlier step failed or was cancelled. |

The first node that is not `Completed` ends the run; later nodes are `NotRun` and earlier
outcomes are kept. `outcome.value()` is the last step's output, and only when every step
completed. `step(name)`, `is_completed()` and `steps` let you inspect the rest.

## Validated handoffs

`step_checked(step, StepSchemas::new().input(schema).output(schema))` checks JSON against a
schema. The input is checked before the step runs (a bad input is `StepError::InvalidInput`
and the step never starts); the output is checked before the next step starts
(`StepError::InvalidOutput`). Checking uses the tool-argument validator on the schema **as
written**: types, required fields, enums, bounds, `additionalProperties`, and boolean
schemas (`false` rejects every value). An object accepts extra properties unless the schema
says `additionalProperties: false`.

The validator cannot enforce everything, so `build()` rejects a schema that uses `$ref`,
`pattern`, `format`, `not`, `if`/`then`/`else`, `contains`, `minItems`, `maxItems`,
`uniqueItems` and similar keywords (`WorkflowBuildError::UnsupportedSchema`) instead of
letting bad data through. Inline references before passing the schema.

## Parallel groups

`parallel(name, Vec<Box<dyn Step>>)` runs its steps at the same time. Each gets a clone of the
group's input. The group's output is a JSON object keyed by child name, in declaration order:

```rust
.parallel("checks", vec![
    Box::new(function_step("stock", stock_check)),
    Box::new(function_step("address", address_check)),
])
// the next node receives {"stock": ..., "address": ...}
```

- **Fail fast.** The first child to fail cancels the group's child token. The other children
  stop cooperatively and end `Cancelled`. The group records `Failed` with the error of the
  child that failed first, and later nodes are `NotRun`.
- **Cancel from outside.** Cancelling the run cancels the group; it records `Cancelled`.
- **A child that cancels itself** (returns `StepError::Cancelled`) also stops its siblings.
- **Cooperative stop.** Like any step, a child must watch `ctx.cancel()`. A child that ignores
  the token delays the group's result until it returns.
- Children are not schema-checked, and they take the input as is. Check inside the step.

## Branches

`branch(name, select, Vec<Box<dyn Step>>)` runs one arm. `select` reads the input and returns the
arm's name; the arm runs with the same input and its output is the branch's output:

```rust
.branch("route", |order| Some(if order["amount"] > 100 { "review" } else { "auto" }.into()), vec![
    Box::new(function_step("auto", approve)),
    Box::new(function_step("review", queue_for_review)),
])
```

- No arm chosen (`select` returns `None`), or an unknown name, fails the branch with
  `StepError::Failed`. Other arms are never run.
- The arms are not schema-checked.

## Resumable runs

`Workflow::run_resumable(&run_id, &store, input, cancel)` runs the workflow and saves a
checkpoint after each node completes. Run it again with the same `RunId` after a failure or a
cancel, and it picks up where it stopped:

```rust
let store = FileCheckpointStore::new("checkpoints");          // one JSON file per run
let run = RunId::new("order-1001")?;                          // letters, digits, - _ .
let outcome = workflow
    .run_resumable(&run, &store, order.clone(), CancellationToken::new())
    .await?;                                                  // CheckpointError, not Result in the outcome
```

- **What is saved.** The workflow name, the input, every node name in order, and each completed
  node with its output. A checkpoint is written before the run starts and after every completed
  node.
- **Resume.** Completed nodes are not run again. They appear in the outcome as `Completed` with
  the stored value, and the first unfinished node receives the last stored value. A node that
  failed or was cancelled is not recorded, so resuming a failed run runs that node again.
- **Refusing a mismatch.** A checkpoint for another workflow, another input, or a node list
  that differs anywhere (including a node that has not run yet) is a `CheckpointError::Mismatch`.
  The run is not restarted silently.
- **Delivery is at least once.** A node that was running when the process stopped runs again on
  resume, so a step with side effects (charging a card, sending an email) must be idempotent or
  use its own key. A parallel group is one unit: a crash inside it reruns the whole group.
- **Stores.** `FileCheckpointStore` writes `<run>.json` through a temporary file, syncs it, and
  renames it over the old one (on Unix the directory is synced too). A run id has one writer at a
  time. Implement `CheckpointStore` (`load`, `save`) to keep checkpoints in a database; `save`
  must be atomic.
- `run` (without a store) is unchanged: nothing is saved.

## Agent steps

`AgentStep::new(name, Arc<Agent>)` runs an existing agent as a step.

- **Task.** Each run starts on a fresh `Context`. A JSON string input is the task; any other
  value is sent as compact JSON; `task_with(|input| ...)` builds it yourself.
- **Output.** The agent's final text as a JSON string, or with `output(OutputConstraint)` that
  text parsed and validated into a JSON value (`StepError::Output` when it does not fit).
  Build the agent with the same constraint (`AgentBuilder::output`) so the server enforces it
  too; the step validates locally anyway, because a server constraint is a hint.
- **Failure.** A failed model call is `StepError::Model`, a hook fault `StepError::Hook`, a
  run that stopped early (token or iteration limit, context window) `StepError::Incomplete`,
  and a cancelled run `Cancelled`. The finish reason decides: only `FinishReason::Error`
  is `Model`, so a context-window ending is `Incomplete(ContextWindowExceeded)` even
  though the response carries the overflow error.
- **Delegation.** The agent can have `as_tool` or delegation tools; the step does not care.

## Events

`WorkflowBuilder::observer(|event| ...)` receives `WorkflowEvent { workflow, step, kind }`:
`StepStarted`, `Agent(AgentEvent)` for every event of an agent step's run, and
`StepFinished(StepStatus)`. The workflow and step name tag every event, so one observer can
follow a whole pipeline.

- The observer runs inline on the workflow's task: it **must not block**; hand work to a
  channel instead. A slow observer slows the run and delays cancellation.
- An observer that panics is caught and ignored: the panic never fails the run and the
  observer keeps being called.
- A cancelled agent step drops the run mid-flight, so its final `Done` event is not
  reported.

## Cancellation

The token reaches every step through `StepContext::cancel()`; `AgentStep` hands it to the
agent run and also races the run against the token, so cancellation returns promptly even
when a hook never returns. Precedence:

- Before a step starts (checked before the step and again after the `StepStarted` event, so
  an observer may cancel) the step is `Cancelled` and does not run.
- While a step runs, stopping is cooperative. A function step that ignores the token and
  returns a value is `Completed` with that value; the next node is then `Cancelled`.
- In a parallel group, a child's error that arrives after the run was cancelled is not a
  failure: the group is `Cancelled`.
- A step that returns `StepError::Cancelled` is `Cancelled`.

## Panics

A step that panics while running becomes `Failed(StepError::Panicked(message))`; earlier
outcomes are kept and later nodes are `NotRun`. A panic in a parallel child fails the group. Step names are read once at build, so a step
cannot rename itself after duplicate checking.

## Migrating from the first draft API

The earlier synchronous `Step` (`run(&self, &str) -> Result<String>`), `Workflow::new()`,
`.then(step)` and `run(&str)` were replaced; the crate is unreleased, so there is no
compatibility shim. Move to `Workflow::builder(name).step(..).build()?`, JSON `Value` input
and output, `function_step` for plain functions, and `run(input, token).await`, which
returns a `WorkflowOutcome` instead of `Result<String>`. An empty workflow is now a build
error rather than a pass-through.

## Design notes

- Why JSON in and out: steps compose without shared types, and the JSON boundary is where
  schema validation applies. Wrap typed code in a step with `serde_json`.
- Why `run` returns no `Result`: a failure is data you inspect next to the outputs that
  came before it.
- Usage is not aggregated by the workflow: read it from `AgentEvent::Done` in the observer.
