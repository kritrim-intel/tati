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
`pattern`, `not`, `if`/`then`/`else`, `contains`, `minItems`, `maxItems`,
`uniqueItems` and similar keywords (`WorkflowBuildError::UnsupportedSchema`) instead of
letting bad data through. Inline references before passing the schema. Workflow schemas
accept `format` as an annotation.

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

`Workflow::run_resumable(&run_id, &store, input, cancel)` writes a checkpoint before each
node starts and after it completes. Pass the same run id, workflow version and input to resume
a failed or interrupted run. Set `.version("1")` on the builder and change it when a step's
behavior changes; the default version is the empty string for existing workflows.

```rust
let store = FileCheckpointStore::new("checkpoints");
let run = RunId::new("order-1001")?;
let outcome = workflow.run_resumable(&run, &store, order, CancellationToken::new()).await?;
let inspection = store.inspect(&run).await?; // import CheckpointStore
```

A completed node is never rerun. A node recorded as running when the process stopped is retried,
so its side effects are at least once, not exactly once. Within a resumable step,
`ctx.run_id()`, `ctx.attempt()` and `ctx.idempotency_key()` return `Some`; the key is
`{run}/{node}` and stays the same across attempts. Parallel children append their own name to the enclosing node key; branch arms share the
node key. All share the enclosing node attempt. In key components, `%` and `/` are escaped
as `%25` and `%2F` so distinct names remain distinct. Apply deduplication at the external service; the key
alone does not prevent duplicate effects. Ordinary runs return `None` for these fields.

The inspection reports `Ready`, `Running`, `Failed`, `Completed` or `Cancelled`, the next node and attempt
counts. A cancellation observed by the runner is saved and later resume returns
`CheckpointError::Cancelled`; use a new run id to start again. In-flight futures are dropped on
cancellation and their external effects may already have occurred. A process killed before it
records cancellation cannot persist that intent.

The file store holds an OS advisory lock for the run, including across processes; another runner
gets `Busy`. It checks revisions under a separate write lock, writes a temporary file, syncs and
renames it, and syncs the directory on Unix. Filesystems must support advisory locking. If directory sync fails after the rename, `Durability` reports an indeterminate durability
outcome; reload before taking further action. A direct
`save` uses the checkpoint's loaded revision and stale saves return `StaleRevision`; reload after
saving before another direct save. Corrupt and unsupported records return distinct errors.
A changed workflow name, version, input, node list, recorded structure or step schema
returns `Mismatch`. If an older checkpoint lacks structure or schema identity, the first
resume checks the metadata it has and records the current identities. Resume older records
with an empty workflow version using the default builder version. Start a new run ID when
adopting an explicit version.
Custom stores must implement atomic revision checks and
exclusive `claim`; the default claim refuses execution. Use
`Workflow::new_checkpoint(input)` if a caller needs to create an initial record before running.
Ordinary `run` does not persist. Dropping its future emits a cancelled finish event for
any started step whose finish event has yet to fire.

An attempt counts a persisted execution reservation. A process may stop or cancellation
may arrive after the reservation and before the node is dispatched. The structure check
covers node kinds and names. Bump the workflow version when a branch selector or step
behavior changes without a schema change.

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

`WorkflowBuilder::observer(|event| ...)` receives `WorkflowEvent` records tagged with
the workflow and step names. Resumable runs also supply `run_id` and `attempt`.
`StepStarted` and `StepFinished(StepStatus)` describe the step lifecycle.
`Agent(AgentEvent)` forwards agent events, which may contain model and tool data.
The [orchestration quickstart](10-orchestration.md#correlate-lifecycle-events)
shows the additional lifecycle events and a content-free observer.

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
- In an ordinary run, stopping is cooperative. A function step that ignores the token and
  returns a value is `Completed`; a resumable run races cancellation and drops the node future.
- In a parallel group, a child's error that arrives after the run was cancelled is not a
  failure: the group is `Cancelled`.
- A step that returns `StepError::Cancelled` is `Cancelled`.

## Time limits and usage

Use `WorkflowBuilder::step_timeout(Duration)` for a fresh timer per step, selected
branch arm, or dispatched parallel child. The workflow can also use an absolute
`deadline(SystemTime)`. Supply the same deadline when rebuilding a workflow after
restart. A step that times out yields `Failed(StepError::TimedOut)` and the checkpoint
keeps it pending for retry. The timer drops the step future and signals its cancellation
token. External effects may already have occurred. These limits apply to step execution,
including a durable agent step, while workflow checkpoint I/O can finish separately.

Parallel groups dispatch all children by default. Use
`.parallel_limit(NonZeroUsize::new(1).unwrap())` to run a group's children one at a time
when they share a local model. Children waiting for capacity are skipped if their group
fails. A queued child starts its own step timer at dispatch.

`WorkflowBuilder::token_limits(RunLimits)` shares one token budget across the workflow's
agent steps and their delegates. Each agent can still apply its own limits. In-flight model
calls may overshoot, and enforcement depends on provider usage reporting. Use
`run_measured` or `run_resumable_measured` for the regular outcome plus reported
tokens, elapsed wall time, and `usage_incomplete`. Timeouts, interrupted steps, and
missing usage telemetry can make totals partial. The budget and report cover one invocation.
Workflow checkpoint history is excluded; journal replies replayed by a retried agent can
contribute tokens to the budget. A resumed invocation with prior workflow work reports
incomplete usage.

For a custom `CheckpointStore`, run `check_checkpoint_store` in a disposable namespace
with a fresh `RunId`. It checks exclusive claims, revision fencing, saved records, and
inspection. It leaves one completed test record.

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


### Pause and resume an agent step

Configure `AgentStep::durable(session_store)` and use `Workflow::run_resumable` with
a checkpoint store. The step uses a stable agent run derived from the workflow run
and node. An agent pause produces `StepOutcome::Paused` and the checkpoint reports
`CheckpointStatus::Paused`. Rebuild the same workflow with
`AgentStep::with_answers`, then run it with the original workflow run ID and input.
Use `AgentStep::with_recovery` to pass decisions for uncertain tool operations.

Use a dedicated session store for the workflow's durable steps. A step's derived
identity must fit the file store's session ID limits. The workflow resumes from the
paused node and keeps completed earlier nodes.

See [typed workflows](05-typed-workflow.md) for compile-time edge types, typed outcomes,
and checkpoint schema identity.
