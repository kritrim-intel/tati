# Typed harness layer: design and implementation guide

The typed harness slices are implemented. The guides cover
[typed workflows](../guide/5-multi-agent/05-typed-workflow.md),
[typed agents](../guide/5-multi-agent/06-typed-agent.md),
[human review](../guide/5-multi-agent/07-human-review.md), and
[typed handoff teams](../guide/5-multi-agent/04-handoff.md#return-a-rust-value).
Handoff teams and bounded deterministic review use the optional `orchestration`
feature. The sections below retain the original design context and implementation sketches.

Parent [#13](https://github.com/kritrim-intel/tati/issues/13) also tracks
[typed plans #36](https://github.com/kritrim-intel/tati/issues/36) and
[resumable fan-out #37](https://github.com/kritrim-intel/tati/issues/37).
Long-form research with the framework comparison:
[design study](https://claude.ai/artifact/AdWMpfJtBfx7JLXb6wsAPX) (owner access).

This file is written for a coding agent (Claude, Codex) to implement from. Read `AGENTS.md`,
`docs/design.md` and the files cited below first. Citations are against `main` at `0d86620`.

## Goal

TaTi is a framework for building harnesses. A harness (Kritrim OS, or the support harness used
as the reference example here) must be able to run a single agent, a handoff team or a workflow
behind **one typed interface**, get a Rust value back, and tell invalid model output apart from
a valid business decision. TaTi standardises mechanisms and saved formats; the harness owns
policy (domain types, prompts, tools, business rules, scheduling, storage engines, UI).

## Problem

Today a run ends in three different shapes:

| Runner | Returns | Source |
| --- | --- | --- |
| Single agent | `AgentResponse`; `decode_output::<T>()` gives a typed value | `src/runtime/event.rs:255-273`, `src/output.rs` |
| Workflow | `WorkflowOutcome` whose `value()` is `serde_json::Value` | `src/workflow/run.rs:84-190`, `Step` in `src/workflow/step.rs` |
| Handoff team | A workflow whose last node returns text | `src/orchestration/handoff.rs` (`Respond`, `HandoffState.answers: BTreeMap<String, String>`) |

Consequences:

- `AgentStep` turns its input into a task string and returns `decode::<Value>` or text, so the
  typed value is never built inside a workflow (`src/workflow/agent_step.rs`).
- `branch` arms and `parallel` children are not schema-checked (`src/workflow/run.rs:383-405`).
- Checkpoint `verify` compares workflow name, version string, input and node structure, not
  schemas (`src/workflow/checkpoint.rs:296-338`, `Node::structure` in `src/workflow/run.rs:284-293`).
  A changed field in a saved run is not detected.
- Only a tool (`ToolContext::interrupt`, `src/tool/mod.rs:305-330`) or a hook can pause a run.
  `Interrupt` is `#[non_exhaustive]` with no public constructor (`src/runtime/pause.rs:22-41`), so
  a plain workflow step cannot ask a human.
- A pause inside a handoff hop ends as `StepError::Incomplete(Interrupt)`: hops are not durable.
- `output(...)` sets `response_format` on every model call of the run (`src/agent/builder.rs:252-258`),
  which local servers may refuse together with tools.
- The corrective retry text of `output_checked` is fixed
  (`src/runtime/executor.rs:1412-1417`: `"Your answer was rejected: {problem}. Reply again with only JSON in the required format."`).
  Kritrim OS needs its own exact wording for byte-identical replay.

## Decision

Keep JSON inside the engine (checkpoints, handoff state and transport need it). Add a typed
surface on top so every runner ends the same way. Ship the support harness inside TaTi as the
reference example and integration test.

Patterns taken from other frameworks:

- **Submit tool for typed output** (PydanticAI default tool output, Rig `extractor`, Strands
  `structured_output`): the agent finishes by calling a tool whose parameters are the schema of
  `T`. `ToolSet` already validates arguments before the call and returns errors to the model
  (`src/tool/set.rs:350-356`), so retries come for free and tools keep working on local servers.
- **One output type per team** (the OpenAI Agents SDK lets the last agent pick, so its
  `final_output` is `Any`; avoid that).
- **Pause as a result variant** (PydanticAI `DeferredToolRequests`, OpenAI interruptions), with
  the answer validated on resume (LangGraph `response_schema`).

Rejected: one shared state struct for the whole workflow (LangGraph style; loses compile-time
step order), a harness-only adapter (every harness would rewrite it), and typing through
`response_format` only.

## Target API

Signatures are the contract; names may change in review. No new dependency: everything uses
`serde`, `serde_json`, `schemars`, `async-trait`, `tokio-util`.

```rust
// src/workflow/typed.rs  (re-exported from tati::workflow)

/// One interface for an agent, a handoff team or a workflow.
#[async_trait]
pub trait Runnable<I, O>: Send + Sync {
    async fn run(&self, run: &RunId, input: &I, cancel: CancellationToken)
        -> Result<TypedOutcome<O>, CheckpointError>;
    /// Continue a paused run. Answers are validated against each request's schema.
    async fn resume(&self, run: &RunId, input: &I, answers: Answers, cancel: CancellationToken)
        -> Result<TypedOutcome<O>, CheckpointError>;
}

#[derive(Debug)]
#[non_exhaustive]
pub enum TypedOutcome<O> {
    Completed(O),
    Paused(Vec<Request>),
    Failed { step: String, kind: FailureKind, error: StepError },
    Cancelled,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum FailureKind {
    /// The model's output did not decode or validate after its retries.
    InvalidModelOutput { reply: Option<String> },
    /// An edge schema failed, or stored data no longer decodes. A harness or data bug.
    InvalidInput,
    Model,
    Incomplete(FinishReason),
    RecoveryRequired { operation: String },
    Other,
}

#[async_trait]
pub trait TypedStep: Send + Sync {
    type Input: DeserializeOwned + Serialize + JsonSchema + Send + Sync;
    type Output: DeserializeOwned + Serialize + JsonSchema + Send + Sync;
    fn name(&self) -> &str;
    async fn run(&self, input: Self::Input, ctx: &StepContext) -> Result<Self::Output, StepError>;
}

pub struct TypedWorkflow<I, O> { /* inner: Workflow, PhantomData<fn(I) -> O> */ }
pub struct TypedWorkflowBuilder<I, O> { /* inner: WorkflowBuilder */ }

impl<I> TypedWorkflow<I, I> {
    pub fn builder(name: impl Into<String>) -> TypedWorkflowBuilder<I, I>;
}
impl<I, O> TypedWorkflowBuilder<I, O> {
    pub fn version(self, version: impl Into<String>) -> Self;
    /// Compile-time check: the step's input is this builder's current output.
    pub fn then<S: TypedStep<Input = O> + 'static>(self, step: S) -> TypedWorkflowBuilder<I, S::Output>;
    pub fn branch<P>(self, name: impl Into<String>,
                     select: impl Fn(&O) -> Option<String> + Send + Sync + 'static,
                     arms: Vec<Box<dyn TypedStep<Input = O, Output = P>>>) -> TypedWorkflowBuilder<I, P>;
    pub fn build(self) -> Result<TypedWorkflow<I, O>, WorkflowBuildError>;
}
impl<I, O> TypedWorkflow<I, O> {
    /// The JSON workflow, for nesting and observers.
    pub fn as_workflow(&self) -> &Workflow;
}
// impl Runnable<I, O> for TypedWorkflow<I, O>: wraps run_resumable.

/// Runs an agent; the model returns M (submit tool or output_checked); merge builds O.
pub struct TypedAgentStep<I, M, O> { /* name, Arc<Agent>, task: fn(&I) -> String, merge: fn(I, M) -> O */ }
```

```rust
// src/agent/builder.rs and src/runtime/event.rs

impl AgentBuilder {
    /// Register a tool `name` whose parameters are the schema of T, and stop the run when it
    /// succeeds. The tool returns its validated arguments as JSON.
    pub fn submit<T: JsonSchema + DeserializeOwned + Serialize + 'static>(self, name: &str) -> Self;
    /// Replace the corrective message used by output_checked. `{problem}` is substituted.
    pub fn output_correction(self, template: impl Into<String>) -> Self;
}
impl AgentResponse {
    /// Decode the submit tool's result. Fails with OutputError when the run did not end on it.
    pub fn submitted<T: DeserializeOwned>(&self) -> Result<T, OutputError>;
}
// TypedAgent<I, O>: Runnable<I, O> for a single-agent harness (a one-step TypedWorkflow).
```

```rust
// Slice 2, src/workflow/step.rs and src/runtime/pause.rs (issue #35)
impl StepContext {
    /// Ask from any step. Returns the validated answer on resume; until then StepError::Paused.
    pub fn request<R: JsonSchema + DeserializeOwned>(&self, name: &str, reason: impl Serialize)
        -> Result<R, StepError>;
}
pub struct Request { pub id: String, pub name: String, pub reason: Value, pub schema: Value }
pub struct Answers(/* id -> Value */);
```

```rust
// Slice 3, src/orchestration/handoff.rs (feature `orchestration`)
impl HandoffTeam {
    pub fn build_typed<O: JsonSchema + DeserializeOwned + Serialize + 'static>(
        self,
        builder: WorkflowBuilder,
        submit_name: &str,
    ) -> Result<TypedWorkflow<String, O>, HandoffError>;
}
```

## Semantics

### Edge validation

`then` registers each step with `step_checked` and `StepSchemas` derived from
`tati::tool::schema_for::<S::Input>()` and `::<S::Output>()`. Each branch arm is registered the
same way. The typed step decodes its `Value` input with `serde_json::from_value` and encodes its
output with `serde_json::to_value`.

Known trap to verify first: `schemars` 1.x emits `"format": "uint32"`/`"uint64"` for unsigned
integers, and `step_checked` refuses `format` (`src/workflow/schema.rs`). Fix in slice 1 by
treating `format` as an annotation (allowed, not enforced) and documenting it. Add a test.

### Outcome mapping

`TypedWorkflow::run` maps the JSON outcome like this:

| JSON result | TypedOutcome |
| --- | --- |
| Every node `Completed`; last value decodes into `O` | `Completed(o)` |
| Last value does not decode into `O` | `Failed { kind: InvalidInput }` |
| `StepError::Output(_)`, `StepError::Model(ModelError::InvalidOutput { reply, .. })`, `StepError::InvalidOutput(_)` on a model-backed step | `Failed { kind: InvalidModelOutput { reply } }` |
| `StepError::InvalidInput(_)`, typed-step decode failure | `Failed { kind: InvalidInput }` |
| `StepError::Model(other)` | `Failed { kind: Model }` |
| `StepError::Incomplete(r)` | `Failed { kind: Incomplete(r) }` |
| `StepError::RecoveryRequired { operation }` | `Failed { kind: RecoveryRequired { operation } }` |
| `StepOutcome::Paused(q)` | `Paused(requests)` |
| `StepOutcome::Cancelled`, or `CheckpointError::Cancelled` on resume | `Cancelled` |
| `CheckpointError::Mismatch` | `Err(CheckpointError::Mismatch)` |

Typed-step decode failures must be distinguishable from other `StepError::Failed` strings: add a
dedicated variant (for example `StepError::Decode(String)`) rather than parsing messages.

A business rejection is a variant of the harness's `O` and therefore `Completed`. Never encode
invalid model output as a rejection, and never encode a rejection as an error.

### Submit tool

`submit::<T>(name)` adds a tool whose `parameters()` is the normalized schema of `T`, adds
`name` to `stop_at_tools`, and returns `serde_json::to_string(&args)` as its output. Invalid
arguments are rejected by `ToolSet` before the call and sent back to the model as a tool error,
bounded by `max_iterations`. If the run ends with plain text instead of the submit call,
`submitted::<T>()` returns `OutputError::Incomplete` or `Decode`, which maps to
`InvalidModelOutput`. `output_checked` stays for tool-less agents.

### Schema identity in checkpoints

Add `schemas: Option<Vec<NodeSchemas>>` to `Checkpoint` with `#[serde(default)]` so old records
load. `NodeSchemas { name: String, input: Option<Value>, output: Option<Value> }` per node (and
per branch arm). `Workflow::new_checkpoint` fills it from `StepSchemas`; `verify` returns
`CheckpointError::Mismatch("step schema changed: <node>")` when a stored schema differs. A
checkpoint without `schemas` skips the check (legacy). Bump `CHECKPOINT_VERSION` only if the
format change requires it; prefer the additive field.

### Pause (slice 2)

`StepContext::request::<R>` records a named, versioned `Request` with `R`'s schema and returns
`StepError::AwaitingAnswers`. The run's checkpoint status becomes `Paused`. On `resume`,
the runner validates the complete batch against the stored requests and saves it before
rerunning the step. The restarted step then gets `Ok(r)`. An already accepted answer is reused
through `run` after a crash. A stale, changed, or duplicate batch cannot consume the active pause.

### What survives resume

Request (checkpoint input), every completed node output, attempts and status, durable agent
journals, answers. Rust values are re-decoded; the node running at a crash runs again (at least
once); earlier usage is marked incomplete (`run_resumable_measured`).

## Contracts TaTi standardises

Each is a trait or versioned format with a default and a conformance test. Order of work is set
by Kritrim OS adoption (byte-identical cassette replay first).

| # | Contract | State today | Slice |
| --- | --- | --- | --- |
| 1 | Model seam: `ChatModel`, `ChatRequest` + `extra`, deterministic request mapping | Exists; byte mapping unproven | Kritrim adapter step |
| 2 | Record and replay of model calls as `ModelMiddleware` | Missing (`ModelMiddleware`, `logged` exist) | Separate ticket |
| 3 | Typed result: `Runnable`, `TypedOutcome`, `FailureKind` | Missing | 1 |
| 4 | Output validation with harness validator and harness-supplied correction text | Partial | 1 (`output_correction`), validator hook later (#35 review) |
| 5 | Durability: stores, `RunId`, idempotency key, at-least-once, claims, schema identity, conformance kit | Partial | 1 (schema identity) |
| 6 | Step runner: run one node per call so an external job queue drives the run | Missing | Separate ticket |
| 7 | Pause and answer from any step, typed and versioned | Partial | 2 |
| 8 | Context and budget: `ContextPolicy`, `TokenEstimator`, `RunLimits`, cancellation | Exists | — |
| 9 | Tools: async `Tool`, approval, helper for synchronous tools | Sync helper missing | Later |
| 10 | Content-free correlated events, workflow-node spans | Partial | Later |

Rules: every saved format is versioned and old records keep loading; every pluggable trait has a
conformance kit; optional parts are features off by default; TaTi never owns the harness's main
loop; a contract is added when two harnesses (or one plus the reference harness) need it.

## Slices

### Slice 1: typed workflow, submit tool, Runnable, schema identity

Files: new `src/workflow/typed.rs`; `src/workflow/{mod,run,checkpoint,schema,step}.rs`;
`src/agent/builder.rs`; `src/runtime/{event,executor}.rs`; `src/tool` (submit tool);
`examples/support_harness.rs`; `tests/typed_workflow.rs`; `tests/support_harness.rs`.
Feature: core (no new dependency). Confirm with the owner if it should sit behind a feature.

Acceptance tests (mock models, temp `FileCheckpointStore`):

1. A `SupportDecision` reaches the caller as a Rust value: `assert_eq!` on the enum, not JSON.
2. Each step receives validated input: recording test steps capture the typed input of triage,
   the chosen branch arm, policy and decide; only the chosen arm runs.
3. A step output that breaks the next edge's schema yields `Failed { kind: InvalidInput }` and
   the next step does not run.
4. Triage returning an unknown specialist after its retries yields
   `Failed { kind: InvalidModelOutput { reply: Some(_) } }` and no specialist model call.
5. A model `reject` proposal yields `Completed(SupportDecision::Rejected { .. })`.
6. A failure then resume reuses finished nodes (triage mock called once).
7. Changing a step's output type and resuming a saved run returns `CheckpointError::Mismatch`.
8. A legacy checkpoint without `schemas` still resumes.
9. `schema_for::<T>()` of a struct with `u64` builds under `step_checked`.
10. `submit::<T>()`: valid call ends the run and `submitted::<T>()` decodes; invalid arguments
    are returned to the model and corrected; a text-only ending maps to `InvalidModelOutput`.
11. `output_correction` changes the corrective user message byte for byte.
12. The same caller code gets the same decision from `TypedAgent` and `TypedWorkflow`.
13. Cancelling mid-run yields `Cancelled`; resuming that run yields `Cancelled` with no model call.

### Slice 2: typed pause from any step (#35)

`StepContext::request`, `Request`, `Answers`, and `Runnable::resume` are implemented. The file
checkpoint tests cover invalid, stale, and duplicate answers, plus a process kill after a saved
verdict and replacement of a schema-valid answer rejected by its Rust deserializer. The support
example routes a ticket to a specialist and takes the proposal through policy and human review.

### Slice 3: typed handoff team (#34 follow-up)

`HandoffTeam::build_typed::<O>` installs a shared submit tool for every member.
`LastAgent` returns the submitted JSON through `Runnable<String, O>`. Test: one table of requests gives equal `SupportDecision` values from agent, team and
workflow.

### Separate tickets (not in these slices)

Record/replay model middleware (contract 2), single-step runner (contract 6), sync tool helper
(contract 9), workflow-node spans (contract 10).

## Reference harness (example shape)

```rust
#[derive(Serialize, Deserialize, JsonSchema, Clone, Debug, PartialEq)]
pub struct SupportRequest { pub ticket_id: String, pub order_id: Option<String>, pub message: String }

#[derive(Serialize, Deserialize, JsonSchema, Clone, Debug, PartialEq)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SupportDecision {
    Resolved { action: Proposal, approved_by_human: bool },
    Rejected { reason: RejectReason, reply: String },
    Escalated { queue: String, summary: String },
}

let flow = TypedWorkflow::<SupportRequest, _>::builder("support")
    .version("support-v1")
    .then(intake)                          // SupportRequest -> SupportRequest
    .then(triage)                          // -> Routed   (TypedAgentStep, submit::<Triage>)
    .branch("specialist", |r: &Routed| Some(r.triage.specialist.key().into()),
            vec![billing, shipping, technical]) // Routed -> Drafted
    .then(policy)                          // -> Envelope (Rust: large refund needs a human)
    .then(decide)                          // -> SupportDecision (Rust, no model)
    .build()?;

match flow.run(&RunId::new("t-1042")?, &request, CancellationToken::new()).await? {
    TypedOutcome::Completed(SupportDecision::Rejected { reason, .. }) => close(reason),
    TypedOutcome::Completed(decision) => apply(decision),
    TypedOutcome::Paused(asks) => ask_human(asks),
    TypedOutcome::Failed { kind: FailureKind::InvalidModelOutput { .. }, step, .. } => alert(step),
    other => handle(other),
}
```

## Kritrim OS adoption (consumer view)

Kritrim adopts TaTi. Order: decision record and pinned revision with no default features; an
adapter crate implementing `ChatModel` over its gated model with a request-equality test; the fact
extractor as a one-step `TypedWorkflow<ExtractInput, Facts>` with Kritrim's validator and
`output_correction` reproducing `ask_checked`'s bytes; later a SQLite `CheckpointStore` on Brain's
job leases. Kritrim has no handoffs and needs no slice 2 or 3 in phase one.
See `docs/roadmap/orchestration-design.md` section 8.

## Docs to update with each slice

Per `AGENTS.md`: a guide under `docs/guide/` (workflow group) with a runnable example,
`docs/guide/README.md`, `docs/design.md`, `README.md`, `.agents/skills/tati/SKILL.md` and its
references and status table.

## Open questions

1. Core module or a cargo feature for the typed layer (no new dependency either way)?
2. Does a local model reliably end with the submit call rather than text? Measure on the
   qualification models before making submit the default in examples.
3. Should `Runnable` live in `workflow` or a new `harness` module?
