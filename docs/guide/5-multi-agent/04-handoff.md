# Route a request between agents

Enable the `orchestration` Cargo feature to build a `HandoffTeam`. Supply a registry
of named agents, an entry key and the maximum number of transfers. The team adds
a `transfer_to_agent` tool with the registry keys as eligible targets. The call
carries the target and a free-form reason that becomes the recipient's task.
A successful transfer ends the sender's run after its tool batch and takes precedence over ordinary stop tools in that batch. A cap of zero
lets the entry agent answer and rejects transfers.

```sh
cargo run --features orchestration --example handoff
```

[The offline example](../../../examples/handoff.rs) routes a billing question
with one scripted call per specialist. `LastAgent` returns the last specialist's
text, including its original whitespace. `FinalResponder::Forward { from }`
returns the named specialist's latest text. These modes make zero additional
model calls. `Synthesize` makes one tool-free request to the supplied model with
the initial task and latest answers.

Select history handling with `HandoffTeam::history`.

- `Drop` carries only user and assistant text. It is the default.
- `AsNotes` carries completed results as structured text with the tool name,
  result text and error flag.
- `Keep` carries paired calls and results. An exchange referring to a tool that
  the recipient cannot offer yet becomes notes and emits a content-free
  `WorkflowEventKind::HistoryTransfer` event.

All policies remove system messages, reasoning, unpaired tool calls and results,
background start acknowledgements, tool-repair diagnostics, and the transfer tool's
calls and results. A receiver uses its own instructions.
Use `AgentTool::history_transfer` or `DelegateToolBuilder::specialist_with_transfer`
to opt existing delegation into these policies.

Pass the returned workflow to `run_resumable` with a checkpoint store for
restart recovery between hops. Each completed hop saves the next target and
transferred evidence. Completed hops are reused after restart. An interrupted
hop may run again, so give specialists idempotent tools if they have side
effects. Bump the workflow version when changing registry bindings or policies.

## Return a Rust value

Call `HandoffTeam::build_typed::<Decision>(builder, "submit_decision")` to
build a `TypedWorkflow<String, Decision>` that implements
`Runnable<String, Decision>`. Use it anywhere you run a typed agent or workflow
that accepts a task string and returns the same domain type.

The team installs one submit tool on every specialist for each hop. Derive
`JsonSchema`, `Deserialize` and `Serialize` for an object-shaped decision, and
instruct specialists to call the submit tool when they have an answer. Give
the team members with no standalone submit tool and choose a name that is
free across their tool sets. Typed teams use `FinalResponder::LastAgent`.
If a batch contains a successful submission and a transfer, the submission
ends the team run. Transfer still wins over ordinary stop tools.

A terminal hop checkpoints its submitted JSON. The responder returns it
without another model call, and the typed runner decodes the domain value.
A valid business rejection is a completed decision. Missing submissions
and failed submission validation use the same outcome classification as
typed agents. Resume with the same run ID, store and task string. A change
to the output schema rejects the checkpoint, and a change to the submit tool
name or other team configuration calls for a new workflow version. A workflow
step before routing can ask for typed answers. Use `Runnable::resume` to submit
that step's answer batch and continue to the specialists.

```sh
cargo run --features orchestration --example typed_handoff
```

[The typed support example](../../../examples/typed_handoff.rs) returns a Rust
enum from the billing specialist after one transfer. [The typed agent
guide](06-typed-agent.md) shows the related standalone and workflow patterns.
