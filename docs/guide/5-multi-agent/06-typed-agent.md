# Typed agents

A terminal submit tool lets an agent return a Rust value in the same run as its ordinary tools.
Run the [offline support harness](../../../examples/support_harness.rs) with
`cargo run --example support_harness`. A scripted model looks up an order, gets an error for an
invalid submission, and then submits a valid business rejection.

## Submit a value

Derive `JsonSchema`, `Deserialize`, and `Serialize` on your result and add
`AgentBuilder::submit::<Proposal>("submit_proposal")`. Use a shape represented by a JSON object,
such as a struct or an internally tagged enum with object variants. Give the model instructions
on when to call the tool.

TaTi advertises the normalized parameter schema in the tool list. The tool path checks the
schema and deserializes the arguments. A rejected call sends a tool error back to the model,
which can try again within the agent's iteration budget. A valid submission is serialized
from the Rust value and ends the run. When the same batch contains an ordinary successful stop,
the first valid submission supplies the final result. Terminal submission requires the successful
JSON payload produced by the submit handler after validation.

Use `response.submitted::<Proposal>()` with the raw agent API. It requires the actual
terminal submission, so a plain text reply or a successful result from another tool
returns `OutputError::MissingSubmission`.

## Use the same caller with an agent or workflow

Build `TypedAgentStep::new("support", agent, task, merge)`. The `task` closure formats a
request from a reference to the domain input. The `merge` closure takes the original input
and the decoded model value and returns the next domain value. Pass the step to
`TypedAgent::new` to run it on its own or append it to a `TypedWorkflow` with `.then(step)`.
Both implement `Runnable<I, O>` and accept the same checkpoint store, run ID and cancellation
token. When a later node fails, restarting with the same input and run ID reuses the saved
output of the completed agent step.

Match `TypedOutcome::Completed` for domain decisions, including a valid rejection. Missing
submissions and exhausted submission correction yield `FailureKind::InvalidModelOutput`.
Model transport failures have their own classification.

## Use checked response text

Configure `agent_builder.output_checked(constraint.clone(), retries)` and
`typed_step.output_checked(constraint)` to use the provider's JSON response mode with local
validation. `AgentBuilder::output_correction(template)` controls the exact corrective user
message. Each literal `{problem}` expands to the validation error. Without this setting,
the original correction text is used.
