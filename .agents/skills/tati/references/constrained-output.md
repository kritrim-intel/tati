# Constrained output and capabilities

Read this when you need a model's final answer as typed data (JSON schema), declare what a
server supports, or hit an `InvalidRequest` about capabilities or `extra`.

## Contents

- Request a shape and decode it
- Capabilities
- Precedence with `extra`
- Errors
- Rules

## Request a shape and decode it

```rust
use tati::output::OutputConstraint;

let constraint = OutputConstraint::for_type::<Review>("review")?; // Review: JsonSchema + Deserialize
let agent = Agent::builder("r", model).instructions("...").output(constraint.clone()).build()?;
let response = agent.run("text", Context::new()).await?;
let review: Review = response.decode_output(&constraint)?;
```

- Constructors: `for_type::<T>(name)`, `json_schema(name, value)`, `json_object()`;
  `.strict(bool)` (default true for schemas); `.response_format()` gives the
  `ResponseFormat` for a plain `ChatRequest`.
- Decoding: `decode::<T>(text)`, `decode_chat::<T>(&ChatResponse)`,
  `AgentResponse::decode_output::<T>(&constraint)`. It parses, validates against the schema,
  then deserializes; one markdown fence is tolerated. The validator checks type, required,
  enum, const, anyOf/oneOf, allOf, items, numeric bounds, string minLength/maxLength and additionalProperties only;
  `pattern` is rejected at construction (`json_schema`/`for_type` return `Result`, `OutputError::UnsupportedKeyword`); other keywords (`format`, `minItems`...) are ignored.
- The constraint applies to every model call of a run; use it on tool-free agents or a
  tool-free final turn.

## Capabilities

`OpenAiCompatClient::builder(..).capabilities(ModelCapabilities { json_schema: false,
..Default::default() })`. Fields `json_object`, `json_schema`, `strict_schema`; default all
true, `text_only()` none. A request needing an undeclared capability fails with
`ModelError::InvalidRequest` before any network call (`chat` and `chat_stream`). Read it
back with `client.capabilities()`.

## Precedence with `extra`

Typed fields own `model`, `stream`, `stream_options`, `messages`, `tools`, `temperature`,
`top_p`, `max_tokens`, `stop`, `seed`, `response_format`. An `extra` key with such a name is
`ModelError::InvalidRequest`, never an overwrite. `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `chat_template_kwargs` and
`reasoning_effort` are owned only while the matching typed option is set (thinking, via the dialect). Other keys
(`keep_alive`) pass through.

## Errors

`OutputError`: `Model(ModelError)`, `Truncated` (finish reason `MaxTokens`), `Incomplete(FinishReason)` (run not ended with `EndTurn`), `Empty`,
`NotJson`, `Schema(ValidationError)`, `Decode`. It is non-exhaustive.

## Rules

- Declare capabilities per server; never rely on the server rejecting an unknown field.
- Decode only completed output, never a partial stream.
- Test with the stub server (`tests/constrained.rs`); live checks stay opt-in.

## Checked output

`AgentBuilder::output_checked(constraint, retries)` also decodes the final answer inside the run.
A bad reply stays in history with a corrective user message and the model is asked again
(`AgentEvent::OutputRepair`, `HookKind::OutputRepair`); each retry uses an iteration. Out of
retries: `FinishReason::Error` with `ModelError::InvalidOutput { message, reply }`. Tool turns,
`MaxTokens`, limits, cancellation, pauses and `stop_at_tools` results are not checked, so still
use `decode_output`.


Set `AgentBuilder::output_correction(template)` to reproduce a particular corrective user
message. Each literal `{problem}` expands to the validation error. The default retains the
original wording.

## Terminal submission

Register `AgentBuilder::submit::<T>(name)` to accept a final Rust value alongside ordinary
tools. Derive `JsonSchema`, `Deserialize`, and `Serialize` for an object-shaped type. Tell the
model when to call the submit tool. Invalid arguments produce tool errors and may consume
another iteration. Read an actual successful submission with `AgentResponse::submitted::<T>()`.
For a checkpointed caller or typed workflow step, see [workflow](workflow.md#typed-agents).
