# Constrained output and capabilities

A small local model rarely returns clean JSON when you ask nicely. Constrained output asks
the server to enforce a JSON schema while it generates, and tati then validates and decodes
the finished text into your own type. This guide explains the public API and what each piece
guarantees. Run the companion program with `cargo run --example constrained_output`
([`examples/constrained_output.rs`](../../../examples/constrained_output.rs)); it uses a scripted
`MockModel` unless `TATI_MODEL` names a local model.

## The pieces

```rust
let constraint = OutputConstraint::for_type::<Review>("review")?;   // schema from a schemars type

let agent = Agent::builder("reviewer", model)
    .instructions("Classify the sentiment of the user's text.")
    .output(constraint.clone())          // sets response_format on every model call
    .build()?;

let response = agent.run("I love this library.", Context::new()).await?;
let review: Review = response.decode_output(&constraint)?;
```

- `OutputConstraint` is the shape. `for_type::<T>(name)` derives it from a `JsonSchema` type,
  `json_schema(name, value)` takes a hand-written schema, `json_object()` accepts any JSON
  object. Schemas are normalized like tool schemas (`$ref`s inlined, objects closed).
  `.strict(false)` stops asking the server for strict enforcement.
- `constraint.response_format()` is the request half: it becomes the `response_format`
  field. Use it directly on a `ChatRequest` when you call a client without an agent.
- `constraint.decode::<T>(text)`, `decode_chat(&ChatResponse)` and
  `AgentResponse::decode_output(&constraint)` are the result half.

## Why decode validates again

A server-side constraint is a strong hint, not a proof. A model can still hit the token
limit mid-object, a server can ignore the field, or a grammar can allow something your Rust
type does not. `decode` therefore parses the completed text, checks it against the schema
(the same validator tools use) and only then deserializes. It returns an `OutputError` that
says which step failed: `Model` (the run failed), `Truncated` (finish reason `MaxTokens`),
`Incomplete` (the run ended any way but `EndTurn`: cancelled or out of iterations, so a
cancel message never passes as an answer), `Empty`, `NotJson`, `Schema` (with every problem listed), or `Decode` (schema fine, Rust type
disagrees). One surrounding markdown code fence is tolerated because local models add one.

The validator enforces `type`, `required`, `enum`, `const`, `anyOf`, `oneOf` (exactly one),
`allOf`, `items`, `minimum`/`maximum`, `exclusiveMinimum`/`exclusiveMaximum` and
`additionalProperties`, plus `minLength`/`maxLength` on strings (counted in characters).
`pattern` cannot be enforced (no regex engine is bundled), so `OutputConstraint::json_schema`
and `for_type` return `OutputError::UnsupportedKeyword` for a schema that uses it anywhere.
Other keywords (`format`, `minItems`/`maxItems`, ...) are ignored, not rejected. A server-side constraint is still only a hint.
Integer types with a sized schemars `format` (`uint8`..`uint64`, `int8`..`int64`) get
`minimum`/`maximum` automatically, so a grammar cannot emit an endless number (an unbounded
`u32` once produced `4500000000000000`). The bounds are the true range of the type, `u64` and `i64` included (a JSON number in
`serde_json` holds them exactly; the local validator compares as `f64`, so values within one
rounding step of a 64-bit limit are not distinguished from it). An explicit bound you wrote is kept.

An explicit `additionalProperties` in an output schema is kept; only an absent one defaults
to closed. A `finalize_on_exhaustion` turn cut off by the token limit keeps
`FinishReason::MaxTokens` (not `IterationLimit`) so it reads as truncated.

Streaming needs nothing extra: the agent always streams, and the completed message is
decoded at the end. Never decode a partial stream.

## Checked output: let the model correct itself

`output` asks the server to enforce the shape and leaves checking to you.
`output_checked(constraint, retries)` also checks the final answer inside the run:

```rust
let agent = Agent::builder("reviewer", model)
    .instructions("Classify the sentiment of the user's text.")
    .output_checked(constraint.clone(), 2)
    .build()?;
```

- A reply that does not decode stays in the history, followed by a user message naming the
  problem, and the model is asked again, at most `retries` times. Each corrective turn uses
  an iteration; these retries are counted apart from tool-call repairs and are kept over a
  pause. `AgentEvent::OutputRepair` tells a streaming consumer to discard the text shown.
- With no retry or iteration left, the run ends with `FinishReason::Error` and
  `ModelError::InvalidOutput { message, reply }`. A `finalize_on_exhaustion` turn does not
  count as a retry.
- Only a completed answer is checked. Tool turns are not, nor a run that ends on
  `MaxTokens`, cancellation, an iteration or token limit, a pause, a `stop_at_tools` result
  or a direct call. `decode_output` refuses a run that did not end `EndTurn`, but a
  `stop_at_tools` or direct-call result does end that way: it is not checked in the run, and
  decodes if it happens to match.
- A blank answer is handled first, by `empty_reply_retries`, and ends as
  `ModelError::EmptyReply`.
- The call is the same as `output` otherwise; whichever of `output`, `output_checked` and
  `response_format` you set last wins.

## Capabilities: unsupported is an error

Servers differ, and tati cannot probe them reliably, so you declare what yours supports:

```rust
let client = OpenAiCompatClient::llama_server("my-model")
    .capabilities(ModelCapabilities { json_schema: false, ..ModelCapabilities::default() })
    .build()?;
```

`ModelCapabilities` has `json_object`, `json_schema` and `strict_schema`; the default says
all three are supported (true for Ollama and `llama-server`), `text_only()` says none.
A request needing more fails with `ModelError::InvalidRequest` before any network call, for
both `chat` and `chat_stream`; in an agent run it ends the run with `FinishReason::Error`.
Without this check a server that ignores `response_format` would hand back free text and the
failure would appear later, as a confusing decode error.

## Precedence against `extra`

`ChatRequest::extra` passes provider-specific fields through (`top_k`, `keep_alive`, a
grammar). Typed fields own their wire keys: `model`, `stream`, `stream_options`, `messages`,
`tools`, `temperature`, `top_p`, `max_tokens`, `stop`, `seed` and `response_format`. An
`extra` key with one of those names is an `InvalidRequest` error rather than a silent
overwrite, whether or not the typed field is set. Set those through the typed API.

## Constraints and tools

The constraint applies to every model call of a run, including tool-calling turns. That is
right for an agent without tools (the example) or for a final, tool-free answer such as the
`finalize_on_exhaustion` turn. Many local servers cannot enforce a schema and also emit
tool calls in one request, so do not combine them unless you verified your server and model.

## Testing

`tests/constrained.rs` drives the client and an `Agent` against the stub server: request
serialization, `extra` collisions, unsupported constraints, invalid and truncated output and
streaming. A live check against `llama-server` is opt-in: set `TATI_LIVE_LLAMA_SERVER_MODEL`
(and optionally `TATI_LIVE_LLAMA_SERVER_URL`).
