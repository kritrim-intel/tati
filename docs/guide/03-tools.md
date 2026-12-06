# Tools: the Tool trait, ToolSet and schema normalization

A tool is a named capability the model can call: a name, a description and a JSON Schema for
its arguments. This guide explains how tati describes, validates and runs tools. Run the
companion program with `cargo run --example tools` ([`examples/tools.rs`](../../examples/tools.rs)).

## The Tool trait

```rust
#[async_trait]
pub trait Tool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    fn parameters(&self) -> serde_json::Value;       // JSON Schema of the arguments object
    fn approval(&self) -> Approval { Approval::Never }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError>;
    fn spec(&self) -> ToolSpec { /* name, description, normalized parameters */ }
}
```

`Tool` is object-safe (`Box<dyn Tool>`, `Arc<dyn Tool>`). `spec()` returns the
[`ToolSpec`](01-core-types.md) that goes into a `ChatRequest`; tati reuses that type rather than
defining another.

`ToolContext` carries the `call_id` of the model's request, a `CancellationToken`, the name of
the running agent (`agent_name()`) and the run's `Context::metadata` (`metadata()`, a snapshot taken
when the tool batch starts). Outside an agent run the name is empty and the metadata is empty.
`approval()` is the hook for human-in-the-loop; `Approval::Always` is read by the agent loop,
which is not built yet.

## Failures are data

A tool returns `ToolOutput { content, is_error }`. A failed call is not a Rust `Err` the run dies
on: the model must see it and can retry. Both of these reach the model as an error output:

- `Ok(ToolOutput::error("..."))`: you word the message.
- `Err(ToolError)`: `ToolError` converts from any `std::error::Error` with `?`, so
  `serde_json::from_value(args)?` just works. The model sees `Error: <message>`.

`ToolError` deliberately does not implement `std::error::Error` itself; that is what allows the
blanket `From` conversion (the same trick `anyhow::Error` uses).

## Schemas

Derive the parameter schema from the argument struct, which also deserializes the arguments:

```rust
#[derive(JsonSchema, Deserialize)]
struct AddArgs { a: i64, b: i64 }
fn parameters(&self) -> Value { schema_for::<AddArgs>() }
```

Doc comments on fields become `description`s. Or return a hand-written `serde_json::Value`.

Either way the schema goes through one function, `normalize_schema`, because local servers
(llama-server grammars, Ollama) are stricter than the JSON Schema spec allows:

| Rule | Why |
| --- | --- |
| remove `$schema` | some servers reject the keyword |
| inline `$ref` into `$defs` / `definitions`, then drop the tables | servers do not follow references |
| a recursive or unresolvable `$ref` becomes `{}` (anything) | cannot be inlined; stays valid |
| `additionalProperties: false` on every object | strict mode needs closed objects; map types that declare a value schema keep it |

Normalization is pure and idempotent, never touches data under `default`, `enum`, `const` or
`examples`, and is applied by `Tool::spec()` and once more when a tool joins a `ToolSet`.

## Validation

`validate_args(schema, args)` checks what small models get wrong: `required` fields, JSON
`type` (including `["integer","null"]`), `enum`, `const`, nested `properties`/`items`,
`anyOf`/`oneOf`/`allOf` and unknown fields under `additionalProperties: false`. It reports all
problems together, each with a JSON pointer: `/a: expected integer, got string`. It is not a full
JSON Schema validator; unsupported keywords (`pattern`, `format`, `minItems`, ...) are ignored (tool arguments only; typed output rejects `pattern`). String `minLength`/`maxLength` are enforced.

## ToolSet

```rust
let mut tools = ToolSet::new();
tools.add(Add)?;                       // Err on a duplicate, blank name or empty description
let specs = tools.specs();             // for ChatRequest::with_tools, insertion order
let out = tools.execute(&call, &ctx).await;   // ToolOutput, never an Err
```

Lookup is by exact name; there is no version suffix. `execute` takes the model's `ToolCall` and
turns every problem into an error output the model can act on:

| Situation | Output |
| --- | --- |
| unknown name | `Error: unknown tool `x`` |
| arguments fail the schema | `Error: invalid arguments for `x`: <problems>` |
| tool returns `Err(e)` | `Error: <e>` |
| `null` arguments | treated as `{}` (some models send it for no-argument tools) |

`execute` does not enforce approval; the agent loop asks `ToolSet::approval(name)` first.
