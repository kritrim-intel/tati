# Tools

Read this to define a tool, build a `ToolSet`, or run model tool calls. Module: `tati::tool`.

## Contents

- Define a tool
- Schemas
- ToolSet
- Rules

## Define a tool

```rust
#[derive(JsonSchema, Deserialize)]
struct AddArgs { a: i64, b: i64 }

struct Add;
#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str { "add" }
    fn description(&self) -> &str { "Add two integers." }
    fn parameters(&self) -> Value { schema_for::<AddArgs>() }   // or a hand-written Value
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let AddArgs { a, b } = serde_json::from_value(args)?;    // any std error converts
        Ok(ToolOutput::new((a + b).to_string()))
    }
}
```

`Tool` is object-safe. `approval()` defaults to `Approval::Never`. `ToolContext` has `call_id`,
a `CancellationToken`, `agent_name()` and `metadata()` (the run's `Context::metadata`). Build one with `ToolContext::default()` or `ToolContext::new(id, token)`.

## Schemas

- `schema_for::<T: JsonSchema>()` derives and normalizes.
- `normalize_schema(&Value)` is the single normalizer: no `$schema`, `$ref`s inlined and
  `$defs` removed, `additionalProperties: false` on every object. Pure and idempotent.
- `validate_args(&schema, &args)` checks required fields, JSON types, `enum`, `const`,
  nesting, `anyOf`/`oneOf`/`allOf`, unknown fields, string `minLength`/`maxLength`; `pattern` is ignored. Returns `ValidationError { problems }`.
- `Tool::spec()` returns a `model::ToolSpec` with the normalized schema.

## ToolSet

- `ToolSet::new()`, `add(tool) -> Result<&mut Self, ToolSetError>` (rejects duplicate, blank
  names and empty descriptions; portable names are 1-64 of `A-Za-z0-9_-`, advice only), `add_shared(Arc<dyn Tool>)`, `get`, `contains`, `len`, `is_empty`, `names`.
- `specs() -> Vec<ToolSpec>` for `ChatRequest::with_tools`, insertion order.
- `approval(name) -> Option<Approval>`.
- `execute(&ToolCall, &ToolContext) -> ToolOutput` never errors: unknown tool, invalid
  arguments and tool errors become `ToolOutput { is_error: true, content: "Error: ..." }`.
  Null arguments count as `{}`. Approval is checked by the caller, not here.

## Rules

- A failed call is data: return `Err(ToolError)` or `ToolOutput::error`, never panic.
- Lookup is by exact name; no version suffixes.
- Do not build a second `ToolSpec` type; reuse `model::ToolSpec`.
