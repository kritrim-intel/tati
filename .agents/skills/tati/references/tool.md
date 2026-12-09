# Tools

Read this to define a tool, build a `ToolSet`, or run model tool calls. Module: `tati::tool`.

## Contents

- Define a tool
- Closure tools
- Result content
- Progress
- State and stopping
- Sources and live changes
- Describing a tool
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

## Closure tools

```rust
let add = FunctionTool::new("add", "Add two integers.", |args: AddArgs, _ctx: ToolContext| async move {
    Ok(ToolOutput::new((args.a + args.b).to_string()))
});
```

Schema comes from the annotated argument struct. The closure gets an owned `ToolContext` clone.
`with_approval(..)` is the only extra; implement `Tool` for `check_args` or `result_cap`.

## Result content

`ToolOutput::new(text).with_block(block)`; blocks are `message::ContentBlock`:
`text`, `json`, `image(ImageFormat, base64)`, `document(name, DocumentFormat, text)`, or the
variants directly for an image URL or a binary document. They are kept in history and sessions
(`Message::blocks()`).

- Native tool calling: text, JSON and text documents join the `tool` message; images follow the
  batch in a user message (needs a vision model).
- Binary documents, and images in prompt-JSON mode, reach the model as a "not shown" note; they
  stay in history. Return text if the model should read it.
- Context trimming applies the per-result limit to text and blocks together.

## Progress

`ctx.report_progress(value).await` inside `call` (any JSON value) becomes
`AgentEvent::ToolProgress`. Watchers only: not sent to the model or stored. Waits while the stream
is unread; dropped after the call has its result; a no-op outside an agent run; not forwarded from
a delegated agent to its parent.

## State and stopping

`ctx.state()` is a `ToolState`: `get`, `set`, `remove`, `update` (atomic read and write) and
`snapshot`. It is `Context::state`: kept across turns and runs, saved by sessions, never sent to
the model. Calls of a batch share it. A delegated agent has its own.

`ctx.stop_run()` ends the run after the batch with `EndTurn` and this result, unless the call
failed.

## Sources and live changes

`ToolSource { fn tools(&self) -> Vec<Arc<dyn Tool>> }` is a group; add it with
`AgentBuilder::tools(&source)`. `agent.tools()` (`LiveTools`) has `add`, `add_tool`, `remove`,
`update` and `snapshot`. Changes apply from the next model call, never to a batch in flight.

## Describing a tool

`FunctionTool::with_output::<T>()` and `with_annotations(ToolAnnotations::new().read_only(true))`,
or override `Tool::output_schema` / `Tool::annotations`. Read them with
`tools.get(name)`. They are never sent to the provider, results are not checked against the
schema, and annotations are not a security boundary: stop calls with approval or a hook.

## Schemas

- `schema_for::<T: JsonSchema>()` derives and normalizes.
- `normalize_schema(&Value)` is the single normalizer: no `$schema`, `$ref`s inlined and
  `$defs` removed, `additionalProperties: false` on every object. Pure and idempotent.
- `validate_args(&schema, &args)` checks required fields, JSON types, `enum`, `const`,
  nesting, `anyOf`/`oneOf`/`allOf`, unknown fields, string `minLength`/`maxLength`; `pattern` is ignored. Returns `ValidationError { problems }`.
- `Tool::spec()` returns a `model::ToolSpec` with the normalized schema.

## ToolSet

- `ToolSet::new()`, `add(tool) -> Result<&mut Self, ToolSetError>` (rejects a
  duplicate name, an empty description and a name that is not 1-64 of `A-Za-z0-9_-`), `add_shared(Arc<dyn Tool>)`, `get`, `contains`, `len`, `is_empty`, `names`.
- `specs() -> Vec<ToolSpec>` for `ChatRequest::with_tools`, insertion order.
- `approval(name) -> Option<Approval>`.
- `execute(&ToolCall, &ToolContext) -> ToolOutput` never errors: unknown tool, invalid
  arguments and tool errors become `ToolOutput { is_error: true, content: "Error: ..." }`.
  Null arguments count as `{}`. Approval is checked by the caller, not here.

## Rules

- A model's tool name resolves exactly, then `_` for a registered `-`, then ignoring case; the
  agent uses the registered name everywhere after. Names differing only by `-`/`_` are rejected.
  Call ids repeated within one reply are made unique.
- A failed call is data: return `Err(ToolError)` or `ToolOutput::error`, never panic.
- Names have no version suffixes.
- Do not build a second `ToolSpec` type; reuse `model::ToolSpec`.

With the `jsonschema` feature every schema keyword is enforced (`pattern`, `format`, ...), and a
schema that cannot compile fails `ToolSet::add` with `InvalidSchema`.
