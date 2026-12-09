# Tools: the Tool trait, ToolSet and schema normalization

A tool is a named capability the model can call: a name, a description and a JSON Schema for
its arguments. This guide explains how tati describes, validates and runs tools. Run the
companion program with `cargo run --example tools` ([`examples/tools.rs`](../../../examples/tools.rs)).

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
[`ToolSpec`](../2-models/01-core-types.md) that goes into a `ChatRequest`; tati reuses that type rather than
defining another.

`ToolContext` carries the `call_id` of the model's request, a `CancellationToken`, the name of
the running agent (`agent_name()`) and the run's `Context::metadata` (`metadata()`, a snapshot taken
when the tool batch starts). Outside an agent run the name is empty and the metadata is empty.
`approval()` is the hook for human-in-the-loop: an `Approval::Always` call pauses the run until it
is approved or rejected, and a tool can ask its own questions with `ctx.interrupt`
([approval and interrupts](../4-agents/04-interrupts.md)).

## A tool from a closure

When a tool needs no state or type of its own, build it with `FunctionTool`:

```rust
let add = FunctionTool::new("add", "Add two integers.", |args: AddArgs, _ctx: ToolContext| async move {
    Ok(ToolOutput::new((args.a + args.b).to_string()))
});
```

The schema is derived from the closure's argument type, so annotate it. Use a struct with named
fields (an empty struct for no arguments). The `ToolSet` validates each call against the schema,
then the arguments are deserialized into the struct; a value the type cannot hold becomes an
error output. State the closure needs is moved in, usually as an `Arc` cloned for each call.
`with_approval(Approval::Always)` marks the tool.

The closure gets its own clone of the `ToolContext`, because a future cannot borrow it. Usage
reported on the clone still counts toward the run. Implement `Tool` when you need `check_args` or
`result_cap`.

## Failures are data

A tool returns `ToolOutput { content, is_error }`. A failed call is not a Rust `Err` the run dies
on: the model must see it and can retry. Both of these reach the model as an error output:

- `Ok(ToolOutput::error("..."))`: you word the message.
- `Err(ToolError)`: `ToolError` converts from any `std::error::Error` with `?`, so
  `serde_json::from_value(args)?` just works. The model sees `Error: <message>`.

`ToolError` deliberately does not implement `std::error::Error` itself; that is what allows the
blanket `From` conversion (the same trick `anyhow::Error` uses).

## Result content

`content` is the result's text. `blocks` holds anything that follows it:

```rust
Ok(ToolOutput::new("chart of March sales")
    .with_block(ContentBlock::json(json!({"total": 1200})))
    .with_block(ContentBlock::image(ImageFormat::Png, png_base64)))
```

| Block | Native tool calling | `ToolCallMode::PromptJson` |
| --- | --- | --- |
| text, JSON | appended to the `tool` message | appended to the result text |
| document with text | appended, headed `[document <name>]` | the same |
| image (base64 or URL) | a user message after the batch of results | a note |
| binary document | a note | a note |

The blocks are stored as they are in the history and in sessions; the table is only about what
goes on the wire. A `tool` message of the OpenAI-compatible API holds text only, which is why
images travel in a user message, labelled with the call they came from. They need a model with
vision. A URL works only if the server fetches it, so prefer base64 for local servers. Tati does
not encode: you pass base64 text.

"A note" means the model reads `[document `report.pdf` not shown: this model cannot read it]`
in its place. The run carries on, and the bytes stay in the history for a `ChatModel` that can
read them. Return the text of a document if the model should see it.

Under a [context budget](../3-context/01-context-management.md) blocks count toward the per-result limit. The
text is served first, then each block in order: a long text, JSON or text document keeps its head,
and an image or binary document that does not fit is replaced by a note. An image is estimated at
1024 tokens. As with all trimming, only the request is changed, not the history.

A [delegated agent](../5-multi-agent/01-agent-as-a-tool.md) hands back text: if it stopped at a tool, the text-like
blocks are included and images are dropped.

## Progress

A slow tool can say how far it has got:

```rust
async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
    for (done, file) in files.iter().enumerate() {
        index(file)?;
        ctx.report_progress(json!({"done": done + 1, "total": files.len()})).await;
    }
    Ok(ToolOutput::new("indexed"))
}
```

The data is any JSON value. A run emits it as `AgentEvent::ToolProgress { call_id, tool_name,
data }`; see [`examples/agent.rs`](../../../examples/agent.rs). It is for the person or program
watching: the model never sees it, it is not stored in history and hooks do not fire for it.

- One call's reports arrive in order and before its `ToolResult`. Reports of concurrent calls
  interleave.
- The call waits when the event stream is not being read. `run()` reads it for you.
- A report made after the call has its result (from a task the tool left running) is dropped.
- With `CancelPolicy::Immediate` a cancel ends the batch, and reports the reader had not taken may
  be lost. With `AfterToolBatch` they keep coming until the batch ends.
- Outside an agent run (`ToolSet::execute` on its own) it does nothing.
- A delegated agent's tool reports stay inside the child run; the parent does not see them.

A tool stays one `async fn call` with one result. Strands makes every tool a stream that yields
events and then the result; a method on the context gives the same events without that cost for
the tools that report nothing.

## Final answers made of blocks

A stop tool may return only blocks. `response.text()` is then empty; `response.output_text()`
gives their text, and `decode_output` and workflow agent steps read that.

## State

A tool can keep values for the conversation:

```rust
ctx.state().set("cwd", "src");
let cwd = ctx.state().get("cwd");
ctx.state().update("edits", |n| Some(json!(n.and_then(|n| n.as_u64()).unwrap_or(0) + 1)));
```

The values live in `Context::state`: they carry over to later turns and runs that use the same
context, and a [session](../3-context/02-sessions.md) saves them. The model never sees them. See
[`examples/sessions.rs`](../../../examples/sessions.rs).

- Calls of one batch share one store, so a write is visible to the others at once. Use `update`
  to read and write in one step; `get` then `set` can lose a write under concurrent execution.
- The store is written back to the context when the batch ends. A write after that (from a task
  the tool left running) is ignored.
- A cancelled run hands back what was written so far. A `Session` commits only `EndTurn` runs,
  so it keeps the earlier state along with the earlier history.
- A delegated agent starts with empty state and does not change the parent's.
- To try a tool on its own: `ToolContext::default().with_state(ToolState::new(map))`.

`metadata` is different: it is yours, and tools can only read it.

## Stopping the run

`ctx.stop_run()` ends the run after the current batch, without another model call. The other
calls of the batch still run. The run ends with `FinishReason::EndTurn` and this call's result
as `response.message`, the same as a `stop_at_tools` tool; when several calls stop, the first
in the model's order wins. As with `stop_at_tools`, a failed call does not stop the run. Inside
a delegated agent it ends that agent's run only. To abandon a run, cancel it instead.

## Groups of tools, and changing them

A `ToolSource` hands over a group of tools: implement `tools()` for a pack of related tools.
`Vec<Arc<dyn Tool>>` and `ToolSet` are sources already.

```rust
let agent = Agent::builder("ops", model).tools(&FilePack).build()?;

agent.tools().add(&GitPack)?;          // all of the group, or none
agent.tools().add_tool(search)?;
agent.tools().remove("delete_file");
```

`agent.tools()` is a `LiveTools` handle, cheap to clone, so a tool can capture it to load more
tools. A change applies from the next model call. The request being made and the batch its reply
asks for keep the tools they were offered, even a tool removed half way through the batch. Use
`update` to make several changes as one step.

- A source is asked once, when added.
- Clones of an agent and `as_tool` share the list.
- A paused run resumes with the tools as they are then; a removed tool answers as unknown.
- The context budget counts the tools of each request, so adding many tools leaves less history.

## Describing a tool to your code

A tool can say more than the model is told:

```rust
let search = FunctionTool::new("search", "Search the notes.", handler)
    .with_output::<Hits>()
    .with_annotations(ToolAnnotations::new().read_only(true));

let tool = agent.tools().snapshot().get("search").cloned();
```

A tool type overrides `Tool::output_schema` and `Tool::annotations` instead.

- The annotations are `title`, `read_only`, `destructive`, `idempotent` and `open_world`, as in
  MCP. `None` means the tool does not say.
- Neither is sent to the model or the provider, and tati does not act on them. The spec stays
  name, description and parameters.
- Results are not checked against the output schema.
- Annotations are the tool's own claim, so they are **not a security boundary**. To stop a call
  use [approval or a hook](../4-agents/04-interrupts.md).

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

### Names

Tool names are 1 to 64 ASCII letters, digits, `_` or `-`. Models sometimes get one slightly
wrong, so a call is resolved in this order (as Strands does):

1. the exact name;
2. a registered name whose `-` read as `_` (`read_file` finds `read-file`, not the reverse);
3. the first registered name equal ignoring case.

Registering two names that differ only by `-` against `_` fails with `ToolSetError::Ambiguous`.
An agent replaces the model's spelling with the registered name before anything else sees the
call, so hooks, approval, `stop_at_tools`, events from `ModelResponse` on and the history all
agree; only the raw `Model` stream events show what the model wrote. On a `ToolSet`,
`execute`, `approval` and `resolve` apply the rule, while `get` and `contains` are exact.

If one reply repeats a call id, the later calls get `<id>-2`, `<id>-3` and so on.

```rust
let mut tools = ToolSet::new();
tools.add(Add)?;                       // Err on a duplicate or invalid name, or empty description
let specs = tools.specs();             // for ChatRequest::with_tools, insertion order
let out = tools.execute(&call, &ctx).await;   // ToolOutput, never an Err
```

A name must be 1 to 64 ASCII letters, digits, `_` or `-` (`ToolSetError::InvalidName`
otherwise). Local servers accept more, but hosted providers do not, and a name that works on one
backend should work on all of them. There is no version suffix. `execute` takes the model's `ToolCall` and
turns every problem into an error output the model can act on:

| Situation | Output |
| --- | --- |
| unknown name | `Error: unknown tool `x`` |
| arguments fail the schema | `Error: invalid arguments for `x`: <problems>` |
| tool returns `Err(e)` | `Error: <e>` |
| `null` arguments | treated as `{}` (some models send it for no-argument tools) |

`execute` does not enforce approval; the agent loop asks `ToolSet::approval(name)` first.

## Every keyword

The built-in checks cover types, required and unknown fields, `enum`, `const`, number and length
bounds and `anyOf`/`oneOf`/`allOf`. They skip `pattern`, `format`, `multipleOf`, `uniqueItems`
and the rest. The `jsonschema` cargo feature enforces those too:

```bash
cargo add tati --features jsonschema
```

The full validator then decides, `format` included (formats it does not know, such as `uint32`, are ignored). At most eight problems are
reported, each naming the field and the rule, never echoing the value. A schema that cannot be
compiled, for example with a broken `pattern`, makes `ToolSet::add` fail with `InvalidSchema`.
The same check applies to structured output and workflow step schemas. Nothing is ever fetched
for a `$ref` to a file or URL. Tool schemas are normalized first, as without the feature: a
reference tati cannot inline (external or recursive) accepts anything.

The feature adds about 40 crates, which is why it is off by default.
