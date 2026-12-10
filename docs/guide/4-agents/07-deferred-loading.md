# Deferred tool loading

Every tool you give an agent costs tokens on every request: its name, description and the whole
JSON schema of its arguments. With 20 tools that is several thousand tokens of a 32k window,
spent before the model has said a word, and most runs use two or three of them.

A *deferred* tool is offered by name and one line instead. The model calls `load_tools` for the
ones it needs, and from the next request those tools carry their full schema.

```rust
let agent = Agent::builder("helper", model)
    .instructions("Answer briefly.")
    .tool(add())                          // always offered in full
    .deferred_tool(get_weather())         // listed by name; loaded on demand
    .deferred_tools(&many_other_tools)    // a whole group, all deferred
    .build()?;
```

No feature is needed. Run `cargo run --example deferred_tools` for the numbers below on your
machine.

## What the model sees

The instructions get a short block, and `load_tools` is added to the tool list while the agent
has at least one deferred tool (it belongs to the tool list, so tools added or removed later
through `Agent::tools()` are loadable at once):

```text
More tools exist but are not loaded. To use one, first call `load_tools` with its name; its
full description then appears with your tools.
Not loaded:
- get_weather: Current weather of a city.
- search_files: Does `search files` for the user and returns a short answer.
```

Only the first line of each description is listed, cut at 100 characters. After
`load_tools({"names": ["get_weather"]})` the tool is offered with its full schema and leaves
the list. A tool loaded in a reply is offered from the next model call: a call to it in the
same reply does not run, because the model has not seen its schema. Loading a name that is not
deferred is an error, and nothing is loaded in that call.

A model that calls an unloaded tool anyway (it knows the name from the list) is not guessed at:
the call does not run, the tool is loaded, and the error result carries the schema so the next
call can be right. This costs one turn and avoids a dead end.

## What is kept

Loaded names live in `Context::state["deferred_tools"]` (`DEFERRED_STATE_KEY`), so they travel
with the context: a saved session, a resumed pause and a second `run` on the same context all
start with those tools loaded. A fresh `Context::new()` starts with none.

## What it saves

Measured with 22 tools (two real, twenty with a three-field schema each), first request:

| | Tokens in the first request |
| --- | --- |
| All 22 in full | about 3,870 |
| All 22 deferred | about 660 |

These are the library's estimates. With a real server the prompt tokens it counted, summed over
a whole run including the extra loading turn:

| Model (Ollama, 32k) | Tools in full | Tools deferred |
| --- | --- | --- |
| Qwen3.5 4B | 10/10 right, 5,681 prompt tokens per run | 10/10 right, 2,717 prompt tokens per run |
| Qwen3.5 9B | 10/10 right, 5,385 prompt tokens per run | 10/10 right, 2,991 prompt tokens per run |

Two tasks (one needs `add`, one needs `get_weather`), five runs each, thinking at the server
default. That is a small sample: it shows both models load and use a tool, not a success rate.
The runs were on one machine in one session. Run the example for your model.

The saving is the schemas the run never needed; it shrinks as the model loads more tools, and
the loading turn is the price. Deferring pays off with many tools and few used per run. With
five tools, leave them all in full.

## When not to defer

- Tools the model needs on nearly every run: load cost without a saving.
- Very few tools: the list costs about as much as the schemas.
- Tools whose one-line description does not say what they do: the model cannot choose well from
  a bad line. Write the first line of every deferred tool's description for this.

## Troubleshooting

- *The model never loads anything and answers from memory*: the first line of the descriptions
  is too vague, or the instructions do not say when tools are useful.
- *A tool is offered in full from the start*: the context already has it loaded, from an earlier
  run. Start from `Context::new()` to reset.
- *`load_tools` is missing*: it is offered only while something is deferred. The name is
  reserved: no tool may be called `load_tools`, `Load_Tools` or `load-tools`.

## Without the agent loop

The agent loop promotes the tools a batch loaded after the batch, so they are callable from
the next model call. A caller that runs `ToolSet::execute` itself does the same once its batch
is done: `tati::tool::promote_loaded(ctx.state())`. `stop_at_tools(["load_tools"])` is valid
while any tool is deferred.
