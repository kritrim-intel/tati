# Deferred tool loading (core, no feature)

The model sees a deferred tool's name and first description line; it loads the schema when needed.

```rust
Agent::builder("helper", model)
    .instructions("..")
    .tool(add())                          // in full
    .deferred_tool(get_weather())         // by name until loaded
    .deferred_tools(&group)               // a ToolSource, all deferred
    .build()?;
```

- The tool list offers `load_tools({"names": [..]})` while any tool is deferred (the name is reserved, in any spelling). A tool loaded in a reply is usable from the next model call, not in the same reply. Unknown or non-deferred
  names are an error and load nothing.
- The instructions gain a "Not loaded:" list (name and first line, 100 characters).
- Calling an unloaded tool does not run it: it is loaded and the error carries its schema.
- Loaded names are in `Context::state["deferred_tools"]` (`DEFERRED_STATE_KEY`): they persist with
  sessions and resumed pauses.
- `ToolSet::add_deferred`, `add_deferred_shared`, `deferred_names`, `specs_loaded(&loaded)`.
- 22 tools: about 3,870 tokens in full, about 660 deferred (first request). Defer many, rarely
  used tools; write the first description line for choosing.
