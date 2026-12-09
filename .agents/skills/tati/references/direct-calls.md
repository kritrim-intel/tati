# Direct tool calls

```rust
let r = agent.call_tool("name", json!({..}), context).await?; // no model call
r.message;  // the tool result; r.context has the call and result for later runs
```

- Same path as a model call: name lookup, argument checks, hooks, approval and pause.
- Failures are error results. A paused context is refused (`ResumeError::Paused`).
- `call_tool_with_cancel`, `call_tool_stream`.
- Sessions: `*session.context_mut() = r.context; session.save().await?`.
