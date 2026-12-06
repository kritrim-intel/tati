# testing: MockModel

Use `tati::testing::MockModel` to test agents and tools without a model server. It replays a
script of turns in order and records every `ChatRequest`.

## Contents

- `Turn::text`, `Turn::tool_calls`, `Turn::error`; decorate with `with_reasoning`,
  `with_usage`, `with_finish_reason`; `fail_mid_stream(err)` emits the content, then fails.
- `MockModel::new(turns)`, `MockModel::from_texts(..)`, `with_name`.
- Inspect with `requests()`, `call_count()`, `remaining()`.

## Behavior

- Turns are consumed in order; an empty script returns `ModelError::InvalidRequest`
  ("MockModel script exhausted").
- A scripted error returns that `ModelError`; the request is still recorded and the script
  continues.
- Finish reason defaults to `ToolUse` for tool-call turns, else `EndTurn`.
- `chat_stream` replays the turn, so streaming rebuilds the same response; a
  `fail_mid_stream` turn ends with an `Err` item and no message stop.
- Turns cannot depend on the request; write a custom `ChatModel` for that.

```rust
use tati::testing::{MockModel, Turn};
let model = MockModel::new([Turn::text("hi").with_usage(usage), Turn::error(err)]);
```
