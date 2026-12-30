# testing: MockModel

Use `tati::testing::MockModel` to test agents and tools without a model server. It replays a
script of turns in order and records every `ChatRequest`.

## Contents

- `Turn::text`, `Turn::tool_calls`, `Turn::error`; decorate with `with_reasoning`,
  `with_usage`, `with_finish_reason`; `fail_mid_stream(err)` emits the content, then fails.
- `MockModel::new(turns)`, `MockModel::from_texts(..)`, `with_name`.
- Inspect with `requests()`, `call_count()`, `remaining()`.
- `count_tokens` estimates and `model_info` knows nothing unless scripted with
  `with_token_count(..)` and `with_model_info(..)`.
- For your own `ChatModel`, `testing::conformance::run(|scenario| model)` returns what fails;
  your server or stub must answer each `Scenario`.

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

A full test, with the imports (`call_count()` and `remaining()` return integers; keep the
`Arc<MockModel>` to inspect it after the run):

```rust
use std::sync::Arc;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::ToolCall;
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolContext, ToolOutput};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct AddArgs { a: i64, b: i64 }

#[tokio::test]
async fn calls_add_then_answers() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall { id: "call_1".into(), name: "add".into(),
                                          arguments: json!({"a": 17, "b": 25}) }]),
        Turn::text("42"),
    ]));
    let add = FunctionTool::new("add", "Add two integers.", |args: AddArgs, _: ToolContext| async move {
        Ok(ToolOutput::new((args.a + args.b).to_string()))
    });
    let agent = Agent::builder("calc", model.clone()).tool(add).build()?;
    let response = agent.run("What is 17 + 25?", Context::new()).await?;
    assert_eq!(response.text(), "42");
    assert_eq!(model.call_count(), 2);
    Ok(())
}
```
