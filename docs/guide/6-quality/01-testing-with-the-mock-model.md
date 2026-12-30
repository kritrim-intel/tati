# Testing with MockModel

`tati::testing::MockModel` is a scripted `ChatModel`. You give it a list of turns; each call
to `chat` or `chat_stream` consumes the next one and records the request. It is a public
helper for users who test their own agents and tools, and for fast loop tests inside tati. It
is not the library's own test seam: the HTTP client is tested against a stub server.
Run the companion program with `cargo run --example mock_model`
([`examples/mock_model.rs`](../../../examples/mock_model.rs)).

## Public API

| Item | Purpose |
| --- | --- |
| `Turn::text(s)` | a plain answer, finishes with `EndTurn` |
| `Turn::tool_calls(vec)` | an assistant turn requesting tools, empty text, finishes with `ToolUse` |
| `Turn::error(e)` / `ModelError::into()` | the call fails with that `ModelError` |
| `.fail_mid_stream(e)` | `chat_stream` emits the turn's content, then fails with `e`; `chat` fails with `e` |
| `.with_reasoning(s)`, `.with_usage(u)`, `.with_finish_reason(r)` | decorate a successful turn (no-ops on error turns) |
| `MockModel::new(turns)` | replay `turns` in order |
| `MockModel::from_texts(["a", "b"])` | shorthand for text-only scripts |
| `.with_name(n)` | the `model` reported in responses (default `mock`) |
| `.requests()`, `.call_count()`, `.remaining()` | inspect what the code under test sent and what is left |
| `.with_token_count(c)`, `.with_model_info(i)` | what `count_tokens` and `model_info` answer (default: an estimate, and nothing known) |
| `conformance::run(model_for)` | hold a `ChatModel` of your own to every `Scenario`, and get back what failed |

```rust
let model = MockModel::new([
    Turn::tool_calls(vec![ToolCall::new("c1", "add", json!({"a": 2, "b": 3}))]),
    Turn::text("5"),
]);
```

## How it works

- Turns live in a queue behind a `Mutex`; every call pushes its request onto a second
  `Mutex<Vec<ChatRequest>>` first, so a call that fails is still recorded.
- A scripted error is returned as-is, so you can drive retry, overflow-trimming and error
  paths with the exact `ModelError` variant you want. The script then continues with the
  next turn.
- When the script is empty the call fails with `ModelError::InvalidRequest("MockModel script
  exhausted")`, even after a one-turn script. That makes an agent loop that calls the model too often fail loudly instead
  of hanging or repeating.
- `chat_stream` replays the response as granular events (including reasoning and
  tool-call blocks), so a `StreamAccumulator` rebuilds the scripted response exactly. A
  scripted error is returned before the first event. A turn marked `fail_mid_stream` emits
  its content events, then the error as an `Err` item, with no usage and no message stop.
- The finish reason defaults from the turn: `ToolUse` when it requests tools, else `EndTurn`.

## Limits

Scripts are fixed up front; a turn cannot depend on the request. For that, implement
`ChatModel` yourself. Hand-shaped event sequences are not scripted.
