# The prompt tool protocol

Some local models have a chat template with no tool support: send them a `tools` field and
the server errors, or the model ignores it. `ToolCallMode::PromptJson` makes tools work
anyway by moving them into the prompt. Companion program:
`cargo run --example prompt_tools` ([`examples/prompt_tools.rs`](../../../examples/prompt_tools.rs)).

## Turning it on

It is a per-model switch on the client builder, not a global default, because it is a
property of the model's template:

```rust
let model = OpenAiCompatClient::ollama_openai("some-model")
    .tool_call_mode(ToolCallMode::PromptJson)
    .build()?;
let agent = Agent::builder("helper", Arc::new(model)).instructions("..").tool(Add).build()?;
```

Nothing else changes: the agent, tools, events, history and `FinishReason`s behave as with
native calling. The switch lives in the client (`src/model/prompt_tools.rs` is the codec;
`OpenAiCompatClient` calls it), so any `ChatModel` wrapper above it works unchanged.

## The protocol

When a request offers tools, the client sends **no** `tools` field. Instead it appends a
short protocol and the tool list (name, description, JSON Schema) to the system message
(inserting one if the history has none), and asks for exactly one JSON object:

```text
{"tool_calls":[{"name":"add","arguments":{"a":2,"b":3}}]}   call one or more tools
{"answer":"The sum is 5."}                                   answer the user
```

Several entries in `tool_calls` are parallel calls. The format is deliberately tiny so a
small model can follow it.

## Projecting history

The model only ever sees plain `system`, `user` and `assistant` messages. Canonical history
(`Context`) keeps real `ToolCall`s and `Message::Tool` results and is never rewritten; the
projection exists only on the request going out:

| Canonical | Sent to the model |
| --- | --- |
| assistant turn with tool calls | `assistant` message holding the envelope (`{"tool_calls":[..]}`) |
| plain assistant turn | `assistant` message `{"answer": ".."}` |
| tool results of one turn | **one** `user` message, one block per result: `Tool result for call_0 (add):` then the text, or `Tool error for ..` when `is_error` |

Merging the results of a parallel batch into one `user` message keeps roles strictly
alternating, which many templates require. A new user message that follows tool results
(resuming after a `stop_at_tools` run) is merged into that same message. An `answer` the
model sent next to its calls stays in the echoed envelope.

`response_format` cannot be combined with tools in this mode: it would forbid the
envelope, so a tool-offering request that sets one fails with `ModelError::InvalidRequest`
before anything is sent. Tool-free turns may still use it.

## Decoding the reply

`prompt_tools::decode` is the only place a reply is interpreted, and both paths use it:

- `chat` decodes the complete response.
- `chat_stream` reads the whole upstream stream into a `StreamAccumulator` first (an
  envelope is meaningless half-written), decodes it, then replays the canonical response as
  events. So stream and non-stream always yield the same `ChatResponse`, and a malformed
  envelope forwards none of the model's output. How the failure arrives depends on usage: if
  the server reported none, the `chat_stream` call itself returns the error; if it did, the
  call succeeds and the stream yields `StreamEvent::Usage` and then the error, so the tokens
  the reply cost are still counted. Read the stream to the end rather than relying on the
  opening call alone. The cost: in prompt mode a tool-offering turn does not stream tokens
  incrementally.

Rules:

- Calls get stable, deterministic ids by position: `call_0`, `call_1`, ... The finish
  reason is `ToolUse` when there are calls.
- Text that does not start with `{` (after an optional Markdown fence) is a plain answer:
  a small model that ignores the format still answers.
- Text that starts with `{` is an attempted envelope. It must be a JSON object with a
  non-empty `tool_calls` array (each entry a `name` and optional `arguments`, an object or
  a JSON string) and/or a string `answer`. Anything else is `ModelError::InvalidToolCall`, so
  **nothing is dispatched**: the run ends with `FinishReason::Error`, unless the agent has a
  `ToolRepairPolicy`, which gives the model a bounded corrective turn (see
  [../4-agents/02-tool-call-repair.md](../4-agents/02-tool-call-repair.md)).
- If the token limit cut the reply off (`MaxTokens`), whatever is wrong with the envelope
  (even a complete outer object with a cut-off inner argument string), the raw text is kept,
  no call is made and `MaxTokens` stands, matching native truncation behavior.
- The replayed stream carries a usage event only if usage was reported, and the model name
  falls back to the requested one exactly as in `chat`.
- Fences and text after the JSON object are tolerated.

## Tool-free turns

A request with no tools (for example the last turn of `finalize_on_exhaustion`) gets no
protocol and its reply is not decoded: the answer is plain text. Earlier calls and results
stay visible, projected as prose (`[I called tool add (call_0) with {..}]` plus the result
block) so the model is not invited to answer in an envelope nobody will decode. A request
with no tools and no tool history is sent untouched.

## Testing it

`tests/prompt_tools.rs` drives `Agent::run`/`run_stream` and the client against the stub
server: history projection over several turns, split-chunk buffering, tool-free finalization,
stream/non-stream parity and the malformed, truncated and prose outcomes. The wire-level
codec rules also have unit tests next to the code. A live check is opt-in: run the example
with `TATI_MODEL` set to a model that lacks native tools.
