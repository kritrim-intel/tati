# Context budgeting and overflow recovery

A local model runs with a limited context window and a long run outgrows it. Without help the server answers with a context-overflow error and the run
ends. `ContextPolicy` keeps each *request* inside the window while the conversation history
you keep stays complete. Companion program: `cargo run --example context_management`
([`examples/context_management.rs`](../../../examples/context_management.rs)); it uses a
scripted `MockModel` unless `TATI_MODEL` names a local model.

## Turning it on

```rust
let policy = ContextPolicy::new(ContextBudget::new(32_768, 4_096).with_protocol_overhead(256)); // window, reply reserve
let agent = Agent::builder("helper", model)
    .instructions("..")
    .context_policy(policy)
    .build()?;
```

It is opt-in. With no policy the agent sends its whole history, exactly as before.
Handwritten Rust: no port of Python or other code was needed, so `rust-anything` is not
required to build or change this module.

## The budget

`ContextBudget::new(context_window, generation_reserve)`:

- `context_window` is the window the server really runs with (Ollama `num_ctx`,
  `llama-server --ctx-size`), not the model's advertised maximum.
- `generation_reserve` is held back for the reply. Set it at least as large as
  `GenerationOptions::max_tokens`.
- `with_protocol_overhead(tokens)` covers text the model layer adds that the agent cannot
  see: the chat template. The `ToolCallMode::PromptJson` protocol text is counted automatically
  from the client's wire view (`ChatModel::wire_request`). Tool schemas
  themselves are counted from the request, so do not add them again.

Choose the actual server window, including 4,096 or 8,192 if appropriate. For example,
`ContextBudget::new(8_192, 1_024).with_protocol_overhead(256)` reserves 1,024 tokens
for the reply and 256 for the template. `ContextBudget::default()` uses a 32,768-token
window, a 4,096-token reserve and 256 tokens of overhead. Smaller windows leave less space
for instructions, recall, tool schemas and history; the estimator is approximate, so leave
additional headroom and test your workload. Configure the server separately.

`available()` is the window minus reserve and overhead. `build()` refuses a budget with
nothing available (`AgentBuildError::EmptyContextBudget`). `below_floor` remains available
for compatibility but is no longer needed for small windows.

## What a request keeps

Per model call the loop builds a *projection* of the history. Canonical history
(`Context::messages`) is never trimmed. The projection:

1. Counts the fixed part: the system prompt, the tool schemas and the response format.
2. Shortens tool results longer than `SlidingWindow::with_max_tool_result_tokens`
   (default: a quarter of the available budget). The tool name, call id and error flag stay;
   the text keeps its head and ends with a `[truncated: ...]` marker. A cut that would not
   make the text smaller is skipped.
3. Always keeps the current task, the user message that started this run.
4. Keeps the newest history that still fits, with no gaps. An assistant message with tool
   calls and the results that answer its call ids are one unit: kept or dropped together, so
   the request never holds a call without its result or a result without its call.

Dropping old exchanges alone cannot rescue a turn whose latest tool result exceeds the
window, which is why step 2 exists. `AgentEvent::ContextTrimmed { iteration,
dropped_messages, shortened_results }` is emitted before a model call whose request was
trimmed.

## Estimating tokens

`TokenEstimator::count(&str)` is the one method. The default `CharTokenEstimator` weighs each
character by its kind, because tokenizers split numbers and symbols far finer than words:

| Character | Tokens |
| --- | --- |
| ASCII letter, whitespace | 1/4 |
| digit, or a space before a digit | 1 |
| ASCII punctuation, any non-ASCII character | 3/4 |

Against the Qwen3.5 tokenizer this is within a few percent on number-heavy rows, CSV and JSON,
15 to 35% high on prose, code and Chinese, about 70% high on Bengali, and still about 20% low on
long hashes. It is a guess, so keep a reserve and rely on overflow recovery. Inject a real
tokenizer with `ContextPolicy::with_estimator(Arc<dyn TokenEstimator>)`.

The chat template adds text the agent never sees; with tools Qwen3.5 adds about 240 tokens.
`ContextBudget::default` reserves 256 for it. A budget made with `ContextBudget::new` reserves
none: add `.with_protocol_overhead(256)`.

## Summaries

Trimming drops old turns, and the model forgets what was in them. A summary keeps the gist.
Runnable: [`examples/context_summary.rs`](../../../examples/context_summary.rs).

```rust
let policy = ContextPolicy::new(ContextBudget::new(32_768, 4_096).with_protocol_overhead(256)).with_summarizer(
    summarizer_model, // a small local model is enough
    SummaryPolicy::new(24_000, 12_000), // summarise above 24k, come down to about 12k
);
```

When the estimated request is above the threshold, the agent writes a summary of the turns
before this run's task, oldest first, and stores it in `Context::summary`. Requests then send
the summary in place of the turns it covers, followed by the turns after them. Rules:

- **History stays whole.** `Context::messages` is not changed; `summary.covers` says how many
  of its first messages the summary stands for.
- **Once, then extended.** The summary is saved with the context (and with a session). When
  more turns fall out, the next call is given the old summary and only the new turns.
- **Fewest turns.** Whole turns are folded, a tool call with its results together, until the
  estimate reaches the target. The task of the current run is never folded, and a run's own tool
  turns are left to trimming.
- **Data, not instructions.** The summary goes in a user message that says so. It is never
  a system message.
- **It costs tokens.** The summary call counts in `AgentResponse::usage` and in run limits. With
  a token limit already reached, no summary is made. It is not a loop iteration and fires no
  `BeforeModelCall` hook.
- **It can fail.** An error, an empty reply or a reply cut off by `max_summary_tokens` leaves the
  old turns to be trimmed, with `AgentEvent::ContextSummaryFailed`.
- **Checked at build.** `build()` refuses a threshold above the available tokens, a target not
  below the threshold, or a largest summary (default 1,024 tokens) not below the target
  (`AgentBuildError::InvalidSummaryPolicy`).

Events for a UI: `ContextSummarized { summarised_messages, summary_tokens }` (and the hook kind
of the same name) and `RequestSized { estimated_tokens, available }` before every model call.
Sizes are estimates; keep the threshold well below the window. See
[Token counts](04-token-counts.md) for why, and for what Ollama does with a prompt that is
too long.

The summary is a user message, so it can sit next to another user message; a server with a
strict chat template that insists on alternating roles may refuse that. Test it with yours.

A summary applies only while the messages it was made from are unchanged: it keeps a
fingerprint of them, and one that no longer matches (you cut or edited the history, or it would
end between a tool call and its result) is ignored and, when the request is large, made again.
It is read when the agent has a `ContextPolicy`, whether or not that policy has a summarizer.

Notes on the summary call: it is given the turns as one JSON object per line, so a message
cannot pass for another speaker; tool results are cut to a short length, and images are named,
not sent. A summary much longer than `max_summary_tokens` counts as a failure. After a failure
the same turns are not tried again in that run. One call takes at most `max_input_tokens`
(default: the budget); a single turn larger than that is not summarised.

## Two ways a run ends on context

| Situation | When | Finish reason | `response.error` |
| --- | --- | --- | --- |
| Preflight | The protected payload alone (system prompt, tool schemas, response format, current task) exceeds the available budget. Nothing is sent. | `ContextWindowExceeded` | `ModelError::ContextBudgetExceeded { required, available }` (estimated tokens) |
| Overflow | The server reports `ModelError::ContextOverflow` and recovery cannot shrink the request further. | `ContextWindowExceeded` | `ModelError::ContextOverflow` |

On preflight failure the task is already in `response.context`, so you can retry with a
bigger window.

## Overflow recovery

When the server refuses a request the estimate said would fit, the loop retries the same
model call (it is not a new iteration) with a smaller projection: its target is three
quarters of what was just refused, but never below the protected payload (system prompt,
tool schemas, response format and the task), so history and results shrink as far as
needed down to that floor. The tool-result limit halves per retry. A retry is
sent **only if the projection actually got smaller** than the refused one; otherwise the run
ends at once, so a request that cannot shrink is never resent. Retries are bounded by
`ContextPolicy::with_max_overflow_retries(n)` (default 2, zero turns recovery off).

Overflow is retried only when no model event was forwarded to the caller yet. If the model
streamed any output (for example a text delta) and then failed with an overflow, the run ends
at once with `ContextWindowExceeded` and the error, because a replacement answer would mix
with the partial one.

`AgentResponse::iterations` counts loop iterations, not requests: a preflight failure is one
iteration with zero requests sent, and overflow recovery can send several requests within one
iteration.

## Interaction with other features

- `Retry` treats `ContextOverflow` as not retryable, so it never repeats an oversized
  request; this policy owns that case.
- Tool-call repair adds corrective messages to the history; they are part of the projection
  like any other message.
- `ToolCallMode::PromptJson` puts tool schemas in the system text: set
  `with_protocol_overhead` for the fixed protocol text.

## Limits

Sliding-window trimming and optional summarization are supported; there is no archive or
per-message priority beyond the task. The estimate and the server's own count differ, so the reserve and
the retry loop are the safety margin. Live check: run the example with `TATI_MODEL` and a
small `TATI_CTX`, or the opt-in test with `TATI_LIVE_LLAMA_SERVER_MODEL` and `TATI_CTX` set
(`cargo test --test context live_context_window`).

## Out of memory

A server out of memory is not an overflow. The agent can try once in a smaller window. With a
context policy it trims to that window; without one nothing is trimmed. See [out of memory](../2-models/02-model-client.md#out-of-memory).
