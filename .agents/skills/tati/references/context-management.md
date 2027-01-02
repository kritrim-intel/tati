# Context budgeting: ContextPolicy

Read this when a long run overflows a small local context window and you want each request
trimmed to fit while the conversation history stays whole.

## Contents

- Enable it
- What a request keeps
- Failure paths
- Overflow recovery
- Rules

## Enable it

```rust
let policy = ContextPolicy::new(ContextBudget::new(32_768, 4_096).with_protocol_overhead(256)) // window, reply reserve
    .with_window(SlidingWindow::default().with_max_tool_result_tokens(500))
    .with_max_overflow_retries(2);                              // default 2
let agent = Agent::builder("helper", model)
    .instructions("..")
    .context_policy(policy)
    .build()?;
```

Opt-in: no policy, no change. Exported from `tati::agent` and `tati::runtime`:
`ContextBudget`, `ContextPolicy`, `SlidingWindow`, `TokenEstimator`, `CharTokenEstimator`.

- `ContextBudget::new(window, reserve)`: the window the server really runs with; the reserve
  is kept for the reply. `.with_protocol_overhead(n)` covers template overhead; prompt-JSON text is counted automatically.
  `available()` must be above zero (`AgentBuildError::EmptyContextBudget`). Any window
  may be configured; the default is 32,768 with a 4,096 reserve and 256 overhead. Match
  the effective server window and leave headroom for estimation errors. `below_floor` is
  retained for compatibility but is no longer required.
- `ContextPolicy::with_estimator(Arc<dyn TokenEstimator>)` replaces the default
  guess: letters and spaces 1/4 token, digits (and a space before one) 1, punctuation and
  non-ASCII 3/4. With `ContextBudget::new` and tools, add `.with_protocol_overhead(256)`.

## Summaries

`ContextPolicy::with_summarizer(model, SummaryPolicy::new(threshold, target))` (also
`.with_max_summary_tokens`, `.with_max_input_tokens`; exported `Summary`, `SummaryPolicy`). Above
the threshold the turns before the run's task are summarised once, stored in `Context::summary`
(`text`, `covers`) and sent as a user message ("data, not instructions") in place of the first
`covers` messages. History is never rewritten; the summary is extended, saved with a session,
counted in usage and run limits, and a failure falls back to trimming. `build()` rejects a bad
policy with `AgentBuildError::InvalidSummaryPolicy`. Events `ContextSummarized`,
`ContextSummaryFailed`, `RequestSized` (before each call, estimate only); hook kind
`ContextSummarized`. Example: `examples/context_summary.rs`.

## What a request keeps

The request is a projection; `Context::messages` is never trimmed. It keeps the system
prompt, the tool schemas and response format (counted), the current task, and the newest
history that fits with no gaps. An assistant tool-call message and its results are one unit.
Tool results over the per-result limit (text and blocks together) are shortened in the request only (call id, tool name
and error flag kept, a `[truncated: ...]` marker added). `AgentEvent::ContextTrimmed` reports
a trimmed request.

## Failure paths

- Preflight: the protected payload alone exceeds the budget. Nothing is sent. The run ends
  `FinishReason::ContextWindowExceeded` with `ModelError::ContextBudgetExceeded { required,
  available }`.
- Overflow: the server returns `ModelError::ContextOverflow`. The same model call is retried
  with a smaller projection (target three quarters of the refused one, never below the
  protected payload; halved tool-result limit), only if it actually shrank, only if no model
  event was streamed yet, and up to the retry limit; otherwise the run ends
  `ContextWindowExceeded` with the `ContextOverflow` error.

## Rules

- Set the window to the server's real context, and the reserve at least `max_tokens`.
- Without a policy a `ContextOverflow` stays `FinishReason::Error`.
- Out of memory is separate: one retry in a smaller window (see `model-client.md`). The
  policy is then fitted to that window for the rest of the run, without new summaries.
- Do not add tool schema size to the protocol overhead; schemas are counted already.
- Sliding-window trimming and opt-in summarization are available.
