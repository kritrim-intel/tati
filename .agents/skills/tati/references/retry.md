# retry: Retry and ConcurrencyLimit

Wrap a `ChatModel` with `tati::model::Retry` to survive overload, cold starts and rate
limits on local servers; add a `ConcurrencyLimit` to stop parallel agents piling onto one GPU.

## Contents

- `Retry::builder(Arc<dyn ChatModel>)` with `.policy(..)`, `.clock(..)`, `.jitter(..)`,
  `.limit(..)`, `.build()?` (validates). `Retry::new(inner)` uses defaults. A `Retry` is itself
  a `ChatModel`: pass `Arc::new(retry)` to `Agent::builder`.
- `RetryPolicy` (`max_attempts` 4, `initial_delay` 500ms, `max_delay` 8s, `multiplier` 2.0,
  `jitter`, `deadline` 60s) with `with_*` setters; `JitterMode::{None, Full, Equal}`.
- `ConcurrencyLimit::new(n)`: clone to share across agents; `available()`.
- Injection: `Clock` / `SystemClock`, `JitterSource` / `SystemJitter`; test fakes
  `testing::ManualClock` (records `sleeps()`, advances instantly) and `testing::FixedJitter`.

## Behavior

- Retries `Transport`, `RateLimit` and `Api` 408/5xx only. Auth, invalid request, context
  overflow and decode errors return immediately.
- Delay is exponential, capped, jittered; `Retry-After` (seconds or any HTTP-date form) raises it to at least the hint. A
  wait that would pass `deadline` returns the last error instead of sleeping, and each attempt
  (permit wait included) is bounded by the time left. 5xx `Api` errors carry `Retry-After` too.
- Streams retry only before the first content event (leading `MessageStart`, `Usage` and text/reasoning block starts are held back).
  After that, errors pass through unretried.
- Permit is held per attempt and per open stream, not during backoff; dropping a stream
  frees it.
- Cancelling an agent run drops the model future, which aborts the backoff.

```rust
let limit = ConcurrencyLimit::new(1);
let model = Retry::builder(Arc::new(client)).limit(limit.clone()).build()?;
```

Guide: `docs/guide/2-models/03-retry.md`; example: `examples/retry.rs`.
