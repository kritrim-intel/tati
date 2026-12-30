# Retry and endpoint admission

Small local models fail in ways hosted ones rarely do: the server is still loading the model,
it is overloaded, or another agent is already using the GPU. `Retry` wraps any `ChatModel`
and retries these transient failures with capped exponential backoff.
`ConcurrencyLimit` caps how many calls reach one endpoint at once. Run the companion program
with `cargo run --example retry` ([`examples/retry.rs`](../../../examples/retry.rs)).

## Public API

| Item | Purpose |
| --- | --- |
| `Retry::builder(inner)` ... `.build()` | wrap an injected `Arc<dyn ChatModel>`; `build()` validates the policy |
| `Retry::new(inner)` | wrap with the default policy |
| `RetryPolicy` | `max_attempts` (4), `initial_delay` (500ms), `max_delay` (8s), `multiplier` (2.0), `jitter`, `deadline` (60s); `with_*` setters, `validate()` |
| `JitterMode` | `None`, `Full` (0 to delay), `Equal` (default: half fixed, half random) |
| `Clock`, `SystemClock` | injected time: `now()` and `sleep()` |
| `JitterSource`, `SystemJitter` | injected randomness: `sample()` in `[0, 1)` |
| `ConcurrencyLimit::new(n)` | shared per-endpoint cap; clone it to share; `available()` |
| `testing::ManualClock`, `testing::FixedJitter` | deterministic fakes for tests |

```rust
let limit = ConcurrencyLimit::new(1);
let model = Retry::builder(Arc::new(client))
    .policy(RetryPolicy::default().with_max_attempts(5))
    .limit(limit.clone())
    .build()?;
let agent = Agent::builder("a", Arc::new(model)).instructions("...").build()?;
```

## What is retried

`RetryPolicy::is_retryable` is fixed: `Transport` errors, `RateLimit`, and `Api` with a 5xx
status (overload, a model still loading) or 408 (request timeout). Auth, `InvalidRequest`, `ContextOverflow` and
`Decode` fail the same way every time, so they return at once, and so does `OutOfMemory`,
even though a server reports it as a 500. Context overflow is a
request-rewrite problem, handled by context budgeting in a later part, not by waiting.

## How the wait is chosen

For retry number `n` the delay is `initial_delay * multiplier^(n-1)`, capped at `max_delay`,
then jittered. If the error carries a `Retry-After` hint, the wait is the larger of the
computed delay and the hint. Before sleeping, `Retry` checks the overall `deadline`: if the
time already spent plus the wait would pass it, the last error is returned immediately
instead of sleeping. The deadline also bounds each attempt, including the wait for a
concurrency permit: an attempt still running when it passes ends the retry with the last
error seen. `Api` errors carry the `Retry-After` hint too, so a 503 with the header is
honored like a 429. `Retry-After` is read as integer seconds or as an HTTP date (IMF-fixdate such as
`Sun, 06 Nov 1994 08:49:37 GMT`, RFC 850 or asctime; years outside 1970-9999 are ignored; compared with the clock at response time; a past date means
no extra wait). Unparsable values are ignored. A 408 stays a retryable `Api` error whatever its body says. So a server asking for a 5 minute pause under a 60 second deadline
fails fast rather than hanging. The delay math is a pure function, `RetryPolicy::delay`.

## Streams

`chat_stream` retries only while nothing has reached the caller: a failure to open, or an
error before the first content event. Leading `MessageStart`, `Usage` and text or reasoning block-start events are held back until the next
event arrives, so a connection that dies right after the headers is still retried and the
caller never sees a duplicate start. Once a content event is forwarded, later errors pass
through as `Err` items and nothing is retried, because replaying would duplicate output.

When the last attempt fails after the server reported usage, the call returns a stream that
yields that `Usage` and then the error, instead of failing at once, so the tokens that attempt
cost are not lost. Read the stream to the end. An attempt that is retried has its usage
dropped.

## Admission and cancellation

`ConcurrencyLimit` wraps a semaphore. Each attempt takes a permit and returns it when the
attempt ends, so a call sleeping in backoff does not block other agents. A stream holds its
permit until the consumer has read it to the end or drops it. The agent loop counts a call's
usage as it reads it, so the next call waiting for the endpoint sees a token limit that call
has just used up. Share one limit across every `Retry` that targets the same server.

Retry has no cancellation parameter. The agent loop drops the model future when a run is
cancelled, which drops the backoff sleep; no further attempt is made.

## Testing

Inject `ManualClock` (sleeps record their duration and advance time instantly) and
`FixedJitter`. Assert `clock.sleeps()` for exact backoff schedules. The integration tests in
`tests/retry.rs` drive `Retry` against the stub HTTP server and `Agent::run`.

## Limits

No per-error policy and no retry budget across calls; the policy applies to each call
independently.
