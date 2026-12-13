# Observability

## Contents

- Timing of one call
- Summary of a run
- Spans and events (feature `tracing`)

## Timing

`ChatResponse::timing: Option<Timing>` has `duration`, `time_to_first_token` (streamed calls
only) and `server: Option<ServerTiming>` (prompt and generation time and tokens per second,
when the server sends `timings`: `llama-server`, and Ollama on streamed replies). Streams carry it as `StreamEvent::Timing` before `MessageStop`; in an agent that is
`AgentEvent::Model(..)`, and hooks get `AfterModelCall { timing, .. }`. Equality ignores it.

## Run summary

`AgentResponse::summary: RunSummary` has `model_calls`, `model_time` and
`tools: BTreeMap<String, ToolStats { calls, errors, time }>`. This run only; denied and unknown
tool calls are not counted; `Retry` attempts count as one model call. Tokens are in
`AgentResponse::usage`.

```rust
let run = agent.run("task", Context::new()).await?;
println!("{} calls in {:?}", run.summary.model_calls, run.summary.model_time);
```

## Spans and events

Enable feature `tracing` and install your own subscriber; target `tati`. Spans `invoke_agent`,
`chat`, `execute_tool` with `gen_ai.*` fields, and `recall` (outcome, retrieved and inserted counts, duration) when recall is set; events for retries, trimming, repair, empty
replies and failures. Never any prompt, reply, tool argument or result, error message or key.
For calls without an agent: `tati::model::Logged::new(Arc::new(client))`.

## Export to Jaeger (feature `otel`)

`otel` implies `tracing`. With `TATI_ENABLE_OTEL=true`, building an agent starts trace export once
per process: OTLP/HTTP to `OTEL_EXPORTER_OTLP_ENDPOINT` (default `http://localhost:4318`, `/v1/traces`
added), service `OTEL_SERVICE_NAME` (default `tati`). In code: `tati::otel::start(OtelOptions::new()
.endpoint(..).service_name(..))`. Traces only, no content. Tati installs its subscriber only if none
is global; otherwise `start` returns `OtelError::SubscriberInstalled` and the env path logs why. Spans
go to a worker thread as they end, so runs never wait; call `tati::otel::shutdown()` at the end of
`main` (safe any time, any number of times). Export errors are logged at most once a minute. Example:
`examples/otel_jaeger.rs`.
