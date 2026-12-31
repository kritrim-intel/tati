# Observability: timing, run summary and tracing

What a run did and how fast it was. Timing and the summary are always there; spans and log
events need the `tracing` feature. Runnable: [`examples/observability.rs`](../../../examples/observability.rs).

## Call timing

`ChatResponse::timing` is an `Option<Timing>`. `OpenAiCompatClient` sets it:

| Field | Meaning |
| --- | --- |
| `duration` | From sending the request to the end of the reply |
| `time_to_first_token` | To the first answer, reasoning or tool-call output; `None` for a call that was not streamed |
| `server` | The server's own figures (`ServerTiming`): prompt and generation time and tokens per second. `llama-server` reports them, and so did Ollama 0.40 on streamed replies; where a server does not, this is `None` |

A streamed reply carries it as `StreamEvent::Timing`, before `MessageStop`, so an agent's event
stream shows it as `AgentEvent::Model(StreamEvent::Timing(..))`, and hooks get it in
`AfterModelCall { timing, .. }`. A custom `ChatModel` that does not measure leaves it `None`.
Comparing two responses ignores timing. Behind `Retry`, it describes the attempt that succeeded.

## Run summary

`AgentResponse::summary` is a `RunSummary`:

- `model_calls`: calls the loop made, including the ones after an empty reply, a tool repair or
  a context overflow. The attempts inside `Retry` count as one.
- `model_time`: time spent waiting for those calls.
- `tools`: per tool name, `calls`, `errors` and `time`. Only calls that ran count, so not a
  denied or unknown one. Concurrent calls overlap, so their times add up to more than the clock.

It covers this run only: not the runs it delegated to, and after `Agent::resume` it starts
again. `AgentResponse::usage` holds the tokens.

## Tracing

```bash
cargo add tati --features tracing
```

Tati records through the [`tracing`](https://docs.rs/tracing) crate, target `tati`. Add the
subscriber your application already uses (for example `tracing-subscriber`, or
`tracing-opentelemetry` to export to OpenTelemetry); tati depends on neither.

| Span | One per | Fields |
| --- | --- | --- |
| `invoke_agent` | run | `gen_ai.agent.name`, `gen_ai.usage.*`, `tati.finish_reason`, `tati.iterations`, `tati.model_calls` |
| `chat` | model call | `gen_ai.response.model`, `gen_ai.response.finish_reasons`, `gen_ai.usage.*`, `gen_ai.server.time_to_first_token` (seconds), `tati.duration_ms`, `tati.output_tokens_per_second`, `error.type` |
| `execute_tool` | tool execution | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `tati.tool.is_error` |
| `recall` | run with [recall](../3-context/03-memory.md) configured | `tati.recall.outcome` (`found`, `empty`, `failed`, `cancelled`), `tati.recall.retrieved`, `tati.recall.inserted`, `tati.duration_ms`, `error.type` |

`retrieved` is what the store returned; `inserted` is how many entries went into the request
after the token cap and the context budget, so `retrieved` above `inserted` means entries were
cut. The span covers the store call, and closes when the first request is built. An agent
without recall has no `recall` span.

Spans nest: model, tool and recall under their run, a delegated run under the tool call that
started it. Events report retries, context trimming, tool-call repair, empty replies, failed
model calls, failed memory recall and failed hooks.

**No content is recorded**: no prompt, reply, reasoning, tool argument or result, memory text,
error message or key. A tool name the model made up is recorded as `unknown`. To keep content,
use a [hook](../4-agents/03-hooks.md), where you decide what is stored and where.

For what a run saved, see [Savings estimate](#savings-estimate).

For calls you make without an agent, wrap the model in `Logged`:

```rust
let model = Logged::new(Arc::new(OllamaClient::builder("qwen3.5:4b").context_size(8_192).build()?));
```

A `Logged` model used by an agent still gets one span a call. An
[embedding call](../2-models/06-embeddings.md) opens its own `embeddings` span, with the model,
input tokens and duration and neither the texts nor the vectors.

## Export to Jaeger or another OTLP backend

The `otel` feature sends the spans above to a trace backend such as Jaeger, with no telemetry
code in your program. It implies `tracing`; the default build has no OpenTelemetry dependency.
Runnable: [`examples/otel_jaeger.rs`](../../../examples/otel_jaeger.rs).

```toml
tati = { version = "..", features = ["otel"] }
```

```text
docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/all-in-one:latest
TATI_ENABLE_OTEL=true OTEL_SERVICE_NAME=my-harness cargo run
```

Open `http://localhost:16686` and pick your service. A run is one trace: `invoke_agent` with
`recall`, `chat` and `execute_tool` under it.

| Variable | Meaning | Default |
| --- | --- | --- |
| `TATI_ENABLE_OTEL` | `true`, `1`, `yes` or `on` starts the export when an agent is built | off |
| `OTEL_EXPORTER_OTLP_ENDPOINT` | the collector's base URL (OTLP/HTTP); `/v1/traces` is added; an `https` URL needs the `tls` feature | `http://localhost:4318` |
| `OTEL_SERVICE_NAME` | the service name on every span | `tati` |

- **Quiet unless asked.** With the feature on and the variable unset, nothing starts.
- **Your subscriber wins.** Tati installs its own `tracing` subscriber only if none is global. If
  yours is, tati leaves it alone and logs `telemetry export did not start` through it; add an
  OpenTelemetry layer to your subscriber yourself.
- **From code,** instead of the environment: `tati::otel::start(OtelOptions::new().endpoint("http://collector:4318").service_name("my-harness"))?`.
  It runs once per process; a second call changes nothing.
- **No flush needed.** Each span is handed to a worker thread as it ends and sent at once, so a
  short run is not lost. Call `tati::otel::shutdown()` at the end of `main` to make sure the last
  spans left; it is safe to call at any time and more than once.
- **Never in the way.** A collector that cannot be reached is logged at most once a minute and
  never fails or slows a run: ending a span does not wait for the network. With tati's own subscriber
  there is no logger, so the failure goes to standard error.
- **Only tati's own spans** (target `tati`) are exported. A span or event of your application or of a
  dependency never leaves through this pipeline, whatever fields it carries.
- **Traces only,** no metrics, and no content: the same fields as above, so no prompt, reply, tool
  argument, memory text or error message leaves the process.
- **No OpenTelemetry types** are part of tati's API, so an OpenTelemetry release never forces a
  breaking tati release.

## Savings estimate

Give tati the prices of a hosted model you would otherwise use, and it prices any `Usage`:

```rust
use tati::message::TokenPrice;

// Per million tokens, in any one currency. Take them from the provider's price page.
let price = TokenPrice::new(2.0, 10.0)?.cached_input(0.5)?;
let this_run = run.usage.cost(&price);
let this_session = run.context.usage.cost(&price);
```

`run.usage` includes delegated agents. For [embeddings](../2-models/06-embeddings.md), pass
`Usage { input_tokens: response.input_tokens, ..Default::default() }`.

It is an estimate. A hosted model counts tokens differently and may need more or fewer calls,
reasoning tokens are counted as output, and your electricity and hardware are not subtracted.
tati ships no price table.
