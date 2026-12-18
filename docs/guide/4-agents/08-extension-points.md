# Extension points: hooks, tool and model middleware, plugins

Where you can put your own code into an agent, and which one to use. Runnable:
[`examples/extension_points.rs`](../../../examples/extension_points.rs).

| You want to | Use |
| --- | --- |
| Watch a run, deny or change a tool call, change a result, add request text | A [hook](03-hooks.md) |
| Run code around every tool execution (timing, caching, rate limits) | `ToolMiddleware` |
| Run code around every model call (timing, caching, request shaping, fallback) | `ModelMiddleware` |
| Ship tools, hooks, middleware and instructions as one piece | A `Plugin` |

## Tool middleware

```rust
struct Timing;

#[async_trait]
impl ToolMiddleware for Timing {
    async fn call(&self, call: &ToolCall, _ctx: &ToolContext, next: Next<'_>) -> ToolOutput {
        let started = Instant::now();
        let output = next.run().await; // the rest of the chain, then the tool
        println!("{} took {:?}", call.name, started.elapsed());
        output
    }
}

let agent = Agent::builder("helper", model)
    .instructions("..")
    .tool_middleware(Timing)
    .build()?;
```

A middleware that does not call `next.run()` answers the call itself, so a cache never reaches
the tool. It cannot change the call: that is what a hook's `ReplaceCall` is for.

For one call, in this order:

1. Before-call hooks (they may deny, change the call, or choose another tool).
2. Approval (`Approval::Always` pauses the run until it is given).
3. Middleware, the first registered outermost.
4. The tool, the one a hook chose if it chose one.
5. After-call hooks (they may replace the result or ask for the call to run again).

So middleware never sees a call that was denied or not approved, and cannot get around either.
It wraps every execution: a run again after `RetryTool`, the run after an approval is given,
and a direct call (`Agent::call_tool`). It does not wrap the wait for an answer, so it runs once
per execution, not once per pause.

It runs on the same task as the tool, so cancellation, a panic and the result cap work as for a
tool. Watch `ctx.cancellation` in long work. Usage the middleware spends on a model of its own
should be reported with `ctx.report_usage`.

## Model middleware

`ModelMiddleware` is the same idea for the model call. It receives the request and a `Next`,
and returns the reply stream. Streaming is the base case because the agent loop streams every
call. Tati ships none; the option is the feature. Companion program:
`cargo run --example model_middleware`
([`examples/model_middleware.rs`](../../../examples/model_middleware.rs)).

```rust
struct Timing;

#[async_trait]
impl ModelMiddleware for Timing {
    fn usage_tracked(&self) -> bool { true }

    async fn call(&self, ctx: ModelContext, next: Next<'_>) -> Result<ChatStream, ModelError> {
        let started = Instant::now();
        let stream = next.run(ctx.request).await;
        println!("model call opened in {:?}", started.elapsed());
        stream
    }
}

let agent = Agent::builder("helper", model).model_middleware(Timing).build()?;
```

- **Change the request:** pass a different request to `next.run`. The call's observer is put
  back on it, so a request built from scratch still lets a hook veto stop a router fallback.
- **Answer without the model:** return a stream yourself (`reply_stream(&response)` makes one
  from a `ChatResponse`), for a cache.
- **Call the rest again:** `Next` can be run more than once, to retry or to try another
  request, as long as no stream has gone to the caller yet. Once you return a stream the reply
  is committed.
- **Change the reply:** map the events of the stream you got.
- **Two helpers** cover the common cases: `map_request(|request| ..)` and `map_reply(|reply|
  ..)` (the reply is collected first, so a call through it does not stream). For tools there is
  `tool::map_output(|output| ..)`.

TaTi counts provider usage as it reads streams opened through `Next::run`. A fully read
reply counts even if middleware discards it. A cache hit charges zero when it opens no
downstream model stream, even if the cached reply contains historical usage. Custom
middleware can return `true` from `usage_tracked` when every model call goes through
`Next` and downstream streams stay within the call or its returned stream. Failed or
partially read calls can still make usage incomplete.

Where it sits for one call: before-call hooks, then the middleware (first registered
outermost, in the order added, a plugin's where `plugin(..)` was called), then the model (a `Router` or `Retry` you wrapped
it around counts as one call), then after-call hooks. A hook that refuses the call means no
middleware runs. The hooks fire once per call of the loop, however many times a middleware calls
`next`, so usage and logs are not doubled. Cancelling the run drops the middleware's future. An
error before the first event is handled like any model error. The context budget is applied
before the middleware runs, so a middleware that makes the request larger answers for what it adds.
A `Next::run` after a hook gave up on the call, or after the run's token limit is spent, returns an
error instead of reaching the model. The model a `ContextPolicy`
uses to summarize is not wrapped.

A `ChatModel` wrapper still works for what belongs to one model (`Retry`, `Logged`,
`ConcurrencyLimit`); middleware is for what belongs to the agent.

## Plugins

```rust
struct Weather;

impl Plugin for Weather {
    fn name(&self) -> &str { "weather" }
    fn tools(&self) -> Vec<Arc<dyn Tool>> { vec![Arc::new(forecast_tool())] }
    fn hooks(&self) -> Vec<Arc<dyn Hook>> { vec![Arc::new(AuditForecasts)] }
    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> { vec![Arc::new(Cache::new())] }
    fn model_middleware(&self) -> Vec<Arc<dyn ModelMiddleware>> { vec![Arc::new(Timing)] }
    fn instructions(&self) -> Option<String> { Some("Ask for a city before a forecast.".into()) }
}

let agent = Agent::builder("helper", model).instructions("..").plugin(Weather).build()?;
```

Everything but `name` has a default. A plugin is static: it says what it adds and the builder
adds it, in the order calls were made, after what was added before. It cannot change the agent
when it starts.

- **Tools** join the agent's tools. A name that is already taken is a build error that names the
  plugin (`AgentBuildError::Plugin`).
- **Hooks and middleware** run after the ones added before them.
- **Instructions** are appended to the agent's instructions, after a blank line, in plugin order.
  They are part of the system prompt, so a `ContextPolicy` counts them.
- A plugin needs a name that is not empty and that no other plugin of the agent has.

## Policy with hooks

There is no separate "intervention" type: a hook already denies a call
(`HookOutcome::DenyTool`), changes it (`ReplaceCall`) or pauses for a human
(`HookOutcome::Interrupt`). The example shows a small policy that does all three.

## Not here

A hook cannot replace the messages of a model request: that would get around the context
budget. Plugins do not load or unload at run time.
