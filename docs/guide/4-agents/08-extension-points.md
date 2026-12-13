# Extension points: hooks, tool middleware, plugins

Where you can put your own code into an agent, and which one to use. Runnable:
[`examples/extension_points.rs`](../../../examples/extension_points.rs).

| You want to | Use |
| --- | --- |
| Watch a run, deny or change a tool call, change a result, add request text | A [hook](03-hooks.md) |
| Run code around every tool execution (timing, caching, rate limits) | `ToolMiddleware` |
| Run code around every model call (retry, logging, limits) | A `ChatModel` wrapper |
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

There is no trait for it. A `ChatModel` wrapper is the middleware for model calls: `Retry`,
`Logged` and `ConcurrencyLimit` are three. Write one by holding an `Arc<dyn ChatModel>`,
forwarding `wire_request` and `sends_reasoning`, and doing your work around `chat` and
`chat_stream`.

## Plugins

```rust
struct Weather;

impl Plugin for Weather {
    fn name(&self) -> &str { "weather" }
    fn tools(&self) -> Vec<Arc<dyn Tool>> { vec![Arc::new(forecast_tool())] }
    fn hooks(&self) -> Vec<Arc<dyn Hook>> { vec![Arc::new(AuditForecasts)] }
    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> { vec![Arc::new(Cache::new())] }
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
