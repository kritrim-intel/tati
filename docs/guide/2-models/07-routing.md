# Routing and fallback

Runnable: [`examples/router.rs`](../../../examples/router.rs). No feature flag.

A `Router` is a `ChatModel` that holds several named models. Give an agent a router where it
takes a model and nothing else changes. The usual use: a small local model first, a larger
one when it fails.

```rust
let router = Router::fallback([
    Candidate::new("local", local_model),
    Candidate::new("hosted", hosted_model),
])?;
let agent = Agent::builder("helper", Arc::new(router)).instructions("...").build()?;
```

Wrap each candidate with what it needs before you add it: `Retry`, `ConcurrencyLimit`, a
prompt-tool client. The router sits outside them, so a candidate retries its own transient
errors first and the router moves on only when the candidate gives up.

## When it moves on

After an error, the strategy's `falls_back_on` decides. The default says yes for:
transport errors, rate limits, authentication errors, a context window that was too small
(`ContextOverflow`, so a larger candidate can answer), and HTTP 5xx or 408. It says no for an
`InvalidRequest` (the request is wrong, so another model would say the same), for a reply that
arrived but could not be decoded (the model already ran, so replaying would pay twice), and for
anything else. Override it by implementing `RoutingStrategy`.

The router also stops, whatever the strategy says, when an agent hook vetoed a retry of the
call or the run's token limit is spent. If every candidate fails, you get the last error,
except that an earlier `ContextOverflow` wins, so the agent can still shrink the request.

## Which first

- `Fallback`: the order you added them.
- `Classified::new(|request| "name".to_owned())`: choose the first by looking at the request,
  for example the small model for short questions. The others follow as fallbacks;
  `.without_fallback()` tries only the one picked, and a name that matches no candidate sends
  nothing and fails with `InvalidRequest`.
- Your own `RoutingStrategy::order(request, names) -> Vec<usize>`.

## Candidates that cannot do everything

`Candidate::new(..).without_tools()` and `.without_structured_output()` say what a candidate
cannot do. A request with tools, or with a response format, skips it: it is not tried, so it
does not count as a failure and no tokens are spent on it. If no candidate is left the call is
an `InvalidRequest` and nothing was sent. Native tool calling and the prompt JSON protocol can
stand side by side, because each candidate adapts the request itself.

## The context budget

`count_tokens` answers with the largest count among the candidates that may serve the request,
exact only if every one counted it. Each candidate that counts on its server is sent the
request to do so, also one that ends up not serving it. `model_info` answers with the smallest window, unknown if
any candidate's is, and names a feature only if every candidate has it.

The agent counts the request against the budget before a model is chosen, using
`wire_request`. The router answers with the largest view among the candidates that can serve
the request, so the budget holds whichever one answers. `sends_reasoning` is true if any
candidate sends reasoning, which can only count too much. Give the context policy the window
of the **smallest** candidate you may fall back to, or a candidate with a smaller window will
overflow (and the router will move on to the next one, if there is one).

## Streams

For a stream the router reads each candidate's first event. An error when opening or as the
first item moves on to the next candidate. From the first event the stream is committed: a
later error reaches the caller as it would from a single model, and no other candidate is
tried, because the caller would otherwise see two models' words in one reply. Dropping a
call, or a stream, stops the router at once.

## Seeing what happened

`Router::builder(strategy).on_route(|event| ..)` receives `RouteEvent::Failed { candidate,
error, falling_back }` and `RouteEvent::Answered { candidate }`. The listener runs inline, so
it must not block; a panic in it is caught and ignored. Usage of a failed attempt that the server did not report is not counted;
a successful candidate's usage is the response's, as usual.

## Not here

Learned or cost-based routing, health tracking, hedged parallel requests, and switching model
in the middle of a stream.
