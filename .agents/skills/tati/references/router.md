# Router

`tati::model::{Router, RouterBuilder, RouterError, Candidate, RoutingStrategy, Fallback, Classified,
RouteEvent}`. No feature. A `Router` is a `ChatModel`.

- `Router::fallback([Candidate::new(name, model), ..])?` or `Router::builder(strategy).candidate(..)
  .on_route(listener).build()?` (errors: empty, empty name, duplicate name).
- `Candidate::without_tools()` / `.without_structured_output()`: a request needing them skips the
  candidate (not tried); none left is `InvalidRequest`, nothing sent.
- `RoutingStrategy::order(request, names) -> Vec<usize>`, `falls_back_on(&ModelError)`; default
  falls back on Transport, RateLimit, Auth, Decode, ContextOverflow, Api 5xx/408; not InvalidRequest,
  Decode or anything else. Stops on a hook veto or a spent token limit; an earlier ContextOverflow wins
  over a later outage. `Classified::new(|req| name)` picks first (others fall back; `.without_fallback()`).
- `chat`: first success, else the last error. `chat_stream`: falls back on an open error or an error
  first item; committed from the first event. Dropping stops the router.
- `wire_request` = largest view among eligible candidates; `sends_reasoning` = any. Give the context
  policy the window of the smallest candidate.
- `count_tokens` = largest among eligible candidates, `Exact` only if all are; `model_info` =
  smallest window (unknown if any is) and a feature only if every candidate has it.
- Wrap each candidate with `Retry` etc. before adding. Example `examples/router.rs`; guide
  `docs/guide/2-models/07-routing.md`.
