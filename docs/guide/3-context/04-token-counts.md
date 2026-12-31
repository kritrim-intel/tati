# Token counts and showing context use

What the numbers tati reports mean, how exact they are, and how to build a "context used"
gauge from them. Read [Context budgeting](01-context-management.md) first for the budget itself.

The figures below were measured against Ollama 0.40.16 with `qwen3.5:4b`. Servers differ, so
check your own server and model before you rely on an exact figure.

## Three numbers, three meanings

| Number | Where | What it is | Exact? |
| --- | --- | --- | --- |
| Usage of one call | `AgentEvent::ModelResponse { usage, .. }`, `StreamEvent::Usage` | `input_tokens`, `output_tokens` and `cached_tokens` the server counted for one call | Yes, when the server reports usage |
| Usage of a run or a conversation | `AgentResponse::usage`, `Context::usage` | The calls added up. This is what was **consumed**, so it grows with every call and includes the same history again each turn | Yes, as the sum of the above |
| The size of the next request | `ContextPolicy`, `ContextBudget` | An estimate from `TokenEstimator`, made before the call | No |

Do not use the second row as a context gauge. A conversation that fills a 32k window in ten
turns has consumed far more than 32k tokens, because every call sends the history again.

A server that reports no usage gets zero, not a guess. Nothing in tati estimates usage after
the fact. Streaming asks the server for usage by default (`stream_usage`); turn that off only
for a server that rejects the field.

## A context gauge

For one agent, the last model call tells you how full the context was:

```rust
let mut stream = agent.run_stream(task, context);
while let Some(event) = stream.next().await {
    if let AgentEvent::ModelResponse { usage, .. } = event {
        // What the server held for that call: the whole request plus the reply.
        let used = usage.input_tokens + usage.output_tokens;
        show_gauge(used, window); // window: the size the server really runs with
    }
}
```

`input_tokens` counts everything sent, including tokens the server served from its cache.
`cached_tokens` is a part of it, not an addition. On a repeated request Ollama reported 79
input tokens, 75 of them cached.

This is a close guide, not the exact size of the next request:

- **The next turn is larger than input plus output.** The new message and the chat template add
  tokens. Measured: a first turn of 79 + 40 tokens was followed by a second request of 131.
- **Thinking may not come back.** Tati sends earlier reasoning only for the turns after the
  latest user message (a model still working through its tools). A reply that was all thinking
  cost 300 output tokens; the next request was 91 tokens, against 377 for input plus output.
  After a thinking reply the gauge can read much too high.
- **Child agents have their own windows.** The events of one agent show that agent's calls.
  A delegated agent's tokens count toward the parent's usage, but not toward the parent's
  window.

So show the figure as "about", and compact well before the window is full. Leave room for the
next message and the reply, for example by acting at three quarters of the window.

## Estimates and exact counts

`ChatModel::count_tokens` says what a request costs and how sure that is. For `llama-server`,
`OpenAiCompatClient` asks the server and answers `Exact`. For other servers it answers
`Estimated`, multiplied by what the server's reported input tokens showed for earlier requests:
the ratio rises at once, falls slowly and is shared by the clones of one client.

The agent loop asks for a count only when a request is near the budget: the estimate, or the
input tokens the server reported for the agent's last reply, above four fifths of it. It counts
after the before-call hooks have allowed the request. An exact count over the window minus the
generation reserve fits the request again, first without recall and then with a lower budget, at
most twice, and the hooks see each smaller request. A count that fails changes nothing: the
request goes out, and overflow recovery stays behind it. An agent with model middleware only
estimates, because the model is not sent a request the middleware has not seen.

Before a call, tati otherwise only estimates. `CharTokenEstimator` guesses from the kinds of characters and
leans high on ordinary text. It can be low on text full of digits, hashes and ids, so keep a
generation reserve.

For an exact count before sending you need the server's tokenizer, and servers differ:

| Server | Count before sending | If the prompt does not fit |
| --- | --- | --- |
| Ollama | No endpoint (`/api/tokenize` answers 404) | **Can cut the prompt without an error** on `/v1` (below) |
| `llama-server` | Counts at `/v1/chat/completions/input_tokens`, which tati uses for exact counts | Should return an error, which tati's overflow recovery handles. Not measured here |

Implement `TokenEstimator` yourself if you have a tokenizer, and pass it with
`ContextPolicy::with_estimator`.

### Ollama's `/v1` can cut long prompts silently

What `/v1` does with a prompt longer than the window depends on the Ollama version, the model
and the shape of the prompt. The response says nothing when it was cut.

| Ollama | Prompt | Result |
| --- | --- | --- |
| 0.40.16 | 6,012 tokens, 2,048 window | Answered normally from 1,026 input tokens |
| 0.40.26 | One long message, Qwen3.5 4B | `ContextOverflow` |
| 0.40.26 | One long message, Qwen3.5 9B | Answered from about half the window |
| 0.40.26 | Many turns, 4B and 9B | Answered with older turns dropped |

The 0.40.26 rows were measured at windows of 4,096 and 8,192 tokens. Do not count on an error:
overflow recovery waits for one and may never get it.

`OllamaClient` avoids this: it sets the window itself and sends
`truncate: false`, so an oversized prompt is `ContextOverflow`. See
[the model client](../2-models/02-model-client.md#ollamas-own-api).

To stay safe on the compatible address:

- Give `ContextBudget` the window the server really uses. Ollama's `num_ctx` is set on the
  server or in a model file. The OpenAI-compatible endpoint tati talks to has no field for it.
- Keep the budget below that window. Then the trimming happens in tati, where you see a
  `ContextTrimmed` event, and not inside the server, where you do not.
- Watch `input_tokens` against the window. A count that stops growing while the conversation
  does is the sign of a cut.

I measured this through Ollama's native API. The `/v1` endpoint was not measured.

## Thinking tokens

`output_tokens` counts everything the model generated, thinking included. Ollama gives no
separate figure: a call that spent all 400 tokens on thinking reported `completion_tokens: 400`
and nothing else, and its native API reported only `eval_count: 400`. Hosted OpenAI-style APIs
report a reasoning count in a details field; tati's `Usage` has no field for it yet.

To show a thinking figure now, count the reasoning text of the assistant message
(`Message::Assistant { reasoning, .. }`) with a `TokenEstimator` and label it "estimated". The
rest of `output_tokens` is the answer and any tool calls. An exact thinking count needs a
tokenizer for that model.

## What is not built

- Summarising old turns when the context reaches a cutoff, so the user can keep going with the
  gist of what was dropped. Today `ContextPolicy` drops old turns from the request, and your
  application can build a summary itself. See the plan in
  `docs/roadmap/agent-gaps-plan.md` in the repository, step G6.
- A reasoning-token field in `Usage`.
- A "context used" figure from the library. Compute it as above.

## See also

- [Context budgeting](01-context-management.md): the budget, trimming and overflow recovery.
- [The agent loop](../4-agents/01-agent-loop.md): events, and token limits for a run.
- [Observability](../6-quality/04-observability.md): call timing and the `gen_ai.usage.*` span fields.
