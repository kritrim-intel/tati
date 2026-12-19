# Provider plan: OpenAI and Anthropic

Status: planned, not implemented. Tati targets Ollama and `llama-server` with Qwen3.5 today.
OpenAI and Anthropic are future targets. This records where each plugs in and what is missing.

## The two seams

- **`ChatModel`**: the provider interface. Any wire format can implement it. `Retry`, hooks,
  context budgeting and the agent loop work on `dyn ChatModel`.
- **`Dialect`**: for OpenAI-compatible servers only. It owns how `GenerationOptions` are
  spelled and which are refused. Callers can implement it outside tati.

Rules for every provider: neutral settings stay in `GenerationOptions`; a client maps them to
its own wire names; a setting it cannot send is `ModelError::InvalidRequest`, never dropped;
client defaults are merged in `wire_request` so hooks see what is sent; no new crates.

## OpenAI

Same client, new dialect.

- `sampling`: send `max_tokens` as `max_completion_tokens`. For a reasoning model, refuse
  `temperature`, `top_p` and the penalties. The dialect holds that per-model fact, since one
  client serves one model.
- `thinking`: `reasoning_effort`. Needs effort levels back in `Thinking` (`non_exhaustive`).
- The Responses API is a different wire format and is out of scope until needed.

## Anthropic

A new `AnthropicClient` implementing `ChatModel`, with its own wire module. Not a dialect.

- Top-level system prompt, tool use and results as content blocks, required `max_tokens` (the
  client needs a default), its own streaming events.
- `thinking` is an object; a token budget variant of `Thinking` may be needed.
- Provider-only settings (cache control) go in a typed options struct on that client.

## Gap to close first: reasoning replay

`Message::Assistant.reasoning` is plain text. Anthropic needs thinking blocks sent back with
their signature (or redacted data) in tool-use turns. Strands keeps this as opaque provider
data tagged with provider and model, and replays it only to the model that produced it.

Tati has the following foundation for an Anthropic client:

- An optional opaque field on the assistant message (provider, model, JSON data), with exact origin matching.
- A stream event that carries it into `StreamAccumulator`.
- Session snapshots retain the additive, serde-defaulted field.
- Context trimming still needs provider-specific validation: editing history before a thinking block can invalidate it.

Adding the field changes a public enum variant, so decide before the first public release
(M4.5).

## Verify when building

The provider behaviors above come from API knowledge and from reading Strands' adapters, not
from running tati against these services. Check each against current provider documentation,
add stub-server wire tests, and keep live tests opt-in behind environment variables.
