# Generation options: sampling and thinking

Read this when you set temperature, `top_k`, a token cap or thinking on a client or a request,
or when a request fails with `ModelError::InvalidRequest` before any call.

## Contents

- Where options live
- Fields
- Thinking
- Refusals

## Where options live

- Client-wide defaults: `OpenAiCompatClient::ollama_openai(model).default_options(GenerationOptions { .. })`.
- Per request: `ChatRequest::new(messages).with_options(GenerationOptions { .. })`. A field the
  request sets wins; the rest comes from the client. `stop` counts as set when non-empty.
- Agents have no sampling options of their own; set them on the client.
- `client.wire_request(&request)?` returns the request as it will be sent, defaults merged. Use
  it to check what a request carries.

```rust
use tati::model::{GenerationOptions, OpenAiCompatClient, Thinking};

let client = LlamaServerClient::builder("qwen3.5-4b")
    .default_options(GenerationOptions {
        temperature: Some(0.7),
        top_p: Some(0.8),
        top_k: Some(20),
        max_tokens: Some(1024),
        thinking: Some(Thinking::Off),
        ..Default::default()
    })
    .build()?;
```

## Fields

`temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `seed`,
`max_tokens`, `stop`, `thinking`. An unset field is not sent. No model-specific defaults are
bundled; choose values for your model.

## Thinking

`thinking: Some(Thinking::Off | Thinking::On)`; `None` leaves the server default. The client's
dialect spells it: Ollama sends `reasoning_effort`, `llama-server` sends
`chat_template_kwargs.enable_thinking` (and, for `Off`, also `reasoning_effort: none`), the
generic dialect refuses. There are no effort levels
and no token budget. Qwen3.5 9B with thinking on often ends a turn with empty content and the
answer in `reasoning`; use `Thinking::Off` for 9B.

## Refusals

- `top_k` and `min_p` work on `llama-server`; the Ollama dialect refuses them, because Ollama's
  compatible endpoint ignores them. Set them only when the backend is `llama-server` or the client
  is `OllamaClient`, which sends both.
- A mode the dialect cannot express is refused, not dropped silently.
- A typed field owns its wire key: the same key in `ChatRequest::with_extra` is refused.

Runnable: `examples/sampling_profile.rs` (profile on the client, thinking per request) and
`examples/client_config.rs` (every builder setting, `wire_request`, streaming).
