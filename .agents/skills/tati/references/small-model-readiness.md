# Small-model readiness

Read this when choosing a model or context size, or when measuring tool-calling and
structured-output reliability.

## Contents

- Target models and context windows
- Bounded integer schemas
- Sampling and thinking
- Known limits at 32k
- The evaluation harness

## Target models and context windows

Tati targets Qwen3.5 4B and 9B on Ollama or `llama-server`. `ContextBudget::default()`
uses a 32,768 window, 4,096 reply reserve and 256 template overhead. `ContextBudget::new`
accepts any window with a nonempty budget, including 4k and 8k; match the actual server
configuration and allow headroom for estimates, prompts and tools. The policy is opt-in.
The qualification guide covers the 32K baseline and matched 4K and 8K Ollama runs.

## Bounded integer schemas

`OutputConstraint::for_type` and `json_schema` add `minimum`/`maximum` to integer schemas whose
`format` is `uint8`..`uint64` or `int8`..`int64`. 64-bit types use their full range. Explicit
`minimum`/`maximum`, exclusive bounds, and `allOf`/`anyOf`/`oneOf`/`not` suppress inference. For a custom range use
`#[schemars(range(min = 1, max = 10))]`.

## Sampling and thinking

`GenerationOptions` has `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`,
`frequency_penalty`, `seed`, `max_tokens`, `stop` and `thinking: Option<Thinking>`; unset fields
are not sent. Set client-wide defaults with `OpenAiCompatBuilder::default_options`; a request's own set fields (`ChatRequest::with_options`) win. Agents have no sampling options.
`thinking: Option<Thinking>` (`Off`, `On`) is spelled by the client's `Dialect`: `OllamaDialect` uses
`reasoning_effort` (`none`/`medium`), `LlamaServerDialect` uses `chat_template_kwargs.enable_thinking` (plus `reasoning_effort: none` for `Off`),
`GenericDialect` sends nothing and refuses. There are no low/medium/high levels (Qwen3.5 ignores
them, measured on both backends) and no token budget. The presets set the dialect;
`builder.dialect(..)` overrides. An inexpressible mode is `ModelError::InvalidRequest` before
any call. `top_k` and `min_p` work
on llama-server only; `OllamaDialect` refuses them with `ModelError::InvalidRequest`. A set typed field owns its wire key: the same key in `extra` is
`ModelError::InvalidRequest`. No model-specific defaults are bundled.

## Known limits at 32k

Measured on Qwen3.5: a 32k near-limit request stays inside the window less the reserve on both
backends. Ollama's `/v1` can truncate an oversized
request without an error; `llama-server` returns `ContextOverflow`. With thinking on, 9B
often ends a turn with empty content and the answer in `reasoning`; use `Thinking::Off` for 9B.

## The evaluation harness

`cargo run --release --example small_model_eval` with `TATI_MODEL`, `TATI_EVAL_RUNS` (default 5),
`TATI_BACKEND`, `TATI_BASE_URL`, `TATI_EVAL_CONFIG`, `TATI_EVAL_SUITE`, `TATI_EVAL_SEEDS`, `TATI_EVAL_TASKS` (comma-separated task labels from the selected suite), `TATI_THINKING`, `TATI_EVAL_OUT`. It prints a
success-rate table for tasks (native tool call, two-tool sequence, bounded verdict, delegation)
across native/PromptJson and with/without `ToolRepairPolicy`, then each failure's class. Unset `TATI_MODEL` runs offline with `MockModel`. Run `ollama stop <model>`
when done. `TATI_EVAL_SUITE=challenge` selects multi-step arithmetic, delegation with
arithmetic, and using a fact at the beginning of a longer synthetic note. The default five runs are a preliminary
screen, not the qualification gate; inspect reported usage because the note is not an exact
near-limit probe. For the 9B delegation seeds previously associated with failures, use
`TATI_EVAL_SEEDS=0,1,2,3,6`; explicit seeds override the run count. Never run Ollama and
`llama-server` at the same time; run backend phases sequentially. Captured streaming
fixtures from both backends live in `tests/fixtures/streaming/` and are replayed by
`tests/streaming_fixtures.rs`.
