# Small-model readiness

Tati targets small local models: **Qwen3.5 4B and 9B**, served by Ollama or `llama-server`,
which will be fine-tuned later. This page lists the rules that follow from that choice and
the harness that measures them.

## The 32k context floor

`ContextBudget` has a minimum and default window of 32,768 tokens
(`ContextBudget::MIN_CONTEXT_WINDOW`). Tool schemas, history and a reply do not fit a small
window reliably.

```rust
let agent = Agent::builder("helper", model)
    .instructions("..")
    .context_policy(ContextPolicy::default()) // 32,768 window, 4,096 reserve
    .build()?;
```

The context policy is opt-in: an agent built without `.context_policy(..)` sends its whole
history and the floor does not apply to it. The 32k floor binds agents that configure a
policy, and `.context_policy(ContextPolicy::default())` is the recommended small-model setup.

`ContextBudget::new(4_096, 512)` still constructs, but `build()` returns
`AgentBuildError::ContextWindowTooSmall { window, minimum }`. The explicit opt-out is
`ContextBudget::below_floor(window, reserve)`; use it in tests that need a tiny window, not
for a real model.

The budget describes the window the server really runs with. Ollama's default is smaller:
start it with `OLLAMA_CONTEXT_LENGTH=32768`, and `llama-server` with `--ctx-size 32768`.

## Bounded integers in output schemas

A constrained decoder can run on forever inside an unbounded integer. `OutputConstraint`
derives `minimum`/`maximum` from the schemars `format` of sized integer types (`uint8`,
`uint16`, `uint32`, `uint64`, `int8`..`int64`), so a `u32` field cannot exceed 4,294,967,295.
`u64` and `i64` get their full range, which `serde_json` numbers carry exactly. Nothing is
inferred when the schema also uses `allOf`, `anyOf`, `oneOf` or `not`, since the author may
bound the value there. Bounds you declare yourself are never overridden; for a tighter range
use `#[schemars(range(min = 1, max = 10))]`.

## Sampling and thinking

Qwen3.5 recommends specific sampling values and thinks by default. `GenerationOptions` carries
them as typed fields: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`,
`frequency_penalty`, `seed` and `thinking`. Unset fields are not sent.

```rust
let client = OpenAiCompatClient::llama_server("qwen3.5-4b")
    .default_options(GenerationOptions {
        temperature: Some(0.7),
        top_p: Some(0.8),
        top_k: Some(20),
        presence_penalty: Some(1.5),
        thinking: Some(Thinking::Off),
        ..Default::default()
    })
    .build()?;
let agent = Agent::builder("assistant", client).instructions("...").build()?;
```

Set them on the client, as agentbyte and Strands do; a field on a request's own options
overrides the client's. `thinking` is a `Thinking`: `Off` or `On`. Providers spell it differently, so the client has a
`Dialect` (a trait), set by the preset:

| Dialect | `Off` / `On` |
|---|---|
| `OllamaDialect` (`OpenAiCompatClient::ollama`) | `reasoning_effort` `none` / `medium` |
| `LlamaServerDialect` (`llama_server`) | `chat_template_kwargs.enable_thinking` |
| `GenericDialect` (`builder`) | refused |

There are no `low`/`medium`/`high` levels and no token budget: on Qwen3.5 4B (same prompt,
temperature 0, 3 runs) all three levels gave identical reasoning on both Ollama and
llama-server, and a budget exists only on llama-server and depends on the model's template.
`Off` removed reasoning on both. A mode the dialect cannot express fails with
`ModelError::InvalidRequest` before any network call. Set the dialect with
`builder.dialect(..)`. `top_k` and `min_p` are
honored by llama-server. Ollama's OpenAI-compatible endpoint ignores them, so `OllamaDialect`
refuses them with `ModelError::InvalidRequest`. Tati does not
bundle model-specific values: pick them for your model. A typed field owns its wire key while
set, so the same key in `extra` is rejected. Runnable: `examples/sampling_profile.rs`.

## The evaluation harness

`examples/small_model_eval.rs` runs a fixed set of tasks N times per configuration and prints
a success-rate table. It is the baseline to beat after fine-tuning.

```bash
OLLAMA_CONTEXT_LENGTH=32768 ollama serve   # if not already running
TATI_MODEL=qwen3.5:9b TATI_EVAL_RUNS=5 cargo run --release --example small_model_eval
cargo run --example small_model_eval       # offline, scripted MockModels
```

- Tasks: one native `add` call, a two-tool sequence (`add` then `multiply`), a structured
  verdict with an integer bounded to 1..=10, and a delegation to two specialists.
- Configurations: native tool calls and `ToolCallMode::PromptJson`, each with and without
  `ToolRepairPolicy`.
- Environment: `TATI_MODEL`, `TATI_EVAL_RUNS` (default 5), `TATI_BACKEND`, `TATI_BASE_URL`,
  `TATI_EVAL_CONFIG` (run one configuration, e.g. `"native, repair"`), `TATI_THINKING`
  (`on`/`off`) and `TATI_EVAL_OUT` (append one JSON line per run, with the transcript).
- Live runs share one sampling profile and use the run index as the seed. Each failure is
  listed with its class.
- The gate and the measured results are in [the 32k qualification](03-qualification.md).
- A transport failure or timeout counts as a failed run.
- Unload the model afterwards with `ollama stop <model>`.

Related: [context management](../3-context/01-context-management.md),
[constrained output](../2-models/04-constrained-output.md), [prompt tools](../2-models/05-prompt-tool-protocol.md),
[tool-call repair](../4-agents/02-tool-call-repair.md).
