# Small-model readiness

Tati targets small local models: **Qwen3.5 4B and 9B**, served by Ollama or `llama-server`,
which will be fine-tuned later. This page lists the rules that follow from that choice and
the harness that measures them.

## Choosing a context window

The optional default context policy uses a 32,768-token window, a 4,096-token reply reserve
and 256 tokens of template overhead. A smaller or larger window can be configured explicitly:

```rust
let policy = ContextPolicy::new(ContextBudget::new(8_192, 1_024)
    .with_protocol_overhead(256));
let agent = Agent::builder("helper", model)
    .instructions("..")
    .context_policy(policy)
    .build()?;
```

Match the effective server window, for example Ollama's `num_ctx` or llama-server's
`--ctx-size`. Tati does not configure the server. Smaller windows leave less room for tool
schemas, prompts and history; token estimates are approximate. A protected payload that does
not fit fails before the model call. The qualification guide covers the 32K baseline and
matched 4K and 8K Ollama runs. Measure your workload and hardware separately. Without a
context policy, Tati sends the whole history and does not automatically fit it to the server
window.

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
let client = LlamaServerClient::builder("qwen3.5-4b")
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
| `OllamaDialect` (`OpenAiCompatClient::ollama_openai`) | `reasoning_effort` `none` / `medium` |
| `LlamaServerDialect` (`LlamaServerClient`) | `chat_template_kwargs.enable_thinking`; for `Off` also `reasoning_effort` `none` |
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
- Set `TATI_EVAL_SUITE=challenge` for three harder cases: a three-step arithmetic chain,
  delegation followed by arithmetic, and using a fact at the beginning of a long synthetic
  note before an arithmetic tool call. Their checks require the calls and final answer, not just a plausible
  answer. The note scales with the available input budget, but tokenizer estimates differ;
  inspect recorded usage and do not treat it as an exact near-limit test.
- Five runs are a preliminary screen, not the 20-seed qualification gate. Set
  `TATI_EVAL_SEEDS=0,1,2,3,6` to include the previously problematic 9B delegation seeds;
  explicit seeds override `TATI_EVAL_RUNS`.
- Configurations: native tool calls and `ToolCallMode::PromptJson`, each with and without
  `ToolRepairPolicy`.
- Environment: `TATI_MODEL`, `TATI_EVAL_RUNS` (default 5), `TATI_BACKEND`, `TATI_BASE_URL`,
  `TATI_EVAL_CONFIG` (run one configuration, e.g. `"native, repair"`), `TATI_EVAL_SUITE`,
  `TATI_EVAL_SEEDS`, `TATI_THINKING`
  (`on`/`off`) and `TATI_EVAL_OUT` (append one JSON line per run, with the transcript).
- Live runs share one sampling profile and use explicit seeds, or the run index by default. Each failure is
  listed with its class.
- The gate and the measured results are in [the small-model qualification](03-qualification.md).
- A transport failure or timeout counts as a failed run.
- Unload the model afterwards with `ollama stop <model>`.

### Preliminary challenge screen

On 19 December 2026, Ollama 0.40.16 ran the challenge suite on a GeForce RTX 4060
Laptop GPU (8 GiB). Both Qwen3.5 4B (`d8b0f5e9760c`) and 9B (`6488c96fa5fa`)
reported 100% GPU at both 4,096 and 8,192 effective context tokens. Native tools, two
repair attempts, thinking off, a 1,024-token generation reserve, and seeds 0, 1, 2, 3,
and 6 were used. This targeted sample intentionally includes two seeds that failed
9B delegation previously; it is not an unbiased reliability estimate or qualification.

| Model | Context | Three-step arithmetic | Delegation and arithmetic | Long-note fact use |
| --- | ---: | ---: | ---: | ---: |
| 4B | 4096 | 5/5 | 5/5 | 5/5 |
| 9B | 4096 | 5/5 | 3/5 | 5/5 |
| 4B | 8192 | 5/5 | 5/5 | 4/5 |
| 9B | 8192 | 5/5 | 3/5 | 5/5 |

9B received incorrect specialist facts at seeds 1 and 6 in both windows. At seed 1,
the returned price was 100 instead of 19; at seed 6, the returned stock code was 3452
instead of KX-7731. The 4B 8K long-note failure returned the correct answer without the
required tool call. All three-step trials passed before a subsequent scoring fix made
swapped operands acceptable. A later check also requires both distinct specialists to be
called; every recorded delegation trial requested both roles. A later check also separates
missing delegation from an incorrect specialist fact and enforces the final arithmetic after
delegation. Raw records label the four 9B failures `missed specialist`; the more precise
current label is `wrong specialist fact`. These changes did not alter pass counts. The
screen used the development checkout before these fixes; local records include the benchmark
binary and source hashes. Raw synthetic transcripts and recorded
processor placement remain on the benchmark machine. Token counts are aggregated over model calls, not a measure of a
single prompt's occupancy. These long-note cases do not test near-limit truncation.

To reproduce, start an Ollama server with the chosen effective context, one parallel slot,
`OLLAMA_KV_CACHE_TYPE=q8_0` and `OLLAMA_FLASH_ATTENTION=1`. The measured run used a
dedicated server on port 11435; verify placement with `ollama ps` and use a separate
output file for each model and window:

```bash
TATI_MODEL=qwen3.5:9b TATI_BACKEND=ollama TATI_CTX=4096 TATI_RESERVE=1024 \
  TATI_BASE_URL=http://127.0.0.1:11435/v1 TATI_THINKING=off \
  TATI_EVAL_SUITE=challenge TATI_EVAL_SEEDS=0,1,2,3,6 \
  TATI_EVAL_CONFIG='native, repair' TATI_EVAL_OUT=challenge-9b-4096.jsonl \
  cargo run --release --example small_model_eval
```

Set `TATI_BASE_URL` when using a dedicated server, and use the same seed list for each
comparison. Restart or reconfigure the server before switching windows, and verify its
effective context rather than relying on `TATI_CTX` alone.

Related: [context management](../3-context/01-context-management.md),
[constrained output](../2-models/04-constrained-output.md), [prompt tools](../2-models/05-prompt-tool-protocol.md),
[tool-call repair](../4-agents/02-tool-call-repair.md).
