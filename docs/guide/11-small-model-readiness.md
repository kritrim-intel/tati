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

## The evaluation harness

`examples/small_model_eval.rs` runs a fixed set of tasks N times per configuration and prints
a success-rate table. It is the baseline to beat after fine-tuning.

```bash
OLLAMA_CONTEXT_LENGTH=32768 ollama serve   # if not already running
TATI_MODEL=qwen3.5:9b TATI_EVAL_RUNS=5 cargo run --release --example small_model_eval
cargo run --example small_model_eval       # offline, scripted MockModels
```

- Tasks: one native `add` call, a two-tool sequence (`add` then `multiply`), and a structured
  verdict with an integer bounded to 1..=10.
- Configurations: native tool calls and `ToolCallMode::PromptJson`, each with and without
  `ToolRepairPolicy`.
- Environment: `TATI_MODEL`, `TATI_EVAL_RUNS` (default 5), `TATI_BACKEND`, `TATI_BASE_URL`.
- A transport failure or timeout counts as a failed run.
- Unload the model afterwards with `ollama stop <model>`.

Related: [context management](10-context-management.md),
[constrained output](07-constrained-output.md), [prompt tools](08-prompt-tool-protocol.md),
[tool-call repair](09-tool-call-repair.md).
