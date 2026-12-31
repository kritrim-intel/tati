# Qualification: is a model fit for an agent

Read this when choosing a local model or backend, deciding thinking on or off, or reproducing
the small-model results. Pair it with [small-model-readiness.md](small-model-readiness.md).

## What qualified

Historical 32K gate: native tool calls with `ToolRepairPolicy::new(2)`, a 32k window, four tasks (tool call,
two tools, bounded verdict, delegation), 20 runs each with seeds 0 to 19, a pass at 18 or more.
A cell also needs a near-limit request answered inside the window less the 4,096 reserve.

- Qwen3.5 4B qualifies on Ollama and on `llama-server` with thinking at the server default.
- Qwen3.5 9B qualifies on both only with `Thinking::Off`: with thinking on it sometimes writes its
  answer inside an unclosed thinking block, leaving empty content.
- `examples/summary_case.rs` qualifies a structured background summary in eight languages.
  4B on `llama-server` often answers Bengali and Chinese in English; check the language.
- Overflow: Ollama's `/v1` can truncate an oversized request silently (0.40.16 and 0.40.26); `llama-server` returns
  `ContextOverflow`. Start `llama-server` with `--no-context-shift` so an oversized request
  fails instead of dropping the oldest tokens.

Matched reruns after the token-estimate fix (issue #10, thinking off fixed in advance,
seeds 0–19): 4B full matrix 20/19/20/20 on Ollama and 20/20 everywhere on `llama-server`;
9B two-tools 20/20 on both. PromptJson+repair two-tools is weaker (17–19/20 on 4B) because
batched calls force the model to predict intermediate operands. Sanitized SSE fixtures from
both backends are in `tests/fixtures/streaming/` (replay: `tests/streaming_fixtures.rs`);
nested delegation and token-budget exhaustion are covered by opt-in live tests in
`tests/delegation.rs` and `tests/limits.rs`. Run Ollama and `llama-server` phases
sequentially, never together, and use the upstream llama.cpp build
(`~/llama.cpp/build/bin/llama-server`), not the unsloth dev build.

## Matched 4K and 8K Ollama runs

Both Qwen3.5 4B and 9B qualified at 4K and 8K on a CPU runner with a 1,024-token
reserve. The first run used the working tree; the remaining runs used a pinned checkout. Each task
passed 20/20 except 9B delegation, which passed 18/20 at both windows. Ollama accepted
the oversized prompts after truncation. For a preliminary screen, set `TATI_EVAL_RUNS=5`;
a screen is not the 20-run qualification gate. See the qualification guide for pins,
settings, measured context probes and reproduction commands.

## Run the harness

`TATI_MODEL=<model> cargo run --release --example small_model_eval`, with `TATI_BACKEND`,
`TATI_BASE_URL`, `TATI_EVAL_RUNS`, `TATI_THINKING` (`off`). For matched 4K and 8K Ollama
runs set `TATI_CTX` to the server window, verify it with `ollama ps`, and set
`TATI_RESERVE=1024`. Use `TATI_EVAL_OUT` to record per-run settings and outcomes. Without `TATI_MODEL` it runs offline
on `MockModel`. Run `ollama stop <model>` afterwards.

## Start llama-server for 32k

```bash
llama-server -hf ggml-org/Qwen3.5-4B-GGUF:Q4_K_M -c 32768 -np 1 --jinja \
  -ngl -1 --fit off --flash-attn on --no-context-shift
```

Results are pinned to one machine and build; the full numbers and pins live in the repository's
qualification guide page.
