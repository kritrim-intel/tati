# Small-model qualification

## Matched 4K and 8K Ollama runs

Use the same Qwen3.5 4B and 9B model builds at 4,096 and 8,192 tokens. Pin thinking off, native
tool calls with two repair attempts, and a 1,024-token generation reserve. Run all four tasks
with seeds 0 to 19. Each task needs 18 passes, along with a passing near-limit check and a
recorded overflow outcome, for the configuration to qualify. Task runs and near-limit checks
use different prompts. The near-limit probe caps its own reply at 256 tokens.

Start Ollama with `OLLAMA_CONTEXT_LENGTH=4096`, `OLLAMA_NUM_PARALLEL=1`,
`OLLAMA_KV_CACHE_TYPE=q8_0` and `OLLAMA_FLASH_ATTENTION=1`. Run each model in turn, use a
fresh transcript file per model and window, and verify the loaded model's effective context
and processor placement with `ollama ps`. Restart the qualification server at 8192 for the
second window. Match `TATI_CTX` to that server setting.

```bash
mkdir -p qualification-runs
window=4096
model=qwen3.5:4b
ollama run "$model" ""  # preload the model
ollama ps                   # check the CONTEXT column before the run
TATI_CTX="$window" TATI_RESERVE=1024 TATI_MODEL="$model" TATI_BACKEND=ollama \
  TATI_THINKING=off TATI_EVAL_RUNS=20 TATI_EVAL_CONFIG='native, repair' \
  TATI_EVAL_OUT="qualification-runs/${model##*:}-$window.jsonl" \
  cargo run --release --example small_model_eval
ollama ps
TATI_CTX="$window" TATI_RESERVE=1024 TATI_LIVE_OLLAMA_MODEL="$model" \
  cargo test --test live_context live_ollama -- --nocapture --test-threads=1
```

For a dedicated server on a different port, set `TATI_BASE_URL` for the harness and
`TATI_LIVE_OLLAMA_URL` for the tests to its `/v1` URL. The harness appends JSONL with the
window, reserve, thinking setting, seed, finish reason, usage, time, and transcript.

Ollama 0.40.16 ran all four cells on a separate 100% CPU runner while the laptop GPU served
another workload. The first 4B/4K run recorded checkout `e50134a` with the qualification
harness changes in the working tree; the remaining cells used pinned checkout `b746d2f`.
Model IDs were `d8b0f5e9760c` (4B) and `6488c96fa5fa` (9B). All four cells qualified
under the gate above.

| Model | Window | Tool call | Two tools | Verdict | Delegation | Near limit | Overflow |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Qwen3.5 4B | 4096 | 20/20 | 20/20 | 20/20 | 20/20 | 2,980 / 3,072 input tokens | Accepted with 3,875 input tokens after truncation |
| Qwen3.5 9B | 4096 | 20/20 | 20/20 | 20/20 | 18/20 | 2,980 / 3,072 input tokens | Accepted with 3,875 input tokens after truncation |
| Qwen3.5 4B | 8192 | 20/20 | 20/20 | 20/20 | 20/20 | 7,124 / 7,168 input tokens | Accepted with 8,005 input tokens after truncation |
| Qwen3.5 9B | 8192 | 20/20 | 20/20 | 20/20 | 18/20 | 7,124 / 7,168 input tokens | Accepted with 8,005 input tokens after truncation |

Both 9B delegation failures were `missed specialist` at seeds 1 and 6 in each window.
Ollama accepted the intentionally oversized prompts, which were truncated; a successful
response does not mean the complete prompt fit. Raw transcripts stay on the benchmark machine.
For a faster preliminary screen, set `TATI_EVAL_RUNS=5`; this does not meet the 20-run gate.
See [issue #8](https://github.com/kritrim-intel/tati/issues/8).

## Captured streaming fixtures (issue #10)

Agents always stream, so the wire shapes both backends send are pinned by sanitized
captures in `tests/fixtures/streaming/` (synthetic prompts only, no local paths or secrets),
replayed offline by `tests/streaming_fixtures.rs`:

| Fixture | Backend | Shows |
|---|---|---|
| `ollama-tool-call.sse` | Ollama 0.40.16 | reasoning fragments, one tool-call chunk, `finish_reason: tool_calls`, usage in a later chunk |
| `ollama-two-tools.sse` | Ollama | first of two requested calls (`add(3,4)`) |
| `ollama-text.sse` | Ollama | `reasoning` deltas kept out of content, `stop`, late usage |
| `ollama-truncated.sse` | Ollama | `max_tokens: 4` ends `length` during reasoning, late usage |
| `llama-server-*.sse` | llama.cpp b12993 | same scenarios; `reasoning_content` deltas, tool arguments fragmented over several chunks |

Capture with `curl -N` against `/v1/chat/completions` with `stream: true`,
`stream_options.include_usage: true`, temperature 0 and seed 0 for reproducible captures
(the harness itself samples at temperature 1.0; see `profile()` in
`examples/small_model_eval.rs`); the truncated capture adds `max_tokens: 4`. The fixtures
prove accumulated shape only; interleaved multi-call fragments and cut-off arguments have
deterministic stub coverage in `tests/openai_client.rs`, and the agent dispatch rule —
a stream cut before its finish chunk executes no tool — is asserted end-to-end in
`tests/streaming_fixtures.rs` and `tests/agent.rs`. Reasoning never enters PromptJson or
verdict parsing: decoding reads content only (`tests/prompt_tools.rs`).

The two-tools checker measures requested order from history, not the execution log:
calls batched in one reply execute concurrently, so log order is a race. With the old
order-strict log check, correct batched PromptJson runs were misclassified.

Backend phases run sequentially, never Ollama and `llama-server` at the same time; they
contend for GPU memory. The unsloth llama.cpp dev build died mid-run twice during these
runs (2026-12-19); the pinned upstream build above completed them.

## Matched reruns after the token-estimate fix (issue #10)

Same gate as the historical 32K runs, with thinking fixed off in advance for every cell:
native tool calls, `ToolRepairPolicy::new(2)`, 32,768-token window, 4,096 reserve, seeds
0 to 19, on 2026-12-19 (RTX 4060 Laptop; Ollama 0.40.16 with
`OLLAMA_CONTEXT_LENGTH=32768`; llama.cpp b12993 `0570c9701` with `-c 32768 -np 1 --jinja
-ngl 99 --fit off --flash-attn on`, q8_0 KV cache; same model builds as the pins below).
The harness gained a `TATI_EVAL_TASKS` filter for focused cells, and the two-tools checker
now reads requested order from history (see above), so PromptJson and native cells are
measured by the same rule.

| Cell | Tool call | Two tools | Verdict | Delegation |
|---|---|---|---|---|
| 4B, Ollama | 20/20 | 19/20 | 20/20 | 20/20 |
| 4B, `llama-server` | 20/20 | 20/20 | 20/20 | 20/20 |
| 9B, Ollama (two tools only) | — | 20/20 | — | — |
| 9B, `llama-server` (two tools only) | — | 20/20 | — | — |

All cells meet the 18/20 gate. Near-limit probes rerun inside the budget on both backends
(Ollama 28,436 and `llama-server` 28,443 of 28,672 input tokens, via the opt-in
`tests/live_context.rs`). This closes the historical caveat that the 4B task matrix
predated the token-estimate fix.

The 9B two-tools gap is explained: with thinking on (the historical first table), 9B
often ended the final turn with the answer inside its thinking block and empty content.
With thinking off it matches 4B (20/20 on both backends here). The one native failure
(4B, Ollama, seed 1) called `add` twice, the second time with the multiply operands.

`PromptJson, repair` on 4B (tool call / two tools): Ollama 20/20 and 17/20; `llama-server`
20/20 and 19/20. PromptJson batches both calls into one envelope, so the model must
predict the multiply operands before seeing the `add` result; the remaining failures are
wrong predicted operands (and one run that called no tool), not parsing failures. Native
sequential turns see each result first. PromptJson remains a non-gating configuration.

Live structure checks added for the remaining M4.2 items, both backends, 3 runs each:
nested delegation (lead → manager → worker) reached the worker in 3/3 runs on Ollama and
`llama-server` (`tests/delegation.rs`), and a 100-token run limit stopped the run in 3/3
runs on both (`tests/limits.rs`); near-limit probes above cover budget-edge context.
Retained caveats: Ollama still truncates oversized requests silently (known backend
limit, documented in Context below), and the 9B quantization differs between backends, so
9B cells compare setups, not only servers.

## Historical 32K runs (M4.1)

## Gate

Set before the first run.

- Cells: Qwen3.5 4B and 9B, each on Ollama and on `llama-server`.
- Configuration under test: native tool calls with `ToolRepairPolicy::new(2)`.
- Tasks: tool call, two tools, verdict, delegation.
- 20 runs per task, seeds 0 to 19. A task passes with 18 or more.
- A cell qualifies when all four tasks pass, a near-limit request is answered within the
  window less the 4,096 reserve, and the overflow behavior is known.

Other configurations (no repair, `PromptJson`) are reported when run but do not gate.

## Result

**Both 4B cells qualify with thinking at the server default. Both 9B cells qualify only with
thinking off.** The task runs in the first table were made before the token-estimate fix
(`2a8b1ea`) and were not repeated; the near-limit check was re-run after it. The thinking-off
runs were added after the 9B failures, so the gate did not fix the thinking setting in advance.
Superseded by the matched reruns above, which fixed thinking off in advance and reran the
4B matrix after the fix.

| Cell | Tool call | Two tools | Verdict | Delegation | Near limit | Overflow |
|---|---|---|---|---|---|---|
| 4B, Ollama | 19 | 20 | 20 | 20 | pass | silent truncation |
| 9B, Ollama | 19 | **9** | 20 | 20 | pass | silent truncation |
| 4B, `llama-server` | 20 | 20 | 20 | 20 | pass | `ContextOverflow` |
| 9B, `llama-server` | 20 | 18 | 20 | **13** | pass | `ContextOverflow` |

## 9B with thinking off

Cause of the empty replies: Qwen3.5 starts each turn inside a thinking block. 9B sometimes writes
its final answer there and ends the turn without closing the block, so the server returns it as
reasoning and the content is empty. In 20 raw completions of the two-tools final turn, 8 had no
text after the block closed; one wrote a tool call inside the block, which can cause a repeated
call. It is the model's output, not a parsing fault, and it happens on both backends.

`GenerationOptions { thinking: Some(Thinking::Off), .. }` removes it. Same settings and seeds
0 to 19, `TATI_THINKING=off`:

| Cell | Tool call | Two tools | Verdict | Delegation |
|---|---|---|---|---|
| 9B, Ollama | 20 | 20 | 20 | 18 |
| 9B, `llama-server` | 20 | 19 | 20 | 19 |

Failures left: one wrong tool call (`llama-server`) and three delegation runs labelled
`missed specialist`, not inspected. The 4B cells were not re-run with thinking off.

## Get the models

Let `llama-server` fetch each model into llama.cpp's default cache; name no directory and set
no `LLAMA_CACHE`. Current builds (checked on `b12993`) use the Hugging Face cache,
`~/.cache/huggingface/hub`, shared with the Hugging Face tools; `LLAMA_CACHE` or `HF_HUB_CACHE`
override it. Older builds used `~/.cache/llama.cpp`.

Both models start with 32,768 tokens in one slot (`/props` shows `n_ctx` 32768 and one slot),
and a second start finds the file in the cache without downloading it again.

```bash
llama-server -hf ggml-org/Qwen3.5-4B-GGUF:Q4_K_M -c 32768 -np 1 --jinja
llama-server -hf unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL -c 32768 -np 1 --jinja
```

Run the models the way the pins below did, with these flags added:

```bash
llama-server -hf unsloth/Qwen3.5-9B-GGUF:UD-Q4_K_XL -c 32768 -np 1 --jinja \
  -ngl -1 --fit off --flash-attn on --no-context-shift --metrics \
  --cache-type-k q8_0 --cache-type-v q8_0
```

- `-ngl -1 --fit off` puts the whole model on the GPU and stops the fitter from shrinking it.
  This matters for the 9B on an 8 GB card: with the default fitter it generated 15.7 tokens/s;
  fully on the GPU it generated 40.3, and the 4B is unchanged.
- `--no-context-shift` fails a request that outgrows the 32,768 tokens (HTTP 400,
  `exceed_context_size_error`) instead of silently dropping the oldest tokens.
- `--cache-type-k q8_0 --cache-type-v q8_0` gave the same speed and 386 MiB less GPU memory for
  the 9B (7225 MiB against 7611 MiB), leaving about 960 MiB free.
- `--metrics` serves Prometheus counters at `/metrics`.

| Model | Repository | Quantization |
|---|---|---|
| Qwen3.5 4B | `ggml-org/Qwen3.5-4B-GGUF` | `Q4_K_M` |
| Qwen3.5 9B | `unsloth/Qwen3.5-9B-GGUF` | `UD-Q4_K_XL` |

The quantizations differ (the unsloth 9B is a dynamic quant), as the next section notes. The
file `-hf` fetches for the 4B has the SHA-256 pinned below.

## Pins

- GPU: RTX 4060 Laptop, 8188 MiB, driver 595.112.07. Every model ran fully on the GPU.
- Ollama 0.40.16 with `OLLAMA_CONTEXT_LENGTH=32768`, `OLLAMA_KV_CACHE_TYPE=q8_0`,
  `OLLAMA_FLASH_ATTENTION=1`. Models `qwen3.5:4b` (`d8b0f5e9760c`, Q4_K_M, 3.8 GB) and
  `qwen3.5:9b` (`6488c96fa5fa`, Q4_K_M, 6.1 GB).
- llama.cpp `b12993-0570c9701`, started with:

  ```bash
  llama-server -m "$GGUF" --alias qwen3.5-4b -c 32768 -np 1 --jinja -ngl 99 --fit off \
    --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --host 127.0.0.1 --port 8080
  ```

  `/props` reported one slot of 32,768 tokens for both models.

| Model file | SHA-256 | Chat template SHA-256 (first 16) | GPU memory |
|---|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` | `217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14` | `a4aee8afcf2e0711` | 3839 MiB |
| `Qwen3.5-9B-UD-Q4_K_XL.gguf` (unsloth) | `6f5d30666c2d8ae16a306e616d95341dcf3cc46810df84d7e6f5a7d1e4c1b293` | `7f0e529032c25183` | 6095 MiB |

The 9B quantization and template differ between the backends, so the two 9B cells compare two
setups, not two servers.

Sampling: temperature 1.0, top-p 0.95, top-k 20 (ignored by Ollama, whose model default is also
20), presence penalty 1.5, `max_tokens` 4096, seed = run index, thinking at the server default
(on).

## Task failures

- **9B, Ollama, two tools (11 of 20 failed).** Seven runs repeated a call that had already
  succeeded, three ended with an empty reply and one hit the iteration limit.
- **9B, `llama-server`, two tools (2 failed).** Both ended with an empty reply.
- **9B, `llama-server`, delegation (7 failed).** In six, a specialist returned no text. In one, a
  specialist hit its iteration limit; the lead still answered correctly. The harness labels
  all seven `missed specialist`.
- **Tool call, Ollama (one run each on 4B and 9B).** The model called `add` twice.

In all five empty two-tools replies, `content` was empty and the correct answer was in
`reasoning`. Tati reports such a run as a normal end of turn, and `DelegateTool` returns
`(agent ... returned no text)` as a successful result. Specialist transcripts are not recorded,
so whether the empty specialist replies have the same cause is not verified.

## Context

`tests/live_context.rs` sends far more history than fits.

- **Near limit** (default `ContextPolicy`, one tool, 4,096 reserve; budget 28,672). First run,
  with the old character-based estimate: `llama-server` counted 29,923 input tokens and Ollama
  32,580, both over budget. Ollama's higher number is the oversized request it then truncated
  to the window. After the estimate fix, `llama-server` counted 28,443 and Ollama 28,436 for
  both models, inside the budget.
- **Overflow** (no policy): `llama-server` rejects the request (177,518 tokens) and tati
  returns `ModelError::ContextOverflow`. Ollama answers normally with about 32.6k input tokens,
  so it truncates silently and tati's overflow recovery cannot trigger.

## Opt-in live tests

On `llama-server`, 4B passed every live test except near limit. 9B also failed
`live_llama_server_constrained_output`: with no `max_tokens` and thinking on, the reply was
truncated after about 14 minutes. Delegation passed 3 of 3 for both.

On Ollama, 4B and 9B passed every live test except near limit. In the delegation test 4B
reached both specialists in 3 of 3 runs and 9B in 2 of 3; both gave the correct answer in 3 of 3.

## Reproduce

```bash
TATI_BACKEND=llama-server TATI_MODEL=qwen3.5-4b TATI_EVAL_RUNS=20 \
  TATI_EVAL_CONFIG="native, repair" TATI_EVAL_OUT=qualification-runs/4b.jsonl \
  cargo run --release --example small_model_eval
TATI_LIVE_LLAMA_SERVER_MODEL=qwen3.5-4b TATI_CTX=32768 TATI_LIVE_RUNS=3 \
  cargo test --no-fail-fast live_ -- --nocapture --test-threads=1
```

For Ollama use `TATI_BACKEND=ollama`, `TATI_MODEL=qwen3.5:4b` and
`TATI_LIVE_OLLAMA_MODEL=qwen3.5:4b`. Live context checks opt in via the model environment
variable and default to 32,768 tokens with a 4,096-token reserve. Transcripts contain only the synthetic task data; `qualification-runs/` is not
committed.
