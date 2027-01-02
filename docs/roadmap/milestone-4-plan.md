# Milestone 4 plan: qualified and shippable

For current priorities and open tracking issues, see [roadmap status](status.md).

Status: proposed, revised after a read-only Codex review. Milestone 3 (hooks, sessions, memory,
`as_tool`, delegation, workflow) is on `main`. Tati now captures evaluation trajectories;
reward export remains in the consuming application.

## Goal

Prove tati on both backends and both target models, add the missing generation and thinking
controls, close the two designed-but-unbuilt parts (config, approval), and make the repository
ready to open-source.

## Tickets

Order: M4.0 first. M4.1 and M4.2 run together and gate sign-off. M4.3 stays off the
qualification critical path. M4.4 splits in two. M4.5 last.

### M4.0 MSRV fix (done)

`rust-version` said 1.85 but the code uses let chains, stable from 1.88. Raised to 1.88 in
`Cargo.toml` and `AGENTS.md`. Remaining: test the resolved dependencies on 1.88 in CI.

### M4.1 Reproducible 32k qualification

- Four cells: Qwen3.5 4B and 9B on Ollama and llama-server. Each passes tool call, two tools,
  verdict and delegation. Opt-in delegation live tests exist for both backends.
- Pin backend build, model file and quantization, the llama-server chat template, `--jinja`,
  slot count (`-np 1`) and context. Verify effective per-slot context from `/props`.
- Measure a near-limit request including tool schemas and output reserve. Test overflow
  separately. The context test skips without `TATI_CTX`; make it part of the documented run.
- Predefine pass thresholds, record seeds, failure classes and redacted transcripts. The eval
  harness collapses errors to `false`; keep the error class.
- Status: measured. All four cells meet the gate: 4B at the server's thinking default, 9B only
  with `Thinking::Off` (it otherwise ends turns with the answer inside its thinking block), see
  [../guide/6-quality/03-qualification.md](../guide/6-quality/03-qualification.md). The 4B
  matrix was rerun after the token-estimate fix under issue #10 (thinking off fixed in
  advance; all tasks at or over the gate on both backends), closing that caveat. Open:
  Ollama truncates oversized requests silently (documented backend limit).

### M4.2 Sampling, thinking and streamed tool calls

- `ModelCapabilities` is only a caller-declared response-format gate. Add generation and
  backend profiles: temperature, top-p, top-k, min-p, penalties, seed, thinking on or off.
  Verify each is honored on both backends and expose them through the agent path.
- Status: typed `top_k`, `min_p`, penalties and `thinking` are in `GenerationOptions` and
  verified on the wire, and live on Qwen3.5 4B (Ollama and llama-server: thinking off returns no
  reasoning). Done under issue #10: sanitized SSE fixtures captured from both backends
  (`tests/fixtures/streaming/`, replayed by `tests/streaming_fixtures.rs`) with no-dispatch
  asserted for streams cut before the finish chunk; reasoning kept out of PromptJson and
  verdict parsing; matched 20-run comparisons (9B two-tools gap was the thinking-on empty
  replies — 20/20 with thinking off on both backends; PromptJson+repair two-tools weakness
  is batched operand prediction, 17–19/20); nested delegation and token-budget exhaustion
  verified live on both backends (3/3 each). Inline thinking text is forwarded as answer
  text only when a backend sends it as content; reasoning deltas stay in `reasoning`.
- Inline thinking text is forwarded as answer text. Keep reasoning out of PromptJson and verdict
  parsing.
- Agents always use `chat_stream`. Capture sanitized SSE fixtures from both backends: interleaved
  calls, late metadata, fragmented arguments, truncation, finish markers, optional usage.
  Assert stable call and result pairing and no dispatch from incomplete streams.
- Find why 9B is worse than 4B on two tools (2/5 to 4/5) and why 4B PromptJson plus repair is
  3/5, using matched runs of 20 per cell. Add nested delegation and budget exhaustion on a real
  model.

### M4.3 Config

- `config.rs`: a serde file and environment layer over the existing builders, with explicit
  precedence, injected clients and tools, secrets from the environment only. `build()` validates
  up front. `serde_json` only unless another crate is approved.

### M4.4 Tool approval (done)

Built as parity ticket P6 (issue #34), covering both halves below. See
[approval and interrupts](../guide/4-agents/04-interrupts.md).

Split in two.

- **4.4a Root pause and resume.** The executor already denies `Approval::Always` calls with a
  paired error. Specify a versioned continuation record stored outside message history: batch
  dispatch boundary, hook precedence on resume, decisions bound to a call, rejection of stale or
  duplicate decisions, crash behavior around side effects. Tests: mixed batches, rejection,
  restart without redispatching completed siblings.
- **4.4b Run-tree approval.** `AgentTool` drains child events into a `ToolOutput`, so a pause
  event alone is swallowed. Add typed child-to-root propagation and persist child continuations,
  parent call ids, remaining budgets and completed sibling results. Strands snapshots interrupted
  subagents the same way. Test nested restart and cancellation.

### M4.5 Open-source readiness

- Verify from the packaged crate, not the working tree: `cargo package`, model-free CI, doctests
  from a fresh checkout.
- Scrub local paths, agentbyte and private project references (`AGENTS.md` mentions a sibling Strands
  checkout). Replace the private remote with the public one.
- Add public repository metadata, a CHANGELOG, Strands Apache-2.0 notice if material was copied,
  and check MIT ownership and provenance.
- Decide what history is published (squash to a clean root or keep).

OpenAI and Anthropic are planned, not part of this milestone: see
[providers-plan.md](providers-plan.md). Its reasoning-replay decision is due before M4.5.

## Out of scope

Reward export (host application), training, graphs and checkpoints in workflow, vector
stores, cloud telemetry.

## Risks

- 32k context for 9B may not fit GPU memory on the laptop GPU; this machine's NVML driver is
  currently mismatched, so GPU use needs a check.
- 9B results may need a model-specific profile (M4.2).
