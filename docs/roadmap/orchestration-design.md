# Layer plan, review and handoff onto TaTi

> **Superseded (2026-12-22).** This is research against 0.2.0 (`28e6134`). Handoff, planning,
> fan-out, synthesis and review shipped in 0.3.0 behind the `orchestration` feature, so the
> "absent" and "unproven" statements below are out of date. See
> [design](../design.md#orchestration-design-13) and `src/orchestration/`.

**Date:** 2026-12-20. **Subject:** TaTi (তাঁতি) `main` at `28e61342691d342916c0fdde21855963a04fc43c`, crate 0.2.0. **Scope:** this report replaces the earlier "TaTi orchestration module design" report. It keeps that report's recommendation, matrices, adoption map and tickets, revises them where the second round of research changed something, and adds three sections on the patterns the owner asked about: plan then parallel sub-agents then synthesizer (section 4), reviewer and evaluator agents (section 5), and message history plus the final responder (section 6). **Status:** research and design only. The API sketches are signatures, not implementations. The tickets are DRAFTS for owner review. No dependency change is proposed and no existing ticket is modified.

**Tag legend used throughout.** [S] verified in source and in a named test (TaTi tests were run; comparator tests were read, not run). [C] verified in source only, no test. [D] documented guarantee (docs or release notes). [E] example or sample code only, not an API guarantee. [I] my inference. [—] looked for and not found. A [—] marks a gap in my reading, not proof of absence.

**Citation style.** TaTi: `file:line` or `file` + symbol, relative to `https://github.com/kritrim-intel/tati/blob/28e61342691d342916c0fdde21855963a04fc43c/`. Kritrim OS: `KO:path`. AgentByte and Strands Rust are local checkouts with no web URLs, cited as `agentbyte:path` and `strands:path`. External sources are linked inline and listed in section 13.

---

## Executive summary

**The recommendation stands: build TaTi orchestration as a thin, opt-in layer on the existing workflow executor, not as a second executor.** The three new patterns fit that layer without changing it. TaTi already ships the hard parts: checkpointed workflows with at-least-once nodes and a stable `{run}/{node}` idempotency key, durable agent runs that turn an uncertain tool call into `RecoveryRequired`, a serialisable `Pause`, cooperative cancellation that reaches children, and a shared turn/token budget. It lacks typed handoff, a typed planner, plan identity that survives restart, plan-level limits, and now, explicitly, a bounded map, an in-run review loop, a way to transfer history between agents with different tools, and a policy for who answers the user. Issue #13 is a one-line backlog title, so none of this is specified in the repo.

**The core mechanism is unchanged and still unproven.** A plan version, a handoff hop, a map item and a review round each run as a *derived resumable run* in the existing `CheckpointStore` (`{run}.p1`, `{run}.h2`, `{run}.{node}.g1`), driven by a workflow `Step`. The plan is embedded in the derived run's checkpoint `input`, so `Checkpoint::verify` already refuses a resume after the plan changed. There is no new store, no new persisted format, no `Pause` change and no change to default behaviour. One narrow spike (ticket T2) must prove this before anything is built on it.

**Pattern (a), plan then parallel then synthesize: build a bounded *sequential* map with per-item checkpoints, not parallelism.** On one shared GPU, concurrent calls queue, so fan-out saves no wall time. What it buys is context isolation: each worker sees one item in a small window, and the synthesizer sees compact results. Anthropic's multi-agent research system spent about **15x the tokens of a chat** for its gains ([Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)). A 180-configuration study found every multi-agent variant **degraded sequential planning tasks by roughly 39-70%** ([arXiv 2512.08296](https://arxiv.org/html/2512.08296v2)). So TaTi should offer a `map` node (concurrency 1 by default, `max_items`, per-item timeout, checkpoint key `{run}/{node}/{item_id}`), three join policies (`AllOrFail` default, `Quorum`, `BestEffort` with a failure list), a plan shape of `Plan { stages, synthesize }` with no model-written DAG in v1, and a synthesizer that receives an envelope of id, status, summary and failures, never full transcripts. One finding is new and source-only: durable `AgentStep` children inside a parallel group *already* return their saved answers when the group re-runs.

**Pattern (b), reviewers: ship a `Review` combinator step with a deterministic reviewer by default and a model reviewer off by default.** The verdict is `Accept`, `Revise { feedback }` or `Reject { reason }`. A deterministic reviewer is the default, a model reviewer is opt-in, and a human reviewer uses the existing `Pause`. The defaults are `max_rounds` 2, an explicit exhaustion policy, stall detection, and a reviewer failure that fails closed. The evidence against small-model self-critique is strong. Without an external signal, self-correction lowered Llama-2's GSM8K score from **62.0 to 36.5** after two rounds ([Huang et al.](https://arxiv.org/html/2310.01798v2)). A Gemma-7B self-verifier added **+0.4 points** where a GPT-4 verifier added +6.2 ([arXiv 2404.17140](https://arxiv.org/html/2404.17140v2)). The model reviewer turns on in a preset only after a measured gate. The gate thresholds in section 5 are proposals that need owner confirmation.

**Pattern (c), history and final answer: each of the owner's two claims holds only in part.** AgentByte's shared log does keep complete call/result pairs, and code enforces that. But its *default* handoff flattens history into one text transcript, which loses tool names and arguments. No API source found rejects a correctly paired full cycle. What gets rejected is a half cycle (orphan result or dangling call), a reasoning item sent to a different model, or, on Anthropic, tool blocks in a request that declares no tools. Ollama and llama.cpp check message shape, not tool identity, so their failure is silent quality loss rather than an HTTP 400. TaTi already strips half cycles and reasoning in `clean()`. It should add a `ToolExchanges { Keep, AsNotes, Drop }` setting beside `HistoryInheritance`, an opt-in `Summary` setting, an automatic `Keep -> AsNotes` downgrade when the receiver lacks the tools, and a `FinalResponder { LastAgent (default), Forward { from }, Synthesize }`. LangGraph measured that letting a supervisor paraphrase a worker was the main loss in its benchmark. Forwarding the worker's message verbatim gave a **nearly 50% improvement** ([LangChain](https://www.langchain.com/blog/benchmarking-multi-agent-architectures)).

**Kritrim OS needs none of fan-out, handoff or final-responder logic today, and its first TaTi slice is unchanged.** Kritrim has no sub-agents, planner or handoff, its TaTi adoption was deferred on the record, and its Brain job queue already gives it per-item durability. The one new pattern with a plausible near-term fit is the `Review` combinator with deterministic, code-side checks for single-purpose Brain agents that today do "one checked call plus one corrective retry" [I]. The first proof is still a request-equality adapter test, followed by the fact extractor through a one-step TaTi workflow with byte-identical cassette replay.

**Honest limits.** Every concurrency default, item cap, round cap and gate threshold here is an estimate, not a measurement. Five measured or exploratory tickets exist to replace them: GPU calibration, fan-out measurement, planner reliability, the reviewer gate, and live template replay on Qwen3.5 9B and Gemma 4 e2b. The Qwen3.5 and Gemma 4 chat templates could not be downloaded, several GitHub APIs were blocked, and many framework docs were read through summaries. Section 12 lists everything unverified.

---

## 1. TaTi ships most of the plumbing; the orchestrator, map, review loop and transfer contract are absent

**Conclusion.** Of the 12 capability areas assessed in the first round, 8 ship with proving tests, 3 are partial, and handoff/planner is absent. The table below expands the evaluation row into judging detail and adds one row, output checking, because the review pattern reuses both. The second round of research adds five specific gaps: a bounded map with per-item durability, a synthesizer budget, an in-run review loop with a three-way verdict, transfer of tool history between agents with different tools, and an explicit final-responder policy. TaTi already has most of the building blocks for each: `clean()`, the `eval` judge and checks, `output_checked`, and `StepError::Paused`.

### 1.1 Existing capabilities

| Area | Status | File and symbol | Proving test | Gap |
|---|---|---|---|---|
| Workflows: sequential, parallel group, branch, schema-checked handoff | Ships | `workflow/run.rs:362` `Workflow`/`WorkflowBuilder::step_checked`; `run.rs:264,603` `parallel`/`run_parallel`; `run.rs:280` `branch`; `workflow/schema.rs` | `workflow.rs` `function_steps_pass_json_in_order`; `workflow_graph.rs` `parallel_children_share_the_input_and_report_by_name`, `a_branch_runs_the_arm_it_selects`, `a_parallel_group_is_one_checkpoint_unit` (`:434`), `parallel_children_have_distinct_stable_keys` (`:1027`) | No cycles ("There are no cycles", `workflow/mod.rs:5-6`); `Workflow` is not a `Step`; parallel children get the same input, are not schema-checked, are unbounded and are polled on one task by `JoinAll` (`run.rs:603-660,733-760`, [C]); all-or-fail join only; the group is one checkpoint unit |
| Agent as a step | Ships | `workflow/agent_step.rs:30` `AgentStep`; durable session id derived from the step's idempotency key (`wf-` + escaped key, `agent_step.rs:94-140`) | `workflow_agent.rs` `string_input_is_the_task_and_text_is_the_output`, `a_delegating_agent_works_as_a_step_across_repeated_runs` | Only `.durable(store)` maps a pause to `StepOutcome::Paused`; a completed durable record is returned without a model call (`store.rs` ~399-407, [C]), and no test covers this inside a re-run parallel group |
| Agent delegation (return control) | Ships | `agent/as_tool.rs:111` `AgentTool`; `agent/delegate.rs:21,199` `DelegateTool`, `DelegateBudget`; `agent/subagent.rs:182` `SubagentTool` | `agent_as_tool.rs` `a_delegated_task_returns_the_childs_final_text_to_the_parent`; `delegation.rs` `the_chosen_specialist_runs_with_its_own_model_and_tools_and_the_lead_synthesizes` | Returns text only (capped at 4,000 chars); child events dropped (`as_tool.rs:359-378`); model fixed at child build |
| Explicit context for a child | Ships | `agent/history.rs:1-140` `HistoryInheritance::{None (default), LastUserTask, Recent(n), Full, Custom}`, `clean()` | `history_inheritance.rs` `by_default_a_child_sees_only_the_task`, `a_selector_reads_the_metadata_and_its_choice_is_made_valid` | `clean()` already drops system messages, orphan tool results, unanswered calls (dedup by id), `reasoning` and `opaque_reasoning`, and empty assistant turns [C]. Missing: no option to render foreign tool exchanges as text, no tool-set check against the receiver, no handoff use |
| Sessions | Ships | `session/store.rs:46-130` `SessionStore`; `FileSessionStore` | `sessions.rs` `a_session_resumes_by_id_after_a_restart_with_cumulative_usage` | One session per conversation; failed, limit-hit and cancelled runs are not committed |
| Workflow checkpoints | Ships | `workflow/run.rs:446-601` `run_resumable`; `checkpoint.rs:117-122` `CheckpointEntry{name, output}`; `checkpoint.rs:296-355` `verify` | `workflow_graph.rs` `a_resumed_run_reruns_only_the_node_that_failed`, `resuming_a_changed_workflow_is_refused`, `changing_children_of_a_parallel_node_refuses_resume`, real SIGKILL `crashed_process_releases_claim_and_retries_with_same_key` | One entry per node, none per child; no plan, no usage, no in-flight state stored |
| Durable agent runs | Ships (0.2.0) | `session/store.rs:311-510` `run_durable/answer_durable`; `durable.rs:203-224` `finalize` keeps the `completed` record | `durable_agent.rs` `killed_process_leaves_a_recoverable_tool_intent_and_releases_the_claim` (SIGKILL), `restarted_parallel_batch_keeps_sibling_and_requires_deliberate_retry` (`:192`) | Root loop only: `spawn_child` passes `durable = None` (`as_tool.rs:344-352`); untested with delegation tools |
| Approval pauses | Ships | `runtime/pause.rs:75-110` `Pause` (`PAUSE_VERSION=2`); `workflow/step.rs:168-170` `StepError::Paused`; `agent_step.rs:80-83` `with_answers` | `tool_interrupts.rs` `a_pause_inside_a_delegated_agent_reaches_the_root_and_resumes`, `stale_duplicate_and_missing_answers_are_rejected`; `pause_faults.rs` (15 tests) | Poll-only; whether a non-agent custom `Step` can build and persist its own `Interrupt` is unverified |
| Cancellation | Ships | `runtime/executor.rs:76-87` `CancelPolicy`; `as_tool.rs:347` `child_token()` | `agent_as_tool.rs` `cancelling_the_parent_reaches_the_running_child`; `workflow_graph.rs` `cancelled_run_is_not_implicitly_restarted` | Cooperative and runner-observed only; no cross-process cancel |
| Limits | Partial | `runtime/limits.rs:12` `RunLimits`; turn pool `tool/tree.rs`; `DelegateBudget` | `limits.rs` `a_parent_limit_stops_a_child_during_the_parent_s_tool_batch`; `delegation.rs` `concurrent_delegations_reserve_before_dispatch_and_never_overshoot` | No wall-clock timeout; no fan-out cap; no workflow-level budget; budget does not cross `AgentStep` boundaries |
| Middleware and hooks | Ships | `runtime/hook.rs:142-346`; `tool/middleware.rs`; `model/middleware.rs` | `extension_points.rs`, `hooks.rs` | Per agent only; none at workflow level |
| Tracing | Partial | `telemetry.rs`; `runtime/event.rs:167-180` `RunSummary` | `otel*.rs` | No spans for workflow nodes, pauses, recovery, plans, items or review rounds |
| Evaluation and judging | Partial | `eval.rs:34-55` `Check` (`AnswerEquals`, `AnswerContains`, `ToolCalls`, `ToolCallsWithArguments`, `ToolResultEquals`, `NoToolErrors`, `Max*Tokens`); `eval.rs:222-229,1669-1715` `JudgeResult{Verdict{pass, reason}, Error}`; `eval.rs:674-725` `evaluate_criteria`; `eval/pairwise.rs:150-190,302-412`; `eval/benchmark.rs` | `eval.rs`, `eval_benchmark.rs`, `eval_pairwise.rs` | Runs only offline over saved trajectories, and only against `&Agent`. Judge verdict is pass/fail, not three-way. No in-run use |
| Output checking | Ships | `agent/builder.rs:262-275` `output_checked(constraint, retries)` | (existing output tests) | Already a deterministic schema reviewer with corrective retry *inside one run*; validator ignores `minItems/maxItems` |

### 1.2 Gaps an orchestration module must close

| Gap | Evidence | Needed for |
|---|---|---|
| Handoff (control transfer) | `docs/roadmap/status.md:15`; only workaround `AgentBuilder::stop_at_tools` (`builder.rs:241`) plus an app loop | Scenario 2; pattern (c) |
| Planner API | Nearest parts: `OutputConstraint`, `output_checked`, `StepSchemas` | Scenario 4; pattern (a) |
| Plan identity and persistence | `verify` rejects any node-list change | Scenarios 4, 5 |
| Plan-level limits and timeouts | Only HTTP, retry-wait and `Sleep` timeouts exist (`openai.rs:34,106`, `retry.rs:159-160`) | All |
| **Bounded map with per-item checkpoints and join policy** | Parallel group is one checkpoint unit (`a_parallel_group_is_one_checkpoint_unit`); same input to all children; all-or-fail only | Pattern (a) |
| **Synthesizer window budget** | `ContextPolicy` exists per agent; no step builds a bounded multi-result envelope | Pattern (a) |
| **In-run review loop with three-way verdict** | Workflows have no cycles; `JudgeResult` is pass/fail and offline | Pattern (b) |
| **Tool-history transfer across different tool sets** | `clean()` keeps answered calls structurally, whatever the receiver's tools | Pattern (c) |
| **Final-responder policy** | `DelegateTool` returns text to the caller; no policy, no verbatim forward | Pattern (c) |
| Durable child runs | `as_tool.rs:344-352`; no delegation test in `durable_agent.rs` | Scenario 6 |
| Usage roll-up across steps | "Usage is not aggregated by the workflow" (`03-workflow.md:228`) | Scenario 7; reviewer gate |
| Child events, workflow spans, orchestration eval | `as_tool.rs:359-378`; no `tracing` in `src/workflow` | Observability |

**Stale documents to ignore.** `durable-agent-design.md` still says "proposed, not implemented" though 0.2.0 shipped it; `agent-gaps-plan.md` predates graph workflows and evaluation; `design.md:759-762` says "crate unreleased". This report follows code where code and docs disagree. Branches `durable-execution-integration` (2444563) and `codex/reasoning-replay`, and a stash, were not read.

### 1.3 AgentByte and Strands Rust: what to copy, adapt and avoid

Neither local repo ships a durable agent-level orchestrator. AgentByte (`7b39454`) has a durable *workflow* engine and a separate, non-persisted orchestrator family. Strands Rust (`7fbb3f8`) has agent-as-tool, interrupts, sessions and background tasks, and says "Graph and Swarm come in a later release" (`strands:strands-rs/strands/src/multiagent/mod.rs`). AgentByte files for the second round were staged from the owner's device on 2026-12-20; the commit was not re-confirmed.

| Topic | AgentByte | Strands Rust | For TaTi |
|---|---|---|---|
| Handoff | `HANDOFF: name` text sentinel; unknown target falls back (`agentbyte:orchestration/handoff.py`); spec 0054 proposes typed `HandoffRequest` | No agent-to-agent handoff; `delegate: true` makes the child's answer final | **Avoid** sentinel; **adapt** enum-typed target |
| Plan | `ExecutionPlan` list, no cap; bad output silently becomes a single-step plan; unknown agent runs `workers[0]` (`plan.py`) | None | **Avoid** silent fallbacks; validate in Rust |
| Parallel and join | `WorkflowRunner(max_concurrent_steps=5)`; `JoinFailureMode::{FAIL_FAST (default), SKIP_FAILED}`; join envelope `{branch_outputs, failed_branches}` (`runner.py:980-997`, `models.py:33-37`) | Background `max_concurrency=4`; no join | **Copy** envelope and named policies; **adapt** default concurrency to 1 |
| Checkpoint granularity | Per completed step up to `save_interval_steps`, or per wave in staged mode (`runner.py:486-487,669,761-783`) | Restart simulated in-process | **Copy** per-item cadence for maps |
| Reviewer | Per-step LLM evaluator; `ReviewGatePolicy{max_revision_rounds=2, approval_signal="APPROVED"}`; keyword fallback biased to accept; on exhaustion marks step failed and continues (`policies.py`, `plan.py` ~268-304, ~456-480) | Deterministic Cedar/Dogwood tool policy; HITL intervention; fails closed on engine or classifier failure; LLM steering out of scope (`strands-rs/docs/PARITY.md`, `DIVERGENCES.md`) | **Copy** round cap 2 and Strands' fail-closed stance; **avoid** sentinel, accept-biased fallback, silent continue |
| History at transfer | `AgentHistoryPolicy{window, format}`; default `full` + `text` flattens to one user message; `group_messages` enforces pairs (`base.py`, `compaction/grouping.py`) | `fork_messages` drops reasoning and unanswered calls; `render_context` (`no_tools`) keeps text only (`vended_tools/subagent.rs:687,727`) | **Adapt** the window × format split as `HistoryInheritance` × `ToolExchanges` |
| Final answer | `FinalResultPolicy`: `prefer_agent`, `final_agent` + `finalize_on_exhaustion`, `synthesize` (spec 0065), sentinel stripping | `delegate: true` child answers | **Adapt** as `FinalResponder` |
| Cancellation | Non-streaming `AgentAsTool.execute` does not forward the token | One cancel signal to children, typed result | **Copy** Strands |
| Weight | `base.py` ~62 KB, `runner.py` ~63 KB | Complex hook-ordered delegation plugin | **Avoid** wholesale copying |

---

## 2. Seven scenarios across five frameworks: nobody documents the hard two

**Conclusion.** Every framework documents routing, parallelism and approval pauses. None documents exactly-once side effects (scenario 6). Only Temporal documents cancellation accounting for children (scenario 7). TaTi is already ahead of the comparators on scenario 6 and level on scenario 7. Its weak points are scenarios 2 and 4, where it has no primitive, and scenario 3, where it has a primitive with no cap and no join policy. Sections 4-6 compare the three new patterns in more detail.

**Versions, and a conflict.** For LangGraph, the newest confirmed release is **1.2.24** (tag of 2026-11-20), while `libs/langgraph/pyproject.toml` on `main` reads **1.3.5**; no commit hash was obtained. For the OpenAI Agents SDK, the confirmed release is **v0.26.1** (commit `a1e3ff2…`, 2026-11-30), while `pyproject.toml` on `main` reads **0.28.0**. The examples in section 4 were read on `main`. Microsoft Agent Framework release tags are **python-1.26.0 / dotnet-1.28.0**, and the separately versioned `agent-framework-orchestrations` package on `main` is **1.4.2**; these are different numbering schemes, not a contradiction, and no commit hashes were obtained. Temporal and Restate docs are unversioned. LangGraph, OpenAI and Microsoft behaviour comes from docs, examples and some source files, not from running their tests.

| # | Scenario | LangGraph | OpenAI Agents SDK | MAF | Temporal (Restate) | TaTi 28e6134 |
|---|---|---|---|---|---|---|
| 1 | Route to specialist, return control | Router LLM plus conditional edge [E] | `Agent.as_tool()` [D] | Agent-as-tool [D] | Activity or child workflow [D][I] | **Ships**: `DelegateTool` or `branch` + `AgentStep` [S] |
| 2 | Transfer control with explicit context | `Command(goto, update, graph=PARENT)` [D]; supervisor `output_mode` default `last_message` [D] | `transfer_to_<agent>` tool; default full history; `input_filter`, `remove_all_tools`, opt-in `nest_handoff_history` [D] | Handoff mesh; tool content not broadcast, only user and agent messages [D] | Child gets only its inputs [D] | Context half ships (`HistoryInheritance`, `clean()`) [S]; **transfer half absent**; no tool-set-aware rendering |
| 3 | Parallel agents and join | `Send` per item with per-task `timeout`, reducer join [C][E]; what the join sees after a final failure undocumented [—] | `asyncio.gather` guidance; examples spawn unbounded tasks and drop failures [E] | `ConcurrentBuilder`: same input to fixed participants, aggregator gets full responses [C]; no limit or failure behaviour documented [—] | Many activities or children; keep under 1,000 children [D] | `parallel` group, all-or-fail, **unbounded**, one checkpoint unit [S][C]; durable `AgentStep` children replay saved answers on re-run [C] |
| 4 | Typed plan, validate, execute or revise within limits | Orchestrator-worker example; recursion limit bounds loops (default not retrieved) [E][—] | No planner; `output_type`; `max_turns` [D] | Magentic text plan plus JSON ledger; `max_round/stall/reset`; human plan review [D] | No planner [I] | **Absent**; parts exist [S] |
| 5 | Pause for approval, resume after restart | `interrupt()` + checkpointer + `Command(resume)` [D] | `RunState.to_json/from_json` [D] | `request_info`; pending requests re-emitted on restore [D] | Signal + `wait_condition` [E][D] | **Ships**: `Pause` v2, `answer_durable`, `with_answers` [S] |
| 6 | Crash between side effect and result persistence | Node reruns; make idempotent [D] | Explicit non-guarantee [D] | Azure Functions page: external write before commit can rerun [D] | Only `Scheduled` in history while running [D] | Node reruns with attempt+1 and same key [S, SIGKILL]; durable tool op becomes `RecoveryRequired` [S, SIGKILL]; **delegated child not journaled** [C] |
| 7 | Cancel parent, account for started children | [—] | `cancel()`; cannot undo effects [D] | [—] | Cancel recorded; parent close policy [D] | Token to `child_token()`; usage kept and flagged incomplete [S] |

**What carries over into TaTi's design.** Key approvals by explicit request id, not call position (TaTi's `Interrupt.id` already does). Never regress TaTi's `Running` + attempt save before dispatch and its `ToolStarted` marker, which already beat Temporal's "only `Scheduled` while running". Use Magentic's `max_round / max_stall / max_reset` as the template for bounded replans and review rounds, but define the invalid-output behaviour that Magentic leaves undocumented.

---

## 3. Recommended design: a derived-run ledger driven by a few new steps

**Conclusion.** Keep deterministic control and persistence in the existing workflow executor, with a few small opt-in additions. Put control transfer in a typed `HandoffStep`, planning in a `PlanRunner` step, fan-out in a `map` node plus `SynthesizeStep`, and review in a `Review` combinator step. All of them are `Step`s that run derived resumable runs. Do not write a second executor. The second round changed four details: the plan shape is now stages rather than a model-written DAG; effect declarations move from the plan to the developer-owned specialist; the planner's repair ladder becomes a special case of `Review`; and the transfer contract gains `ToolExchanges` and `FinalResponder`.

### 3.1 Where each behaviour belongs

| Behaviour | Home | Why |
|---|---|---|
| Node ordering, checkpoint-per-node, claim, attempt+1, idempotency key, mismatch refusal, cancelled-not-resumed | **Existing executor, unchanged** | Proven by tests |
| Per-node timeout; bounded `parallel`; usage roll-up | **Existing executor, opt-in additions** | Useful without any planner |
| Bounded `map` over items with per-item checkpoints and join policy | **New, opt-in**: a `Step` that owns a derived run (D13) | Fan-out unit for pattern (a) |
| Window-bounded synthesis of many results | **New `SynthesizeStep`** | Pattern (a) |
| Generate, review, revise loop | **New `Review` combinator step** | Workflows have no cycles; pattern (b) |
| Model-routed return-control delegation | **Agent delegation, unchanged by default**; gains opt-in `ToolExchanges` | Ships |
| Typed control transfer with explicit context and final-responder policy | **New `HandoffStep`** over `AgentStep` and `HistoryInheritance` | Pattern (c) |
| Plan type, validation, replan, plan-level limits | **New `PlanRunner` step** | No existing home |
| Approval pause, human review | **Existing `Pause` v2, reused** | No new format |

### 3.2 Thin layer versus separate executor

| Dimension | Thin layer (recommended) | Separate plan executor |
|---|---|---|
| Mechanism | New steps run `run_resumable` on derived run ids | New dynamic-graph executor with its own run record |
| Callers | Same `run_resumable`, `StepOutcome::Paused`, `with_answers` | New entry points and pause plumbing |
| Storage | Existing `CheckpointStore`/`SessionStore` | A third record, which collides with the accepted "no new store" decision |
| Complexity | One extra nesting level; recovery reused | Re-implement claim, cancel, pause, resume, mismatch |
| Flexibility | Plans change only between versions; loops only inside combinators | Arbitrary mid-run mutation and cycles |
| Comparator evidence | AgentByte kept durability in its workflow engine; Strands avoided a separate executor | None in scope |

The separate executor wins only if the owner wants mid-run plan mutation and general cycles. Reviewer loops and maps do not need either: both are bounded combinators. The thin layer remains the recommendation [I].

### 3.3 The core mechanism (inference, to be proven by spike T2)

Resume today refuses any change to the node list, so a model-generated plan cannot be appended to a running `Workflow` (`checkpoint.rs:296-355`). The design works around this without weakening the check. A parent `Workflow` holds one node, for example a `PlanRunner`. Each plan version *n* is two derived runs: `{run}.p{n}`, the planner call, whose completed output is the validated plan, and `{run}.x{n}`, the plan compiled to a `Workflow`, with the plan embedded in `input` and `workflow_version = plan-v{n}`. Handoff hop *k* is `{run}.h{k}`. Review round *r* of node `nd` is `{run}.{nd}.g{r}` (generator) and `{run}.{nd}.v{r}` (reviewer). A map's items run inside the map's derived run, each with key `{run}/{node}/{item_id}`. On a crash, the parent node reruns under the existing at-least-once rule, re-enters its derived runs, and each resumes from its own checkpoint. The set of derived runs that exist *is* the ledger: the replan count is the number of `p{n}` runs, and the round count is the number of `v{r}` runs. Plan identity is `(run id, version)` plus the embedded plan, so `verify` detects tampering. No hash is proposed, because a digest crate is a dependency decision. `RunId` allows 1-128 characters of `A-Za-z0-9-_.`, so derived ids use `.`; item ids from a plan must be validated to that charset or escaped like the existing key (`run.rs:136-139`).

### 3.4 Who owns what at every transfer

| Axis | Owner | Mechanism | Rule |
|---|---|---|---|
| Tool permissions | Developer, fixed per specialist | Built with its tools; optional `SubagentTool` narrowing | Plans and handoffs select declared specialists; they never widen tools |
| Memory scope | Developer, at agent build | `RecallPolicy` static per agent (`builder.rs:403`) | Nothing carries a parent's scope to a child |
| Model | Developer, per specialist | Fixed at child build | Planner cannot choose a model; group same-model steps [I] |
| **Context mode** | Developer, per specialist or per handoff edge | `HistoryInheritance` (window) × new `ToolExchanges` (`Keep`/`AsNotes`/`Drop`) × optional `Summary`; `clean()` always runs | Default window `None`. `Keep` downgrades automatically to `AsNotes` when the receiver lacks a tool named in an inherited exchange (in `HandoffStep`; opt-in for existing delegation tools, D18). Reasoning never crosses. Inherited history never copied back |
| **Final responder** | Developer, on `HandoffStep`/`PlanRunner` | New `FinalResponder` | Default `LastAgent`; `Forward { from }` is verbatim with no model call; `Synthesize` costs one call and is opt-in |
| Effects | Developer, per specialist (moved from the plan) | `Effects::{None, Idempotent, Uncertain}` on `Specialist` | The model never declares effects; `Uncertain` specialists must be durable `AgentStep`s |
| Budget | Plan-level pool owned by `PlanRunner` | `PlanBudget {calls, tokens, deadline}`; per-step `RunLimits` from the remainder | Planner, repair, review, map items and synthesis all draw from one pool; reserve one call for the final answer |
| **Review rounds** | The `Review` combinator | `max_rounds` (default 2), `OnExhausted` | Counted from persisted rounds, so it holds across restarts; charged to the shared pool |
| **Map width** | Developer, per map | `max_items` (default 8), `concurrency` (default 1), `item_timeout` | Checked with `Vec::len`, not schema `maxItems` |
| Max steps, replans, handoffs | Developer `Limits` | `max_steps`, `max_replans`, `max_handoffs` | Checked after decode |
| Timeouts | Developer; step wrapper | Per-node and per-item timeout; optional absolute deadline | Timeout cancels via `child_token()`; result is `Failed(Timeout)`; effects may have happened |
| Terminal failure | Caller | Typed `OrchestrationError` | No silent fallback |

### 3.5 What survives restart

| Item | Persisted where | On restart | Guarantee |
|---|---|---|---|
| Plan identity and version | `{run}.p{n}` output; `{run}.x{n}` input and `workflow_version` | Loaded; mismatch refused | Same plan or refusal |
| Completed steps, items, review rounds | Completed entries in their derived runs | Never re-run | Exact |
| In-flight step or item | `Running` + attempt saved before dispatch | Rerun with attempt+1 and the same key | At-least-once |
| In-flight durable tool op | Journal `ToolStarted` | `RecoveryRequired`; caller picks `Retry` or `Fail` | Never silently retried |
| In-flight model op | Not persisted | Re-requested; partial stream discarded | Regenerated, not exactly-once |
| Pending approvals and human reviews | `Pause` v2 | Re-surfaced; rebuild step with answers | Reuses `PAUSE_VERSION=2` |
| Remaining budget | Derived from usage in completed outputs | Undercounts by at most the in-flight unit | Estimate, flagged `usage_incomplete` |
| Cancel intent | `Cancelled` status if observed | Not resumed | Lost if killed first |

This preserves the at-least-once checkpoint contract, the `{run}/{node}` key (derived runs extend it), `RecoveryRequired`, the absence of any exactly-once claim, opt-in behaviour, `Pause` reuse, and "no new store". Persisted-format impact: none needed for `Checkpoint` or `Pause`. New `WorkflowEventKind` and `StepError` variants are additive on `#[non_exhaustive]` enums. If the spike shows per-child checkpoint entries are needed (D14), the field must be additive with `#[serde(default)]`, as 2444563 did.

### 3.6 Effect declarations decide what may run concurrently

Specialists declare `effects` (developer-owned; the earlier design put this field in the model's plan, which let the model assert its own safety). `None` means read-only and safe to rerun. `Idempotent` means a rerun with the same key is safe. `Uncertain` means it needs a human or a recovery decision. Validation rules: an `Uncertain` specialist must run as a durable `AgentStep`, so its tool ops get `ToolStarted`/`RecoveryRequired`, or the plan is rejected unless the caller opts into at-least-once. A map with `concurrency > 1` is allowed only for `effects = None` workers. With per-item checkpoints and concurrency 1, at most one item is in flight at a crash, so `Idempotent` workers are also safe in a sequential map. **Specialists with side effects must be steps, not delegate tools** [I].

### 3.7 Single shared GPU, small models, repair as review

**Defaults [I, estimates, not measured].** Run sequentially, with fan-out and map concurrency of 1, raised to 2 at most after calibration (T-X1, T-X3). Keep one resident model per run and order calls so same-model steps are adjacent (all map items, then the synthesizer). Clone one `ConcurrencyLimit` across planner, workers, reviewer and synthesizer so they share permits (`retry.rs:497-523`; test `a_one_permit_endpoint_shared_by_parent_and_child_does_not_deadlock`). Ollama non-MLX backends default to one request per model, queue FIFO, and multiply context allocation by the parallel count ([Ollama FAQ](https://raw.githubusercontent.com/ollama/ollama/main/docs/faq.mdx)). llama.cpp splits context across slots and reuses the prompt cache by default ([llama.cpp server](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md)), so byte-stable prefixes matter: put rubrics and system text first and the candidate last. The only concurrency benchmark found is on an A100 ([Red Hat](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking)). **No 8-12 GB, 2-9B measurements exist.**

**Validity is not correctness.** In a sub-3B study, hard schema decoding raised validity from **61.5% to 100%** but cut accuracy from **19.7% to 11.0%** ([arXiv 2605.26128](https://arxiv.org/abs/2605.26128)). llama.cpp's grammar engine covered 0.39 of hard schemas ([JSONSchemaBench](https://arxiv.org/pdf/2501.10868)). Users report Ollama ignoring `format` for Qwen3.5 with thinking off on some versions ([ollama#14645](https://github.com/ollama/ollama/issues/14645)). Keep schemas tiny, validate in Rust, and never trust server enforcement.

**The repair ladder is `Review(planner, Validate(plan_rules))` with `max_rounds(1)`** [I]. Step 1: a tool-free planner call with `output_checked(constraint, 1)` and agent names as a runtime-built `enum`. Step 2: Rust validation (section 4.5). Step 3: on failure, one corrective re-prompt that lists the validator's errors verbatim (`Revise { feedback }`), for at most 2 planner attempts per plan version. Step 4: an explicit fallback plan, only if the caller configured one, recorded as an event; otherwise the terminal error `OrchestrationError::InvalidPlan { attempts, errors }`. Step 5: replan at most 1-2 times, rejecting a replan whose canonical text equals an earlier plan. These limits are estimates that ticket T-X4 measures. Expressing the ladder as `Review` gives plan review the same events, stall rule and human sign-off (`Reviewer::Human`) as any other review.

### 3.8 Core API sketch (names provisional; pattern-specific sketches in sections 4-6)

```rust
// New module, opt-in, no new dependency. Signatures only.
pub struct Specialist { /* name, description, Agent, Transfer, Effects */ }
pub struct Registry { /* named Specialists; fingerprint folds into workflow_version */ }
#[non_exhaustive] pub enum Effects { None, Idempotent, Uncertain }

pub struct Limits {
    pub max_steps: usize, pub max_replans: usize, pub max_handoffs: usize,
    pub max_items: usize,                  // default 8
    pub concurrency: usize,                // default 1
    pub planner_attempts: usize,           // default 2
    pub step_timeout: Option<Duration>,
    pub budget: PlanBudget,                // calls, tokens, optional deadline
}

pub struct HandoffStep;  // impl workflow::Step
impl HandoffStep {
    pub fn new(registry: Registry) -> Self;
    pub fn entry(self, agent: &str) -> Self;
    pub fn allow(self, from: &str, to: &[&str]) -> Self;  // directed, enum-typed
    pub fn final_responder(self, f: FinalResponder) -> Self;  // section 6
    pub fn limits(self, l: Limits) -> Self;
    pub fn with_answers(self, a: Vec<(String, serde_json::Value)>) -> Self;
}

pub struct PlanRunner;   // impl workflow::Step
impl PlanRunner {
    pub fn new(registry: Registry, planner: Agent) -> Self;
    pub fn plan_reviewer(self, r: Reviewer) -> Self;      // default Validate(plan_rules)
    pub fn synthesizer(self, s: SynthesizeStep) -> Self;  // section 4
    pub fn limits(self, l: Limits) -> Self;
    pub fn fallback(self, p: Plan) -> Self;               // explicit, traced
    pub fn with_answers(self, a: Vec<(String, serde_json::Value)>) -> Self;
}

#[non_exhaustive] pub enum OrchestrationError {
    InvalidPlan { attempts: usize, errors: Vec<String> },
    LimitReached(LimitKind), NoProgress, RegistryMismatch,
    QuorumNotMet { ok: usize, required: usize }, SynthesisTooLarge { estimate: usize, window: usize },
    Review(ReviewOutcome), RecoveryRequired { operation: String },
    Cancelled, StepFailed { step: String },
}
// On the existing builder (defaults equal today's behaviour):
//   WorkflowBuilder::parallel_bounded(name, n, children)
//   WorkflowBuilder::step_timeout(name, Duration)
//   WorkflowBuilder::map(name, worker, MapOptions)          // section 4
```

### 3.9 Usage example 1: handoff with explicit context and final responder

```rust
// Sketch only. Triage hands to one declared specialist; that specialist answers.
let registry = Registry::new()
    .specialist(Specialist::new("triage", "classify request", triage_agent))
    .specialist(Specialist::new("billing", "billing issues", billing_agent)
        .transfer(Transfer::new(HistoryInheritance::Recent(6), ToolExchanges::AsNotes)))
    .specialist(Specialist::new("tech", "technical issues", tech_agent));

let handoff = HandoffStep::new(registry)
    .entry("triage")
    .allow("triage", &["billing", "tech"])        // model picks from this enum only
    .final_responder(FinalResponder::LastAgent)   // the default, shown for clarity
    .limits(Limits { max_handoffs: 2, ..Limits::local_default() });

let wf = Workflow::builder("support", "v1").step("handle", handoff).build()?;
let out = wf.run_resumable(RunId::new("req-42")?, &store, input, cancel).await?;
```

### 3.10 Execution diagram: ownership, pause and recovery

```
CALLER (owns: run id, store, cancel token, approvals UI, RecoveryRequired decisions)
  |  run_resumable(run_id, store, input, cancel)
  v
PARENT WORKFLOW [existing executor: claim, Running+attempt before dispatch]
  |  node "plan_and_run" = PlanRunner           <-- reruns on crash (at-least-once)
  v
PlanRunner (owns Limits, PlanBudget, registry)
  |-1-> {run}.p1  Review(planner, Validate(plan_rules) [+ Human sign-off])
  |        Revise -> 1 corrective attempt; still invalid -> fallback OR InvalidPlan -> CALLER
  |-2-> {run}.x1  Workflow compiled from Plan{stages, synthesize}; plan in input
  |        stage One:  AgentStep (durable if Uncertain)
  |             crash mid tool op => RecoveryRequired ------------------> CALLER
  |             pause => Interrupt (Pause v2) -> Paused -> CALLER answers -> same run id
  |        stage Map:  items run one at a time, key {run}/{node}/{item_id}
  |             each item optionally Review(worker, reviewer); join policy -> envelope
  |        synthesize: envelope (id, status, summary, failures) fits window?
  |             no -> batched reduce (<= 2 levels) -> still no -> SynthesisTooLarge
  |        step fails -> replan if count({run}.p*) <= max_replans and plan differs
  +-- CANCEL: token -> child_token() into every derived run -> Cancelled, never auto-resumed
```

---

## 4. Plan, parallel sub-agents, synthesizer: on one GPU, build a bounded sequential map

**Conclusion.** Build pattern (a) as a `Plan { stages, synthesize }`, where a stage is one task or a `map` of one worker over a bounded item list, followed by a `SynthesizeStep`. Run the map with concurrency 1, a per-item checkpoint key `{run}/{node}/{item_id}`, `max_items`, a per-item timeout, and a named join policy. The synthesizer receives a compact envelope, never transcripts. No framework in scope documents an end-to-end contract for this pattern. LangGraph has the best primitives; OpenAI has only example code that silently drops failures; MAF fans the same input out to fixed participants; AgentByte alone has a named join-failure policy. On a single shared GPU the calls queue, so "parallel" saves no wall time. The real benefit is context isolation, which a sequential map gives just as well.

### 4.1 How the frameworks do it

| Framework (version) | Plan production | Fan-out, cap, timeout | Worker sees | Failure and join | Synthesizer input | Durability unit |
|---|---|---|---|---|---|---|
| LangGraph (main 1.3.5; released 1.2.24) | LLM structured output lists sections, then one `Send` per section [E] ([workflows](https://docs.langchain.com/oss/python/langgraph/workflows-agents)) | `Send(node, arg, timeout=None)` per task [C] ([types.py](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/types.py)); `RetryPolicy.max_attempts` default 3 [D]; graph-wide cap not verified [—] | Only the `arg` payload, not parent state [C] | Failed-attempt writes discarded; one `error_handler` per node fires after retries [D] ([fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)); what the join sees after a final `Send` failure is undocumented [—] | Reducer-accumulated final outputs (`operator.add` list) [E] | Superstep [D]; per-task pending writes on resume unconfirmed [—] |
| OpenAI Agents SDK (main 0.28.0) | `research_bot` planner `output_type=WebSearchPlan`; the "5 to 20" cap is in prompt text only [E] ([planner_agent.py](https://github.com/openai/openai-agents-python/blob/main/examples/research_bot/agents/planner_agent.py)) | `asyncio.create_task` per item, no semaphore [E] ([manager.py](https://github.com/openai/openai-agents-python/blob/main/examples/research_bot/manager.py)) | Query and reason only [E] | `except Exception: return None`; failures dropped, writer never told [E]. `parallelization.py` uses `gather`, so one failure fails all [E] ([parallelization.py](https://github.com/openai/openai-agents-python/blob/main/examples/agent_patterns/parallelization.py)) | List of `str(final_output)`; typed `ReportData` out [E] | None |
| MAF (`agent-framework-orchestrations` 1.4.2) | No per-item plan; `ConcurrentBuilder` sends the same input to fixed participants [C] ([_concurrent.py](https://github.com/microsoft/agent-framework/blob/main/python/packages/orchestrations/agent_framework_orchestrations/_concurrent.py)); Magentic plans but runs one agent per round [D] | No concurrency limit documented [—] | Same input for all [C] | Participant failure behaviour undocumented [—]; aggregator raises on empty list or no assistant replies [C] | `list[AgentExecutorResponse]`, full responses including conversation; default emits one assistant message per participant [C] | Superstep [D] |
| AgentByte (local) | `PlanBasedOrchestrator` list run sequentially; silent single-step fallback [C] | DAG runner `max_concurrent_steps=5` semaphore [C] (`runner.py:86-88,490,550`); `timeout_seconds` via `asyncio.wait_for` [C] (`steps/step.py:165`) | Step input | `FAIL_FAST` (default) / `SKIP_FAILED`; failed branch tolerated only if all downstream joins skip [C] (`models.py:33-37,202-203`) | `{branch_outputs, failed_branches}` [C] (`runner.py:980-997`) | Per step up to `save_interval_steps`, or per wave [C] |
| Strands Rust (local) | None | Concurrent tools; background `max_concurrency` 4 [C] | Per-axis `Fixed/Inherit/Open/Choice`; tool subset "cannot exceed your own" [C] (`multiagent/spec.rs:1-40`) | No join | None | n/a |
| TaTi 28e6134 | None | `parallel`: unbounded, one task, `JoinAll` [C] | Clone of the same input [C] | First non-cancel error cancels the group [C]; output keyed by child name | n/a | Whole group [S] `a_parallel_group_is_one_checkpoint_unit` |

Two failure contracts recur: all-or-fail (`asyncio.gather`, TaTi today, AgentByte `FAIL_FAST`) and best-effort. Only AgentByte passes the failure list to the join. OpenAI's example hides failures from the synthesizer, which TaTi must not copy. No framework replans on worker failure by default; LangGraph retries and then calls an error handler. Synthesizers almost always get final outputs, not transcripts. MAF's default is the exception, and it is the expensive choice for a 4K-8K window [I].

### 4.2 Evidence: the gains come from decomposition and tokens, not concurrency

Anthropic's research system has a lead model plan, save the plan to memory, and start **3-5 sub-agents in parallel**. Each sub-agent needs an objective, an output format, tool guidance and clear boundaries, and condenses its findings for the lead. Agents used about **4x** the tokens of chat and multi-agent about **15x**. The multi-agent setup beat a single Opus 4 agent by **90.2%** on Anthropic's internal research eval, and token usage alone explained about **80%** of the variance on BrowseComp ([Anthropic](https://www.anthropic.com/engineering/multi-agent-research-system)). The same write-up names poor fits: domains that need shared context or many inter-agent dependencies, and "most coding tasks". Its lead also waits for each batch of sub-agents, which creates bottlenecks. These are frontier-model numbers and do not transfer directly to small local models.

The Google/DeepMind/MIT scaling study (180 configurations, 3 model families, 4 benchmarks) gives the sharper limits. Centralised coordination improved a parallelisable financial-reasoning task by up to **80.8%**. On sequential planning tasks, every multi-agent variant **degraded performance by roughly 39-70%**. Once a single agent passes about **45% accuracy**, extra agents give diminishing or negative returns (β = −0.404). Tool-heavy tasks suffer from coordination overhead under fixed budgets (β = −0.267). Independent agents amplified errors about **17.2x**, against about **4.4x** with central coordination ([arXiv 2512.08296](https://arxiv.org/html/2512.08296v2)). An ICLR 2026 paper found that one orchestrator plus a few restricted sub-agents can beat much larger single agents on tool-heavy tasks, and that the orchestrator's capacity drives most of the gain, while sub-agent reasoning gives little or negative benefit ([arXiv 2601.11327](https://arxiv.org/abs/2601.11327v1)).

What this means on one GPU [I]: with concurrency 1, "parallel" workers run one after another, and wall time is the sum of worker times either way. The real choice is between isolated contexts (a map) and one growing context (a sequential agent). Isolation matters for 4K-8K windows. Put the stronger model (Qwen3.5 9B) on planning and synthesis, and the weaker one (Gemma 4 e2b) on narrow map items if at all. Prefer a plain sequential agent when step *k* needs step *k−1*'s result, when items share context, when a single agent already does well, or when the token multiple breaks the local time budget. Use a map when items are independent and each fits a small window: per-document extraction, per-source summary, per-file review. Central coordination with a deterministic join and a validator is the evidence-backed shape. Independent free-for-all agents are not.

### 4.3 The TaTi gap, and a source-only finding

TaTi's `parallel` group gives every child the same input, has no cap, polls children on one task, fails as a group on the first error, and checkpoints as one unit. So a crash mid-group re-runs every child (`a_parallel_group_is_one_checkpoint_unit` asserts the group ran once on a completed re-run). Children get distinct keys `{key}/{child}` (`parallel_children_have_distinct_stable_keys`). There is no per-item list, no join policy, no item timeout and no window-bounded synthesis.

**New, source-only finding.** A durable `AgentStep` derives its session id from its idempotency key (`wf-` + escaped key, `agent_step.rs:94-140`). `run_durable_inner` returns `completed.response(...)` without calling the model when the record is complete (`store.rs` ~399-407). `finalize` with `keep_journal=false` clears the journal and context but keeps the `completed` record (`durable.rs:203-224`). Together, this means that **when a parallel group re-runs, its durable `AgentStep` children that had finished return their saved answers without a new model call, while plain function children run again** [C]. Per-item durability is therefore partly present for agent workers today, but no test pins it. Ticket T5 adds that test, and the map design reuses the behaviour first (D14).

### 4.4 Recommended TaTi API (sketch)

```rust
pub struct MapOptions {
    pub max_items: usize,                 // default 8; checked with Vec::len before any call
    pub concurrency: usize,               // default 1; > 1 only for Effects::None workers
    pub join: JoinPolicy,                 // default AllOrFail
    pub item_timeout: Option<Duration>,   // cancels via child_token(); failure kind Timeout
    pub item_attempts: usize,             // default 1; InvalidOutput counts as a failure
    pub output: Option<OutputConstraint>, // per-item typed, capped output
}
#[non_exhaustive] pub enum JoinPolicy {
    AllOrFail,                    // today's semantics: first failure cancels siblings
    Quorum { min_ok: usize },     // siblings continue; fail with QuorumNotMet if ok < min_ok
    BestEffort { min_ok: usize }, // default min_ok = 1; failures listed in the envelope
}
impl WorkflowBuilder {
    // Input: {"items":[{"id","input"}...]}. Key per item: {run}/{node}/{item_id}.
    pub fn map(self, name: &str, worker: impl Step, opts: MapOptions) -> Self;
}
pub struct MapEnvelope { pub items: Vec<ItemOk>, pub failed: Vec<ItemFailed>, pub skipped: Vec<String> }
pub struct ItemOk     { pub id: String, pub status: ItemStatus, pub output: serde_json::Value }
pub struct ItemFailed { pub id: String, pub error: ItemError } // Timeout | InvalidOutput | Failed | Cancelled

pub struct SynthesizeStep;   // impl workflow::Step; input is a MapEnvelope
impl SynthesizeStep {
    pub fn new(agent: Agent) -> Self;
    pub fn window(self, tokens: usize) -> Self;
    pub fn item_output_cap(self, tokens: usize) -> Self;
    pub fn reduce_depth(self, levels: u8) -> Self;   // default 2, maximum 2
    pub fn on_overflow(self, o: Overflow) -> Self;    // Fail (default) | TruncateByOrder
}

pub struct Plan  { pub stages: Vec<Stage>, pub synthesize: SynthSpec }
#[non_exhaustive] pub enum Stage {
    One(Task),                                     // Task { id, agent, task }
    Map { worker: String, items: Vec<Item> },      // Item { id, input }
}
```

`parallel_bounded(name, n, children)` remains for fixed, heterogeneous groups. `map` is the plan-driven, homogeneous case. There is no model-written `depends_on` DAG in v1: order is list order, and map items are independent by construction, so no cycle check is needed. If a DAG is wanted later, Rust compiles it into stages (topological levels), so the executor still runs stages [I].

### 4.5 Deterministic plan validation and the synthesizer envelope

Plan checks run in Rust before any worker call. They are: (1) stage count ≤ `max_steps`; (2) `items.len()` ≤ `max_items`, checked in Rust because small-model grammars do not enforce `maxItems`; (3) every worker exists in the registry and is permitted; (4) item ids are unique, stable and valid in `RunId`; (5) each item's prompt (template + item + tool schemas) plus `max_output_tokens` fits the worker's window; (6) the synthesizer budget fits, meaning the sum of per-item output caps plus the synthesizer prompt plus its output is within its window, or else hierarchical reduce applies; (7) no duplicate items (canonical text); (8) the plan differs from earlier versions in this run. Each failure is a distinct `InvalidPlan` error, returned to the planner on its single corrective retry [I]. MAF's `ConcurrentBuilder` similarly rejects empty and duplicate participants at build time [C]. No framework documents check (6); it is my proposal.

The synthesizer envelope follows a ladder that Rust decides before the call [I]. (a) Bound each item's output with `max_output_tokens` and a typed schema such as `{item_id, status, summary ≤ N chars, evidence[] ≤ k}`. (b) Assemble the envelope: id, status and summary for each successful item, then the `failed` list. (c) If the estimate exceeds `window − prompt − output_reserve`, split the items into batches that each fit, reduce each batch with the same synthesizer under a "partial" instruction, then reduce the partials, with **at most two levels**. (d) If it still does not fit, the default is `SynthesisTooLarge`. With `TruncateByOrder`, it drops whole items by order and emits `Truncated { dropped }`, never cutting mid-item and never silently. Full worker transcripts never reach the synthesizer; they stay in the durable child records for audit. Token estimates must use the same estimator as `ContextBudget`, with a safety margin if it is byte-based (which estimator TaTi uses here is unverified). No source measured hierarchical-reduce quality against truncation for small models.

### 4.6 Usage example 2: a plan with a map stage

```rust
// Sketch only. Planner emits Plan{stages, synthesize}; Rust validates; items run one at a time.
let runner = PlanRunner::new(registry, planner_agent)       // planner: Qwen3.5 9B
    .synthesizer(SynthesizeStep::new(synth_agent).window(8_192).item_output_cap(400))
    .limits(Limits {
        max_steps: 4, max_items: 6, concurrency: 1, max_replans: 1,
        step_timeout: Some(Duration::from_secs(120)),
        budget: PlanBudget::calls(24), ..Limits::local_default()
    });
// A compiled map stage uses MapOptions { join: JoinPolicy::BestEffort { min_ok: 4 }, .. }
let wf = Workflow::builder("per_doc_extract", "v1").step("plan_and_run", runner).build()?;
match wf.run_resumable(run_id, &store, goal, cancel).await? {
    WorkflowOutcome::Completed { .. } => { /* typed result + failed list */ }
    WorkflowOutcome::Paused { interrupts, .. } => { /* answer, rebuild .with_answers, same run id */ }
    other => { /* typed OrchestrationError */ }
}
```

---

## 5. Reviewers: deterministic by default, model reviewers only behind a measured gate

**Conclusion.** Add a `Review` combinator that is itself a workflow `Step`. It must be a combinator because TaTi workflows have no cycles, so a generate-review-revise loop cannot be a graph back-edge. The verdict is `Accept`, `Revise { feedback }` or `Reject { reason }`. The default reviewer is deterministic: Rust validators, `eval::Check`s, or a chain of them. A model reviewer is opt-in and stays off by default in every preset until it passes a measured gate. A human reviewer uses the existing `Pause` v2. `max_rounds` defaults to 2, exhaustion is an explicit policy, stalls are detected, and a failed reviewer fails closed. No framework ships a general typed reviewer with a documented round cap and stall policy. The research says small-model self-critique without an external signal usually hurts.

### 5.1 How the frameworks do it

| Framework | Placement | Reviewer sees | Verdict | Rounds | When the reviewer keeps rejecting | Human | Tag |
|---|---|---|---|---|---|---|---|
| LangGraph evaluator-optimizer | After each generation | Latest output only | `Feedback{grade: "funny"/"not funny", feedback}` | **No cap**; Functional API is `while True` | Loops until the recursion limit | Not in example (`interrupt` exists) | [E] ([workflows](https://docs.langchain.com/oss/python/langgraph/workflows-agents)) |
| OpenAI `llm_as_a_judge.py` (main) | After each generation | Full accumulated input | `EvaluationFeedback{feedback, score: pass/needs_improvement/fail}` | `max_rounds=3` in auto mode only | Interactive: unbounded; auto: keeps last; "fail" treated like "needs_improvement" | No | [E] ([example](https://github.com/openai/openai-agents-python/blob/main/examples/agent_patterns/llm_as_a_judge.py)) |
| OpenAI output guardrails | Final output of last agent | Final output | Tripwire | No retry | Run halts with exception | No | [D] ([guardrails](https://openai.github.io/openai-agents-python/guardrails/)) |
| MAF Magentic plan review | After plan creation and stall replans | Plan text, progress ledger, `IsStalled` | Typed `approve()` / `revise(feedback)` | No stated cap | .NET loops until a plan is accepted | Yes, documented as human | [D] ([Magentic](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/magentic)); Python `enable_plan_review` default `False`, .NET `RequirePlanSignoff` default `true` |
| MAF group chat writer/reviewer | Alternating turns | Full broadcast conversation | Free text; manager checks substring "approve" | `MaximumIterationCount` 5/10 | Stops at cap | Not covered | [E] ([group chat](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/group-chat)) |
| AgentByte | After every plan step, plus optional review gate | Step task, agent, reasoning, that step's output | Typed `StepProgressEvaluation`; gate = `APPROVED` line | `max_revision_rounds=2`, `max_step_retries=3`, `max_iterations=50` | Step marked failed; plan **continues** | No | [C] (`policies.py`, `plan.py`) |
| Strands Rust | Before tool calls; after-model hook may set `retry` | Tool call and state | Deny / approve / interrupt | Hook | Deny; engine or classifier failure **fails closed** | HITL intervention | [C] (`PARITY.md`, `DIVERGENCES.md`) |

The defects to avoid are clear [I]: unbounded loops (LangGraph example, OpenAI interactive mode, Magentic revisions); text sentinels (MAF's substring check would end the chat on "I do not approve"); a fallback that leans toward accept when the reviewer fails (AgentByte accepts output over 20 characters with a positive word or no error word, `plan.py` ~456-480); no difference between "fail" and "revise" (OpenAI example); and silently continuing after exhaustion (AgentByte). Strands' fail-closed stance is the safe default for any gate that guards a side effect.

### 5.2 Evidence: reviewers help only with a reliable signal

**Self-correction without external feedback lowers accuracy.** In Huang et al., GPT-3.5 on CommonSenseQA fell from **75.8 to 38.1** after one round, GPT-4 on GSM8K from **95.5 to 89.0** after two, and Llama-2 on GSM8K from **62.0 to 36.5**. When GPT-3.5 changed its answer, it was more likely to turn a correct answer wrong than to fix a wrong one. With oracle labels deciding when to stop, GPT-3.5 rose to **84.3** (GSM8K) and **89.7** (CommonSenseQA). That is the signal earlier positive results depended on. At an equal number of responses, multi-agent debate lost to self-consistency voting: **83.0 vs 88.2** at 9 responses ([Huang et al.](https://arxiv.org/html/2310.01798v2)). A TACL survey found no successful self-correction from prompted-LLM feedback except in unusually suitable tasks. It works where reliable external feedback exists ([Kamoi et al.](https://arxiv.org/abs/2406.01297)). Self-Refine reported about **20% absolute** average gains on GPT-3.5/4 across 7 tasks ([arXiv 2303.17651](https://arxiv.org/abs/2303.17651)). But on math, ChatGPT's feedback was "everything looks good" for **94%** of cases, gains were 74.8 → 75.0, and Vicuna-13B could not produce feedback in the required format ([full text](https://arxiv.org/html/2303.17651)). CRITIC, which checks with tools (search, a code interpreter), "consistently enhances" results ([arXiv 2305.11738](https://arxiv.org/abs/2305.11738)). Across 14 open models, Self-Correction Bench measured a **64.5%** blind spot: models fix errors in external input better than the same errors in their own output ([arXiv 2507.02778](https://arxiv.org/abs/2507.02778)).

**Small models are weak verifiers and lenient judges.** With their own fine-tuned verifier, Gemma-7B gained **+0.4** and LLaMA-2-13B **+0.3** on GSM8K. With GPT-4 as the verifier they gained +6.2 and +4.2, and with an oracle +11.1 and +8.8. The authors conclude that performance is "bottlenecked by the verifier rather than the refiner" ([arXiv 2404.17140](https://arxiv.org/html/2404.17140v2)). In "Judging the Judges", Llama-3 8B reached a Scott's pi of **59** while its raw agreement was "well above 80%"; subset means were Gemma-2B **0.26** against Llama3-70B **0.88**; smaller judges lean positive when in doubt ([arXiv 2406.12624](https://arxiv.org/html/2406.12624v6)). In a verification study, a Qwen2.5-72B verifier caught wrong math answers at a true-negative rate of **0.68** on Llama-3.1-8B solutions but only **0.17** on Qwen3-32B solutions; with a fixed GPT-4o verifier, Gemma2-9B closed **75.5%** of its gap to Gemma2-27B ([arXiv 2509.17995](https://arxiv.org/html/2509.17995v1)). A NeurIPS 2026 workshop poster found Qwen2.5-0.5B/1.5B saying "yes" to nearly everything (balanced accuracy **0.50**) ([poster](https://neurips.cc/virtual/2026/168445)), though those models are below TaTi's 2-9B range. Strong judges such as GPT-4 reach over 80% agreement with humans, with documented position, verbosity and self-enhancement biases ([MT-Bench](https://arxiv.org/abs/2306.05685); [position bias](https://arxiv.org/abs/2406.07791v9)). One single-author preprint found that a fresh-session review beat a second same-session review (F1 **28.6 vs 21.7**) but not a single same-session review ([arXiv 2603.12123](https://arxiv.org/pdf/2603.12123)). Treat it as anecdotal.

**What this means for Qwen3.5 9B and Gemma 4 e2b** [I; no model-specific study found]. Expect self-review on closed-form tasks to be neutral or harmful, and expect modest help at best on open writing. Gemma 4 e2b reviewing Qwen3.5 9B is the weak-verifies-strong case that the verification study found worst. Qwen3.5 9B reviewing Gemma 4 e2b is the most promising model-review setup, and it still needs measurement. Because small reviewers are lenient, they mostly cost calls without changing output. The harmful case is a reviewer that says "revise" on a correct answer and a reviser that then breaks it. The gate must therefore count flips in both directions, not only net accuracy. Use deterministic reviewers whenever the criterion is checkable: JSON schema, enum or plan rules, tests, compile, tool-result equality, a quote found in retrieved text, length limits, regex policy.

**Cost on one GPU** (my arithmetic, not measured). With `max_rounds` 2, the worst case is 3 generator calls plus 3 reviewer evaluations. That is 3 model calls with a deterministic reviewer and 6 with a model reviewer, run serially, so roughly 3-6x the latency of one call. The revise prompt (original + draft + feedback) is the one that risks `ContextOverflow` in a 4K-8K window. Show the reviewer the output and task, not the transcript, and put the rubric first, so the prefix stays byte-stable and llama.cpp's prompt cache can reuse it.

### 5.3 The TaTi gap

TaTi has most of the pieces already: `JudgeResult` parsing that treats errors, non-EndTurn finishes, tool calls and bad JSON as `Error` and tells the judge to treat inputs as untrusted (`eval.rs:1669-1715`); deterministic `Check`s; `evaluate_criteria` that mixes checks and a rubric; pairwise judging that alternates sides; `BenchmarkPlan` with baseline comparison; `output_checked`; and `StepError::Paused` with `with_answers`. All of the judging runs offline on saved trajectories. What is missing is an **in-run loop combinator**, a **three-way verdict** (`JudgeResult` is pass/fail), persisted rounds, and per-round usage attribution. Whether a non-agent custom `Step` can raise and persist its own `Interrupt` is unverified, and that matters for `Reviewer::Human`.

### 5.4 Recommended TaTi API (sketch)

```rust
#[non_exhaustive] pub enum Verdict { Accept, Revise { feedback: String }, Reject { reason: String } }

#[non_exhaustive] pub enum Reviewer {
    Validate(Arc<dyn Fn(&serde_json::Value) -> Verdict + Send + Sync>), // host code; default kind
    Checks(Vec<eval::Check>),                                            // over the round's trajectory
    Model { agent: Agent, rubric: String, sees: Sees },                  // opt-in; output_checked verdict
    Human { question: String },                                          // Interrupt "review", Pause v2
    Chain(Vec<Reviewer>),                                                // cheap first; stop at first non-Accept
}
pub enum Sees { Output, OutputAndTask /* default */, Transcript }
pub enum OnExhausted { Fail /* default */, ReturnLast /* flagged */, Escalate /* Human */ }

pub struct Review;   // impl workflow::Step
impl Review {
    pub fn new(generator: impl Step, reviewer: Reviewer) -> Self;
    pub fn max_rounds(self, n: usize) -> Self;          // revise rounds; default 2; 0 = review once
    pub fn on_exhausted(self, p: OnExhausted) -> Self;
    pub fn with_answers(self, a: Vec<(String, serde_json::Value)>) -> Self;
}
#[non_exhaustive] pub enum ReviewOutcome { Accepted, Rejected, Exhausted, Stalled, ReviewerFailed, BudgetExhausted }
// Events: ReviewRoundStarted{node, round}; ReviewVerdict{node, round, kind, verdict, usage};
//         ReviewEnded{node, outcome, rounds, usage}  (ids and counts only, no content)
```

The semantics follow [I]. Round *r* runs the generator as derived run `{run}.{node}.g{r}` and the reviewer as `{run}.{node}.v{r}`. `Revise` appends the feedback as a corrective user message to the next generator input. `Reject` ends the loop at once with a typed error (unrecoverable, for example a policy violation). There is no confidence score, because small-model confidence is not calibrated. **Stall**: if candidate *r+1* equals candidate *r* after normalisation, or the feedback repeats verbatim, the loop ends as `Stalled`, which counts as exhaustion. **Reviewer failure** (model error, or an invalid verdict after the `output_checked` retries) ends as `ReviewerFailed` and goes to the exhaustion policy. It never counts as `Accept`. **Budget**: every call is charged to the shared pool. If the pool runs out, the result is `BudgetExhausted` with the latest candidate flagged unreviewed, never silently accepted. **Exhaustion**: `Fail` is the default and is required for gates that guard side effects. `ReturnLast` is for pure text, flagged in output metadata. There is no "mark failed and continue".

**Composition.** Plan review is `Review(planner, Chain[Validate(plan_rules), optional Human])`, which is section 3.7's repair ladder. Per-item review in a map is `Review(worker, reviewer)` inside the map, so only accepted outputs reach the synthesizer, and rejected or exhausted items appear in the envelope's `failed` list as typed failures, not as text. Reviewing items before synthesis is worth it only when item outputs are checkable by code. Otherwise, review the final answer once, which costs fewer calls. A final-answer guardrail is `Review(final, Validate(..)).max_rounds(0)` with `OnExhausted::Fail`, which matches OpenAI's output tripwire.

### 5.5 Usage example 3: deterministic review around an extraction step

```rust
// Sketch only. Code checks quotes against the source; at most 2 corrective rounds; fail closed.
let checked = Review::new(
        AgentStep::new(extractor).durable(store.clone()),
        Reviewer::Validate(Arc::new(|v| quotes_are_verbatim(v))),   // host-written rule
    )
    .max_rounds(2)
    .on_exhausted(OnExhausted::Fail);
let wf = Workflow::builder("extract", "v1").step("facts", checked).build()?;
```

### 5.6 The model-reviewer gate (proposal, owner to confirm)

The benchmark uses TaTi's `eval::benchmark` with five variants: (A) no review; (B) deterministic review only; (C) B plus same-model self-review; (D) B plus review by the other target model; (E) self-consistency voting with the same call budget as C, where answers can be voted on. It runs on Qwen3.5 9B and Gemma 4 e2b as generators, on one closed-form task, one tool-using task with deterministic success checks, and one open writing task judged pairwise with sides alternated by the strongest available local judge plus a human-labelled subset. The protocol fixes seeds and temperature, uses at least 3 repeats and at least 100 cases per dataset (estimate), and reports accuracy with a confidence interval, flip counts in both directions, extra calls, extra tokens, and p50/p95 wall time on the target GPU.

**Proposed thresholds, which are proposals and not derived from any source.** A model reviewer turns on in a preset only if, on **both** target models: it beats B by **≥ 3 percentage points** absolute with the 95% CI of the delta excluding 0; it does not lose to E at equal call budget; correct→incorrect flips are **≤ half** of incorrect→correct flips; and p95 latency is **≤ 2.5x** that of B. Otherwise it ships opt-in and off. The thresholds were chosen because sub-point deltas are common in the studies above, and repeat noise for small models is of that order. The verdict JSON shape (flat `{"verdict":"revise","feedback":"..."}` vs a tagged enum) should be chosen by measuring decode success on Gemma 4 e2b.

---

## 6. Message history and the final answer: keep pairs intact, render foreign tools as notes, let the last agent answer

**Conclusion.** Each of the owner's two claims holds only in part (6.1). What every API refuses is a *broken* cycle, not a full one. TaTi's `clean()` already removes broken cycles and reasoning on every child transfer. The gap is a receiver whose tool set differs from the sender's. Add a `ToolExchanges { Keep, AsNotes, Drop }` setting beside `HistoryInheritance`, an opt-in `Summary` setting, an automatic `Keep → AsNotes` downgrade, and a `FinalResponder` whose default is that the last agent answers. A supervisor relaying a worker's answer is the costly exception, and LangGraph's own benchmark shows why.

### 6.1 Verdict on the owner's two claims

| Claim | Verdict | Evidence |
|---|---|---|
| "AgentByte passes the full cycle of messages, not half" | **Partly true.** Its shared log holds full cycles, and code enforces pairing: `group_messages` treats a call plus its results as one indivisible exchange and raises `ToolExchangeError` / `PendingToolExchangeError` on orphans, duplicates and unanswered calls (`agentbyte:compaction/grouping.py`). With `format=messages`, the next agent gets those structured pairs. **But the default for both the base and handoff orchestrators is `window="full", format="text"`** (`base.py`, `handoff.py` `_default_history_policy`). That renders history as a single `UserMessage` of `- {source} ({role}): {content}` lines, so an assistant turn that only called tools renders empty: **tool names and arguments are lost**, and tool results survive as text (`_format_history_as_text`, `_format_message_line`). Reasoning never enters the log, because `AssistantMessage` has no reasoning field | [C], source read; AgentByte's tests for text rendering not read |
| "OpenAI does not accept the full cycle" | **Partly true.** No source found shows any API rejecting a *correctly paired* full cycle. What is rejected: **half cycles** (Chat Completions: "messages with role 'tool' must be a response to a preceeding message with 'tool_calls'"; Responses: "No tool output found for function call", "No tool call found for function call output"; Anthropic: `tool_result` must immediately follow its `tool_use`); **reasoning items crossing models or separated from their item** (Responses: "Reasoning items can only be provided as input to the same model that generated them", "provided without its required following item"); and **Anthropic tool blocks when the request declares no tools** ("Requests must define tools when including 'tool_use' or 'tool_result' blocks"). Whether Chat Completions rejects a paired call to a function absent from `tools` was not found either way, so treat it as "not observed" and test it | [D] and user-reported errors, see links below |

The sources for the second row are: [OpenAI community: orphan tool message](https://community.openai.com/t/invalid-parameter-messages-with-role-tool-must-be-a-response-to-a-preceeding-message-with-tool-calls/303653); [Responses dangling call](https://community.openai.com/t/need-help-no-tool-output-found-for-function-call-error-after-function-call-in-responses-api/1245970); [Responses dangling output](https://community.openai.com/t/issue-with-new-responses-api-400-no-tool-call-found-for-function-call-output-with-call-id/1142327); [reasoning across models](https://community.openai.com/t/using-previous-response-id-fails-when-swapping-from-reasoning-non-reasoning-models/1266924); [reasoning without following item](https://community.openai.com/t/one-potential-cause-of-item-rs-xx-of-type-reasoning-was-provided-without-its-required-following-item-error-stateless-using-agents-sdk/1370540); [Agents SDK #2020](https://github.com/openai/openai-agents-python/issues/2020), a reasoning-item 404 after handoff, still reported after a fix; [Anthropic tool-call rules](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls); [Anthropic tools-required error](https://portkey.ai/error-library/tool-definition-error-10488); and LangChain's summary of the pairing contract ([INVALID_TOOL_RESULTS](https://docs.langchain.com/oss/python/langchain/errors/INVALID_TOOL_RESULTS)).

**Local servers check shape, not tool identity.** Ollama's native protocol returns results as `{"role":"tool","tool_name":...}` with no `tool_call_id` documented ([Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling)). Its 400s are about shape, for example a Mistral template rejecting "Unexpected role 'system' after role 'tool'" and Gemma3 rejecting an unknown `index` variant ([continue #9249](https://github.com/continuedev/continue/issues/9249)). llama.cpp returned HTTP 500 on empty tool-call ids until fixes around March 2025 ([llama.cpp #12279](https://github.com/ggml-org/llama.cpp/issues/12279)). For Qwen3.5 on Ollama 0.17.x, a renderer that failed to close `</think>` left later tool calls inside a think block. The symptoms were silent stops and calls appearing as text, not errors; one commenter says v0.19.0 fixed it, unconfirmed ([ollama #14493](https://github.com/ollama/ollama/issues/14493)). Gemma 4 keys tool responses by **name**, with no call id ([Gemma 4 function calling](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4)), so two agents' same-named tools would be indistinguishable. Templates render history calls from the message itself, regardless of the declared tools, so a foreign call usually renders. The risk is that a small model imitates a call to a tool it does not have [I]. TaTi's own notes say Qwen's template drops older reasoning, and that without recent reasoning Qwen3.5 9B repeated tool calls (`docs/design.md` ~236-241).

### 6.2 How the frameworks transfer history

| Framework | Default at transfer | Other modes | Reasoning | Tag |
|---|---|---|---|---|
| OpenAI Agents SDK | Receiver sees the entire previous history | `input_filter(HandoffInputData)`; `remove_all_tools` (does not redact tool text already copied into messages); opt-in beta `nest_handoff_history` summary, skipped when a filter is set | Model-bound on Responses; #2020 shows handoff problems | [D] ([handoffs](https://openai.github.io/openai-agents-python/handoffs/)) |
| MAF handoff | No shared session; "Tool related contents, including handoff tool calls, are not broadcasted"; only user and agent messages | — | Not broadcast | [D] ([handoff](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/handoff)) |
| LangGraph supervisor | `output_mode='last_message'` (only the worker's final response) | `full_history`; `add_handoff_messages` default True; maintainers now recommend building the supervisor with tools directly | n/a | [D] ([reference](https://reference.langchain.com/python/langgraph-supervisor/supervisor/create_supervisor); [README](https://github.com/langchain-ai/langgraph-supervisor-py)) |
| AgentByte | `full` + `text` (flattened) | `recent` (never splits an exchange), `run` (earlier turns condensed); formats `messages/markdown/json`; agent-as-tool `ContextStrategy` default `identity`, `full` removes the in-flight delegation | None in log | [C] |
| Strands Rust | Subagent context `all` via `fork_messages` drops reasoning, injected blocks and unanswered calls | `no_tools` keeps text only and escapes `<parent_context>` tags; `last_messages` trims at valid points | Dropped | [C] (`subagent.rs:687,727`) |
| TaTi | `HistoryInheritance::None` (task only) | `LastUserTask`, `Recent(n)`, `Full`, `Custom`; `clean()` on every mode; delegation children only, no handoff | Dropped by `clean()`; on the wire, sent only for turns after the latest user message, opaque only for the same provider and model | [S] history tests; [C] `clean()` |

Every framework that passes structure drops reasoning and keeps only answered calls. MAF and `remove_all_tools` go further and strip tools. **None renders foreign tool exchanges as text notes while keeping their content** [I]. `AsNotes` would be new.

### 6.3 Who answers the user

Swarm and handoff designs let the last agent answer directly: OpenAI handoffs (output guardrails apply to the agent that produces the final output), MAF handoff (`output_from` defaults to all participants), LangGraph swarm, Strands `delegate: true`, and AgentByte's default. Supervisor designs relay through the supervisor. LangGraph's benchmark found swarm slightly ahead of supervisor and attributed the gap to "translation", the supervisor paraphrasing workers, which also cost more tokens. Removing handoff messages from worker state and adding a `forward_message` tool gave the supervisor **a nearly 50% increase** on that benchmark ([LangChain](https://www.langchain.com/blog/benchmarking-multi-agent-architectures)). The tool forwards a worker's last message verbatim to avoid "misrepresentation of the worker's response through paraphrasing" ([README](https://github.com/langchain-ai/langgraph-supervisor-py)). AgentByte's `FinalResultPolicy` offers all three styles: a preferred agent, a reserved finalisation turn on exhaustion, and a synthesizer that runs once and is excluded from routing (spec 0065), with sentinel stripping (`policies.py`, `base.py` ~161-179, ~408-548). So the owner's observation that frameworks "often have a last agent relay the final response" describes supervisor designs. In handoff designs, the last agent *is* the answerer, and relaying is the measured weakness. On one local GPU, a relay adds a full prefill of the longest transcript to the critical path, and a 9B or e2b paraphrase is a likely source of dropped numbers and citations [I]. Persona consistency and safety are the legitimate reasons to relay. Both are cheaper as a `Review` that approves or asks for a rewrite than as a mandatory rewrite.

### 6.4 Recommended TaTi API (sketch)

```rust
#[non_exhaustive] pub enum ToolExchanges {
    Keep,                            // structured pairs (today's behaviour)
    AsNotes { result_chars: usize }, // "[agent X used search(query=..) -> result: ..(truncated)]"
    Drop,                            // user/assistant text only
}
#[non_exhaustive] pub enum Condense { Off, Summary { agent: Agent, max_tokens: usize } } // opt-in, 1 call
pub struct Transfer { pub window: HistoryInheritance, pub tools: ToolExchanges, pub condense: Condense }

#[non_exhaustive] pub enum FinalResponder {
    LastAgent,                                     // default
    Forward { from: String },                      // verbatim, zero model calls
    Synthesize { agent: Agent, history: Transfer }, // exactly one extra call, opt-in
}
// AgentTool / DelegateTool / SubagentTool gain .transfer(Transfer); default unchanged.
```

**Invariants after every mode**, extending `clean()`: no system messages; no `reasoning` or `opaque_reasoning`; every remaining `tool_calls` id has exactly one following result; no tool message without its call; the in-flight handoff or delegation call and its result excluded; transfer-tool messages excluded (LangGraph gained accuracy by removing them); history ends on a user or assistant text turn; tool-result text truncated to budget in `AsNotes`. **Downgrade rule**: `Keep` stays structured only for exchanges whose tool names are all in the receiver's tool set. Every other exchange becomes `AsNotes`, and an event records the downgrade. A receiver with zero tools never receives `tool_calls`, which avoids Anthropic's tools-required 400, the small-model imitation risk on Ollama, and Gemma 4 name collisions. **Default compatibility**: the downgrade is automatic in the new `HandoffStep`. For existing delegation tools, `Full` without an explicit `Transfer` must stay byte-identical to today, because the downgrade is a behaviour change (D18). `HandoffStep` runs agent A until it calls an enum-constrained `transfer_to_<B>`, then starts B with B's `Transfer` plus the handoff reason as a note. A never resumes. Sentinels are stripped from the returned answer. The `AsNotes` format is a proposal with no precedent, and whether it costs task success compared with `Keep` is unmeasured (T-X2).

### 6.5 Usage example 4: supervisor forwarding a worker verbatim

```rust
// Sketch only. The supervisor routes; the chosen worker's last text is returned byte-identical.
let step = HandoffStep::new(registry)
    .entry("supervisor")
    .allow("supervisor", &["researcher", "coder"])
    .final_responder(FinalResponder::Forward { from: "researcher".into() });
```

---

## 7. Crash and cancellation matrix: every cell is at-least-once or escalated, never exactly-once

**Conclusion.** There are now fourteen failure points; the five new ones are in bold. Each one either resumes inside TaTi's existing at-least-once guarantees or ends in a typed error or a caller decision. None depends on exactly-once behaviour, and none fails silently. Rows marked *proposed* depend on the derived-run mechanism (3.3) and on tickets that do not yet exist in code.

| Failure point | Persisted | Retried / resumed / escalated | Guarantee |
|---|---|---|---|
| Planner output invalid | Nothing until `{run}.p{n}` completes | One corrective round; then explicit fallback or terminal `InvalidPlan` | Bounded; *proposed* |
| Crash before step start | Previous completed entry | Resume at next node | Exact |
| Crash between step start and result persistence | `Running` + attempt; durable steps journal `ToolStarted` | Non-durable: attempt+1, same key. Durable tool op: `RecoveryRequired`. Model op: re-request | At-least-once; uncertain effects escalated. How a `ToolRecovery` decision reaches an `AgentStep` inside a workflow is unproven (T2) |
| Crash after persistence | Completed entry | Resume at next node | Exact |
| Crash while paused | `Pause` v2; `CheckpointStatus::Paused` | Re-surface; rebuild with answers; same run id | Survives; waiting call reruns from its start; nested pass-through *proposed* |
| Crash during existing `parallel` group | Completed prefix only | Whole group reruns; durable `AgentStep` children with a completed record return it without a model call [C, untested] | At-least-once for non-durable members |
| **Crash mid-map** | Per-item records under `{run}/{node}/{item_id}` (via durable `AgentStep` items, or per-child entries per D14) | Completed items not rerun; the one in-flight item (concurrency 1) reruns with attempt+1 and the same key; changed item list refused with `Mismatch` | At-least-once per item; *proposed* (T10) |
| **Cancel during map** | Completed item records; `Cancelled` if observed | In-flight item token cancelled; not resumed | Completed items kept; effects of the cut item may have happened |
| **Crash between review rounds** | Completed `{node}.g{r}` and `{node}.v{r}` derived runs | Resume at round *r+1*; round count re-derived from records, so `max_rounds` holds across restart; an in-flight generator or reviewer call is re-requested | At-least-once per round; *proposed* (T14) |
| **Reviewer failure** | `ReviewVerdict` event; generator output of that round kept | `ReviewerFailed` → exhaustion policy (`Fail` default; `ReturnLast` flagged); never `Accept`. A later resume reruns only the failed reviewer round | Fails closed; *proposed* (T13) |
| **Synthesizer input overflow** | Map envelope (completed node) | Deterministic estimate before the call; batched reduce ≤ 2 levels; then `SynthesisTooLarge` or `Truncated{dropped}` by item order per option; a crash during synthesis reruns only the synthesizer | Never silent; never truncates mid-item; *proposed* (T12) |
| Parent cancel while child mid-call | `Cancelled` if observed; usage flagged `usage_incomplete` | Child token cancelled; not resumed; new run id | Effects may have happened; SIGKILL before recording loses cancel intent |
| Cancel during approval or human review | `Paused` or `Cancelled` | Cancelled runs refused on resume | Process kill leaves it `Paused` |
| Restart with changed plan, registry or topology | Input, `workflow_version`, structure | `verify` → `Mismatch`; registry fingerprint in `workflow_version` (*proposed*) | Refused, never migrated |

---

## 8. Kritrim OS adoption map: none of the three patterns is needed now; deterministic review is the nearest fit

**Conclusion.** Very little of the Kritrim harness should be replaced, and the three new patterns do not change the migration order. Kritrim does not depend on TaTi. Its `crates/harness` has only `serde`, `serde_json` and `sha2`, and `import_direction.rs` fails the build if `tokio` or `reqwest` appear (KO:`crates/harness/tests/import_direction.rs`). TaTi can therefore live only in the root crate or a new adapter crate. Adoption was deferred on the record: Brain build-plan decision 18 (2026-12-15); spec 0005 row 2026-12-16 ("adopting tati would change request construction for every cassette"); spec 0022 row 2026-12-18, which was based on TaTi's own assessment, "not a head-to-head run", and states that nothing in S15c-S16 depends on it.

### 8.1 Does Kritrim need each pattern now? (all inference [I])

| Pattern | Kritrim need today | Reason |
|---|---|---|
| (a) Plan, map, synthesize | **No** | No planner or sub-agents in any spec. The Brain job queue (`brain_jobs`, leases, idempotency keys) already gives per-item durability across jobs; a TaTi map inside a job would duplicate it |
| Handoff, `ToolExchanges`, `FinalResponder` | **No** | A specialist persona is prompt layering on one model call, not a transfer of control. The chat loop has one agent, so there is no history to hand over |
| (b) `Review` with deterministic checks | **Plausible, after migration slice 2** | Brain agents already do "checked output plus one corrective retry" with code-side checks: the persona creator (checked JSON, banned-pattern lint, one retry, never persisted without user approval); the router chat arm (checked JSON, one retry); the rule proposer (verbatim-quote and number checks in code). The consumer notes list "a hard code-side validator hook" as a wanted capability. `Review(step, Validate(rule::check)).max_rounds(1)` is the same shape, and `Reviewer::Human` maps to the persona approval |
| Model reviewer | **No** | Kritrim's rule is that code, not the model, validates proposals. That matches the evidence in 5.2 |

Adopting `Review` in Kritrim has one hard condition: the corrective message must reproduce `ask_checked`'s fixed retry bytes exactly, or cassette replay breaks. It belongs after slice 2, behind the same byte-identical gate.

### 8.2 Component map

| Kritrim component | Nearest TaTi feature | Class |
|---|---|---|
| `harness::agent::{ask, ask_checked}` | `Agent`, `output_checked`; later `Review(Validate)` | **Keep now; adapt later** behind a flag. TaTi requests lack `num_ctx` and `priority` |
| Model port `ChatModel`/`CompletionRequest` | `tati::model::ChatModel`, `ChatRequest.extra` | **Adapt**: TaTi `ChatModel` over Kritrim's gated model |
| Native Ollama and llama.cpp adapters | `OpenAiCompatClient` | **Keep**: native `/api/chat` sets `num_ctx`/`think`/`format` |
| Chat run loop, profiles, limits | `Agent::run`, `RunLimits`, hooks | **Keep** |
| Context assembly (tiered, Soul/pins, Czech estimator) | `ContextPolicy`, `TokenEstimator` | **Keep**; inject Kritrim's estimator if TaTi agents are used |
| Tool approval (10-minute in-memory wait) | `Pause`, durable answers | **Keep**; adapt only if approvals must survive restart (no spec requires it) |
| Cancellation (`CancelToken`) | `CancellationToken` | **Adapt**: bridge both ways |
| Run manager, SSE, session store, fenced commit | `Session`/`SessionStore` | **Keep** |
| Job queue and leases | `CheckpointStore::claim`, idempotency key | **Keep queue; adapt** step execution |
| `ModelGate` with priority and preemption | `ConcurrencyLimit` (FIFO) | **Keep**; wrap as `ChatModel` |
| Retry (job attempts, `shrink_window`) | `Retry` middleware | **Keep**; do not stack both |
| Single-purpose Brain agents with code validators | `Workflow` of `AgentStep`; `Review(Validate)` | **Keep validation code; adapt the shell** |
| Deterministic blocking steps | `function_step` | **Keep** |
| Cassette/bench and statistics | `MockModel`, `eval` | **Keep**; adapt only a trajectory recorder via `Hook` |
| Content-free event surface | `AgentEvent`, `WorkflowEvent` | **Adapt**: filter at the adapter; new review/map events must stay content-free |
| Persona policy, Soul, memory, proposals | `memory::*` | **Keep** |
| Delegation, planner, handoff, map, final responder | Sections 3-6 | **None today** |

### 8.3 What belongs in TaTi versus Kritrim

| Belongs in TaTi (reusable) | Stays in Kritrim OS |
|---|---|
| Step-runner contract plus store conformance kit | Brain job kinds, ordering, key formats, `not_before`, dead letters, schema |
| Typed handoff; bounded plan/validate/revise; `map`, join policies, synthesizer envelope | Persona and Soul layering, `ReadPolicy`, proposals, probation, delete-forever suppression |
| `Review` combinator, `Verdict`, reviewer kinds, round cap, fail-closed rule | The validators themselves (`rule::check`, banned-pattern lint, verbatim-quote and number checks) |
| Transfer contract: `HistoryInheritance` × `ToolExchanges`, `clean()` invariants, `FinalResponder` | Chat-over-background priority policy |
| Propagated cancellation and budget accounting | Tiered context, Czech factor, executor leases, SSE, outbox, bench statistics |
| Later: optional admission trait (default FIFO); model-call record/replay seam | Trajectory and reward export; native Ollama request shaping |

### 8.4 Lowest-risk migration order (unchanged)

| Step | Content | Gate | Risk |
|---|---|---|---|
| 0 | Decision record: missing spec 0005 entry for the TaTi dependency; acceptance contract (`cargo test -p kritrim --features bench --test extract_wrapper`; committed `scores.jsonl`/`result.json` replay byte for byte) | Owner decision | None |
| 1 | Adapter crate, off by default: TaTi `ChatModel` over the gated model; prove a TaTi request maps to the same `CompletionRequest` bytes (`think`, temperature 0, seed 7, `num_ctx`, `max_output_tokens`, priority) | Request-equality test | Answers the riskiest question first |
| 2 (**first slice**) | Fact extractor through a one-step TaTi workflow; `ask_checked`'s one retry reproduced exactly | S2 byte-identical replay | Low blast radius |
| 3 | Host SQLite `CheckpointStore` (lease token as claim, `brain_jobs.idempotency_key` as key) | Existing runner preemption tests pass unchanged | Needs conformance kit (T6) |
| 3b (optional, new) | One proposer or creator agent wrapped in `Review(Validate)` | Same replay gate; event surface stays content-free | Low-medium |
| 4 (optional) | Two-step extract → episode workflow per tick | `restart_mid_job` double-episode fixture | Medium |
| Never in phase one | Chat loop, approval, context assembly, executors, gate, bench port | n/a | n/a |

Kritrim needs from TaTi, in priority order: a stable API or pinned revision; no default-feature dependency growth; native `num_ctx` (or confirmation that `extra` suffices, unverified); a per-step crash contract that maps to lease expiry and attempts; later an admission trait and a replay seam. reqwest 0.13 (TaTi) vs 0.12 (Kritrim, unverified) and sync Kritrim tools vs async TaTi tools remain unresolved.

---

## 9. Delivery plan: one dependency-ordered list of draft tickets

**Conclusion.** The smallest slice that validates the architecture is still T2, the nested derived-run spike with a real kill test. Everything else builds on its outcome. History tickets (T7, T8) and the review combinator (T13) need no planner and can start early. Five tickets marked **[M]** are measured or exploratory, and they replace estimates with the owner's data. All are DRAFTS. "#13" is the existing one-line backlog issue; no existing ticket is edited. Every ticket keeps default behaviour unchanged, adds no dependency, and runs clippy and tests with and without `--all-features` (`AGENTS.md`).

| # | Ticket | Deps | Observable acceptance | Tests | Risk |
|---|---|---|---|---|---|
| T1 | Design note (docs only): orchestration section in `docs/design.md`; decisions D1-D21 recorded; stale roadmap lines marked | — | Merged; each decision has an owner answer; #13 links it | none | Low |
| T2 | **First slice.** Derived-run nested step spike | T1 | (a) SIGKILL mid nested step, then resume reruns only the in-flight nested node with attempt+1 and the same key; (b) paused nested durable `AgentStep` resumes with answers; (c) parent cancel marks the derived run `Cancelled`; (d) changed nested input refused with `Mismatch`; (e) derived ids pass `RunId` validation | Subprocess worker as in `workflow_graph.rs`; mock models | Medium; on failure, use D4's additive field or reopen D1 |
| T3 | Step timeout and `parallel_bounded(n)` (opt-in) | — | Defaults behave as today; a timed-out step is never recorded as completed; never more than n in flight | Minimal fake clock (none exists) | Medium |
| T4 | Usage roll-up in step outputs, `usage_incomplete` propagated | — | Three-step workflow reports summed usage; cancelled step reports incomplete | `workflow_agent.rs` | Low |
| T5 | Missing-test pins: durable root with delegation, killed mid-child (`RecoveryRequired`, cost of `Retry`); **parallel group with durable `AgentStep` children re-run returns saved answers with zero new model calls; function children re-run** | — | Both behaviours pinned by tests and documented | SIGKILL; call counters | Low; may reveal a bug |
| T6 | Store conformance kit and fault-injection helpers | — | File stores pass; a deliberately broken store fails named cases | Reusable suite | Low |
| T7 | History H1: `ToolExchanges {Keep, AsNotes, Drop}` and opt-in `Condense::Summary` on `AgentTool`/`DelegateTool`/`SubagentTool` | — | Default byte-identical; property test over random histories: no orphan result, no unanswered call, no reasoning, no system message; `AsNotes` has no `tool_calls` or tool role and each note names tool and truncated result; `Drop` keeps text only; in-flight call absent in every mode | Property tests | Low |
| T8 | History H2: automatic `Keep → AsNotes` downgrade, with event | T7 | Disjoint-tool receiver gets notes; superset receiver gets structured calls; zero-tool receiver never gets `tool_calls`; opt-in for existing tools per D18 | Unit tests | Low |
| T9 | Plan type `Plan{stages, synthesize}` and deterministic validator (pure) | T1 | Each of the eight checks in 4.5 has a rejecting test with a distinct error; unknown agent is an error, never a fallback; `max_items` enforced in Rust | Table-driven, no model | Low |
| T10 | Bounded `map` with per-item durability | T2, T3, T5 | Five items, concurrency 1: never more than one in flight; crash after item 3, then resume, runs only items 4-5 (5 worker calls total) with output equal to an uninterrupted run; changed item list → `Mismatch`; `max_items` exceeded fails before any worker call; default options reproduce today's `parallel` failure semantics | Gate-recording test; kill test | Medium |
| T11 | Join policies `AllOrFail`/`Quorum`/`BestEffort` and item timeout | T10 | `AllOrFail` cancels siblings (mirrors `a_failing_child_cancels_its_siblings_and_fails_the_group`); `BestEffort` with 1 of 4 failing completes with that id and error in `failed`; `Quorum{3}` with 2 of 4 failing → `QuorumNotMet{ok:2, required:3}`; timeout → `failed` kind `Timeout`; one event per item start and finish | Unit and workflow tests | Low |
| T12 | `SynthesizeStep`: envelope and batched reduce | T10, T4 | When it fits: exactly one call whose prompt has each ok item's id and summary plus the `failed` list; when it overflows: every prompt ≤ window (recording model) and levels ≤ 2; otherwise `SynthesisTooLarge` or `Truncated{dropped}`, never silent; no transcript text in any synthesizer prompt | Recording mock model | Medium |
| T13 | Review R1: `Review` combinator, `Verdict`, `Validate`/`Checks`/`Chain`, `OnExhausted`, stall, fail-closed, usage, events | T1, T4 | Reject-then-accept returns round-1 output with 2 verdict events and `Accepted, rounds: 2`; always-`Revise` with `max_rounds=2` → exactly 3 generator calls and 3 evaluations, then `Fail` or flagged `ReturnLast`; identical candidates → `Stalled` early; `Reject` → typed error; erroring reviewer → `ReviewerFailed`, never `Accepted`; small budget → `BudgetExhausted` and usage equals the per-round sum | Mock models, validators | Low-medium |
| T14 | Review R2: durable rounds and `Reviewer::Human` via Pause v2 | T2, T13 | Kill after round-1 verdict: restart resumes at round 2, generator calls across both processes = rounds + 1, cap holds; human `Revise` feeds feedback to round 2; stale or duplicate answer ids rejected; invalid verdict answer → typed error without consuming the pause | SIGKILL; pause tests | Medium (non-agent `Interrupt` unverified) |
| T15 | `HandoffStep` with `Transfer` and `FinalResponder` (old ticket 7 + H3) | T2, T8, T9 | Invalid target is a typed error; hop cap terminal; A never resumes; handoff call and result absent from B's history; `LastAgent` returns B's text; `Forward` returns the worker's text byte-identical with zero extra calls (call count asserted); `Synthesize` makes exactly one call; kill between hops resumes at the next hop | Scripted mock; subprocess kill | Medium |
| T16 | `PlanRunner` v1: plan, review, execute `One` stages sequentially | T2, T3, T4, T9, T13 | Invalid output twice → `InvalidPlan` (no silent fallback); registry change on resume refused; restart mid-plan reruns only the in-flight step; budget exhaustion returns a partial-result error | Mock planner outputs; kill test | High |
| T17 | `PlanRunner` v2: `Stage::Map` + synthesizer, replan with no-progress check | T16, T10, T11, T12 | Valid plan compiles to map + synthesize in the derived run; crash mid-map behaves as T10; replan cap holds across restarts; identical replan rejected | Kill tests | Medium |
| T18 | Review R3: `Reviewer::Model` (opt-in) and plan/per-item wiring | T13, T16, T11 | Invalid model verdict after N tries → `ReviewerFailed`; validator rejecting an unknown agent feeds back and the second plan is accepted; a rejected map item reaches the synthesizer as a typed failure | Mock models | Medium |
| T19 | Orchestration observability: events and spans for plan, hop, item, review round, replan, pause, recovery, downgrade, truncation (ids and counts only) | T15, T16, T13, T10 | Spans nest under the parent run; no content recorded | Trace tests | Low |
| T20 | Guide, runnable durable example, release checklist, backwards-compat tests | Release-blocking set | Examples feature-gated; legacy checkpoints load | Doc tests | Low |
| T-X1 [M] | Single-GPU calibration on the owner's GPU: 1/2/4 concurrent requests and a two-model swap on Ollama and llama.cpp | — | Measured TTFT, tokens/s, VRAM, load time, and whether a dropped connection frees the slot replace estimates in 3.7 | Benchmark | None to code |
| T-X2 [M] | Live template replay (H4) on Ollama `/v1`, `/api/chat` and llama-server with Qwen3.5 9B and Gemma 4 e2b (ignored-by-default) | T7, T8 | Each mode returns HTTP 200 and a non-empty answer; broken histories rejected by TaTi before sending; record server behaviour on broken and foreign-call histories; rate of calls to undeclared tools over N runs; small `AsNotes` vs `Keep` success eval | Integration | Low |
| T-X3 [M] | Fan-out measurement on a fixed 6-item extraction task | T10, T12, T-X1 | Wall time, tokens and score for single agent, sequential map + synthesizer, map at concurrency 2; concurrency default raised only if 2 beats sequential on wall time at equal score | Benchmark file | None to code |
| T-X4 [M] | Planner reliability on both models, thinking on/off | T16, T-X1 | Proposed gate: one-sided lower bound ≥ 0.90 on "valid plan or typed terminal error, no hang or silent fallback", and 100% of failures typed; else ship planner as experimental | Benchmark | May fail on 2B model |
| T-X5 [M] | Reviewer gate (R4) as in 5.6 | T13, T18, T-X1 | Committed plans and snapshots per model; comparison report; preset default changed only if the gate passes | `eval::benchmark` | Thresholds need owner sign-off |

Kritrim-side work (steps 0-3b in 8.4) is owned in the Kritrim repo and is not a TaTi ticket.

---

## 10. "Full orchestration" defined: bounded, resumable, typed, honest

**Conclusion.** "Full orchestration" for TaTi means bounded, resumable, typed and honest. It does not mean parity with Temporal or LangGraph as a general workflow engine. Of the three new patterns: **transfer history and the final responder** are release-blocking because `HandoffStep` is. **The deterministic `Review` combinator** is release-blocking because the planner's repair ladder and human plan sign-off are built on it. **The map** ships in a release-blocking minimal form (concurrency 1, per-item checkpoints, all three join policies, the envelope with a typed overflow error). Model reviewers, batched reduce and summaries come later.

| Release-blocking | Later |
|---|---|
| `HandoffStep` with hop cap, `Transfer` (`ToolExchanges` + downgrade + `clean()` invariants) and `FinalResponder::{LastAgent, Forward, Synthesize}` | `Condense::Summary`; model-chosen `Forward` target via enum tool |
| `PlanRunner` with `Plan{stages, synthesize}`, registry validation, review-based repair ladder, replan cap, typed terminal errors | Model-written DAGs compiled to stages; mid-run mutation; cycles |
| `map` (concurrency 1, `max_items`, item timeout, per-item checkpoints), `AllOrFail`/`Quorum`/`BestEffort`, envelope with failure list and `SynthesisTooLarge` | Batched reduce (2 levels) and `TruncateByOrder`, after T-X3 shows a need; concurrency > 1 after T-X1/T-X3 |
| `Review` with deterministic reviewers, `max_rounds`, exhaustion, stall, fail-closed, durable rounds, `Reviewer::Human` | `Reviewer::Model` defaults (opt-in exists, off until T-X5 passes) |
| Plan identity survives restart; per-step timeout; bounded `parallel`; budget roll-up | Priority admission trait; record/replay seam; swap scheduler |
| `Pause` v2 pass-through; cancel to derived runs; crash matrix (section 7) covered by tests including real kills | Cross-process cancel; pending-approvals inbox |
| Content-free spans and events; guide and example; conformance kit; legacy checkpoints load | Orchestration eval trajectories; child event forwarding; journaled delegated children |

**Explicit non-goals**: exactly-once side effects; instant cancellation of running tools (cooperative; `SETTLE` is 100 ms for async tools); durable timers without a live process; sagas and compensation; deterministic code replay (unless the owner reverses D12); a hosted service, or SQLite as a store inside TaTi.

---

## 11. Open decisions

**Conclusion.** Twenty-one decisions, each with a recommendation. D13-D21 are new in this round.

| # | Decision | Recommended |
|---|---|---|
| D1 | Thin layer or separate executor | **Thin layer** |
| D2 | Handoff representation | **Enum-typed target, validated in Rust; no sentinel** |
| D3 | New `Pause` shape for handoff or review | **None**; human review is an ordinary `Interrupt` |
| D4 | Plan persistence | **Derived runs; additive field only if T2 needs it** |
| D5 | Journal delegated children | **No; side-effecting specialists are steps** |
| D6 | Plan identity | **Version + embedded plan; digest is a separate dependency decision** |
| D7 | Wall-clock semantics across restart | **Per-step/per-item timeouts plus optional absolute deadline** |
| D8 | Default fan-out and map concurrency | **1; host raises after T-X1/T-X3** |
| D9 | Cross-process cancel and approvals inbox | **Later** |
| D10 | Priority admission in TaTi | **Host wraps `ChatModel`** |
| D11 | Plan-level eval trajectories | **Events now; trajectories later** |
| D12 | Deterministic orchestration replay | **Stay out** |
| D13 | `map` as a new node kind (changes checkpoint `structure`) or a `Step` owning a derived run | **Step owning a derived run**, pending T2 |
| D14 | Per-item durability via durable `AgentStep` items or per-child checkpoint entries | **Durable items first (T5 pins it); additive `#[serde(default)]` entries only for non-agent workers if needed** |
| D15 | Default join policy | **`AllOrFail`** (today's semantics) |
| D16 | Model-reviewer default and gate thresholds | **Off; thresholds in 5.6 need owner confirmation** |
| D17 | Verdict JSON shape for weak models | **Decide by measured decode success on Gemma 4 e2b** |
| D18 | Automatic `Keep → AsNotes` downgrade for existing delegation tools | **Automatic in `HandoffStep`; opt-in on existing tools until a minor release decides** |
| D19 | Default final responder | **`LastAgent`** |
| D20 | `Summary` condensing | **Opt-in, later** |
| D21 | What a model reviewer sees by default | **`OutputAndTask`** (smaller, cache-stable; weak evidence for separate context) |

---

## 12. What is unverified

**Conclusion.** The design rests on code reading and docs for the comparators, on source reading without tests for several TaTi claims, and on estimates for every number tuned to the owner's hardware. Each item below has a ticket or a stated way to close it.

| Item | Why unverified | Closed by |
|---|---|---|
| Derived-run ledger, pause pass-through, `ToolRecovery` reaching an `AgentStep`, `RunId` charset use, `serde_json` key order | Inference | T2 |
| Durable `AgentStep` children replaying saved answers in a re-run group | Source only (`agent_step.rs`, `store.rs`, `durable.rs`); no test | T5 |
| Delegated children not journaled; parallel `JoinAll` single task, unbounded | Code-read | T5, T3 |
| Non-agent `Step` raising and persisting its own `Interrupt` | Constructor visibility and checkpoint handling not checked | T14 |
| Which token estimator TaTi uses for budgets; per-item record cost on `FileCheckpointStore` and SQLite | Not checked or measured | T12, T10 |
| Qwen3.5 9B and Gemma 4 e2b chat templates | huggingface.co blocked; templates not downloaded; behaviour on orphan tool messages and foreign calls unknown | T-X2 |
| Chat Completions rejecting a paired call to a function absent from `tools` | No source either way | T-X2 (or a hosted test) |
| Anthropic thinking-signature rules across models; OpenAI Agents SDK item conversion at handoff | Not fetched; GitHub blocked | Open |
| GitHub REST/GraphQL blocked for several repos; docs.langchain.com and arxiv.org fetched as summaries | Wording paraphrased; details may be lost | Re-read raw pages |
| Versions: LangGraph 1.2.24 released vs `main` 1.3.5; OpenAI 0.26.1 released vs `main` 0.28.0 (examples read on `main`, untagged); MAF tags vs orchestrations package 1.4.2; no commit hashes for these three | Conflicting or unpinned | Pin before citing in docs |
| LangGraph: per-task pending writes on resume, graph-wide `Send` concurrency, default recursion limit, `langgraph-reflection` | Not retrieved | Open |
| MAF: participant failure in `ConcurrentBuilder`; whether an agent can answer a plan review; behaviour at `max_reset_count` | Undocumented, not verified in source | Open |
| AgentByte: second-round files staged from the device, commit not re-confirmed; text-rendering tests and termination classes unread; comparator tests read, not run | Partial reading | Open |
| Strands: `interventions/registry.rs` retry bound; `LocalFileStorage` atomicity | Not read | Open |
| Ollama Qwen3.5 renderer fix in v0.19.0; Ollama `format` with thinking off on TaTi's path | Single-commenter claims | T-X2 |
| GPU concurrency and swap times on 8-12 GB cards; reviewer-loop and relay latency | **No measurements**; only an A100 benchmark | T-X1, T-X3, T-X5 |
| Planner limits, `max_items` 8, `max_rounds` 2, gate thresholds (3 pp, 2.5x, flip ratio, 0.90 bound) | **Estimates and proposals**, not measurements | T-X3, T-X4, T-X5; owner sign-off |
| Model-specific reviewer or fan-out results for Qwen3.5 9B / Gemma 4 e2b | No study found; Anthropic and scaling results are frontier or mixed models | T-X3, T-X5 |
| `AsNotes` effect on task success; note format | No precedent; unmeasured | T-X2 |
| Issue #13 content | One line read via summarising fetch | Owner |
| Local checkout equals `main` | By size and mtime, not content diff; branches and stash unread | `git diff` |
| Kritrim: `crates/brain`, `storage/runs.rs`, bench checkers, root `Cargo.toml` unread; `extra` carrying `num_ctx`; reqwest versions | Not read | Kritrim steps 1-2 |
| Some TaTi docs are stale | Report follows code | T1 |

---

## Conclusion

The second round makes the design simpler, not larger. All three patterns are bounded combinators over one mechanism, derived resumable runs. Each borrows its safety from rules TaTi already enforces: at-least-once nodes, stable keys, `RecoveryRequired`, `clean()`, `Pause` v2. The real shift is in what "orchestration" should promise on a single consumer GPU. Not speed, because fan-out queues. Not self-improvement, because small models review leniently and break correct answers. Not faithful relaying, because paraphrase is where supervisor designs lose. What TaTi can honestly promise is context isolation, code-checked acceptance, and verbatim hand-back, each with a typed failure when it cannot deliver.

That also reframes the owner's two observations. The failure to guard against is not passing "too much" history but passing *broken* or *foreign* history. And the last agent answering is the better default, not a quirk. For Kritrim, the practical consequence is restraint. Nothing here should move ahead of the adapter and byte-identical replay slices. The first orchestration piece worth adopting is the least glamorous one: a deterministic review loop around agents that already validate in code.

---

## 13. Sources

**TaTi** (commit `28e6134…`), base `https://github.com/kritrim-intel/tati/blob/28e61342691d342916c0fdde21855963a04fc43c/`. Files: `src/workflow/{run,step,checkpoint,agent_step,schema,mod}.rs`; `src/agent/{mod,as_tool,delegate,subagent,history,builder,plugin}.rs`; `src/runtime/{executor,pause,hook,limits,context,event}.rs`; `src/session/{store,durable,journal,mod}.rs`; `src/tool/{mod,tree,middleware}.rs`; `src/model/{retry,router,openai,dialect}.rs`; `src/output.rs`; `src/eval.rs`, `src/eval/{pairwise,benchmark}.rs`; `docs/roadmap/*`; `docs/guide/5-multi-agent/03-workflow.md`; `docs/design.md`; `AGENTS.md`; tests named inline. Issue [#13](https://github.com/kritrim-intel/tati/issues/13).

**Kritrim OS (local):** `crates/harness/{Cargo.toml,tests/import_direction.rs,src/agent,src/run,src/context}`; `apps/server/src/{brain_runner.rs,runs/{manager,gate}.rs,storage/store/brain_jobs.rs,exec.rs}`; specs 0005 and 0022; slice plans S15a/S15c; project doc `docs/design/brain-final-spec-and-build-plan.md`.

**AgentByte** (`7b39454`; second-round files staged 2026-12-20): `orchestration/{handoff,plan,base,policies}.py`, `compaction/grouping.py`, `messages.py`, `agents/agent_as_tool.py`, `llm/ollama/chat.py`, `workflow/core/{runner,models}.py`, `workflow/steps/step.py`. **Strands Rust** (`7fbb3f8`): `multiagent/{mod,spec}.rs`, `vended_tools/subagent.rs`, `docs/{PARITY,DIVERGENCES}.md`.

**LangGraph:** [workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents); [fault tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance); [types.py](https://github.com/langchain-ai/langgraph/blob/main/libs/langgraph/langgraph/types.py); [checkpointers](https://docs.langchain.com/oss/langgraph/checkpointers); [interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts); [create_supervisor](https://reference.langchain.com/python/langgraph-supervisor/supervisor/create_supervisor); [langgraph-supervisor-py](https://github.com/langchain-ai/langgraph-supervisor-py); [benchmark blog](https://www.langchain.com/blog/benchmarking-multi-agent-architectures); [INVALID_TOOL_RESULTS](https://docs.langchain.com/oss/python/langchain/errors/INVALID_TOOL_RESULTS); [releases](https://github.com/langchain-ai/langgraph/releases).

**OpenAI Agents SDK:** [multi-agent](https://openai.github.io/openai-agents-python/multi_agent/); [handoffs](https://openai.github.io/openai-agents-python/handoffs/); [guardrails](https://openai.github.io/openai-agents-python/guardrails/); [running agents](https://openai.github.io/openai-agents-python/running_agents/); [human in the loop](https://openai.github.io/openai-agents-python/human_in_the_loop/); examples [research_bot manager](https://github.com/openai/openai-agents-python/blob/main/examples/research_bot/manager.py), [planner](https://github.com/openai/openai-agents-python/blob/main/examples/research_bot/agents/planner_agent.py), [writer](https://github.com/openai/openai-agents-python/blob/main/examples/research_bot/agents/writer_agent.py), [parallelization](https://github.com/openai/openai-agents-python/blob/main/examples/agent_patterns/parallelization.py), [llm_as_a_judge](https://github.com/openai/openai-agents-python/blob/main/examples/agent_patterns/llm_as_a_judge.py); [issue #2020](https://github.com/openai/openai-agents-python/issues/2020); [releases](https://github.com/openai/openai-agents-python/releases).

**Microsoft Agent Framework:** [_concurrent.py](https://github.com/microsoft/agent-framework/blob/main/python/packages/orchestrations/agent_framework_orchestrations/_concurrent.py); [Magentic](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/magentic); [group chat](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/group-chat); [handoff](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/handoff); [concurrent](https://learn.microsoft.com/en-us/agent-framework/workflows/orchestrations/concurrent); [workflows concepts](https://learn.microsoft.com/en-us/agent-framework/concepts/workflows/); [checkpoints](https://learn.microsoft.com/en-us/agent-framework/workflows/checkpoints); [releases](https://github.com/microsoft/agent-framework/releases).

**Temporal and Restate (unversioned):** [events](https://docs.temporal.io/workflow-execution/event); [child workflows](https://docs.temporal.io/child-workflows); [cancellation](https://docs.temporal.io/develop/python/workflows/cancellation); [HITL cookbook](https://docs.temporal.io/ai-cookbook/human-in-the-loop-python); [Restate durable execution](https://docs.restate.dev/concepts/durable_execution).

**Model APIs and local servers:** [OpenAI community: orphan tool](https://community.openai.com/t/invalid-parameter-messages-with-role-tool-must-be-a-response-to-a-preceeding-message-with-tool-calls/303653), [API changes](https://community.openai.com/t/new-api-changes-on-chat-completion-broke-some-previous-working-stuff/504311), [no tool output](https://community.openai.com/t/need-help-no-tool-output-found-for-function-call-error-after-function-call-in-responses-api/1245970), [no tool call](https://community.openai.com/t/issue-with-new-responses-api-400-no-tool-call-found-for-function-call-output-with-call-id/1142327), [reasoning item](https://community.openai.com/t/one-potential-cause-of-item-rs-xx-of-type-reasoning-was-provided-without-its-required-following-item-error-stateless-using-agents-sdk/1370540), [reasoning across models](https://community.openai.com/t/using-previous-response-id-fails-when-swapping-from-reasoning-non-reasoning-models/1266924); [Claude tool calls](https://platform.claude.com/docs/en/agents-and-tools/tool-use/handle-tool-calls); [Portkey 10488](https://portkey.ai/error-library/tool-definition-error-10488); [Ollama tool calling](https://docs.ollama.com/capabilities/tool-calling); [Ollama FAQ](https://raw.githubusercontent.com/ollama/ollama/main/docs/faq.mdx); [ollama#14493](https://github.com/ollama/ollama/issues/14493); [ollama#14645](https://github.com/ollama/ollama/issues/14645); [continue#9249](https://github.com/continuedev/continue/issues/9249); [llama.cpp#12279](https://github.com/ggml-org/llama.cpp/issues/12279); [llama.cpp server](https://raw.githubusercontent.com/ggml-org/llama.cpp/master/tools/server/README.md); [Gemma 4 function calling](https://ai.google.dev/gemma/docs/capabilities/text/function-calling-gemma4); [Red Hat benchmark](https://developers.redhat.com/articles/2025/08/08/ollama-vs-vllm-deep-dive-performance-benchmarking).

**Studies:** [Anthropic multi-agent research](https://www.anthropic.com/engineering/multi-agent-research-system); [Scaling agent systems, arXiv 2512.08296](https://arxiv.org/html/2512.08296v2); [Small agents, arXiv 2601.11327](https://arxiv.org/abs/2601.11327v1); [Huang et al., arXiv 2310.01798](https://arxiv.org/html/2310.01798v2); [Kamoi et al., arXiv 2406.01297](https://arxiv.org/abs/2406.01297); [Self-Refine, arXiv 2303.17651](https://arxiv.org/html/2303.17651); [CRITIC, arXiv 2305.11738](https://arxiv.org/abs/2305.11738); [Self-Correction Bench, arXiv 2507.02778](https://arxiv.org/abs/2507.02778); [Small LMs need strong verifiers, arXiv 2404.17140](https://arxiv.org/html/2404.17140v2); [Judging the Judges, arXiv 2406.12624](https://arxiv.org/html/2406.12624v6); [Variation in Verification, arXiv 2509.17995](https://arxiv.org/html/2509.17995v1); [NeurIPS 2026 MATH-AI poster](https://neurips.cc/virtual/2026/168445); [MT-Bench, arXiv 2306.05685](https://arxiv.org/abs/2306.05685); [Position bias, arXiv 2406.07791](https://arxiv.org/abs/2406.07791v9); [Fresh-session review, arXiv 2603.12123](https://arxiv.org/pdf/2603.12123); [Constraint tax, arXiv 2605.26128](https://arxiv.org/abs/2605.26128); [JSONSchemaBench](https://arxiv.org/pdf/2501.10868).
