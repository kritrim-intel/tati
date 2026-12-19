# Development roadmap status

This page tracks the agreed priority order. A ticket is complete only when its acceptance
criteria are verified; the linked plans contain implementation details. Issue links point to GitHub Issues in `kritrim-intel/tati`. Tickets opened before the move were
migrated from GitLab; the P0 link is a closed historical GitLab ticket. New work belongs in the
GitHub issue tracker.

| Priority | Work | Current status and remaining work | Tracking |
| --- | --- | --- | --- |
| P0 | Reconcile roadmap, README and issues | This page aligns the roadmap with the current implementation and open tracking issues. | [GitLab #76](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/76) (historical) |
| P1 | Small-model qualification and streaming | Partial: four qualification cells met the documented gate under different thinking settings, but the original task matrix was not repeated after the token-estimate fix (near-limit checks were rerun), 9B thinking-off was selected after failures, and Ollama silently truncates oversized input. Streaming exists; captured SSE fixtures, inline reasoning isolation, matched reliability runs, nested delegation and budget exhaustion remain. See [qualification](../guide/6-quality/03-qualification.md) and [M4 plan](milestone-4-plan.md). | [#10](https://github.com/kritrim-intel/tati/issues/10) |
| P1 | Declarative configuration | Implemented: `tati::config::AgentConfig` reads a checked JSON document over the existing builders, with environment overrides, injected tools and model clients, and environment-only API keys. Guide: [declarative configuration](../guide/4-agents/11-declarative-config.md). | [#11](https://github.com/kritrim-intel/tati/issues/11) |
| P1 | Parallel workflows, branching and checkpoints | Implemented: `Workflow` runs steps, parallel groups and branches in order with validated handoffs, and `run_resumable` checkpoints each completed node in a `CheckpointStore` (`FileCheckpointStore`) and resumes from it, at least once. Guide: [workflow](../guide/5-multi-agent/03-workflow.md). Agent sessions and checkpoints are separate features. | [#12](https://github.com/kritrim-intel/tati/issues/12) |
| P1 | Durable agent execution | Design only: [durable agent design](durable-agent-design.md). Hardens resumable workflows first (run claims, attempt markers, cancel intent), then journals model and tool operations so a crash mid-loop does not repeat them. Nothing is implemented yet. | [#19](https://github.com/kritrim-intel/tati/issues/19) |
| P2 | Handoff and planner orchestration | Agent delegation and the optional `handoff_to_user` tool exist; that tool pauses for human input. Agent-to-agent handoff and planner orchestration remain to be specified. | [#13](https://github.com/kritrim-intel/tati/issues/13) |
| P2 | OpenAI and Anthropic providers | Local OpenAI-compatible Ollama and llama-server clients exist. The planned OpenAI dialect and Anthropic client are not implemented; Anthropic needs a reasoning-replay decision. See [provider plan](providers-plan.md). | [#14](https://github.com/kritrim-intel/tati/issues/14), [#15](https://github.com/kritrim-intel/tati/issues/15) |
| P2 | Lightweight evaluation | Implemented behind `eval`: trajectories, criteria, datasets, repeated runs, comparisons and pluggable persistence. Tool input/output checks handle repeated call IDs, background acknowledgments and delivery ordering, and report insufficient or ambiguous evidence as errors; legacy or manually built trajectories without provenance return errors. Comparison rejects snapshots with unevaluable checks. | [#9](https://github.com/kritrim-intel/tati/issues/9) |
| P3 | Packaging and open-source readiness | Partially prepared. Public repository and release decisions, package verification and account-dependent publication remain. Publication status is unverified; publication and CI runs are deferred; agent skills must not be packaged. | [#16](https://github.com/kritrim-intel/tati/issues/16) |

[Milestone 4](milestone-4-plan.md) and [agent gaps](agent-gaps-plan.md) are detailed plans;
where their status statements lag, use this page and the linked issues for current tracking.
