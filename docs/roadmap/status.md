# Development roadmap status

This page tracks the agreed priority order. A ticket is complete only when its acceptance
criteria are verified; the linked plans contain implementation details. Issue links refer to existing GitLab tickets created before the move to GitHub; those tickets
have not yet been migrated. New work belongs in the GitHub issue tracker.

| Priority | Work | Current status and remaining work | Tracking |
| --- | --- | --- | --- |
| P0 | Reconcile roadmap, README and issues | This page aligns the roadmap with the current implementation and open tracking issues. | [#76](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/76) |
| P1 | Small-model qualification and streaming | Partial: four qualification cells met the documented gate under different thinking settings, but the original task matrix was not repeated after the token-estimate fix (near-limit checks were rerun), 9B thinking-off was selected after failures, and Ollama silently truncates oversized input. Streaming exists; captured SSE fixtures, inline reasoning isolation, matched reliability runs, nested delegation and budget exhaustion remain. See [qualification](../guide/6-quality/03-qualification.md) and [M4 plan](milestone-4-plan.md). | [#77](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/77) |
| P1 | Declarative configuration | Not implemented; existing builders provide configuration programmatically. | [#78](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/78) |
| P1 | Parallel workflows, branching and checkpoints | Sequential workflows are implemented; graph branching, parallel workflow execution and workflow checkpoints remain. Agent sessions and checkpoints are separate features. | [#79](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/79) |
| P2 | Handoff and planner orchestration | Agent delegation and the optional `handoff_to_user` tool exist; that tool pauses for human input. Agent-to-agent handoff and planner orchestration remain to be specified. | [#80](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/80) |
| P2 | OpenAI and Anthropic providers | Local OpenAI-compatible Ollama and llama-server clients exist. The planned OpenAI dialect and Anthropic client are not implemented; Anthropic needs a reasoning-replay decision. See [provider plan](providers-plan.md). | [#81](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/81), [#82](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/82) |
| P2 | Lightweight evaluation | Implemented behind `eval`: trajectories, criteria, datasets, repeated runs, comparisons and pluggable persistence. Tool input/output checks handle repeated call IDs, background acknowledgments and delivery ordering, and report insufficient or ambiguous evidence as errors; legacy or manually built trajectories without provenance return errors. Comparison rejects snapshots with unevaluable checks. | [#75](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/75) |
| P3 | Packaging and open-source readiness | Partially prepared. Public repository and release decisions, package verification and account-dependent publication remain. Publication status is unverified; publication and CI runs are deferred; agent skills must not be packaged. | [#83](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/83) |

[Milestone 4](milestone-4-plan.md) and [agent gaps](agent-gaps-plan.md) are detailed plans;
where their status statements lag, use this page and the linked issues for current tracking.
