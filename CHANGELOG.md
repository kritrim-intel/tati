# Changelog

## 0.2.0

- Recover durable agent runs and paused agent steps in resumable workflows after a process restart.
  Completed model replies and tool results are reused. Uncertain tool calls need an
  explicit decision, and deliberate retries keep the operation ID. Custom session
  stores need run records and claims to support durable execution.
- Run parallel workflow groups and branches with resumable checkpoints, exclusive
  run claims, and persisted cancellation. Custom checkpoint stores must support claims
  and revision-checked saves. Use `Workflow::new_checkpoint` to prepare a record.
- Configure agents from JSON and tune context for local models, including qualified
  4K and 8K Ollama windows. Opaque reasoning replay is limited to matching providers
  and models.
- Evaluate repeated datasets with structured trajectories, exact tool evidence,
  token checks, saved snapshots, comparisons, and an embedded local UI for registered suites.

## 0.1.1

Validate the GitHub Actions trusted publishing workflow for both crates.

## 0.1.0

Initial Rust SDK for local models with streaming, tool calls, memory, sessions,
delegation and sequential workflows. Optional features include MCP, OpenTelemetry
and the `#[tool]` macro from `tati-macros`.
