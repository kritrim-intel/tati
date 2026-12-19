# Changelog

## Unreleased

Workflows gain parallel groups (fail-fast), branches that pick one arm, and resumable runs: `run_resumable` checkpoints each completed node through a `CheckpointStore` (`FileCheckpointStore`).

Custom workflow checkpoint stores must now implement exclusive run claims and compare-and-increment saves. Use `Workflow::new_checkpoint` to construct a resumable record with its workflow structure.

## 0.1.1

Validate the GitHub Actions trusted publishing workflow for both crates.

## 0.1.0

Initial Rust SDK for local models with streaming, tool calls, memory, sessions,
delegation and sequential workflows. Optional features include MCP, OpenTelemetry
and the `#[tool]` macro from `tati-macros`.
