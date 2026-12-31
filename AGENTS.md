# AGENTS.md

Working guide for coding agents in this repository. It is the single source of truth for
agent instructions: put every repo rule here.

## Project

Tati (তাঁতি, "weaver") is a lightweight, local-first, modular AI agent library in Rust. It
weaves models, tools, agents and workflows into intelligent systems.

- Primary inference targets: Ollama and llama.cpp (`llama-server`). Each backend has its own
  public client (`OllamaClient`, `LlamaServerClient`, `OpenAiCompatClient`) over shared
  transport and wire code; do not copy that code into a client.
- `docs/design.md` is the design reference: interfaces, module layout, build order and
  approved dependencies. Read it before changing public API, and update it in the same
  change when the design moves.

## Source Of Truth

- Library code: `src/`
- Integration tests: `tests/`; unit tests live next to the code in `#[cfg(test)]` modules
- Rust edition 2024, minimum Rust `1.89` (`rust-version` in `Cargo.toml`)
- License: MIT

## Layout

```text
src/
  lib.rs
  error.rs      crate error type
  config.rs     serializable configuration
  message.rs    Message, ToolCall, Usage
  model/        ChatModel trait, request/response types, OpenAI-compatible client
  tool/         Tool trait, ToolSet, ToolOutput
  agent/        Agent, builder, AgentResponse
  memory/       Memory trait and in-memory implementation
  workflow/     Step and Workflow
  runtime/      context, events, cancellation, the agent loop
tati-macros/    the `#[tool]` proc macro (its own crate; feature `macros`)
```

Dependency direction: `workflow -> agent -> tool, memory -> model -> message`. A layer
never imports from a layer above it. The skeleton in `src/` is flat files today and moves
to this layout as each part is built.

## Commands

```bash
cargo build
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

- Run one test: `cargo test <name>`; one file: `cargo test --test <file>`.
- Before finishing a change, `cargo fmt`, clippy and the full test run must pass.

If the sandbox blocks `glab api` from reaching GitLab, retry with approved network access.
If the crates.io API returns HTTP 403, verify published versions in the sparse registry index:
`curl -fsS https://index.crates.io/ta/ti/tati` and
`curl -fsS https://index.crates.io/ta/ti/tati-macros`. Inspect the JSON lines' `vers` and
`yanked` fields for the version being checked.
If `jq` is unavailable, parse `glab api` JSON output with Python’s `json` module.
To close a GitHub issue with a comment from a file, run `gh issue comment <number>
--body-file <file>` followed by `gh issue close <number>`; `gh issue close` has no
`--comment-file` option.
If `cargo test` reports `bind stub` with `PermissionDenied`, rerun the same command with
approved localhost access so the mock servers can bind.

## Features And Crates

Tati is one crate. Optional parts are added as cargo features, not as new crates.

- Put optional functionality in a module of `tati` behind a cargo feature that is off by
  default, with its dependencies marked `optional`. Examples: `tools` for the ready-made
  tools, `mcp` for the MCP client.
- Add a separate crate only when a feature cannot do the job, for example a proc macro,
  which Rust requires in its own crate. Say why and ask the user first.
- Gate the feature's tests, examples and doc examples too, so the default build never needs
  it. Once a feature exists, run the commands below both without features and with
  `--all-features`.
- Document each feature in `README.md` and the skill.

## Dependencies

Approved set: `tokio`, `reqwest`, `serde`, `serde_json`, `thiserror`, `async-trait`,
`schemars`, `tokio-util`, `futures-core`, `rusqlite` (feature `eval-sqlite` only), `base64` (feature `tools` only), `axum` (feature `eval-ui` only), `tracing` (feature `tracing` only) `jsonschema` (feature `jsonschema` only) and `syn`, `quote` and `proc-macro2` (crate `tati-macros` only, feature `macros`) and `rmcp` (feature `mcp` only; it brings `tokio-stream` along, which tati code never uses) and `htmd` (feature `web` only; it brings its HTML parser along) and `opentelemetry`, `opentelemetry_sdk`, `opentelemetry-otlp`, `tracing-opentelemetry` and `tracing-subscriber` (feature `otel` only; approved with issue #64, none of their types appear in tati's public API).

- Do not add a crate outside this set without asking the user. Keep the set small.
- Use `cargo add` (and `--features`) to add or change dependencies; never hand-edit
  version numbers.
- `reqwest` uses `default-features = false` with `json`;
  `rustls` comes only with the `tls` feature.
- Streaming uses `futures-core`'s `Stream`; do not add `tokio-stream` or `futures-util`
  without asking.

## Style And Design

- Format with `rustfmt` and lint with clippy; fix warnings, do not silence them. Use
  `#[expect(lint, reason = "...")]` rather than `#[allow]`.
- No `unsafe`. If it is truly needed: minimal, isolated, with a `// SAFETY:` comment.
- Public items get doc comments. Comment only non-obvious behavior.
- Errors: `thiserror` enums with specific variants. Convert provider and HTTP errors at the
  client boundary. No `unwrap`/`expect`/`panic!` in library code paths that handle
  external input; return `Result`.
- A failed tool call is data the model sees (`ToolOutput { is_error: true, .. }`), not a
  Rust `Err`. `Err` is for framework faults.
- Async: I/O paths are `async` on `tokio`. Do not wrap blocking I/O in async-looking
  functions. `Tool` and `ChatModel` use `async-trait` so they work as `dyn` objects.
- Third-party clients are injected, never built privately (agentbyte principle): a module
  that talks to an external service takes its client (or a small trait over it) through its
  constructor or builder, with a sensible default. Example: `OpenAiCompatClient` accepts a
  `reqwest::Client`. Wrappers (retry, hooks) wrap an injected `ChatModel`.
- Fixed sets of options are enums, not strings.
- Prefer builders for types with many optional fields; `build()` returns `Result` and
  validates configuration up front.
- Keep public API small and stable: `message`, `error` and the traits are the core. Do not
  re-export internals.

## Configuration And Secrets

- Never hardcode API keys, endpoints or secrets. Read them from environment variables or a
  config file the user owns.
- Do not commit `.env` files or credentials.
- Local endpoints may be defaults (Ollama `http://localhost:11434/v1`, llama-server
  `http://localhost:8080/v1`); they must be overridable.

## Testing

- Add or update tests for every behavior change.
- Unit tests first; keep them deterministic and isolated.
- The HTTP client is tested against a local stub server, not a real model.
- Live-model tests (Ollama, `llama-server`) are opt-in: skip them unless the endpoint
  environment variable is set, so `cargo test` passes on a machine with no model running.
- Never run Ollama and `llama-server` at the same time for qualification or live runs;
  run backend phases sequentially (they contend for GPU memory). Use the upstream
  llama.cpp build pinned in the qualification guide (`~/llama.cpp/build/bin/llama-server`);
  the unsloth dev build died mid-run twice on 2026-12-19.
- Assert message roles and content, tool call ids, usage fields and error paths
  explicitly.
- Do not use `#[tokio::test]` flavors that hide ordering bugs without a reason.

## Educational Docs

- Every feature ships with a guide in `docs/guide/<N>-<group>/<NN>-<topic>.md` that explains the
  internals to library users: concept, public API, how it works and why, and a link to a
  runnable file in `examples/`. Groups are numbered by dependency (1 tools, 2 models,
  3 context, 4 agents, 5 multi-agent, 6 quality); a group builds only on lower numbers, and
  guides inside a group are numbered from 01. `0-start/` holds onboarding and `security/` the
  cross-cutting security page. Add the guide to `docs/guide/README.md` in the same change.
- Write or update the guide in the same change as the code. Examples use public APIs only and
  read endpoints from environment variables.

## Repo Skill

- `.agents/skills/tati/SKILL.md` teaches agents how to use tati. Keep it current: any change
  to public API, behavior or the status of a part updates the skill (including its status
  table) in the same change as the code, guide and `docs/design.md`.
- `SKILL.md` holds the core rules and a topic directory; each module adds a reference file
  under `.agents/skills/tati/references/` and a directory row when it ships.
- Keep the skill portable: no absolute or machine-specific paths.

## Delegating To Other Agents

- Independent slices may be handed to Codex or another coding agent. Give each a brief that
  names the files it may touch and what done looks like; two agents never edit the same files.
- This file is the shared rulebook; do not add a separate instruction file for another tool.

## Repository Rules

- Branches and worktrees follow the size of the work (below). There are no release branches:
  `main` is what gets released, by tagging it (`docs/releasing.md`).
  - One ticket (feature, bug or task): work on `main`. Use a short branch and a pull request
    into `main` when the user asks for one or a skill's flow calls for it.
  - A spec with several tickets (for example the `implement-spec` skill): one integration
    branch off `main`, one worktree and branch per ticket merged into it, then one pull
    request into `main`.
  - Prototypes and research go on `prototype/<name>` or `research/<name>` branches.
  - After a branch is merged, remove its worktree and delete it. Check first for uncommitted
    changes and unpushed commits.
- Every ticket (feature, bug or task) is finished by this cycle, in this order. The ticket
  counts as complete only after the last step:
  1. Write the code and tests (the ticket exists first).
  2. Review it using the global OpenCode-first review process, then fix what holds up.
     Re-review when the fixes were large.
  3. Update the docs and skills the change touches: guide, `docs/design.md`, `README.md`, the
     repo skill and its references, an example.
  4. Commit, push and get it into `main`, directly or by the branch flow above.
  5. Close the completed ticket in its issue tracker.
  Starting a ticket means the user wants this cycle: commit, push and close then need no
  separate ask. Without a ticket or a go-ahead, commit only when asked.
- Use GitHub issues for all work. The open GitLab tickets were migrated to GitHub #9 to #16; GitLab is historical only. Do not assume issue numbers match across trackers. See `docs/agents/issue-tracker.md`.
- Use a single short one-line commit message.
- Remote: `origin` points to `kritrim-intel/tati` on GitHub (SSH),
  default branch `main`. A commit the user asks for is pushed straight away, with no separate
  ask; never force-push.
- Do not add tool-specific instruction files that duplicate this one.
- Keep `docs/design.md` and `README.md` current when behavior or the dependency set
  changes.

## Porting From Agentbyte

Agentbyte (Python) is a reference for ideas, not a source to translate line by line.

- Read agentbyte; never modify it from this repository's work.
- `rust-anything` may port pure functions (retry backoff, pricing math, parameter
  validation, message conversion). Run it in a scratch copy of agentbyte, then move the
  resulting `port.rs` and recorded cases into tati, adapted to tati's types and
  dependencies. Tati must not depend on the generated crate.
- Interfaces (tools, models, agents) are written by hand from `docs/design.md`.

Strands (Rust SDK) is a second reference, cloned outside this repo at
`../strands-harness-sdk` (sparse checkout of `strands-rs`, `harness-rs`, `shared`; Apache-2.0).
It is read-only: never link it as a submodule or dependency, never push to it, and write
tati's code by hand. Check what is new with `git -C ../strands-harness-sdk pull` and
`git -C ../strands-harness-sdk log --oneline -- strands-rs harness-rs`.

## Agent skills

### Issue tracker

New issues are tracked in GitHub Issues for this repo. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root. See `docs/agents/domain.md`.
