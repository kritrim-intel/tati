---
name: tati
description: Build local-first AI agents in Rust with the tati crate, covering model clients for Ollama and llama-server, tools, agents and workflows. Use for tati API usage, agent construction and tati library development.
---

# tati

Tati (তাঁতি, "weaver") is a lightweight Rust library that weaves models, tools, agents and
workflows. It targets local inference: Ollama and llama.cpp `llama-server`, through one shared
OpenAI-compatible client.

## How to use this skill

1. Match the task to the topic directory below.
2. Read only the relevant reference files. Paths are relative to this skill directory; do not
   load every topic by default.
3. For tasks spanning modules, read the smallest set of references. Follow further links only
   when needed.
4. Check the crate's public API when versions differ. In a tati checkout, `docs/design.md` is
   the design reference, `docs/guide/` holds the internals guides and `AGENTS.md` holds the
   repository rules.

## Core rules

- Run on tokio; every I/O call is `async`.
- Read endpoints and keys from environment variables; never hardcode them.
- Local presets: Ollama `http://localhost:11434/v1`, llama-server `http://localhost:8080/v1`;
  both are overridable.
- A failed tool call is data the model sees (`ToolOutput { is_error: true, .. }`), not a Rust
  `Err`. `Err` is for framework faults.
- Errors are `thiserror` enums; no `unwrap` on external input.
- Test against a stub HTTP server; live-model tests are opt-in.

## Topic directory

A topic gets a row and a reference file in the same change that ships its module. Until then
it is listed as planned, with no link.

| Topic | When to read it | Reference path |
| --- | --- | --- |
| message | Message enum, tool calls, usage. | planned (Milestone 1) |
| model-client | `ChatModel`, `OpenAiCompatClient`, Ollama and llama-server presets, non-streaming and streaming. | planned (Milestone 1) |
| tool | `Tool`, `ToolSet`, `ToolOutput`, schemars-derived parameter schemas. | planned (Milestone 1) |
| agent | Agent builder, loop, events, `run`, `run_stream`, cancellation. | planned (Milestone 1) |
| config, memory, retry | Later milestones. | planned |
| workflow | `Step` and `Workflow`. | planned |

## Maintenance

- Each new module adds `references/<topic>.md` and a row here, in the same change as the code,
  its `docs/guide/` page and `docs/design.md`.
- A reference holds operational guidance: when to use the topic, a contents list, the public API
  and short examples. Link to it from other topics instead of repeating it.
- Keep everything inside this folder, with no absolute or machine-specific paths, so the skill
  distributes as one unit.
