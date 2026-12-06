# tati (তাঁতি)

*Tati* is the Bengali word for a weaver. The library weaves **models**, **tools**,
**agents** and **workflows** together into intelligent systems.

A lightweight, local-first, modular, developer-friendly AI agent library in Rust.

## Layers

```text
workflow  ->  agent  ->  tool  ->  model  ->  message
```

| Module | Purpose |
| --- | --- |
| `message` | `Message` and `Role`, shared by every layer |
| `model` | `Model` trait: messages in, assistant message out |
| `tool` | `Tool` trait and `ToolSet` |
| `agent` | `Agent`: a model, tools and instructions |
| `workflow` | `Step` trait and a linear `Workflow` |

## Status

Skeleton only. The agent runs a single model turn; the tool-calling loop,
real model backends (local first, e.g. Ollama / llama.cpp), async and streaming
are not implemented yet.

## License

MIT. Free to use, modify and distribute. See [LICENSE](LICENSE).

## Develop

```bash
cargo test
cargo clippy --all-targets
```
