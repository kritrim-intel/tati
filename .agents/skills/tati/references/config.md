# Declarative configuration

Load an agent from a JSON document. The program supplies tools and may supply the model client.

```rust
use tati::config::{AgentConfig, ProcessEnv};

let config = AgentConfig::load("agent.json")?;          // or AgentConfig::from_json(text)?
let agent = config.build(&tools)?;                      // model connection from the document
let agent = config.build_with_model(&ProcessEnv, model, &tools)?; // your own client
let client = config.model_client(&ProcessEnv)?;         // resolved client only, for checks
```

- `model.context_size` is required for provider `ollama` (the window in tokens) and refused for
  the others. `ollama` takes an address without `/v1`.
- Required: `instructions` (non-empty), `model.provider` (`ollama`, `llama_server`,
  `openai_compatible` with `base_url`), `model.name`.
- `tools` names program-supplied tools; unknown or duplicate names fail.
- Environment overrides the document: `TATI_MODEL`, `TATI_BASE_URL`, `TATI_MAX_ITERATIONS`. Empty
  counts as unset.
- Never put a key in the document. Use `model.api_key_env` to name the variable.
- Unknown fields are rejected. Errors: `ConfigError` (`Invalid { field, reason }`, `UnknownTool`, ...).
- Guide: `docs/guide/4-agents/11-declarative-config.md`. Example: `examples/declarative_config.rs`.
