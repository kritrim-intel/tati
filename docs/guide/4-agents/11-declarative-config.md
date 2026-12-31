# Declarative configuration

Runnable: [`examples/declarative_config.rs`](../../../examples/declarative_config.rs). No feature flag.

An agent's name, instructions, model connection, tool selection and limits can live in a JSON
document. The program still supplies the tools and, when it wants, the model client. The document
only chooses among what the program owns, so it cannot introduce code or a secret.

```rust
let config = AgentConfig::load("agent.json")?;
let agent = config.build(&tools)?;                       // connect to the described model
let agent = config.build_with_model(&env, model, &tools)?; // or use a client you built
```

## The document

```json
{
  "name": "support",
  "instructions": "Answer order questions with the lookup tool.",
  "model": { "provider": "ollama", "name": "qwen3.5:4b", "context_size": 8192, "api_key_env": "SUPPORT_KEY" },
  "tools": ["lookup_order"],
  "max_iterations": 8,
  "limits": { "total_tokens": 20000 }
}
```

| Field | Default | Meaning |
| --- | --- | --- |
| `name` | `"agent"` | Agent name |
| `instructions` | required | System instructions, must not be empty |
| `model.provider` | required | `ollama`, `llama_server` or `openai_compatible` (needs `base_url`) |
| `model.context_size` | required for `ollama` | the window in tokens; refused for the other providers |
| `model.name` | required | Model name the server expects |
| `model.base_url` | the provider's address | Endpoint, `http://` or `https://` (`https` needs the `tls` feature) |
| `model.api_key_env` | none | Name of the variable that holds the key |
| `model.timeout_secs` | the client's default | Time limit per call, at least 1 |
| `tools` | none | Names of program-supplied tools the agent may use; each once |
| `max_iterations` | the agent's default | Model calls per run, at least 1 |
| `limits.output_tokens`, `limits.total_tokens` | none | Token caps per run, at least 1 |

Unknown and duplicate fields are rejected, so a misspelt setting fails loudly. Parsing checks the
document's own values; the values the environment overrides are checked when the agent or client is
built, against the value that will be used. A bad document endpoint therefore does not fail a run
whose `TATI_BASE_URL` is valid, and a configuration changed in code is checked again at build.

## Precedence

For each setting, the highest source wins:

1. Environment: `TATI_MODEL` (model name), `TATI_BASE_URL` (endpoint) and `TATI_MAX_ITERATIONS`.
   An empty variable counts as unset.
2. The document.
3. The defaults in the table above.

The tools come from code, not from the environment. With `build_with_model` the `model` section is
still validated but does not connect; the chosen client is used instead.

## Secrets

The document never holds a key. A `model.api_key` field is rejected, even when it is repeated or the `model` object is duplicated. Name an
environment variable with `api_key_env`; the key is read from it when the agent is built, and an
unset or empty variable means no key.

## Errors

`ConfigError` says what failed: `Parse` for bad JSON or unknown fields, `SecretInDocument`,
`Invalid { field, reason }` for a value out of range (the field is the JSON path or the environment
variable name); an endpoint must be an absolute `http` or `https` URL with a host, `UnknownTool` and `DuplicateTool` for the `tools` list, and `Model` or `Agent` for
a failure in the builders. `Read` covers a file that cannot be opened.

## Testing without a server

Pass an environment as a closure (`|name: &str| -> Option<String>`) and a `MockModel` to
`build_with_model`. `AgentConfig::model_client` returns the resolved client without an agent, so a
test can check the model name and endpoint that precedence picked.
