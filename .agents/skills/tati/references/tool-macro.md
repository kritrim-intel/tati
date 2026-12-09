# `#[tool]` macro (feature `macros`)

`tati::tool` turns an `async fn` into a tool. The function stays callable; a unit struct named
after it in `PascalCase` (`get_weather` -> `GetWeather`) implements `Tool`.

```rust
use tati::tool;
use tati::tool::ToolContext;

/// Current weather of a city.        // description (stops at the first `# ` heading)
#[tool]                              // or #[tool(name = "..", description = "..", approval = "always")]
async fn get_weather(
    /// The city, for example Oslo.  // property description
    city: String,
    unit: Option<String>,            // optional property
    #[tool(context)] ctx: &ToolContext,   // not in the schema
) -> Result<String, std::fmt::Error> { .. }

Agent::builder("a", model).tool(GetWeather).build()?;
```

- Parameters: owned types with `Deserialize` + `JsonSchema`; `#[serde(..)]`/`#[schemars(..)]` on a
  parameter apply to its property. Arguments are schema-checked before the call.
- Returns: `Result<T, E>` (`E`: `ToolError`, or `std::error::Error + Send + Sync + 'static`; else `ToolError::msg`) or `T`; `T` is `ToolOutput`, a
  string, number, bool, `serde_json::Value` or `()`. `ctx.interrupt(..)?` pauses as usual.
- Compile errors, pointing at the function: no description, not `async`, generic, `self`, pattern
  parameter, unknown option, bad name, two `#[tool(context)]`.
- `#[tool(crate = "path")]` when tati is renamed or re-exported.
- The macro lives in the `tati-macros` crate (Rust requires it); the `macros` feature brings it.
