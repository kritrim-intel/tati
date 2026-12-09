# `#[tool]`: a tool from a plain function

Writing a tool by hand means an arguments struct, a schema, a name, a description and a closure.
With the `macros` feature you write the function and put `#[tool]` on it.

```bash
cargo add tati --features macros
```

```rust
use tati::tool;

/// Add two whole numbers and return the sum.
#[tool]
async fn add(
    /// The first number.
    a: i64,
    /// The second number.
    b: i64,
) -> i64 {
    a + b
}

let agent = Agent::builder("helper", model)
    .instructions("Answer briefly.")
    .tool(Add)                 // the struct the macro made, named after the function
    .build()?;
```

`add` stays an ordinary function you can call and test. Next to it, `#[tool]` makes a unit struct
`Add` (the function name in `PascalCase`) that is a tool. Run
`cargo run --example tool_macro --features macros` to see what the model is told.

## What becomes what

| In your code | What the model sees |
| --- | --- |
| The function's doc comment, up to the first `# ` heading | The tool description |
| The function name (or `#[tool(name = "..")]`) | The tool name |
| Each parameter | A property of the argument schema |
| A parameter's doc comment | That property's description |
| `Option<T>` | An optional property |
| `#[serde(default)]` on a parameter | An optional property with a default |

A heading such as `# Errors` ends the description, so details for Rust readers can follow it
without costing the model tokens.

## Parameters and the context

Parameter types must be owned and implement `serde::Deserialize` and `schemars::JsonSchema`
(`String`, numbers, `Vec<T>`, your own `#[derive(Deserialize, JsonSchema)]` types). Arguments
are checked against the schema before your function runs, as for any tool.

A parameter marked `#[tool(context)]` of type `&ToolContext` receives the call's context (its
id, the cancellation token, `ctx.interrupt(..)`, the shared state). It is not in the schema.

## What a function may return

`Result<T, E>` where `E` is a `ToolError` or a `std::error::Error + Send + Sync + 'static` (map any other error with `ToolError::msg`), or a plain `T`. `T` can be a
`ToolOutput`, a string, a number, a `bool`, a `serde_json::Value` or `()` (shown as `Done.`). An
`Err` becomes an error result the model reads. A question raised with `ctx.interrupt(..)?`
pauses the run as it does in any tool.

## Options

`#[tool(name = "..", description = "..", approval = "always", struct_name = "..", crate = "..")]`

- `name`: when the function name is not the name you want (`fail-now`, say).
- `description`: instead of the doc comment.
- `approval = "always"`: a person approves every call; see [Approval and
  interrupts](../4-agents/04-interrupts.md).
- `struct_name`: the generated struct's name, when the function name gives no usable `PascalCase` one or collides. Giving an option twice, or `#[serde(alias = ..)]` on a parameter, is a compile error.
- `crate`: the path to tati, for a crate that re-exports it. Default `::tati`.

## Mistakes are compile errors

A tool with no description, one that is not `async`, one that is generic, takes `self`, uses a
pattern as a parameter, has an unknown option or a name a model would refuse is refused at
compile time, pointing at the function:

```text
error: a tool needs a description: add a doc comment (`/// Adds two numbers.`) or
       `#[tool(description = "..")]`; the model reads it to choose the tool
 --> src/tools.rs:5:10
  |
5 | async fn no_doc(a: i64) -> i64 { a }
  |          ^^^^^^
```

## Why a separate crate

Rust requires procedural macros to live in their own crate, so `#[tool]` is in `tati-macros`.
You do not depend on it: the `macros` feature of `tati` brings it, and `tati::tool` is the
macro. Without the feature, tati compiles none of it. The crate adds `syn`, `quote` and
`proc-macro2`.

## Troubleshooting

- *"the trait `Deserialize` is not implemented"*: a parameter type needs
  `#[derive(serde::Deserialize, schemars::JsonSchema)]`, and your crate needs `serde` and
  `schemars` for that derive.
- *A borrowed parameter (`&str`) does not compile*: use `String`; arguments are deserialized
  into owned values.
- *`cannot find value `Add``*: the struct is named after the function, `add` becomes `Add`.
