//! Procedural macros for tati: [`macro@tool`].
//!
//! Use it through the `tati` crate with the `macros` feature (`tati::tool`); the generated code
//! names only `tati` paths, so a crate needs no `serde` or `schemars` dependency of its own for
//! the parameters it declares with plain types.

mod expand;

use proc_macro::TokenStream;

/// Turns an `async fn` into a tool.
///
/// The function stays callable as written. Next to it the macro generates a unit struct named
/// after the function in `PascalCase` (`get_weather` becomes `GetWeather`) that implements
/// `tati::tool::Tool`. Add it to an agent with `.tool(GetWeather)`.
///
/// - **Name.** The function name; `#[tool(name = "..")]` overrides it. A name is 1 to 64 ASCII
///   letters, digits, `_` or `-`.
/// - **Description.** The function's doc comment up to its first `# ` heading, trimmed.
///   `#[tool(description = "..")]` overrides it. A tool with neither does not compile: a model
///   needs the description to choose a tool.
/// - **Parameters.** Every parameter becomes a property of the input schema, in order. Its doc
///   comment is its `description`; an `Option<T>` parameter is optional; `#[serde(..)]` and
///   `#[schemars(..)]` attributes on a parameter apply to its property. Parameter types must be
///   owned and implement `serde::Deserialize` and `schemars::JsonSchema`.
/// - **Context.** One parameter marked `#[tool(context)]`, of type `&ToolContext`, receives the
///   call's context. It is not part of the schema.
/// - **Result.** `Result<T, E>` with `E` a `ToolError` or a `std::error::Error + Send + Sync +
///   'static` (map any other error with `ToolError::msg`), or a plain `T`. `T` is a `ToolOutput`, a string, a number, a `bool`, a `serde_json::Value` or `()`.
///   An `Err` becomes an error result the model sees; a question from `ctx.interrupt(..)?`
///   pauses the run as in any tool.
/// - **Struct name.** `#[tool(struct_name = "..")]` sets it, for a function name that gives no
///   usable `PascalCase` name (`_1`) or two that give the same one (`foo_bar`, `foo__bar`).
///   Giving an option twice, or `#[serde(alias = ..)]` on a parameter, is a compile error.
/// - **Approval.** `#[tool(approval = "always")]` asks a person before every call.
/// - **Paths.** The code names `::tati`. A crate that renames or re-exports tati sets
///   `#[tool(crate = "path::to::tati")]`.
#[proc_macro_attribute]
pub fn tool(attr: TokenStream, item: TokenStream) -> TokenStream {
    match expand::tool(attr.into(), item.into()) {
        Ok(tokens) => tokens.into(),
        Err(error) => error.into_compile_error().into(),
    }
}
