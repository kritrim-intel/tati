//! Deferred tool loading: the model sees the names of some tools first and asks for the full
//! schemas of the ones it needs.
//!
//! Which tools are loaded is kept in the run's tool state under [`DEFERRED_STATE_KEY`], so it
//! travels with the [`Context`](crate::agent::Context): a saved session or a resumed pause
//! keeps what was loaded.

use std::collections::HashSet;
use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};

use super::{FunctionTool, ToolAnnotations, ToolContext, ToolError, ToolOutput};

/// The key in `Context::state` holding the names of the deferred tools loaded so far.
pub const DEFERRED_STATE_KEY: &str = "deferred_tools";

/// The name of the tool that loads deferred tools.
pub const LOAD_TOOLS: &str = "load_tools";

/// The longest description shown for a tool that is not loaded, in characters.
const LISTING_CHARS: usize = 100;

/// The deferred tools loaded in `state`.
pub(crate) fn loaded(state: &Map<String, Value>) -> HashSet<String> {
    state
        .get(DEFERRED_STATE_KEY)
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(|n| n.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

/// Mark `names` as loaded in the run's tool state.
pub(crate) fn mark_loaded<'a>(ctx: &ToolContext, names: impl IntoIterator<Item = &'a str>) {
    let names: Vec<&str> = names.into_iter().collect();
    ctx.state().update(DEFERRED_STATE_KEY, |current| {
        let mut all: Vec<Value> = current
            .and_then(|v| v.as_array().cloned())
            .unwrap_or_default();
        for name in names {
            if !all.iter().any(|n| n.as_str() == Some(name)) {
                all.push(Value::String(name.to_owned()));
            }
        }
        Some(Value::Array(all))
    });
}

/// Whether the tool state says `name` is loaded.
pub(crate) fn is_loaded(ctx: &ToolContext, name: &str) -> bool {
    ctx.state()
        .get(DEFERRED_STATE_KEY)
        .and_then(|v| v.as_array().cloned())
        .is_some_and(|names| names.iter().any(|n| n.as_str() == Some(name)))
}

/// The text added to the instructions: the tools that are not loaded yet, one line each.
pub(crate) fn listing(unloaded: &[(String, String)]) -> String {
    let mut text = format!(
        "More tools exist but are not loaded. To use one, first call `{LOAD_TOOLS}` with its \
         name; its full description then appears with your tools.\nNot loaded:"
    );
    for (name, description) in unloaded {
        let line = description.lines().next().unwrap_or("").trim();
        let line: String = if line.chars().count() > LISTING_CHARS {
            line.chars().take(LISTING_CHARS - 1).chain(['…']).collect()
        } else {
            line.to_owned()
        };
        text.push_str(&format!("\n- {name}: {line}"));
    }
    text
}

#[derive(JsonSchema, Deserialize)]
struct LoadArgs {
    /// Names of the tools to load.
    names: Vec<String>,
}

/// `load_tools`, over the deferred tools named in `known`.
pub(crate) fn load_tools(known: Vec<String>) -> FunctionTool {
    let known = Arc::new(known);
    FunctionTool::new(
        LOAD_TOOLS,
        "Load tools that are listed as not loaded, so that you can use them. Say the names of \
         the ones you need, and only those.",
        move |args: LoadArgs, ctx: ToolContext| {
            let known = known.clone();
            async move {
                let unknown: Vec<&str> = args
                    .names
                    .iter()
                    .map(String::as_str)
                    .filter(|n| !known.iter().any(|k| k == n))
                    .collect();
                if !unknown.is_empty() {
                    return Err(ToolError::msg(format!(
                        "unknown tool {}; choose from: {}",
                        unknown.join(", "),
                        known.join(", ")
                    )));
                }
                if args.names.is_empty() {
                    return Err(ToolError::msg("`names` must name at least one tool"));
                }
                mark_loaded(&ctx, args.names.iter().map(String::as_str));
                Ok(ToolOutput::new(format!(
                    "Loaded: {}. You can use them now.",
                    args.names.join(", ")
                )))
            }
        },
    )
    .with_annotations(ToolAnnotations::new().read_only(true))
}
