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

/// The key holding names loaded during the current batch of tool calls. They join the loaded
/// ones when the batch is done, so a tool is never run in the reply that loads it: the model
/// has not seen its schema yet.
const PENDING_STATE_KEY: &str = "deferred_tools_pending";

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

/// Mark `names` as loaded from the next model call on.
pub(crate) fn mark_loaded<'a>(ctx: &ToolContext, names: impl IntoIterator<Item = &'a str>) {
    let names: Vec<&str> = names.into_iter().collect();
    ctx.state().update(PENDING_STATE_KEY, |current| {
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

/// Move the names loaded during a batch of calls into the loaded ones. The agent loop does
/// this after each batch; a caller that runs [`ToolSet::execute`](super::ToolSet::execute)
/// itself calls it on the context's state once the batch is done, so the tools the batch
/// loaded can be called from the next one.
pub fn promote(state: &super::ToolState) {
    let mut map = state.snapshot();
    promote_map(&mut map);
    for key in [PENDING_STATE_KEY, DEFERRED_STATE_KEY] {
        match map.remove(key) {
            Some(value) => state.set(key, value),
            None => {
                state.remove(key);
            }
        }
    }
}

pub(crate) fn promote_map(state: &mut Map<String, Value>) {
    let Some(Value::Array(pending)) = state.remove(PENDING_STATE_KEY) else {
        return;
    };
    let mut all = match state.remove(DEFERRED_STATE_KEY) {
        Some(Value::Array(names)) => names,
        _ => Vec::new(),
    };
    for name in pending {
        if !all.contains(&name) {
            all.push(name);
        }
    }
    state.insert(DEFERRED_STATE_KEY.to_owned(), Value::Array(all));
}

/// Whether `name` is loaded: offered to the model with its schema.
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

/// Whether `name` is a spelling of the loader's name that dispatch accepts.
pub(crate) fn is_loader_name(name: &str) -> bool {
    name.replace('-', "_").eq_ignore_ascii_case(LOAD_TOOLS)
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
