//! `notebook`: named text notes the model keeps between turns.
//!
//! The notes live in the run's [`ToolState`](crate::tool::ToolState) under the key
//! `notebooks`, so they are saved with the conversation and come back with a resumed session.

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use crate::tool::{FunctionTool, ToolContext, ToolError, ToolOutput};

/// The state key the notebooks are kept under.
pub const NOTEBOOK_STATE_KEY: &str = "notebooks";
/// The most bytes one notebook holds unless [`notebook_with`] says otherwise.
pub const DEFAULT_NOTEBOOK_BYTES: usize = 64 * 1024;
/// The most lines `read` returns at once.
const READ_LINES: usize = 200;

#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum Action {
    /// Make a notebook, replacing one with that name.
    Create,
    /// Show the names of all notebooks.
    List,
    /// Show a notebook, or some of its lines.
    Read,
    /// Add text at the end.
    Append,
    /// Replace text, which must occur exactly once.
    Replace,
    /// Add text after a line.
    Insert,
    /// Remove a notebook.
    Clear,
}

#[derive(JsonSchema, Deserialize)]
struct Args {
    /// What to do.
    action: Action,
    /// The notebook, for every action but `list`.
    name: Option<String>,
    /// The text for `create`, `append` and `insert`.
    text: Option<String>,
    /// For `replace`: the text to find.
    old_text: Option<String>,
    /// For `replace`: what to put in its place.
    new_text: Option<String>,
    /// For `insert`: the line to insert after, counting from 1; 0 inserts at the top.
    after_line: Option<u64>,
    /// For `read`: the first line, counting from 1.
    start_line: Option<u64>,
    /// For `read`: the last line.
    end_line: Option<u64>,
}

/// The `notebook` tool with the default size limit.
pub fn notebook() -> FunctionTool {
    notebook_with(DEFAULT_NOTEBOOK_BYTES)
}

/// The `notebook` tool where one notebook holds at most `max_bytes` (at least 1).
pub fn notebook_with(max_bytes: usize) -> FunctionTool {
    let max_bytes = max_bytes.max(1);
    FunctionTool::new(
        "notebook",
        "Keep notes you will need later, such as a plan, findings or a to-do list. Actions: \
         create, list, read, append, replace, insert, clear. Notes stay across turns.",
        move |args: Args, ctx: ToolContext| async move { run(args, &ctx, max_bytes) },
    )
}

fn run(args: Args, ctx: &ToolContext, max_bytes: usize) -> Result<ToolOutput, ToolError> {
    if matches!(args.action, Action::List) {
        let books = books(ctx);
        let names: Vec<&String> = books.keys().collect();
        return Ok(ToolOutput::new(if names.is_empty() {
            "(no notebooks)".to_owned()
        } else {
            names
                .iter()
                .map(|n| n.as_str())
                .collect::<Vec<_>>()
                .join("\n")
        }));
    }
    let name = args
        .name
        .as_deref()
        .map(str::trim)
        .filter(|n| !n.is_empty())
        .ok_or_else(|| ToolError::msg("`name` is required"))?
        .to_owned();
    if let Action::Read = args.action {
        let books = books(ctx);
        let text = book(&books, &name)?;
        return Ok(ToolOutput::new(show(text, args.start_line, args.end_line)));
    }
    // The change is computed inside the update, so two calls on one notebook never lose a
    // write.
    let mut outcome: Result<String, String> = Err("unreachable".into());
    ctx.state().update(NOTEBOOK_STATE_KEY, |current| {
        let mut books = current
            .as_ref()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default();
        outcome = change(&mut books, &name, &args, max_bytes);
        // A change that failed leaves what was stored exactly as it was.
        if outcome.is_err() {
            current
        } else {
            Some(Value::Object(books))
        }
    });
    outcome.map(ToolOutput::new).map_err(ToolError::msg)
}

fn books(ctx: &ToolContext) -> Map<String, Value> {
    ctx.state()
        .get(NOTEBOOK_STATE_KEY)
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn book<'a>(books: &'a Map<String, Value>, name: &str) -> Result<&'a str, ToolError> {
    books
        .get(name)
        .and_then(Value::as_str)
        .ok_or_else(|| ToolError::msg(format!("no notebook named `{name}`")))
}

/// Lines `start..=end` (from 1) with their numbers, at most [`READ_LINES`] of them.
fn show(text: &str, start: Option<u64>, end: Option<u64>) -> String {
    let lines: Vec<&str> = text.lines().collect();
    if lines.is_empty() {
        return "(empty)".to_owned();
    }
    let first = start.unwrap_or(1).max(1) as usize;
    let last = end
        .map_or(lines.len(), |e| e as usize)
        .min(lines.len())
        .min(first.saturating_add(READ_LINES - 1));
    if first > last {
        return format!("(the notebook has {} lines)", lines.len());
    }
    let mut out: Vec<String> = (first..=last)
        .map(|n| format!("{n}\t{}", lines[n - 1]))
        .collect();
    // A range the model asked for needs no note; one cut short by the limit does.
    if last < lines.len() && end.is_none_or(|e| e as usize > last) {
        out.push(format!(
            "... {} more lines; read from line {}",
            lines.len() - last,
            last + 1
        ));
    }
    out.join("\n")
}

fn change(
    books: &mut Map<String, Value>,
    name: &str,
    args: &Args,
    max_bytes: usize,
) -> Result<String, String> {
    let current = books.get(name).and_then(Value::as_str).map(str::to_owned);
    let missing = || format!("no notebook named `{name}`");
    let text = |field: &Option<String>, what: &str| {
        field
            .clone()
            .ok_or_else(|| format!("`{what}` is required for this action"))
    };
    let next = match args.action {
        Action::Create => text(&args.text, "text").or_else(|_| Ok::<_, String>(String::new()))?,
        Action::Append => {
            let mut body = current.ok_or_else(missing)?;
            if !body.is_empty() && !body.ends_with('\n') {
                body.push('\n');
            }
            body + &text(&args.text, "text")?
        }
        Action::Replace => {
            let body = current.ok_or_else(missing)?;
            let old = text(&args.old_text, "old_text")?;
            let new = text(&args.new_text, "new_text")?;
            if old.is_empty() {
                return Err("`old_text` must not be empty".into());
            }
            match body.matches(&old).count() {
                0 => return Err("`old_text` was not found".into()),
                1 => body.replacen(&old, &new, 1),
                n => return Err(format!("`old_text` occurs {n} times; make it longer")),
            }
        }
        Action::Insert => {
            let body = current.ok_or_else(missing)?;
            let after = line_after(args.after_line, body.lines().count())?;
            let added = text(&args.text, "text")?;
            // Cut at the end of line `after`, so the lines around it keep their endings.
            let at: usize = body.split_inclusive('\n').take(after).map(str::len).sum();
            let (head, tail) = body.split_at(at);
            let lead = if head.is_empty() || head.ends_with('\n') {
                ""
            } else {
                "\n"
            };
            format!("{head}{lead}{added}\n{tail}")
        }
        Action::Clear => {
            books.remove(name).ok_or_else(missing)?;
            return Ok(format!("Removed notebook `{name}`."));
        }
        Action::List | Action::Read => unreachable!("handled before the change"),
    };
    if next.len() > max_bytes {
        return Err(format!(
            "the notebook would hold {} bytes; the limit is {max_bytes}",
            next.len()
        ));
    }
    books.insert(name.to_owned(), json!(next));
    Ok(format!("Notebook `{name}` now has {} bytes.", next.len()))
}

fn line_after(after: Option<u64>, lines: usize) -> Result<usize, String> {
    let after = after.ok_or("`after_line` is required for `insert`")? as usize;
    if after > lines {
        return Err(format!("the notebook has {lines} lines"));
    }
    Ok(after)
}
