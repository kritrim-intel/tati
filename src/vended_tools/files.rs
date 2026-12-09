//! `read`, `write` and `edit`.

use std::sync::Arc;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use schemars::JsonSchema;
use serde::Deserialize;
use tokio::sync::Mutex;

use super::Limits;
use crate::message::{ContentBlock, DocumentFormat, DocumentSource, ImageFormat};
use crate::sandbox::{Sandbox, SandboxError};
use crate::tool::{FunctionTool, ToolAnnotations, ToolContext, ToolError, ToolOutput};

#[derive(JsonSchema, Deserialize)]
struct ReadArgs {
    /// A file or directory, absolute or relative to the working directory.
    path: String,
    /// The first line to show, counting from 1.
    offset: Option<u64>,
    /// How many lines to show.
    limit: Option<u64>,
}

/// `read`: a text file as numbered lines, a directory as a listing, an image or a PDF, Word or
/// Excel file as a content block.
pub fn read(sandbox: Arc<dyn Sandbox>, limits: Limits) -> FunctionTool {
    FunctionTool::new(
        "read",
        "Read a file as numbered lines, or list a directory. Use offset and limit for long \
         files.",
        move |args: ReadArgs, _: ToolContext| {
            let sandbox = sandbox.clone();
            async move { read_path(sandbox.as_ref(), args, limits).await }
        },
    )
    .with_annotations(ToolAnnotations::new().read_only(true))
}

async fn read_path(
    sandbox: &dyn Sandbox,
    args: ReadArgs,
    limits: Limits,
) -> Result<ToolOutput, ToolError> {
    let path = args.path.as_str();
    let name = path.rsplit('/').next().unwrap_or(path);
    let extension = name
        .rsplit_once('.')
        .map_or_else(String::new, |(_, e)| e.to_ascii_lowercase());
    let media = matches!(
        extension.as_str(),
        "png" | "jpg" | "jpeg" | "gif" | "webp" | "pdf" | "docx" | "xlsx"
    );
    let cap = if media {
        limits.media_bytes
    } else {
        limits.file_bytes
    };
    let bytes = match sandbox.read_file(path, cap).await {
        Ok(bytes) => bytes,
        Err(SandboxError::IsDirectory(_)) => return list(sandbox, path, limits).await,
        Err(error) => return Err(error.into()),
    };
    if media {
        return media_block(name, &extension, &bytes, limits);
    }
    let Ok(text) = String::from_utf8(bytes) else {
        return Err(ToolError::msg(format!("{path} is not UTF-8 text")));
    };
    Ok(ToolOutput::new(window(
        &text,
        args.offset,
        args.limit,
        limits,
    )))
}

/// The block for a file whose bytes are what its extension promises.
fn media_block(
    name: &str,
    extension: &str,
    bytes: &[u8],
    limits: Limits,
) -> Result<ToolOutput, ToolError> {
    let image = match extension {
        "png" => Some((ImageFormat::Png, bytes.starts_with(b"\x89PNG\r\n\x1a\n"))),
        "jpg" | "jpeg" => Some((ImageFormat::Jpeg, bytes.starts_with(b"\xff\xd8\xff"))),
        "gif" => Some((ImageFormat::Gif, bytes.starts_with(b"GIF8"))),
        "webp" => Some((
            ImageFormat::Webp,
            bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP"),
        )),
        _ => None,
    };
    let document = match extension {
        "pdf" => Some((DocumentFormat::Pdf, bytes.starts_with(b"%PDF-"))),
        "docx" => Some((DocumentFormat::Docx, bytes.starts_with(b"PK\x03\x04"))),
        "xlsx" => Some((DocumentFormat::Xlsx, bytes.starts_with(b"PK\x03\x04"))),
        _ => None,
    };
    let genuine = image.map(|i| i.1).or(document.map(|d| d.1)) == Some(true);
    if !genuine {
        return Err(ToolError::msg(format!(
            "{name} is not really a .{extension} file"
        )));
    }
    let about = format!("{name} ({extension}, {} bytes)", bytes.len());
    if !limits.media {
        return Ok(ToolOutput::new(format!("{about}: contents not shown")));
    }
    let data = STANDARD.encode(bytes);
    let block = match (image, document) {
        (Some((format, _)), _) => ContentBlock::image(format, data),
        (None, Some((format, _))) => ContentBlock::Document {
            name: name.to_owned(),
            format,
            source: DocumentSource::Base64(data),
        },
        (None, None) => return Err(ToolError::msg(format!("cannot read {name}"))),
    };
    Ok(ToolOutput::new(about).with_block(block))
}

/// Numbered lines from `offset`, stopping at the line or byte limit, with a note saying where
/// to go on.
fn window(text: &str, offset: Option<u64>, limit: Option<u64>, limits: Limits) -> String {
    let total = text.lines().count();
    if total == 0 {
        return "(the file is empty)".to_owned();
    }
    let first = usize::try_from(offset.unwrap_or(1).max(1)).unwrap_or(usize::MAX);
    if first > total {
        return format!("(the file has {total} lines; offset {first} is past the end)");
    }
    let wanted = limit
        .and_then(|l| usize::try_from(l).ok())
        .map_or(limits.lines, |l| l.clamp(1, limits.lines.max(1)));
    let mut out = String::new();
    let mut last = first - 1;
    for (i, line) in text.lines().enumerate().skip(first - 1).take(wanted) {
        let numbered = format!("{}\t{line}\n", i + 1);
        if out.len() + numbered.len() > limits.output_bytes {
            if out.is_empty() {
                // One line longer than the whole budget: show its start.
                let mut end = limits.output_bytes.min(numbered.len());
                while !numbered.is_char_boundary(end) {
                    end -= 1;
                }
                out.push_str(&numbered[..end]);
                out.push_str("[line cut]\n");
                last = i + 1;
            }
            break;
        }
        out.push_str(&numbered);
        last = i + 1;
    }
    if first > 1 || last < total {
        out.push_str(&format!("[lines {first}-{last} of {total}]"));
    }
    out
}

async fn list(sandbox: &dyn Sandbox, path: &str, limits: Limits) -> Result<ToolOutput, ToolError> {
    // One more than is shown tells whether there are more.
    let entries = sandbox
        .list_files(path, limits.lines.saturating_add(1))
        .await?;
    if entries.is_empty() {
        return Ok(ToolOutput::new("(the directory is empty)"));
    }
    let mut out = String::new();
    for (i, entry) in entries.iter().enumerate() {
        let slash = if entry.is_dir { "/" } else { "" };
        if i >= limits.lines || out.len() + entry.name.len() > limits.output_bytes {
            out.push_str("[more entries not shown]\n");
            break;
        }
        out.push_str(&format!("{}{slash}\n", entry.name));
    }
    Ok(ToolOutput::new(out))
}

#[derive(JsonSchema, Deserialize)]
struct WriteArgs {
    /// The file, absolute or relative to the working directory.
    path: String,
    /// The whole new content of the file.
    content: String,
}

/// `write`: create or replace a text file.
pub fn write(sandbox: Arc<dyn Sandbox>) -> FunctionTool {
    FunctionTool::new(
        "write",
        "Create a file, or replace the whole content of an existing one.",
        move |args: WriteArgs, _: ToolContext| {
            let sandbox = sandbox.clone();
            async move {
                sandbox
                    .write_file(&args.path, args.content.as_bytes())
                    .await?;
                let lines = args.content.lines().count();
                let noun = if lines == 1 { "line" } else { "lines" };
                Ok(ToolOutput::new(format!(
                    "Wrote {lines} {noun} to {}",
                    args.path
                )))
            }
        },
    )
    .with_annotations(ToolAnnotations::new().destructive(true).idempotent(true))
}

#[derive(JsonSchema, Deserialize)]
struct EditArgs {
    /// The file, absolute or relative to the working directory.
    path: String,
    /// The exact text to replace. It must appear exactly once.
    old_str: String,
    /// The text to put there.
    new_str: String,
}

/// `edit`: replace the one occurrence of a piece of text in a file.
pub fn edit(sandbox: Arc<dyn Sandbox>, limits: Limits) -> FunctionTool {
    // A reply may hold several edits of one file, and they run at once: each must read what
    // the one before wrote.
    let turn: Arc<Mutex<()>> = Arc::default();
    FunctionTool::new(
        "edit",
        "Replace one exact piece of text in a file. Read the file first and copy the text \
         without line numbers.",
        move |args: EditArgs, _: ToolContext| {
            let (sandbox, turn) = (sandbox.clone(), turn.clone());
            async move {
                let _mine = turn.lock().await;
                replace(sandbox.as_ref(), args, limits).await
            }
        },
    )
    .with_annotations(ToolAnnotations::new().destructive(true))
}

async fn replace(
    sandbox: &dyn Sandbox,
    args: EditArgs,
    limits: Limits,
) -> Result<ToolOutput, ToolError> {
    let path = args.path.as_str();
    if args.old_str.is_empty() {
        return Err(ToolError::msg("old_str must not be empty"));
    }
    let bytes = sandbox.read_file(path, limits.file_bytes).await?;
    let Ok(text) = String::from_utf8(bytes) else {
        return Err(ToolError::msg(format!("{path} is not UTF-8 text")));
    };
    match text.matches(&args.old_str).count() {
        1 => {}
        0 => {
            return Err(ToolError::msg(format!(
                "old_str is not in {path}; it must match exactly, spaces included"
            )));
        }
        n => {
            return Err(ToolError::msg(format!(
                "old_str is in {path} {n} times; add surrounding lines to make it unique"
            )));
        }
    }
    let changed = text.replacen(&args.old_str, &args.new_str, 1);
    sandbox.write_file(path, changed.as_bytes()).await?;
    Ok(ToolOutput::new(format!("Edited {path}")))
}
