//! Turning what a server sends into tati's types. Everything goes through JSON, so the code
//! depends on the protocol's wire format and not on the shapes of one client library.

use serde::Deserialize;
use serde_json::Value;

use crate::message::{ContentBlock, DocumentFormat, DocumentSource, ImageFormat, ImageSource};
use crate::tool::{ToolAnnotations, ToolOutput};

/// The result of a `tools/call`, as the model should see it.
pub(crate) fn tool_output(result: &Value) -> ToolOutput {
    let mut text: Vec<String> = Vec::new();
    let mut blocks = Vec::new();
    let items = result
        .get("content")
        .and_then(Value::as_array)
        .map_or(&[][..], Vec::as_slice);
    for item in items {
        match item.get("type").and_then(Value::as_str) {
            Some("text") => text.push(str_field(item, "text").to_owned()),
            Some("image") => match image(item) {
                Some(block) => blocks.push(block),
                None => text.push(note("image", item)),
            },
            Some("audio") => text.push(note("audio", item)),
            Some("resource") => embedded(item, &mut text, &mut blocks),
            Some("resource_link") => text.push(format!(
                "[resource: {} ({})]",
                str_field(item, "name"),
                str_field(item, "uri")
            )),
            _ => text.push(note("content", item)),
        }
    }
    if let Some(data) = result.get("structuredContent").filter(|v| !v.is_null()) {
        blocks.push(ContentBlock::Json { json: data.clone() });
    }
    let mut content = text.join("\n");
    if content.is_empty() && blocks.is_empty() {
        content = "(no output)".to_owned();
    }
    let failed = result
        .get("isError")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut output = if failed {
        ToolOutput::error(content)
    } else {
        ToolOutput::new(content)
    };
    output.blocks = blocks;
    output
}

fn str_field<'a>(value: &'a Value, key: &str) -> &'a str {
    value.get(key).and_then(Value::as_str).unwrap_or("")
}

fn note(kind: &str, item: &Value) -> String {
    let mime = str_field(item, "mimeType");
    if mime.is_empty() {
        format!("[{kind} not shown]")
    } else {
        format!("[{kind} not shown: {mime}]")
    }
}

fn image(item: &Value) -> Option<ContentBlock> {
    let format = match str_field(item, "mimeType") {
        "image/png" => ImageFormat::Png,
        "image/jpeg" | "image/jpg" => ImageFormat::Jpeg,
        "image/gif" => ImageFormat::Gif,
        "image/webp" => ImageFormat::Webp,
        _ => return None,
    };
    let data = str_field(item, "data");
    (!data.is_empty()).then(|| ContentBlock::Image {
        format,
        source: ImageSource::Base64(data.to_owned()),
    })
}

fn embedded(item: &Value, text: &mut Vec<String>, blocks: &mut Vec<ContentBlock>) {
    let Some(resource) = item.get("resource") else {
        return text.push(note("resource", item));
    };
    let uri = str_field(resource, "uri");
    if let Some(body) = resource.get("text").and_then(Value::as_str) {
        text.push(format!("[resource {uri}]\n{body}"));
    } else if let Some(data) = resource.get("blob").and_then(Value::as_str) {
        let mime = str_field(resource, "mimeType");
        if let Some(block) = image(&serde_json::json!({"data": data, "mimeType": mime})) {
            blocks.push(block);
        } else if let Some(format) = document_format(mime) {
            blocks.push(ContentBlock::Document {
                name: uri.to_owned(),
                format,
                source: DocumentSource::Base64(data.to_owned()),
            });
        } else {
            text.push(note(&format!("resource {uri}"), resource));
        }
    } else {
        text.push(note("resource", resource));
    }
}

fn document_format(mime: &str) -> Option<DocumentFormat> {
    Some(match mime {
        "application/pdf" => DocumentFormat::Pdf,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => {
            DocumentFormat::Docx
        }
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => DocumentFormat::Xlsx,
        _ => return None,
    })
}

/// The hints a tool lists about itself.
pub(crate) fn annotations(tool: &Value) -> ToolAnnotations {
    let mut out = ToolAnnotations::new();
    if let Some(hints) = tool.get("annotations") {
        if let Some(title) = hints.get("title").and_then(Value::as_str) {
            out = out.title(title);
        }
        for (key, set) in [
            ("readOnlyHint", ToolAnnotations::read_only as fn(_, _) -> _),
            ("destructiveHint", ToolAnnotations::destructive),
            ("idempotentHint", ToolAnnotations::idempotent),
            ("openWorldHint", ToolAnnotations::open_world),
        ] {
            if let Some(flag) = hints.get(key).and_then(Value::as_bool) {
                out = set(out, flag);
            }
        }
    } else if let Some(title) = tool.get("title").and_then(Value::as_str) {
        out = out.title(title);
    }
    out
}

/// One argument a prompt takes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct McpPromptArgument {
    /// The argument's name.
    pub name: String,
    /// What it is for.
    #[serde(default)]
    pub description: Option<String>,
    /// The prompt cannot be built without it.
    #[serde(default)]
    pub required: bool,
}

/// A prompt a server offers.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct McpPrompt {
    /// The prompt's name.
    pub name: String,
    /// What it does.
    #[serde(default)]
    pub description: Option<String>,
    /// The arguments it takes.
    #[serde(default)]
    pub arguments: Vec<McpPromptArgument>,
}

/// A resource a server offers.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct McpResource {
    /// Its address, which `read_resource` takes.
    pub uri: String,
    /// A name for people.
    #[serde(default)]
    pub name: String,
    /// What it holds.
    #[serde(default)]
    pub description: Option<String>,
    /// Its media type.
    #[serde(default, rename = "mimeType")]
    pub mime_type: Option<String>,
}

/// A template for resource addresses, such as `file:///logs/{name}`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct McpResourceTemplate {
    /// The template, in RFC 6570 form.
    #[serde(rename = "uriTemplate")]
    pub uri_template: String,
    /// A name for people.
    #[serde(default)]
    pub name: String,
    /// What the resources hold.
    #[serde(default)]
    pub description: Option<String>,
    /// Their media type.
    #[serde(default, rename = "mimeType")]
    pub mime_type: Option<String>,
}

/// What reading a resource returned: text or base64 bytes.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct McpResourceContents {
    /// The address.
    pub uri: String,
    /// The media type.
    #[serde(default, rename = "mimeType")]
    pub mime_type: Option<String>,
    /// The text, for a text resource.
    #[serde(default)]
    pub text: Option<String>,
    /// The bytes, base64 encoded, for a binary resource.
    #[serde(default)]
    pub blob: Option<String>,
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn embedded_images_and_documents_become_blocks_and_the_rest_notes() {
        let out = tool_output(&json!({"content": [
            {"type": "resource", "resource": {"uri": "mem://a", "mimeType": "image/png", "blob": "AAAA"}},
            {"type": "resource", "resource": {"uri": "mem://b", "mimeType": "application/pdf", "blob": "BBBB"}},
            {"type": "resource", "resource": {"uri": "mem://c", "mimeType": "application/zip", "blob": "CCCC"}},
            {"type": "resource", "resource": {"uri": "mem://d", "text": "hello"}},
            {"type": "audio", "data": "x", "mimeType": "audio/wav"},
            {"type": "resource_link", "uri": "mem://e", "name": "e"}
        ]}));

        assert!(matches!(out.blocks[0], ContentBlock::Image { .. }));
        assert!(matches!(
            out.blocks[1],
            ContentBlock::Document {
                format: DocumentFormat::Pdf,
                ..
            }
        ));
        assert_eq!(out.blocks.len(), 2);
        assert!(
            out.content
                .contains("[resource mem://c not shown: application/zip]"),
            "{}",
            out.content
        );
        assert!(out.content.contains("[resource mem://d]\nhello"));
        assert!(out.content.contains("[audio not shown: audio/wav]"));
        assert!(out.content.contains("[resource: e (mem://e)]"));
    }

    #[test]
    fn an_error_flag_and_an_empty_result_are_kept_apart() {
        let failed =
            tool_output(&json!({"content": [{"type": "text", "text": "no"}], "isError": true}));
        assert!(failed.is_error && failed.content == "no");

        let empty = tool_output(&json!({"content": []}));
        assert!(!empty.is_error && empty.content == "(no output)");
    }

    #[test]
    fn an_image_of_an_unknown_kind_is_a_note_not_a_block() {
        let out = tool_output(&json!({"content": [
            {"type": "image", "data": "AAAA", "mimeType": "image/tiff"}]}));

        assert!(out.blocks.is_empty());
        assert_eq!(out.content, "[image not shown: image/tiff]");
    }
}
