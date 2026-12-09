//! [`ContentBlock`]: the non-plain-text parts a tool result can carry.

use std::borrow::Cow;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One block of a tool result, after its leading text.
///
/// Serialized with a `type` tag, so blocks survive a session save and load.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
#[non_exhaustive]
pub enum ContentBlock {
    /// More text.
    Text {
        /// The text.
        text: String,
    },
    /// Structured data, sent to a text-only wire as compact JSON.
    Json {
        /// The value.
        json: Value,
    },
    /// An image, for a model with vision.
    Image {
        /// Encoding of the image.
        format: ImageFormat,
        /// Where the image is.
        source: ImageSource,
    },
    /// A named document.
    Document {
        /// File name or title shown to the model.
        name: String,
        /// Kind of document.
        format: DocumentFormat,
        /// The document itself.
        source: DocumentSource,
    },
}

/// Encoding of an image block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ImageFormat {
    /// PNG.
    Png,
    /// JPEG.
    Jpeg,
    /// GIF.
    Gif,
    /// WebP.
    Webp,
}

impl ImageFormat {
    pub(crate) fn mime_type(self) -> &'static str {
        match self {
            ImageFormat::Png => "image/png",
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::Gif => "image/gif",
            ImageFormat::Webp => "image/webp",
        }
    }
}

/// Where an image is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum ImageSource {
    /// The image bytes, already base64 encoded.
    Base64(String),
    /// A URL the model server fetches itself. Not every server does.
    Url(String),
}

/// Kind of a document block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum DocumentFormat {
    /// Plain text.
    Txt,
    /// Markdown.
    Md,
    /// Comma separated values.
    Csv,
    /// HTML.
    Html,
    /// PDF.
    Pdf,
    /// Word.
    Docx,
    /// Excel.
    Xlsx,
}

/// The content of a document block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum DocumentSource {
    /// Text the model can read directly.
    Text(String),
    /// Binary bytes, already base64 encoded. The OpenAI-compatible client cannot send
    /// these.
    Base64(String),
}

impl ContentBlock {
    /// A text block.
    pub fn text(text: impl Into<String>) -> Self {
        ContentBlock::Text { text: text.into() }
    }

    /// A JSON block.
    pub fn json(json: Value) -> Self {
        ContentBlock::Json { json }
    }

    /// An image from base64 encoded bytes.
    pub fn image(format: ImageFormat, base64: impl Into<String>) -> Self {
        ContentBlock::Image {
            format,
            source: ImageSource::Base64(base64.into()),
        }
    }

    /// A document whose content is text.
    pub fn document(
        name: impl Into<String>,
        format: DocumentFormat,
        text: impl Into<String>,
    ) -> Self {
        ContentBlock::Document {
            name: name.into(),
            format,
            source: DocumentSource::Text(text.into()),
        }
    }

    /// The block as text, or `None` when it cannot be written as text (an image or a
    /// binary document).
    pub fn as_text(&self) -> Option<Cow<'_, str>> {
        match self {
            ContentBlock::Text { text } => Some(Cow::Borrowed(text)),
            ContentBlock::Json { json } => Some(Cow::Owned(json.to_string())),
            ContentBlock::Document {
                name,
                source: DocumentSource::Text(text),
                ..
            } => Some(Cow::Owned(format!("[document {name}]\n{text}"))),
            ContentBlock::Image { .. } | ContentBlock::Document { .. } => None,
        }
    }

    /// A short description for error messages and omission notes.
    pub(crate) fn label(&self) -> String {
        match self {
            ContentBlock::Text { .. } => "text".to_owned(),
            ContentBlock::Json { .. } => "JSON".to_owned(),
            ContentBlock::Image { .. } => "image".to_owned(),
            ContentBlock::Document { name, .. } => format!("document `{name}`"),
        }
    }
}

/// A tool result's leading text followed by every block that can be written as text, one
/// per line, and a note for each block `noted` picks out of those that cannot.
pub(crate) fn result_text(
    content: &str,
    blocks: &[ContentBlock],
    noted: impl Fn(&ContentBlock) -> bool,
) -> String {
    let mut text = content.to_owned();
    // The model is told what it is missing. Refusing the request instead would refuse every
    // later one too, since the result stays in the history.
    let parts = blocks.iter().filter_map(|block| {
        block.as_text().or_else(|| {
            noted(block).then(|| {
                let label = block.label();
                Cow::Owned(format!("[{label} not shown: this model cannot read it]"))
            })
        })
    });
    for part in parts {
        if !text.is_empty() {
            text.push('\n');
        }
        text.push_str(&part);
    }
    text
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn every_kind() -> Vec<ContentBlock> {
        vec![
            ContentBlock::text("more"),
            ContentBlock::json(json!({"n": 1})),
            ContentBlock::image(ImageFormat::Png, "aGk="),
            ContentBlock::Image {
                format: ImageFormat::Webp,
                source: ImageSource::Url("https://example.com/a.webp".into()),
            },
            ContentBlock::document("a.md", DocumentFormat::Md, "# A"),
            ContentBlock::Document {
                name: "b.pdf".into(),
                format: DocumentFormat::Pdf,
                source: DocumentSource::Base64("aGk=".into()),
            },
        ]
    }

    #[test]
    fn every_kind_round_trips() {
        for block in every_kind() {
            let value = serde_json::to_value(&block).unwrap();
            assert_eq!(
                serde_json::from_value::<ContentBlock>(value).unwrap(),
                block
            );
        }
    }

    #[test]
    fn result_text_keeps_order_and_skips_what_is_not_text() {
        assert_eq!(
            result_text("head", &every_kind(), |_| false),
            "head\nmore\n{\"n\":1}\n[document a.md]\n# A"
        );
        let only = [ContentBlock::text("only")];
        assert_eq!(result_text("", &only, |_| false), "only");
    }
}
