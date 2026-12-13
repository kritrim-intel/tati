//! Offloading: keep large tool results out of the context.
//!
//! [`Offload`] is a [`Plugin`]. A successful tool result longer than a threshold is written to
//! an [`OffloadStore`]; what the history holds (and so every later request) is a short
//! preview and an id. A `read_offloaded` tool lets the model fetch ranges of the stored text.
//! The history is written once, with the preview, and never rewritten.
//!
//! It is tool middleware, so after-call hooks and result events see the preview, not the full
//! text. Errors, results with a failed store write, and `read_offloaded` itself are left
//! alone.

use std::collections::VecDeque;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde_json::{Value, json};
use thiserror::Error;
use tokio::sync::Mutex;

use crate::agent::Plugin;
use crate::message::ToolCall;
use crate::tool::{Next, Tool, ToolContext, ToolError, ToolMiddleware, ToolOutput};

/// The name of the tool that reads stored results.
pub const READ_OFFLOADED: &str = "read_offloaded";

/// Numbers staging files, across all stores of the process.
static STAGING: AtomicU64 = AtomicU64::new(0);

const DEFAULT_THRESHOLD: usize = 8_000;
const DEFAULT_PREVIEW: usize = 1_000;
const DEFAULT_MAX_READ: usize = 4_000;

/// Why a store or a setting failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum OffloadError {
    /// The store could not write or read.
    #[error("offload store: {0}")]
    Store(String),
    /// A text is larger than the store takes.
    #[error("the text of {size} {unit} is larger than the store's limit of {max}")]
    TooLarge {
        /// The text's size.
        size: usize,
        /// What `size` and `max` count: "characters" or "bytes".
        unit: &'static str,
        /// The limit.
        max: usize,
    },
    /// A size setting is not allowed.
    #[error("{0}")]
    Settings(String),
}

/// A part of a stored text. Positions count characters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Slice {
    /// The text from `start`, at most the length asked for.
    pub text: String,
    /// Where it starts.
    pub start: usize,
    /// The length of the whole stored text.
    pub total: usize,
}

/// Where large results are kept. Ids are not secrets and a store is not per conversation:
/// give each user or conversation its own store if results must not mix.
#[async_trait]
pub trait OffloadStore: Send + Sync {
    /// Keep `text` and return its new id.
    async fn put(&self, text: &str) -> Result<String, OffloadError>;

    /// Up to `max_chars` characters of the text with `id`, from character `start`. `None`
    /// when the id is unknown or has expired. A `start` past the end gives an empty slice.
    async fn read(
        &self,
        id: &str,
        start: usize,
        max_chars: usize,
    ) -> Result<Option<Slice>, OffloadError>;
}

fn new_id(counter: &AtomicU64, seed: u64) -> String {
    format!("off-{seed:x}-{:x}", counter.fetch_add(1, Ordering::Relaxed))
}

fn seed() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| {
        u64::try_from(d.as_nanos() & u128::from(u64::MAX)).unwrap_or(0)
    })
}

fn slice_of(text: &str, start: usize, max_chars: usize) -> Slice {
    Slice {
        text: text.chars().skip(start).take(max_chars).collect(),
        start,
        total: text.chars().count(),
    }
}

/// A bounded in-process store. The oldest results go first when a limit is reached.
#[derive(Debug)]
pub struct InMemoryOffloadStore {
    max_entries: usize,
    max_chars: usize,
    counter: AtomicU64,
    seed: u64,
    state: Mutex<MemoryState>,
}

#[derive(Debug, Default)]
struct MemoryState {
    entries: VecDeque<(String, Arc<str>)>,
    chars: usize,
}

impl Default for InMemoryOffloadStore {
    fn default() -> Self {
        Self::new()
    }
}

impl InMemoryOffloadStore {
    /// A store of at most 64 results and 4 million characters in all.
    pub fn new() -> Self {
        Self::with_limits(64, 4_000_000)
    }

    /// A store of at most `max_entries` results (at least one) and `max_chars` characters in
    /// all.
    pub fn with_limits(max_entries: usize, max_chars: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_chars,
            counter: AtomicU64::new(0),
            seed: seed(),
            state: Mutex::new(MemoryState::default()),
        }
    }
}

#[async_trait]
impl OffloadStore for InMemoryOffloadStore {
    async fn put(&self, text: &str) -> Result<String, OffloadError> {
        let chars = text.chars().count();
        if chars > self.max_chars {
            return Err(OffloadError::TooLarge {
                size: chars,
                unit: "characters",
                max: self.max_chars,
            });
        }
        let id = new_id(&self.counter, self.seed);
        let mut state = self.state.lock().await;
        while state.entries.len() >= self.max_entries
            || (state.chars + chars > self.max_chars && !state.entries.is_empty())
        {
            if let Some((_, old)) = state.entries.pop_front() {
                state.chars -= old.chars().count();
            }
        }
        state.chars += chars;
        state.entries.push_back((id.clone(), Arc::from(text)));
        Ok(id)
    }

    async fn read(
        &self,
        id: &str,
        start: usize,
        max_chars: usize,
    ) -> Result<Option<Slice>, OffloadError> {
        let text = {
            let state = self.state.lock().await;
            state
                .entries
                .iter()
                .find(|(key, _)| key == id)
                .map(|(_, text)| text.clone())
        };
        Ok(text.map(|text| slice_of(&text, start, max_chars)))
    }
}

/// A store with one file per result in a directory, so ids stay valid across restarts and a
/// saved session can still read what it offloaded.
#[derive(Debug)]
pub struct FileOffloadStore {
    dir: PathBuf,
    max_bytes: usize,
    counter: AtomicU64,
}

impl FileOffloadStore {
    /// Keep results in `dir` (created when first written), at most 16 MiB each.
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self {
            dir: dir.into(),
            max_bytes: 16 * 1024 * 1024,
            counter: AtomicU64::new(0),
        }
    }

    /// The largest result accepted, in bytes.
    pub fn with_max_bytes(mut self, bytes: usize) -> Self {
        self.max_bytes = bytes;
        self
    }

    fn path(&self, id: &str) -> Option<PathBuf> {
        // Only the form `off-<hex>-<hex>` that this store makes: another file in the
        // directory cannot be read by guessing its name.
        let mut parts = id.split('-');
        let hex = |part: Option<&str>| {
            part.is_some_and(|p| {
                !p.is_empty()
                    && p.len() <= 16
                    && p.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
            })
        };
        let plain = parts.next() == Some("off")
            && hex(parts.next())
            && hex(parts.next())
            && parts.next().is_none();
        plain.then(|| self.dir.join(format!("{id}.txt")))
    }
}

fn store_error(e: impl std::fmt::Display) -> OffloadError {
    OffloadError::Store(e.to_string())
}

#[async_trait]
impl OffloadStore for FileOffloadStore {
    async fn put(&self, text: &str) -> Result<String, OffloadError> {
        if text.len() > self.max_bytes {
            return Err(OffloadError::TooLarge {
                size: text.len(),
                unit: "bytes",
                max: self.max_bytes,
            });
        }
        let (dir, text) = (self.dir.clone(), text.to_owned());
        let ids: Vec<String> = (0..3).map(|_| new_id(&self.counter, seed())).collect();
        let nonce = STAGING.fetch_add(1, Ordering::Relaxed);
        let paths: Vec<PathBuf> = ids
            .iter()
            .map(|id| self.path(id).ok_or_else(|| store_error("bad id")))
            .collect::<Result<_, _>>()?;
        let taken = tokio::task::spawn_blocking(move || {
            use std::io::Write;
            std::fs::create_dir_all(&dir)?;
            // Written under a name no other writer uses, then linked to the id, which fails
            // if the id exists: a result is never overwritten, and a failed write leaves
            // nothing readable under the id.
            let temp = dir.join(format!(".{}-{nonce}.part", std::process::id()));
            let staged = (|| {
                let mut file = std::fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&temp)?;
                file.write_all(text.as_bytes())?;
                file.sync_all()
            })();
            let linked = staged.and_then(|()| {
                for (index, path) in paths.iter().enumerate() {
                    match std::fs::hard_link(&temp, path) {
                        Ok(()) => return Ok(index),
                        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
                        Err(e) => return Err(e),
                    }
                }
                Err(std::io::Error::other("no free id"))
            });
            let _ = std::fs::remove_file(&temp);
            linked
        })
        .await
        .map_err(store_error)?
        .map_err(store_error)?;
        Ok(ids[taken].clone())
    }

    async fn read(
        &self,
        id: &str,
        start: usize,
        max_chars: usize,
    ) -> Result<Option<Slice>, OffloadError> {
        // An id that could name another path is simply unknown.
        let Some(path) = self.path(id) else {
            return Ok(None);
        };
        let limit = self.max_bytes;
        let text = tokio::task::spawn_blocking(move || {
            // A link is not something this store made.
            match std::fs::symlink_metadata(&path) {
                Ok(meta) if meta.is_file() => {}
                Ok(_) => return Ok(None),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(store_error(e)),
            }
            let file = match std::fs::File::open(&path) {
                Ok(file) => file,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(store_error(e)),
            };
            let mut bytes = Vec::new();
            file.take((limit as u64).saturating_add(1))
                .read_to_end(&mut bytes)
                .map_err(store_error)?;
            if bytes.len() > limit {
                return Err(store_error("the stored file is larger than the limit"));
            }
            String::from_utf8(bytes).map(Some).map_err(store_error)
        })
        .await
        .map_err(store_error)??;
        Ok(text.map(|text| slice_of(&text, start, max_chars)))
    }
}

/// The offloading plugin. Clones share the store.
#[derive(Clone)]
pub struct Offload {
    store: Arc<dyn OffloadStore>,
    threshold: usize,
    preview: usize,
    max_read: usize,
}

impl Offload {
    /// Offload results over 8000 characters to `store`, keeping a preview of 1000, and let the
    /// model read 4000 characters per call.
    pub fn new(store: Arc<dyn OffloadStore>) -> Self {
        Self {
            store,
            threshold: DEFAULT_THRESHOLD,
            preview: DEFAULT_PREVIEW,
            max_read: DEFAULT_MAX_READ,
        }
    }

    /// Set the sizes, in characters: the length above which a result is offloaded, the preview
    /// kept in the history (smaller than the threshold) and the most one `read_offloaded` call
    /// returns. None may be zero.
    pub fn with_sizes(
        mut self,
        threshold: usize,
        preview: usize,
        max_read: usize,
    ) -> Result<Self, OffloadError> {
        if preview == 0 || max_read == 0 || preview >= threshold {
            return Err(OffloadError::Settings(
                "the preview must be smaller than the threshold, and no size may be zero".into(),
            ));
        }
        (self.threshold, self.preview, self.max_read) = (threshold, preview, max_read);
        Ok(self)
    }
}

impl Plugin for Offload {
    fn name(&self) -> &str {
        "offload"
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(ReadTool {
            store: self.store.clone(),
            max_read: self.max_read,
        })]
    }

    fn tool_middleware(&self) -> Vec<Arc<dyn ToolMiddleware>> {
        vec![Arc::new(self.clone())]
    }

    fn instructions(&self) -> Option<String> {
        Some(format!(
            "A long tool result is replaced by its first part and an id. To read more of it, \
             call `{READ_OFFLOADED}` with the id and a start position."
        ))
    }
}

#[async_trait]
impl ToolMiddleware for Offload {
    async fn call(&self, call: &ToolCall, _ctx: &ToolContext, next: Next<'_>) -> ToolOutput {
        let mut output = next.run().await;
        if output.is_error || call.name == READ_OFFLOADED {
            return output;
        }
        let total = output.content.chars().count();
        if total <= self.threshold {
            return output;
        }
        // A failed write leaves the full result: offloading never loses one.
        let Ok(id) = self.store.put(&output.content).await else {
            return output;
        };
        let preview: String = output.content.chars().take(self.preview).collect();
        // The note comes first: when a request shortens a long result it keeps the start.
        output.content = format!(
            "[Stored as id \"{id}\": a result of {total} characters, of which the first {} are \
             shown below. Read more with `{READ_OFFLOADED}` and a start position.]\n{preview}",
            self.preview
        );
        output
    }
}

struct ReadTool {
    store: Arc<dyn OffloadStore>,
    max_read: usize,
}

#[async_trait]
impl Tool for ReadTool {
    fn name(&self) -> &str {
        READ_OFFLOADED
    }

    fn description(&self) -> &str {
        "Read part of a long tool result that was replaced by a preview and an id."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "id": {"type": "string", "description": "The id given with the preview."},
                "start": {"type": "integer", "minimum": 0,
                          "description": "Character position to start at. Default 0."},
                "length": {"type": "integer", "minimum": 1,
                           "description": "How many characters to read, at most the tool's limit."}
            },
            "required": ["id"],
            "additionalProperties": false
        })
    }

    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let Some(id) = args.get("id").and_then(Value::as_str) else {
            return Ok(ToolOutput::error("Error: `id` is required."));
        };
        // A count may arrive as `100` or `100.0`; a present value that is neither is an error,
        // not a silent default.
        let number = |key: &str| -> Result<Option<usize>, ToolOutput> {
            match args.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(value) => value
                    .as_u64()
                    .or_else(|| {
                        value
                            .as_f64()
                            .filter(|f| *f >= 0.0 && f.fract() == 0.0 && *f < 1e18)
                            .map(|f| f as u64)
                    })
                    .map(|n| Some(usize::try_from(n).unwrap_or(usize::MAX)))
                    .ok_or_else(|| {
                        ToolOutput::error(format!(
                            "Error: `{key}` must be a whole number of characters, 0 or more."
                        ))
                    }),
            }
        };
        let (start, length) = match (number("start"), number("length")) {
            (Ok(start), Ok(length)) => (
                start.unwrap_or(0),
                length.unwrap_or(self.max_read).clamp(1, self.max_read),
            ),
            (Err(e), _) | (_, Err(e)) => return Ok(e),
        };
        match self.store.read(id, start, length).await {
            Ok(Some(slice)) if slice.start >= slice.total && slice.total > 0 => {
                Ok(ToolOutput::error(format!(
                    "Error: start {} is past the end; the result has {} characters.",
                    slice.start, slice.total
                )))
            }
            Ok(Some(slice)) => {
                let end = slice.start + slice.text.chars().count();
                let more = if end < slice.total {
                    format!(" Continue with start {end}.")
                } else {
                    " That is the end.".to_owned()
                };
                Ok(ToolOutput::new(format!(
                    "{}\n[Characters {}-{end} of {}.{more}]",
                    slice.text, slice.start, slice.total
                )))
            }
            Ok(None) => Ok(ToolOutput::error(format!(
                "Error: no stored result with id `{id}`; it may have expired."
            ))),
            Err(e) => Ok(ToolOutput::error(format!("Error: {e}"))),
        }
    }
}
