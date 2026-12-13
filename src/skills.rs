//! Skills: instruction files the model loads when it needs them.
//!
//! A skill is a directory with a `SKILL.md`: a name, a description and a body of
//! instructions. [`Skills`] is a [`Plugin`]. The system prompt lists only names and
//! descriptions; a `skill` tool returns one body on demand, so many skills do not fill a small
//! context window. The names of the skills the model loaded are kept in `Context::state`, so
//! a saved session or a resumed pause keeps them.
//!
//! The loader only reads files, once, when the skills are built. Running a skill's scripts is
//! left to the sandbox tools.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{Value, json};
use thiserror::Error;

use crate::agent::{Context, Plugin};
use crate::tool::{Tool, ToolContext, ToolError, ToolOutput};

/// The key in `Context::state` holding the names of the skills loaded so far.
pub const SKILLS_STATE_KEY: &str = "skills_loaded";

/// The name of the tool that loads a skill.
pub const SKILL_TOOL: &str = "skill";

const DEFAULT_MAX_BODY_BYTES: usize = 32 * 1024;
const MAX_NAME_CHARS: usize = 64;
const MAX_DESCRIPTION_CHARS: usize = 1024;

/// Why skills could not be built.
#[derive(Debug, Error)]
pub enum SkillError {
    /// A directory or file could not be read.
    #[error("cannot read `{path}`: {message}")]
    Io {
        /// What was being read.
        path: PathBuf,
        /// The operating system's message.
        message: String,
    },
    /// A skill directory has no `SKILL.md`.
    #[error("skill directory `{0}` has no SKILL.md")]
    MissingFile(PathBuf),
    /// `SKILL.md` leads outside the skills directory (a symbolic link).
    #[error("`{0}` leads outside the skills directory")]
    Escapes(PathBuf),
    /// The header of a `SKILL.md` is not the plain form that is accepted.
    #[error("`{path}`: {reason}")]
    Header {
        /// The file.
        path: PathBuf,
        /// What is wrong.
        reason: String,
    },
    /// A name or description is not allowed.
    #[error("skill `{name}`: {reason}")]
    Invalid {
        /// The name given (possibly empty).
        name: String,
        /// What is wrong.
        reason: String,
    },
    /// A body is larger than the limit.
    #[error("skill `{name}` has a body of {bytes} bytes; the limit is {max}")]
    TooLarge {
        /// The skill.
        name: String,
        /// The size of the body.
        bytes: usize,
        /// The limit.
        max: usize,
    },
    /// Two skills have the same name.
    #[error("duplicate skill name `{0}`")]
    Duplicate(String),
}

/// One skill: a name, a description for the listing and the instructions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Skill {
    name: String,
    description: String,
    body: String,
}

impl Skill {
    /// A skill built in code. The name and description are checked when it is added to
    /// [`Skills`].
    pub fn new(
        name: impl Into<String>,
        description: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            description: description.into(),
            body: body.into(),
        }
    }

    /// The name the model loads it by.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The line shown in the listing.
    pub fn description(&self) -> &str {
        &self.description
    }

    /// The instructions.
    pub fn body(&self) -> &str {
        &self.body
    }

    fn check(&self, max_body: usize) -> Result<(), SkillError> {
        let invalid = |reason: &str| SkillError::Invalid {
            name: self.name.clone(),
            reason: reason.to_owned(),
        };
        let chars = self.name.chars().count();
        if chars == 0 || chars > MAX_NAME_CHARS {
            return Err(invalid("the name must be 1 to 64 characters"));
        }
        if !self
            .name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-' || c == '_')
        {
            return Err(invalid("the name may only use a-z, 0-9, `-` and `_`"));
        }
        let description = self.description.chars().count();
        if self.description.trim().is_empty() || description > MAX_DESCRIPTION_CHARS {
            return Err(invalid("the description must be 1 to 1024 characters"));
        }
        // The description goes into the system prompt as one line.
        if self
            .description
            .chars()
            .any(|c| c.is_control() || c == '\u{2028}' || c == '\u{2029}')
        {
            return Err(invalid(
                "the description must be one line without control characters",
            ));
        }
        if self.body.len() > max_body {
            return Err(SkillError::TooLarge {
                name: self.name.clone(),
                bytes: self.body.len(),
                max: max_body,
            });
        }
        Ok(())
    }
}

/// A set of skills, usable as a [`Plugin`]. Clones share the same skills.
///
/// ```no_run
/// # use tati::skills::Skills;
/// let skills = Skills::from_dir("skills")?;
/// // agent_builder.plugin(skills)
/// # Ok::<(), tati::skills::SkillError>(())
/// ```
#[derive(Debug, Clone)]
pub struct Skills {
    skills: Arc<Vec<Skill>>,
    max_body_bytes: usize,
}

impl Default for Skills {
    fn default() -> Self {
        Self::new()
    }
}

impl Skills {
    /// No skills yet. With none, the plugin adds nothing to the agent.
    pub fn new() -> Self {
        Self {
            skills: Arc::new(Vec::new()),
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }

    /// The largest body accepted, in bytes (default 32 KiB). Set it before adding skills.
    pub fn with_max_body_bytes(mut self, bytes: usize) -> Self {
        self.max_body_bytes = bytes;
        self
    }

    /// Add one skill built in code.
    pub fn skill(mut self, skill: Skill) -> Result<Self, SkillError> {
        skill.check(self.max_body_bytes)?;
        if self.skills.iter().any(|s| s.name == skill.name) {
            return Err(SkillError::Duplicate(skill.name));
        }
        Arc::make_mut(&mut self.skills).push(skill);
        Ok(self)
    }

    /// Load every skill directory under `root`, in name order. Plain files and hidden
    /// entries are skipped. A directory without `SKILL.md` is an error, so is a `SKILL.md`
    /// that is a link leading out of `root`.
    pub fn from_dir(root: impl AsRef<Path>) -> Result<Self, SkillError> {
        Self::new().load_dir(root)
    }

    /// Like [`from_dir`](Skills::from_dir), adding to the skills already held (so the body
    /// limit set with [`with_max_body_bytes`](Skills::with_max_body_bytes) applies).
    pub fn load_dir(mut self, root: impl AsRef<Path>) -> Result<Self, SkillError> {
        let root = root.as_ref();
        let io = |path: &Path, e: std::io::Error| SkillError::Io {
            path: path.to_owned(),
            message: e.to_string(),
        };
        let canonical_root = fs::canonicalize(root).map_err(|e| io(root, e))?;
        let mut dirs = Vec::new();
        for entry in fs::read_dir(root).map_err(|e| io(root, e))? {
            let entry = entry.map_err(|e| io(root, e))?;
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            // A link to a directory counts as a directory; where it leads is checked below.
            if fs::metadata(entry.path())
                .map_err(|e| io(&entry.path(), e))?
                .is_dir()
            {
                dirs.push(entry.path());
            }
        }
        dirs.sort();
        for dir in dirs {
            let file = dir.join("SKILL.md");
            if !file.exists() {
                return Err(SkillError::MissingFile(dir));
            }
            let real = fs::canonicalize(&file).map_err(|e| io(&file, e))?;
            if !real.starts_with(&canonical_root) {
                return Err(SkillError::Escapes(file));
            }
            let text = read_bounded(&real, self.max_body_bytes, &dir)?;
            self = self.skill(parse(&file, &text)?)?;
        }
        Ok(self)
    }

    /// The skills, in the order they were added.
    pub fn list(&self) -> &[Skill] {
        &self.skills
    }

    /// The names of the skills the conversation in `context` has loaded, in load order.
    pub fn loaded(context: &Context) -> Vec<String> {
        loaded_names(&context.state)
    }

    fn listing(&self) -> String {
        let mut text = String::from(
            "Skills are instructions you can load. When one fits the task, call the `skill` \
             tool with its name before you start. Available skills:",
        );
        for skill in self.skills.iter() {
            text.push_str(&format!("\n- {}: {}", skill.name, skill.description));
        }
        text
    }
}

/// The most the header of a `SKILL.md` may take, besides the body.
const MAX_HEADER_BYTES: usize = 8 * 1024;

/// Read `path` as text, never more than the body limit and a header allowance. The file is
/// opened once, must be a regular file (a FIFO would block), and is read through a bound, so a
/// file that grows meanwhile cannot take more memory.
fn read_bounded(path: &Path, max_body: usize, dir: &Path) -> Result<String, SkillError> {
    use std::io::Read;
    let io = |e: std::io::Error| SkillError::Io {
        path: path.to_owned(),
        message: e.to_string(),
    };
    let not_regular = || SkillError::Io {
        path: path.to_owned(),
        message: "not a regular file".into(),
    };
    // Checked before opening, because opening a FIFO waits for a writer.
    if !fs::metadata(path).map_err(io)?.is_file() {
        return Err(not_regular());
    }
    let file = fs::File::open(path).map_err(io)?;
    if !file.metadata().map_err(io)?.is_file() {
        return Err(not_regular());
    }
    let limit = max_body.saturating_add(MAX_HEADER_BYTES);
    let mut bytes = Vec::new();
    file.take((limit as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io)?;
    if bytes.len() > limit {
        return Err(SkillError::TooLarge {
            name: dir
                .file_name()
                .map_or_else(String::new, |n| n.to_string_lossy().into_owned()),
            bytes: bytes.len(),
            max: max_body,
        });
    }
    String::from_utf8(bytes).map_err(|_| SkillError::Io {
        path: path.to_owned(),
        message: "not valid UTF-8".into(),
    })
}

fn loaded_names(state: &serde_json::Map<String, Value>) -> Vec<String> {
    state
        .get(SKILLS_STATE_KEY)
        .and_then(Value::as_array)
        .map(|names| {
            names
                .iter()
                .filter_map(|n| n.as_str().map(str::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

/// Read the plain header and the body of a `SKILL.md`.
fn parse(path: &Path, text: &str) -> Result<Skill, SkillError> {
    let bad = |reason: String| SkillError::Header {
        path: path.to_owned(),
        reason,
    };
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut lines = text.split_inclusive('\n');
    // Byte offsets come from the raw lines, so CRLF and multibyte text count correctly.
    let first = lines.next().unwrap_or("");
    if first.trim_end() != "---" {
        return Err(bad("the file must start with a `---` line".into()));
    }
    let (mut name, mut description) = (None, None);
    let mut closed = false;
    let mut consumed = first.len();
    for raw in lines {
        consumed += raw.len();
        if consumed > MAX_HEADER_BYTES {
            return Err(bad(format!(
                "the header is longer than {MAX_HEADER_BYTES} bytes"
            )));
        }
        // Only the line ending and spaces go, so a stray tab is seen by the checks.
        let line = raw.trim_end_matches(['\r', '\n', ' ']);
        if line == "---" {
            closed = true;
            break;
        }
        if line.is_empty() {
            continue;
        }
        if line.starts_with([' ', '\t', '-', '#']) {
            return Err(bad(format!(
                "only plain `key: value` lines are accepted, not `{line}`"
            )));
        }
        let Some((key, value)) = line.split_once(':') else {
            return Err(bad(format!("`{line}` is not a `key: value` line")));
        };
        let key = key.trim_matches(' ');
        if key.is_empty()
            || !key
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(bad(format!("`{key}` is not a plain key")));
        }
        let value = value.trim_matches(' ');
        if value.is_empty() {
            // `key:` with nothing after it opens a nested value in YAML.
            return Err(bad(format!("`{key}` has no value on its line")));
        }
        if value.starts_with(['|', '>', '[', '{', '&', '*', '!']) {
            return Err(bad(format!("the value of `{key}` is not plain text")));
        }
        let value = unquote(value).map_err(bad)?;
        let slot = match key {
            "name" => &mut name,
            "description" => &mut description,
            _ => continue,
        };
        if slot.replace(value).is_some() {
            return Err(bad(format!("`{key}` is given twice")));
        }
    }
    if !closed {
        return Err(bad("the header has no closing `---` line".into()));
    }
    let name = name.ok_or_else(|| bad("missing `name`".into()))?;
    let description = description.ok_or_else(|| bad("missing `description`".into()))?;
    // Blank lines after the header go; the indentation of the first line stays, because
    // it can matter in Markdown.
    let body = text
        .get(consumed..)
        .unwrap_or("")
        .trim_start_matches(['\r', '\n'])
        .trim_end();
    Ok(Skill::new(name, description, body))
}

fn unquote(value: &str) -> Result<String, String> {
    for quote in ['"', '\''] {
        if let Some(rest) = value.strip_prefix(quote) {
            return match rest.strip_suffix(quote) {
                Some(inner) if !inner.contains(quote) => Ok(inner.to_owned()),
                _ => Err(format!("`{value}` is not a closed quoted string")),
            };
        }
    }
    Ok(value.to_owned())
}

impl Plugin for Skills {
    fn name(&self) -> &str {
        "skills"
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        if self.skills.is_empty() {
            return Vec::new();
        }
        vec![Arc::new(SkillTool {
            skills: self.skills.clone(),
        })]
    }

    fn instructions(&self) -> Option<String> {
        (!self.skills.is_empty()).then(|| self.listing())
    }
}

struct SkillTool {
    skills: Arc<Vec<Skill>>,
}

#[async_trait]
impl Tool for SkillTool {
    fn name(&self) -> &str {
        SKILL_TOOL
    }

    fn description(&self) -> &str {
        "Load the instructions of one skill by name."
    }

    fn parameters(&self) -> Value {
        let names: Vec<&str> = self.skills.iter().map(|s| s.name.as_str()).collect();
        json!({
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "enum": names,
                    "description": "The skill to load."
                }
            },
            "required": ["name"],
            "additionalProperties": false
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let wanted = args.get("name").and_then(Value::as_str).unwrap_or_default();
        let Some(skill) = self.skills.iter().find(|s| s.name == wanted) else {
            let names: Vec<&str> = self.skills.iter().map(|s| s.name.as_str()).collect();
            return Ok(ToolOutput::error(format!(
                "No skill named `{wanted}`. Available: {}.",
                names.join(", ")
            )));
        };
        ctx.state().update(SKILLS_STATE_KEY, |current| {
            let mut names = current
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default();
            if !names.iter().any(|n| n.as_str() == Some(&skill.name)) {
                names.push(Value::String(skill.name.clone()));
            }
            Some(Value::Array(names))
        });
        Ok(ToolOutput::new(format!(
            "Instructions of the skill `{}`:\n\n{}",
            skill.name, skill.body
        )))
    }
}
