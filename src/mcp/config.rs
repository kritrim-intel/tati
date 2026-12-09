//! `mcp.json`-style configuration: which servers to start or reach.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::Deserialize;

use super::McpError;

/// How to reach one server. Its `Debug` output shows setting names but not their values.
#[derive(Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Transport {
    /// Start a program and talk to it over its standard input and output.
    Stdio {
        /// The program.
        command: String,
        /// Its arguments, each of which may use `${NAME}`.
        args: Vec<String>,
        /// Environment variables for it. A value may use `${NAME}`.
        env: BTreeMap<String, String>,
        /// Where to run it.
        cwd: Option<PathBuf>,
    },
    /// Talk to a server over streamable HTTP.
    Http {
        /// The address, which may use `${NAME}`.
        url: String,
        /// Request headers. A value may use `${NAME}`.
        headers: BTreeMap<String, String>,
    },
}

impl std::fmt::Debug for Transport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // A value may be a credential written by hand: show what is set, not to what.
        let names = |map: &BTreeMap<String, String>| map.keys().cloned().collect::<Vec<_>>();
        match self {
            Transport::Stdio {
                command,
                args,
                env,
                cwd,
            } => f
                .debug_struct("Stdio")
                .field("command", command)
                .field("args", &args.len())
                .field("env", &names(env))
                .field("cwd", cwd)
                .finish(),
            Transport::Http { headers, .. } => f
                .debug_struct("Http")
                .field("headers", &names(headers))
                .finish_non_exhaustive(),
        }
    }
}

/// One server of an [`McpConfig`].
///
/// Values are kept as written, `${NAME}` included, and filled in from the environment only when
/// the server is connected, so a secret is never stored in the configuration or printed by its
/// `Debug` output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ServerConfig {
    /// How to reach it.
    pub transport: Transport,
    /// Text put before the name of each of its tools, as the model sees them.
    pub prefix: Option<String>,
    /// Only tools matching one of these patterns (`*` matches any text). Empty means all.
    pub include: Vec<String>,
    /// Tools matching one of these patterns are left out, after `include`.
    pub exclude: Vec<String>,
    /// How long one tool call may take.
    pub timeout: Option<Duration>,
    /// Skip this server.
    pub disabled: bool,
}

impl ServerConfig {
    /// A server started as a program.
    pub fn stdio(command: impl Into<String>) -> Self {
        Self::new(Transport::Stdio {
            command: command.into(),
            args: Vec::new(),
            env: BTreeMap::new(),
            cwd: None,
        })
    }

    /// A server reached over streamable HTTP.
    pub fn http(url: impl Into<String>) -> Self {
        Self::new(Transport::Http {
            url: url.into(),
            headers: BTreeMap::new(),
        })
    }

    fn new(transport: Transport) -> Self {
        Self {
            transport,
            prefix: None,
            include: Vec::new(),
            exclude: Vec::new(),
            timeout: None,
            disabled: false,
        }
    }

    /// Add program arguments (no effect on an HTTP server).
    #[must_use]
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        if let Transport::Stdio { args: a, .. } = &mut self.transport {
            a.extend(args.into_iter().map(Into::into));
        }
        self
    }

    /// Set an environment variable for the program, or a header for an HTTP server. The
    /// value may use `${NAME}`.
    #[must_use]
    pub fn setting(mut self, name: impl Into<String>, value: impl Into<String>) -> Self {
        match &mut self.transport {
            Transport::Stdio { env, .. } => env.insert(name.into(), value.into()),
            Transport::Http { headers, .. } => headers.insert(name.into(), value.into()),
        };
        self
    }

    /// Put `prefix` before every tool name.
    #[must_use]
    pub fn prefix(mut self, prefix: impl Into<String>) -> Self {
        self.prefix = Some(prefix.into());
        self
    }

    /// Offer only the tools matching one of `patterns`.
    #[must_use]
    pub fn include<I, S>(mut self, patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.include = patterns.into_iter().map(Into::into).collect();
        self
    }

    /// Leave out the tools matching one of `patterns`.
    #[must_use]
    pub fn exclude<I, S>(mut self, patterns: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.exclude = patterns.into_iter().map(Into::into).collect();
        self
    }

    /// Limit how long one tool call may take.
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = Some(timeout);
        self
    }
}

/// The servers of an `mcp.json` file, in the format used by Claude Desktop and others:
///
/// ```json
/// {"mcpServers": {
///   "files": {"command": "mcp-files", "args": ["--root", "."], "env": {"KEY": "${FILES_KEY}"}},
///   "web":   {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${TOKEN}"}}
/// }}
/// ```
///
/// Tati adds `prefix`, `include`, `exclude`, `timeout_seconds` and `disabled`. Other keys are
/// ignored.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct McpConfig {
    /// The servers by name, in name order.
    pub servers: BTreeMap<String, ServerConfig>,
}

#[derive(Deserialize)]
struct File {
    #[serde(rename = "mcpServers", alias = "servers")]
    servers: BTreeMap<String, Raw>,
}

#[derive(Deserialize)]
struct Raw {
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    cwd: Option<PathBuf>,
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    prefix: Option<String>,
    #[serde(default)]
    include: Vec<String>,
    #[serde(default)]
    exclude: Vec<String>,
    timeout_seconds: Option<f64>,
    #[serde(default)]
    disabled: bool,
}

/// Refuse a literal value under a name that looks like a credential.
pub(crate) fn check_secret(server: &str, key: &str, value: &str) -> Result<(), McpError> {
    let lower = key.to_ascii_lowercase();
    if SECRET_WORDS.iter().any(|w| lower.contains(w)) && !value.contains("${") {
        return Err(McpError::LiteralSecret {
            server: server.to_owned(),
            key: key.to_owned(),
        });
    }
    Ok(())
}

/// Words in a setting name that mark its value as a secret.
const SECRET_WORDS: [&str; 6] = [
    "authorization",
    "token",
    "key",
    "secret",
    "password",
    "cookie",
];

impl McpConfig {
    /// Parse `mcp.json` text.
    ///
    /// A value under a name that looks like a secret (`Authorization`, `API_KEY`, ...) must
    /// use `${NAME}`: a literal one is refused, so credentials stay in the environment.
    pub fn from_json(text: &str) -> Result<Self, McpError> {
        let file: File = serde_json::from_str(text).map_err(|e| McpError::Config(e.to_string()))?;
        let mut servers = BTreeMap::new();
        for (name, raw) in file.servers {
            let transport = match (raw.command, raw.url) {
                (Some(command), None) => Transport::Stdio {
                    command,
                    args: raw.args,
                    env: raw.env,
                    cwd: raw.cwd,
                },
                (None, Some(url)) => Transport::Http {
                    url,
                    headers: raw.headers,
                },
                _ => {
                    return Err(McpError::Config(format!(
                        "server `{name}` needs exactly one of `command` and `url`"
                    )));
                }
            };
            let settings = match &transport {
                Transport::Stdio { env, .. } => env,
                Transport::Http { headers, .. } => headers,
            };
            for (key, value) in settings {
                check_secret(&name, key, value)?;
            }
            let timeout = match raw.timeout_seconds {
                Some(s) if s > 0.0 && Duration::try_from_secs_f64(s).is_ok() => {
                    Some(Duration::from_secs_f64(s))
                }
                Some(_) => {
                    return Err(McpError::Config(format!(
                        "server `{name}`: `timeout_seconds` must be a positive number"
                    )));
                }
                None => None,
            };
            servers.insert(
                name,
                ServerConfig {
                    transport,
                    prefix: raw.prefix,
                    include: raw.include,
                    exclude: raw.exclude,
                    timeout,
                    disabled: raw.disabled,
                },
            );
        }
        Ok(Self { servers })
    }

    /// Read and parse an `mcp.json` file.
    pub async fn from_file(path: impl AsRef<Path>) -> Result<Self, McpError> {
        let path = path.as_ref();
        let text = tokio::fs::read_to_string(path)
            .await
            .map_err(|source| McpError::Io {
                path: path.display().to_string(),
                source,
            })?;
        Self::from_json(&text)
    }
}

/// Replace each `${NAME}` in `text` with the value `lookup` gives.
pub(crate) fn expand(
    server: &str,
    text: &str,
    lookup: &dyn Fn(&str) -> Option<String>,
) -> Result<String, McpError> {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("${") {
        out.push_str(&rest[..start]);
        let after = &rest[start + 2..];
        let Some(end) = after.find('}') else {
            // The text is not shown: it may be a credential.
            return Err(McpError::Config(format!(
                "server `{server}`: a setting has `${{` with no closing `}}`"
            )));
        };
        let variable = &after[..end];
        let value = lookup(variable).ok_or_else(|| McpError::MissingEnv {
            server: server.to_owned(),
            variable: variable.to_owned(),
        })?;
        out.push_str(&value);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Whether `name` matches `pattern`, where `*` stands for any text.
pub(crate) fn matches(pattern: &str, name: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().unwrap_or("");
    let Some(mut rest) = name.strip_prefix(first) else {
        return false;
    };
    let mut parts: Vec<&str> = parts.collect();
    let Some(last) = parts.pop() else {
        return rest.is_empty();
    };
    for part in parts {
        match rest.find(part) {
            Some(at) => rest = &rest[at + part.len()..],
            None => return false,
        }
    }
    rest.ends_with(last)
}
