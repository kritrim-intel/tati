//! [`McpError`]: what can go wrong talking to a tool server.

use thiserror::Error;

/// A failure to configure, reach or use an MCP server.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum McpError {
    /// The configuration is not valid `mcp.json`.
    #[error("invalid MCP configuration: {0}")]
    Config(String),
    /// A `${NAME}` in the configuration names an environment variable that is not set.
    #[error("server `{server}`: environment variable `{variable}` is not set")]
    MissingEnv {
        /// The server whose setting uses the variable.
        server: String,
        /// The variable.
        variable: String,
    },
    /// A setting that looks like a secret is written in the file instead of `${NAME}`.
    #[error(
        "server `{server}`: `{key}` looks like a secret; write `${{NAME}}` and set it in the environment"
    )]
    LiteralSecret {
        /// The server.
        server: String,
        /// The setting.
        key: String,
    },
    /// The server could not be started or reached, or did not complete the handshake.
    #[error("server `{server}`: cannot connect: {reason}")]
    Connect {
        /// The server.
        server: String,
        /// What went wrong.
        reason: String,
    },
    /// A request to a connected server failed.
    #[error("server `{server}`: {reason}")]
    Request {
        /// The server.
        server: String,
        /// What went wrong.
        reason: String,
    },
    /// The server does not offer what was asked for, such as prompts.
    #[error("server `{server}` does not offer {what}")]
    Unsupported {
        /// The server.
        server: String,
        /// The missing capability.
        what: &'static str,
    },
    /// The configuration file could not be read.
    #[error("cannot read `{path}`: {source}")]
    Io {
        /// The file.
        path: String,
        /// The cause.
        source: std::io::Error,
    },
}
