//! MCP client: use the tools, prompts and resources of Model Context Protocol servers.
//!
//! See `docs/guide/1-tools/04-mcp.md`.

mod client;
mod config;
mod convert;
mod error;

pub use client::{ElicitReply, Elicitation, McpClient, McpOptions, McpWatch};
pub use config::{McpConfig, ServerConfig, Transport};
pub use convert::{
    McpPrompt, McpPromptArgument, McpResource, McpResourceContents, McpResourceTemplate,
};
pub use error::McpError;
