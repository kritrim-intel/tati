//! `mcp_router`: one tool through which the model connects to MCP servers you allowlisted
//! and uses their tools, without those tools being in its tool list from the start.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use tokio::sync::Mutex;

use crate::mcp::{McpClient, McpConfig, McpOptions, ServerConfig};
use crate::tool::{
    Approval, Tool, ToolAnnotations, ToolContext, ToolError, ToolOutput, ToolSource,
    normalize_schema, validate_args,
};

/// The most servers connected at once unless [`McpRouter::max_connections`] says otherwise.
pub const DEFAULT_MAX_CONNECTIONS: usize = 4;

#[derive(Debug, Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Action {
    ListServers,
    Connect,
    ListTools,
    DescribeTool,
    CallTool,
    Disconnect,
}

#[derive(Deserialize)]
struct Args {
    action: Action,
    server: Option<String>,
    tool: Option<String>,
    arguments: Option<Map<String, Value>>,
}

/// The `mcp_router` tool. Create it with [`mcp_router`].
///
/// The model can only name servers of the allowlist it was built with; it cannot give a
/// command, an address or a header. Connections open on `connect`, close on `disconnect`, and
/// close when the router is dropped. A connected server's tools are used through
/// `call_tool`, and its own filters (`include` and `exclude`) decide which exist. A tool that
/// needs [approval](Approval) still does: the router asks the same question the agent would.
pub struct McpRouter {
    servers: BTreeMap<String, ServerConfig>,
    options: McpOptions,
    max_connections: usize,
    /// Connected servers, each with the number of its connection: a reconnect gets a new one.
    open: Mutex<HashMap<String, (u64, McpClient)>>,
    generation: AtomicU64,
}

/// Make an `mcp_router` over the servers of `allowlist` (disabled ones left out). Servers
/// connect with `options`.
pub fn mcp_router(allowlist: McpConfig, options: McpOptions) -> McpRouter {
    McpRouter {
        servers: allowlist
            .servers
            .into_iter()
            .filter(|(_, server)| !server.disabled)
            .collect(),
        options,
        max_connections: DEFAULT_MAX_CONNECTIONS,
        open: Mutex::new(HashMap::new()),
        generation: AtomicU64::new(0),
    }
}

impl McpRouter {
    /// Allow at most `max` servers connected at once (at least 1).
    #[must_use]
    pub fn max_connections(mut self, max: usize) -> Self {
        self.max_connections = max.max(1);
        self
    }

    fn unknown(&self, server: &str) -> ToolError {
        ToolError::msg(format!(
            "unknown server `{server}`; choose one of: {}",
            self.servers.keys().cloned().collect::<Vec<_>>().join(", ")
        ))
    }

    async fn connected(&self, server: &str) -> Result<(u64, McpClient), ToolError> {
        self.open
            .lock()
            .await
            .get(server)
            .cloned()
            .ok_or_else(|| ToolError::msg(format!("`{server}` is not connected; connect first")))
    }

    async fn connect(&self, server: &str, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        // A cancelled run neither waits for the lock nor leaves a connection behind: dropping
        // the unfinished connection stops the program.
        tokio::select! {
            () = ctx.cancellation.cancelled() => Err(ToolError::msg("cancelled")),
            result = self.connect_inner(server) => result,
        }
    }

    async fn connect_inner(&self, server: &str) -> Result<ToolOutput, ToolError> {
        let config = self
            .servers
            .get(server)
            .ok_or_else(|| self.unknown(server))?;
        // Held across the connection, so two calls cannot go past the limit together.
        let mut open = self.open.lock().await;
        if open.contains_key(server) {
            return Ok(ToolOutput::new(format!("`{server}` is already connected.")));
        }
        if open.len() >= self.max_connections {
            return Err(ToolError::msg(format!(
                "{} servers are connected already; disconnect one first",
                open.len()
            )));
        }
        let client = McpClient::connect(server, config, self.options.clone()).await?;
        let count = client.tools().len();
        let generation = self.generation.fetch_add(1, Ordering::Relaxed);
        open.insert(server.to_owned(), (generation, client));
        Ok(ToolOutput::new(format!(
            "Connected to `{server}`: {count} tools. Use list_tools to see them."
        )))
    }

    async fn disconnect(&self, server: &str) -> Result<ToolOutput, ToolError> {
        // The lock stays held until the server is closed, so the slot is not free before then.
        let mut open = self.open.lock().await;
        match open.get(server).cloned() {
            Some((_, client)) => {
                client.close().await;
                open.remove(server);
                Ok(ToolOutput::new(format!("Disconnected from `{server}`.")))
            }
            None => Ok(ToolOutput::new(format!("`{server}` was not connected."))),
        }
    }

    async fn find(&self, server: &str, name: &str) -> Result<(u64, Arc<dyn Tool>), ToolError> {
        let (generation, client) = self.connected(server).await?;
        client
            .tools()
            .into_iter()
            .find(|tool| tool.name() == name)
            .map(|tool| (generation, tool))
            .ok_or_else(|| {
                ToolError::msg(format!(
                    "`{server}` has no tool `{name}`; use list_tools to see its tools"
                ))
            })
    }

    async fn call_tool(
        &self,
        server: &str,
        name: &str,
        arguments: Option<Map<String, Value>>,
        ctx: &ToolContext,
    ) -> Result<ToolOutput, ToolError> {
        let (generation, tool) = self.find(server, name).await?;
        let arguments = Value::Object(arguments.unwrap_or_default());
        // The agent checks a tool's own arguments before a call; here the router does.
        tool.check_args(&arguments).map_err(ToolError::msg)?;
        validate_args(&normalize_schema(&tool.parameters()), &arguments)
            .map_err(|e| ToolError::msg(format!("invalid arguments for `{name}`: {e}")))?;
        if tool.approval() == Approval::Always {
            let answer = ctx.interrupt(
                // The connection number is part of the name: an answer given for one
                // connection never approves a tool of a later one.
                format!("approve_{server}_{name}#{generation}"),
                json!({"server": server, "tool": name, "arguments": arguments}),
            )?;
            if !(answer == json!(true) || answer["approved"] == json!(true)) {
                let why = answer["reason"].as_str().unwrap_or("not approved");
                return Ok(ToolOutput::error(format!(
                    "Error: the call was refused: {why}"
                )));
            }
        }
        tool.call(arguments, ctx).await
    }
}

fn need<'a>(field: &'a Option<String>, what: &str) -> Result<&'a str, ToolError> {
    field
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| ToolError::msg(format!("`{what}` is required for this action")))
}

#[async_trait]
impl Tool for McpRouter {
    fn name(&self) -> &str {
        "mcp_router"
    }

    fn description(&self) -> &str {
        "Use tools of other programs (MCP servers). Steps: list_servers, connect to one, \
         list_tools, describe_tool for its arguments, call_tool, and disconnect when done."
    }

    fn parameters(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list_servers", "connect", "list_tools", "describe_tool", "call_tool", "disconnect"],
                    "description": "What to do."
                },
                "server": {
                    "type": "string",
                    "enum": self.servers.keys().collect::<Vec<_>>(),
                    "description": "The server, for every action but list_servers."
                },
                "tool": {
                    "type": "string",
                    "description": "The tool, for describe_tool and call_tool."
                },
                "arguments": {
                    "type": "object",
                    "additionalProperties": {},
                    "description": "The tool's arguments, for call_tool."
                }
            },
            "required": ["action"],
            "additionalProperties": false
        })
    }

    fn annotations(&self) -> ToolAnnotations {
        ToolAnnotations::new().open_world(true)
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let args: Args = serde_json::from_value(args)?;
        if args.action == Action::ListServers {
            let open = self.open.lock().await;
            let lines: Vec<String> = self
                .servers
                .keys()
                .map(|name| {
                    let state = if open.contains_key(name) {
                        "connected"
                    } else {
                        "not connected"
                    };
                    format!("{name} ({state})")
                })
                .collect();
            return Ok(ToolOutput::new(lines.join("\n")));
        }
        let server = need(&args.server, "server")?;
        if !self.servers.contains_key(server) {
            return Err(self.unknown(server));
        }
        match args.action {
            Action::ListServers => unreachable!("handled above"),
            Action::Connect => self.connect(server, ctx).await,
            Action::Disconnect => self.disconnect(server).await,
            Action::ListTools => {
                let (_, client) = self.connected(server).await?;
                let lines: Vec<String> = client
                    .tools()
                    .iter()
                    .map(|t| format!("{}: {}", t.name(), first_line(t.description())))
                    .collect();
                Ok(ToolOutput::new(if lines.is_empty() {
                    format!("`{server}` has no tools.")
                } else {
                    lines.join("\n")
                }))
            }
            Action::DescribeTool => {
                let (_, tool) = self.find(server, need(&args.tool, "tool")?).await?;
                Ok(ToolOutput::new(format!(
                    "{}\n\n{}\n\nArguments (JSON Schema):\n{}",
                    tool.name(),
                    tool.description(),
                    tool.parameters()
                )))
            }
            Action::CallTool => {
                let name = need(&args.tool, "tool")?;
                self.call_tool(server, name, args.arguments, ctx).await
            }
        }
    }
}

fn first_line(text: &str) -> &str {
    text.lines().next().unwrap_or("").trim()
}
