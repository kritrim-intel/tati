//! The connection to one server, its tools, and the pieces the server can call back into.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use rmcp::ServiceExt;
use rmcp::model::{
    CallToolRequestParams, ClientCapabilities, ClientConfig, ClientRequest, ElicitRequestParams,
    ElicitResult, ElicitationAction, Implementation, ProgressToken, Request, ServerResult,
};
use rmcp::service::{
    NotificationContext, Peer, PeerRequestOptions, RequestContext, RequestHandle, RoleClient,
    RunningService,
};
use rmcp::{ClientHandler, ErrorData};
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use tokio::io::{AsyncRead, AsyncWrite};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use super::McpError;
use super::config::{ServerConfig, Transport, check_secret, expand, matches};
use super::convert::{
    McpPrompt, McpResource, McpResourceContents, McpResourceTemplate, annotations, tool_output,
};
use crate::message::Message;
use crate::tool::{
    Approval, LiveTools, Tool, ToolAnnotations, ToolContext, ToolError, ToolOutput, ToolSource,
    normalize_schema,
};

/// The change counter value that tells a watcher the client was closed.
const CLOSED: u64 = u64::MAX;
/// How long to wait for a server to start and answer the handshake.
const CONNECT_TIMEOUT: Duration = Duration::from_secs(30);
/// How long one tool call may take unless the server's settings say otherwise.
const CALL_TIMEOUT: Duration = Duration::from_secs(120);
/// Longest name providers accept for a tool.
const MAX_NAME: usize = 64;

/// A question a server asks the user while a tool runs.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Elicitation {
    /// The server that asks.
    pub server: String,
    /// What it wants to know, for the user.
    pub message: String,
    /// A JSON Schema of the answer, for a form. `Null` for a request to open `url`.
    pub schema: Value,
    /// An address to send the user to, for a request that is not a form.
    pub url: Option<String>,
}

/// The user's answer to an [`Elicitation`].
#[derive(Debug, Clone, PartialEq)]
pub enum ElicitReply {
    /// The user answered; the value matches the form's schema.
    Accept(Value),
    /// The user refused.
    Decline,
    /// The user dismissed the question.
    Cancel,
}

type Elicitor =
    Arc<dyn Fn(Elicitation) -> Pin<Box<dyn Future<Output = ElicitReply> + Send>> + Send + Sync>;
type Lookup = Arc<dyn Fn(&str) -> Option<String> + Send + Sync>;

/// How to connect, beyond what the server's configuration says.
#[derive(Clone)]
pub struct McpOptions {
    elicitor: Option<Elicitor>,
    lookup: Lookup,
    approval: Approval,
    connect_timeout: Duration,
}

impl Default for McpOptions {
    fn default() -> Self {
        Self {
            elicitor: None,
            lookup: Arc::new(|name| std::env::var(name).ok()),
            approval: Approval::Never,
            connect_timeout: CONNECT_TIMEOUT,
        }
    }
}

impl McpOptions {
    /// The defaults: no answers to server questions (they are declined), values for `${NAME}`
    /// from the process environment, no approval needed, 30 seconds to connect.
    pub fn new() -> Self {
        Self::default()
    }

    /// Answer the questions a server asks while a tool runs. Without this they are declined,
    /// and the server is told the client cannot ask.
    #[must_use]
    pub fn on_elicit<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(Elicitation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ElicitReply> + Send + 'static,
    {
        self.elicitor = Some(Arc::new(move |e| Box::pin(handler(e))));
        self
    }

    /// Where `${NAME}` values come from. The default is the process environment; set this to
    /// read them from somewhere else, such as a test.
    #[must_use]
    pub fn environment(
        mut self,
        lookup: impl Fn(&str) -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        self.lookup = Arc::new(lookup);
        self
    }

    /// Whether the tools of the server need a human go-ahead before they run.
    #[must_use]
    pub fn approval(mut self, approval: Approval) -> Self {
        self.approval = approval;
        self
    }

    /// How long to wait for the server to start and answer the handshake.
    #[must_use]
    pub fn connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }
}

#[derive(Clone)]
struct Handler {
    server: String,
    progress: Arc<Progress>,
    changed: watch::Sender<u64>,
    elicitor: Option<Elicitor>,
}

impl ClientHandler for Handler {
    fn get_info(&self) -> ClientConfig {
        // Built from JSON, so the capability is exactly what the protocol names.
        let capabilities = if self.elicitor.is_some() {
            serde_json::json!({"elicitation": {"form": {}, "url": {}}})
        } else {
            serde_json::json!({})
        };
        ClientConfig::new(
            serde_json::from_value::<ClientCapabilities>(capabilities).unwrap_or_default(),
            Implementation::new("tati", env!("CARGO_PKG_VERSION")),
        )
    }

    async fn on_progress(
        &self,
        params: rmcp::model::ProgressNotificationParam,
        _context: NotificationContext<RoleClient>,
    ) {
        let report = report(&params);
        self.progress.deliver(params.progress_token, report);
    }

    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        self.changed
            .send_modify(|n| *n = n.saturating_add(1).min(CLOSED - 1));
    }

    async fn create_elicitation(
        &self,
        request: ElicitRequestParams,
        context: RequestContext<RoleClient>,
    ) -> Result<ElicitResult, ErrorData> {
        let Some(elicitor) = &self.elicitor else {
            return Ok(ElicitResult::new(ElicitationAction::Decline));
        };
        let wire = serde_json::to_value(&request).unwrap_or(Value::Null);
        let question = Elicitation {
            server: self.server.clone(),
            message: wire
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            schema: wire.get("requestedSchema").cloned().unwrap_or(Value::Null),
            url: wire.get("url").and_then(Value::as_str).map(str::to_owned),
        };
        // The server may give up on the question, or the connection may end.
        let reply = tokio::select! {
            reply = elicitor(question) => reply,
            () = context.ct.cancelled() => ElicitReply::Cancel,
        };
        Ok(match reply {
            ElicitReply::Accept(value) => {
                ElicitResult::new(ElicitationAction::Accept).with_content(value)
            }
            ElicitReply::Decline => ElicitResult::new(ElicitationAction::Decline),
            ElicitReply::Cancel => ElicitResult::new(ElicitationAction::Cancel),
        })
    }
}

struct Conn {
    server: String,
    peer: Peer<RoleClient>,
    service: tokio::sync::Mutex<Option<RunningService<RoleClient, Handler>>>,
    progress: Arc<Progress>,
    changed: watch::Sender<u64>,
    /// What the server said it can do, as sent in the handshake.
    capabilities: Value,
    /// How long a request other than a tool call may take.
    request_timeout: Duration,
}

struct Filter {
    prefix: String,
    include: Vec<String>,
    exclude: Vec<String>,
    timeout: Duration,
    request_timeout: Duration,
    approval: Approval,
}

struct Inner {
    conn: Arc<Conn>,
    filter: Filter,
    tools: RwLock<Vec<Arc<dyn Tool>>>,
    skipped: RwLock<Vec<String>>,
}

/// A connection to one MCP server and the tools it offers.
///
/// Add it where tools go (`AgentBuilder::tools`, `ToolSet::add_source`, `LiveTools::add`): the
/// tools are those the server listed when you connected. To follow the server when it adds or
/// removes tools, use [`McpClient::watch`]. Clones share the connection, which closes when the
/// last clone and the last tool are dropped, or at once with [`McpClient::close`].
#[derive(Clone)]
pub struct McpClient {
    inner: Arc<Inner>,
}

impl McpClient {
    /// Start or reach the server described by `config` and list its tools.
    ///
    /// A program is started with a small environment (`PATH`, `HOME` and the like) plus the
    /// settings of the configuration; `${NAME}` in them is filled in from the environment.
    pub async fn connect(
        name: &str,
        config: &ServerConfig,
        options: McpOptions,
    ) -> Result<Self, McpError> {
        let fail = |reason: String| McpError::Connect {
            server: name.to_owned(),
            reason,
        };
        let lookup = options.lookup.clone();
        let fill = |text: &str| expand(name, text, lookup.as_ref());
        let handler = Handler::new(name, &options);
        let service = match &config.transport {
            Transport::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let mut cmd = tokio::process::Command::new(fill(command)?);
                // The program does not outlive this process, even if nobody closes it.
                cmd.kill_on_drop(true);
                cmd.env_clear();
                for key in PASSED_ENV {
                    if let Some(value) = std::env::var_os(key) {
                        cmd.env(key, value);
                    }
                }
                for arg in args {
                    cmd.arg(fill(arg)?);
                }
                for (key, value) in env {
                    check_secret(name, key, value)?;
                    cmd.env(key, fill(value)?);
                }
                if let Some(dir) = cwd {
                    cmd.current_dir(dir);
                }
                let (transport, _) = rmcp::transport::TokioChildProcess::builder(cmd)
                    .stderr(std::process::Stdio::null())
                    .spawn()
                    .map_err(|e| fail(e.to_string()))?;
                start(handler.clone().serve(transport), &options, &fail).await?
            }
            Transport::Http { url, headers } => {
                let mut config =
                    rmcp::transport::streamable_http_client::StreamableHttpClientTransportConfig::with_uri(fill(url)?);
                let mut custom = std::collections::HashMap::new();
                for (key, value) in headers {
                    check_secret(name, key, value)?;
                    let value = fill(value)?;
                    let header = reqwest::header::HeaderName::from_bytes(key.as_bytes())
                        .map_err(|e| fail(format!("header `{key}`: {e}")))?;
                    // A bearer token goes where the transport expects it; any other scheme
                    // is sent as written.
                    let bearer = value
                        .split_once(' ')
                        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("bearer"));
                    if header == reqwest::header::AUTHORIZATION
                        && let Some((_, token)) = bearer
                    {
                        config = config.auth_header(token.trim().to_owned());
                        continue;
                    }
                    let mut header_value = reqwest::header::HeaderValue::from_str(&value)
                        .map_err(|_| fail(format!("header `{key}` has an invalid value")))?;
                    header_value.set_sensitive(true);
                    if custom.insert(header, header_value).is_some() {
                        return Err(fail(format!("header `{key}` is set twice")));
                    }
                }
                let transport = rmcp::transport::StreamableHttpClientTransport::from_config(
                    config.custom_headers(custom),
                );
                start(handler.clone().serve(transport), &options, &fail).await?
            }
        };
        Self::finish(name, config_filter(config, &options), handler, service).await
    }

    /// Talk to a server over a reader and a writer, such as the two ends of a pipe or a
    /// duplex stream, with no configuration. For a server running in the same program, or one
    /// reached by a transport this crate does not start itself.
    pub async fn connect_io(
        name: &str,
        reader: impl AsyncRead + Send + Unpin + 'static,
        writer: impl AsyncWrite + Send + Unpin + 'static,
        config: &ServerConfig,
        options: McpOptions,
    ) -> Result<Self, McpError> {
        let fail = |reason: String| McpError::Connect {
            server: name.to_owned(),
            reason,
        };
        let handler = Handler::new(name, &options);
        let service = start(handler.clone().serve((reader, writer)), &options, &fail).await?;
        Self::finish(name, config_filter(config, &options), handler, service).await
    }

    async fn finish(
        name: &str,
        filter: Filter,
        handler: Handler,
        service: RunningService<RoleClient, Handler>,
    ) -> Result<Self, McpError> {
        let capabilities = service
            .peer_info()
            .and_then(|info| serde_json::to_value(&*info).ok())
            .and_then(|info| info.get("capabilities").cloned())
            .unwrap_or(Value::Null);
        let conn = Arc::new(Conn {
            request_timeout: filter.request_timeout,
            capabilities,
            server: name.to_owned(),
            peer: service.peer().clone(),
            service: tokio::sync::Mutex::new(Some(service)),
            progress: handler.progress,
            changed: handler.changed,
        });
        let client = Self {
            inner: Arc::new(Inner {
                conn,
                filter,
                tools: RwLock::new(Vec::new()),
                skipped: RwLock::new(Vec::new()),
            }),
        };
        client.refresh().await?;
        Ok(client)
    }

    /// The server's name, as given when connecting.
    pub fn name(&self) -> &str {
        &self.inner.conn.server
    }

    /// Ask the server for its tools again and keep the new list. Returns it.
    pub async fn refresh(&self) -> Result<Vec<Arc<dyn Tool>>, McpError> {
        // A server that offers only prompts or resources has no tool list to ask for.
        let listed = if self.inner.conn.capabilities.get("tools").is_none() {
            Vec::new()
        } else {
            self.list_tools().await?
        };
        let listed: Vec<Value> = listed
            .iter()
            .map(|t| serde_json::to_value(t).unwrap_or(Value::Null))
            .collect();
        self.replace_tools(&listed)
    }

    async fn list_tools(&self) -> Result<Vec<rmcp::model::Tool>, McpError> {
        self.bounded(self.inner.conn.peer.list_all_tools()).await
    }

    fn replace_tools(&self, listed: &[Value]) -> Result<Vec<Arc<dyn Tool>>, McpError> {
        let (tools, skipped) = self.inner.build_tools(listed);
        *self
            .inner
            .tools
            .write()
            .unwrap_or_else(PoisonError::into_inner) = tools.clone();
        *self
            .inner
            .skipped
            .write()
            .unwrap_or_else(PoisonError::into_inner) = skipped;
        Ok(tools)
    }

    /// Tools the server listed that were left out: ones whose name cannot be used (empty,
    /// longer than 64 characters once prefixed) and ones whose name another tool of the
    /// server already took after punctuation was replaced by `_`.
    pub fn skipped(&self) -> Vec<String> {
        self.inner
            .skipped
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    /// Keep `live` in step with the server: whenever it says its tool list changed, list the
    /// tools again and replace this server's tools in `live`. Call it right after adding the
    /// client's tools to `live`. The tools are listed once when it starts, so a change made
    /// since you connected is not missed. Stops when the returned handle is dropped or the
    /// client is closed.
    ///
    /// If the replacement is refused, for example because another source already has a tool
    /// of that name, `live` is left as it was and the next change tries again; tools that
    /// are not this server's are never removed.
    pub fn watch(&self, live: &LiveTools) -> McpWatch {
        let client = self.clone();
        let live = live.clone();
        let mut changes = self.inner.conn.changed.subscribe();
        // What this watcher last put in `live`.
        let mut installed = self.tool_names();
        let task = tokio::spawn(async move {
            loop {
                let Ok(new) = client.refresh().await else {
                    // Keep the tools as they are; the next change tries again.
                    if changes.changed().await.is_err() || *changes.borrow() == CLOSED {
                        return;
                    }
                    continue;
                };
                // `update` keeps `live` as it was when the closure fails.
                let swapped = live.update(|set| {
                    for name in &installed {
                        set.remove(name);
                    }
                    set.add_source(&new)
                });
                if swapped.is_ok() {
                    installed = new.iter().map(|t| t.name().to_owned()).collect();
                }
                if changes.changed().await.is_err() || *changes.borrow() == CLOSED {
                    return;
                }
            }
        });
        McpWatch(task)
    }

    fn tool_names(&self) -> Vec<String> {
        self.inner
            .tools
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .iter()
            .map(|t| t.name().to_owned())
            .collect()
    }

    /// The prompts the server offers.
    pub async fn prompts(&self) -> Result<Vec<McpPrompt>, McpError> {
        self.needs("prompts")?;
        let listed = self
            .bounded(self.inner.conn.peer.list_all_prompts())
            .await?;
        self.decode(&listed)
    }

    /// Build a prompt from the server, as messages to start a conversation with.
    pub async fn get_prompt(
        &self,
        name: &str,
        arguments: &BTreeMap<String, String>,
    ) -> Result<Vec<Message>, McpError> {
        self.needs("prompts")?;
        let mut params = rmcp::model::GetPromptRequestParams::new(name.to_owned());
        if !arguments.is_empty() {
            let map: Map<String, Value> = arguments
                .iter()
                .map(|(k, v)| (k.clone(), Value::String(v.clone())))
                .collect();
            params = params.with_arguments(map);
        }
        let result = self
            .bounded(self.inner.conn.peer.get_prompt(params))
            .await?;
        let wire = serde_json::to_value(&result).unwrap_or(Value::Null);
        let items = wire
            .get("messages")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        Ok(items
            .iter()
            .map(|item| {
                let content = item.get("content").unwrap_or(&Value::Null);
                let text = match content.get("type").and_then(Value::as_str) {
                    Some("text") => content
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    Some(other) => format!("[{other} not shown]"),
                    None => String::new(),
                };
                match item.get("role").and_then(Value::as_str) {
                    Some("assistant") => Message::assistant(text),
                    _ => Message::user(text),
                }
            })
            .collect())
    }

    /// The resources the server offers.
    pub async fn resources(&self) -> Result<Vec<McpResource>, McpError> {
        self.needs("resources")?;
        let listed = self
            .bounded(self.inner.conn.peer.list_all_resources())
            .await?;
        self.decode(&listed)
    }

    /// The resource templates the server offers.
    pub async fn resource_templates(&self) -> Result<Vec<McpResourceTemplate>, McpError> {
        self.needs("resources")?;
        let listed = self
            .bounded(self.inner.conn.peer.list_all_resource_templates())
            .await?;
        self.decode(&listed)
    }

    /// Read a resource.
    pub async fn read_resource(&self, uri: &str) -> Result<Vec<McpResourceContents>, McpError> {
        self.needs("resources")?;
        let result = self
            .bounded(
                self.inner
                    .conn
                    .peer
                    .read_resource(rmcp::model::ReadResourceRequestParams::new(uri.to_owned())),
            )
            .await?;
        let wire = serde_json::to_value(&result).unwrap_or(Value::Null);
        self.decode(wire.get("contents").unwrap_or(&Value::Null))
    }

    /// End the connection and, for a program, stop it.
    pub async fn close(&self) {
        // Ends any watcher.
        self.inner.conn.changed.send_modify(|n| *n = CLOSED);
        if let Some(mut service) = self.inner.conn.service.lock().await.take() {
            let _ = service.close().await;
        }
    }

    /// Wait for a server's answer, but not for ever.
    async fn bounded<T>(
        &self,
        request: impl Future<Output = Result<T, rmcp::service::ServiceError>>,
    ) -> Result<T, McpError> {
        let wait = self.inner.conn.request_timeout;
        match tokio::time::timeout(wait, request).await {
            Ok(result) => result.map_err(|e| self.request_error(&e)),
            Err(_) => Err(McpError::Request {
                server: self.name().to_owned(),
                reason: format!("no answer within {} seconds", wait.as_secs()),
            }),
        }
    }

    fn needs(&self, what: &'static str) -> Result<(), McpError> {
        if self.inner.conn.capabilities.get(what).is_some() {
            Ok(())
        } else {
            Err(McpError::Unsupported {
                server: self.name().to_owned(),
                what,
            })
        }
    }

    fn decode<T: DeserializeOwned, S: serde::Serialize>(
        &self,
        listed: &S,
    ) -> Result<Vec<T>, McpError> {
        let wire = serde_json::to_value(listed).unwrap_or(Value::Null);
        serde_json::from_value(wire).map_err(|e| McpError::Request {
            server: self.name().to_owned(),
            reason: format!("unexpected reply: {e}"),
        })
    }

    fn request_error(&self, error: &rmcp::service::ServiceError) -> McpError {
        McpError::Request {
            server: self.name().to_owned(),
            reason: error.to_string(),
        }
    }
}

impl ToolSource for McpClient {
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.inner
            .tools
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl std::fmt::Debug for McpClient {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpClient")
            .field("server", &self.name())
            .field("tools", &self.tool_names())
            .finish()
    }
}

/// Keeps a [`McpClient::watch`] task running; dropping it stops the task.
pub struct McpWatch(JoinHandle<()>);

impl Drop for McpWatch {
    fn drop(&mut self) {
        self.0.abort();
    }
}

/// Environment variables a started program gets from this process, besides its own settings.
#[cfg(not(windows))]
const PASSED_ENV: &[&str] = &[
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "TMPDIR",
];
#[cfg(windows)]
const PASSED_ENV: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LANG",
    "SYSTEMROOT",
    "USERPROFILE",
    "APPDATA",
    "PATHEXT",
    "COMSPEC",
    "TEMP",
    "TMP",
];

impl Handler {
    fn new(server: &str, options: &McpOptions) -> Self {
        let (changed, _) = watch::channel(0);
        Self {
            server: server.to_owned(),
            progress: Arc::new(Progress::default()),
            changed,
            elicitor: options.elicitor.clone(),
        }
    }
}

/// Run the handshake, within the connect timeout.
async fn start<F, E>(
    handshake: F,
    options: &McpOptions,
    fail: &(dyn Fn(String) -> McpError + Sync),
) -> Result<RunningService<RoleClient, Handler>, McpError>
where
    F: Future<Output = Result<RunningService<RoleClient, Handler>, E>>,
    E: std::fmt::Display,
{
    match tokio::time::timeout(options.connect_timeout, handshake).await {
        Ok(Ok(service)) => Ok(service),
        Ok(Err(e)) => Err(fail(e.to_string())),
        Err(_) => Err(fail(format!(
            "no answer within {} seconds",
            options.connect_timeout.as_secs()
        ))),
    }
}

fn config_filter(config: &ServerConfig, options: &McpOptions) -> Filter {
    Filter {
        prefix: config.prefix.clone().unwrap_or_default(),
        include: config.include.clone(),
        exclude: config.exclude.clone(),
        timeout: config.timeout.unwrap_or(CALL_TIMEOUT),
        request_timeout: options.connect_timeout,
        approval: options.approval,
    }
}

/// A name a model can use for a tool, or `None`: only ASCII letters, digits, `_` and `-`
/// survive; other characters become `_`.
fn model_name(prefix: &str, remote: &str) -> Option<String> {
    let name: String = prefix
        .chars()
        .chain(remote.chars())
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    (!remote.is_empty() && name.len() <= MAX_NAME).then_some(name)
}

impl Inner {
    fn build_tools(&self, listed: &[Value]) -> (Vec<Arc<dyn Tool>>, Vec<String>) {
        let filter = &self.filter;
        let mut tools: Vec<Arc<dyn Tool>> = Vec::new();
        let mut taken = std::collections::HashSet::new();
        let mut skipped = Vec::new();
        for tool in listed {
            let remote = tool.get("name").and_then(Value::as_str).unwrap_or_default();
            let wanted =
                filter.include.is_empty() || filter.include.iter().any(|p| matches(p, remote));
            if !wanted || filter.exclude.iter().any(|p| matches(p, remote)) {
                continue;
            }
            let Some(name) = model_name(&filter.prefix, remote) else {
                skipped.push(remote.to_owned());
                continue;
            };
            if !taken.insert(name.replace('-', "_")) {
                skipped.push(remote.to_owned());
                continue;
            }
            let schema = tool
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| serde_json::json!({"type": "object"}));
            tools.push(Arc::new(McpTool {
                conn: self.conn.clone(),
                remote: remote.to_owned(),
                name,
                description: ["description", "title"]
                    .iter()
                    .filter_map(|key| tool.get(*key).and_then(Value::as_str))
                    .map(str::trim)
                    .find(|text| !text.is_empty())
                    .unwrap_or(remote)
                    .to_owned(),
                parameters: normalize_schema(&schema),
                annotations: annotations(tool),
                approval: filter.approval,
                timeout: filter.timeout,
            }));
        }
        (tools, skipped)
    }
}

/// One tool of a server, as the model sees it.
struct McpTool {
    conn: Arc<Conn>,
    remote: String,
    name: String,
    description: String,
    parameters: Value,
    annotations: ToolAnnotations,
    approval: Approval,
    timeout: Duration,
}

fn report(p: &rmcp::model::ProgressNotificationParam) -> Value {
    let mut out = Map::new();
    out.insert("progress".into(), p.progress.into());
    if let Some(total) = p.total {
        out.insert("total".into(), total.into());
    }
    if let Some(message) = &p.message {
        out.insert("message".into(), message.clone().into());
    }
    Value::Object(out)
}

/// Progress reports by request, with the ones that arrive before the call subscribes.
///
/// A report can reach us before the request's answer is awaited, so those are kept for a
/// moment, a bounded number of them, instead of being lost.
#[derive(Default)]
struct Progress(Mutex<ProgressState>);

#[derive(Default)]
struct ProgressState {
    subscribers: HashMap<ProgressToken, mpsc::Sender<Value>>,
    early: VecDeque<(ProgressToken, Value)>,
}

/// Reports a call holds for its reader.
const PROGRESS_BUFFER: usize = 64;
/// Reports kept for a request nobody has subscribed to yet.
const EARLY_LIMIT: usize = 256;

impl Progress {
    fn lock(&self) -> std::sync::MutexGuard<'_, ProgressState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn deliver(&self, token: ProgressToken, report: Value) {
        let mut state = self.lock();
        match state.subscribers.get(&token) {
            Some(sender) => {
                // Progress is advisory: a reader that cannot keep up misses reports.
                let _ = sender.try_send(report);
            }
            None => {
                if state.early.len() >= EARLY_LIMIT {
                    state.early.pop_front();
                }
                state.early.push_back((token, report));
            }
        }
    }

    fn subscribe(&self, token: ProgressToken) -> mpsc::Receiver<Value> {
        let (sender, receiver) = mpsc::channel(PROGRESS_BUFFER);
        let mut state = self.lock();
        let (mine, rest): (VecDeque<_>, VecDeque<_>) = std::mem::take(&mut state.early)
            .into_iter()
            .partition(|(t, _)| *t == token);
        state.early = rest;
        for (_, report) in mine {
            let _ = sender.try_send(report);
        }
        state.subscribers.insert(token, sender);
        receiver
    }
}

/// Removes a call's subscription when the call ends, however it ends.
struct Unsubscribe(Arc<Progress>, ProgressToken);

impl Drop for Unsubscribe {
    fn drop(&mut self) {
        self.0.lock().subscribers.remove(&self.1);
    }
}

#[async_trait]
impl Tool for McpTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> Value {
        self.parameters.clone()
    }

    fn approval(&self) -> Approval {
        self.approval
    }

    fn annotations(&self) -> ToolAnnotations {
        self.annotations.clone()
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let arguments = match args {
            Value::Object(map) => Some(map),
            Value::Null => None,
            _ => return Err(ToolError::msg("arguments must be a JSON object")),
        };
        let deadline = tokio::time::Instant::now() + self.timeout;
        let timed_out = || {
            ToolError::msg(format!(
                "`{}` did not answer within {} seconds",
                self.remote,
                self.timeout.as_secs()
            ))
        };
        let server_error = |e: &dyn std::fmt::Display| {
            ToolError::msg(format!("server `{}`: {e}", self.conn.server))
        };

        let mut params = CallToolRequestParams::new(self.remote.clone());
        params.arguments = arguments;
        // Even handing the request to a stuck connection counts against the deadline.
        let mut handle = match tokio::time::timeout_at(
            deadline,
            self.conn.peer.send_cancellable_request(
                ClientRequest::CallToolRequest(Request::new(params)),
                PeerRequestOptions::no_options(),
            ),
        )
        .await
        {
            Ok(Ok(handle)) => handle,
            Ok(Err(e)) => return Err(server_error(&e)),
            Err(_) => return Err(timed_out()),
        };
        let mut answer = std::mem::replace(&mut handle.rx, tokio::sync::oneshot::channel().1);
        let token = handle.progress_token.clone();
        let mut progress = self.conn.progress.subscribe(token.clone());
        let _unsubscribe = Unsubscribe(self.conn.progress.clone(), token);
        // From here the server is told to stop if this future is dropped or gives up.
        let mut request = Abandoned(Some(handle));
        let sleep = tokio::time::sleep_until(deadline);
        tokio::pin!(sleep);

        let outcome = loop {
            tokio::select! {
                biased;
                () = ctx.cancellation.cancelled() => break Err(Stop::Cancelled),
                result = &mut answer => {
                    break Ok(result.unwrap_or(Err(rmcp::service::ServiceError::TransportClosed)));
                }
                () = &mut sleep => break Err(Stop::TimedOut),
                Some(report) = progress.recv() => {
                    // The event reader may be slow; stay answerable to cancel and the deadline.
                    tokio::select! {
                        biased;
                        () = ctx.cancellation.cancelled() => break Err(Stop::Cancelled),
                        () = &mut sleep => break Err(Stop::TimedOut),
                        () = ctx.report_progress(report) => {}
                    }
                }
            }
        };
        let result = match outcome {
            Ok(result) => {
                request.done();
                result
            }
            Err(stop) => {
                request.cancel(stop.reason()).await;
                return Err(match stop {
                    Stop::Cancelled => ToolError::msg("the call was cancelled"),
                    Stop::TimedOut => timed_out(),
                });
            }
        };
        // Reports are handled on tasks of their own, so one sent just before the result may
        // still be on its way.
        for _ in 0..3 {
            tokio::task::yield_now().await;
        }
        let _ = tokio::time::timeout(Duration::from_secs(1), async {
            while let Ok(report) = progress.try_recv() {
                ctx.report_progress(report).await;
            }
        })
        .await;
        match result {
            Ok(ServerResult::CallToolResult(result)) => {
                let wire = serde_json::to_value(&result).unwrap_or(Value::Null);
                Ok(tool_output(&wire))
            }
            Ok(_) => Err(server_error(&"answered a tool call with something else")),
            // The server refused the call (bad arguments, no such tool): the model can retry.
            Err(rmcp::service::ServiceError::McpError(e)) => Ok(ToolOutput::error(e.message)),
            Err(e) => Err(server_error(&e)),
        }
    }
}

/// Why a call stopped waiting.
enum Stop {
    Cancelled,
    TimedOut,
}

impl Stop {
    fn reason(&self) -> &'static str {
        match self {
            Stop::Cancelled => "cancelled by the caller",
            Stop::TimedOut => "timed out",
        }
    }
}

/// How long to wait for the server to take a cancellation.
const CANCEL_WAIT: Duration = Duration::from_secs(5);

/// A request that has been sent and not answered. When dropped still pending, for example
/// because the run was cancelled and the call future dropped, the server is told to stop.
struct Abandoned(Option<RequestHandle<RoleClient>>);

impl Abandoned {
    fn done(&mut self) {
        self.0 = None;
    }

    async fn cancel(&mut self, reason: &'static str) {
        if let Some(handle) = self.0.take() {
            let _ = tokio::time::timeout(CANCEL_WAIT, handle.cancel(Some(reason.into()))).await;
        }
    }
}

impl Drop for Abandoned {
    fn drop(&mut self) {
        if let (Some(handle), Ok(runtime)) = (self.0.take(), tokio::runtime::Handle::try_current())
        {
            runtime.spawn(async move {
                let _ = tokio::time::timeout(
                    CANCEL_WAIT,
                    handle.cancel(Some("the caller gave up".into())),
                )
                .await;
            });
        }
    }
}
