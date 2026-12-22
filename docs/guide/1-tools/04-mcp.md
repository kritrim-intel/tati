# MCP: use the tools of other programs

The [Model Context Protocol](https://modelcontextprotocol.io) lets a program offer tools,
prompts and resources to any agent. The `mcp` cargo feature adds a client, so an agent can use
the many servers that exist (files, git, browsers, databases) without code of its own.

```bash
cargo add tati --features mcp
```

## Connect and use

```rust
use tati::mcp::{McpClient, McpOptions, ServerConfig};

let server = ServerConfig::stdio("mcp-files").args(["--root", "."]);
let client = McpClient::connect("files", &server, McpOptions::new()).await?;

let agent = Agent::builder("helper", model)
    .instructions("Use the tools to answer.")
    .tools(&client)
    .build()?;
```

`connect` starts the program (or reaches the address for `ServerConfig::http(url)`), does the
handshake and lists the tools. The client is a [`ToolSource`](01-tools.md): add it where tools
go. The tools are the ones the server listed at that moment; see "Follow the server" below to
keep up with changes. The connection lives as long as the client or one of its tools does, and
`client.close().await` ends it and stops the program.

Each tool looks like any other to the model and the agent: arguments are checked against the
server's schema first, [hooks](../4-agents/03-hooks.md) and [approval](../4-agents/04-interrupts.md) apply, and the
result goes back as text, with images and structured data as blocks.

## `mcp.json`

A server with an `https://` URL needs the `tls` feature next to `mcp`.

The file format is the one Claude Desktop and others use:

```json
{"mcpServers": {
  "files": {"command": "mcp-files", "args": ["--root", "${PROJECT}"],
            "env": {"FILES_KEY": "${FILES_KEY}"}, "include": ["read*", "list*"]},
  "web":   {"url": "https://example.com/mcp",
            "headers": {"Authorization": "Bearer ${WEB_TOKEN}"}, "prefix": "web_",
            "timeout_seconds": 60}
}}
```

```rust
let config = McpConfig::from_file("mcp.json").await?;
for (name, server) in &config.servers {
    if !server.disabled {
        let client = McpClient::connect(name, server, McpOptions::new()).await?;
        // add it to the agent
    }
}
```

Tati adds `prefix`, `include`, `exclude`, `timeout_seconds` and `disabled`. Other keys are
ignored, so a file written for another tool still loads.

### Secrets stay in the environment

A value may contain `${NAME}`, which is filled in from the environment when you connect. The
configuration keeps what was written, so printing it shows `${WEB_TOKEN}`, not the token. A
literal value under a name that looks like a secret (`Authorization`, anything with `token`,
`key`, `secret`, `password` or `cookie`) is refused when the file is read. A missing variable
is an error that names it.

The same check applies to a server you describe in code: `ServerConfig::setting` with a literal
credential fails at `connect`. `Debug` output of a configuration shows setting names, never
values. Put a token in a header, not in the URL: an address can appear in a connection error.

A program you start gets a small environment: `PATH`, `HOME` and a few similar variables of
this process (a few more on Windows), plus the settings of its entry. Your other variables, API
keys included, do not reach it. The list is much like the [sandbox](02-sandbox.md)'s, and it
controls only what the program inherits, not what it can read: a program you start can read
files your user can read. It is killed when the client is dropped.

A header `Authorization: Bearer <token>` is sent as a bearer token; any other scheme is sent as
written. A header set twice is an error.

## Tool names

`prefix` is put before each tool's name, so two servers with a `search` tool do not clash.
`include` and `exclude` take patterns where `*` matches any text, matched against the server's
own names; `exclude` wins. Characters other than letters, digits, `_` and `-` become `_`, and a
tool whose name is then taken (`a.b` after `a_b`; `-` and `_` count as the same), or is over 64
characters, is left out: `client.skipped()` lists them. A blank description falls back to the
tool's title, then its name. A server with no tools capability, only prompts, connects with an
empty tool list. A clash between two servers is reported when you add the second (give one a prefix).

## Follow the server

A server can add or remove tools while it runs and says so. To follow it:

```rust
let live = agent.tools();                  // the agent's LiveTools
let _watch = client.watch(&live);          // keep it while the agent is in use
```

The server's tools in `live` are replaced as a whole, from the next model call. The watcher
lists the tools once when it starts, so a change since you connected is not missed. If the
replacement is refused (another tool already has a name the server added) `live` stays as it
was, nothing of yours is removed, and the next change tries again. Dropping the returned
`McpWatch`, or closing the client, stops following. `client.refresh().await?` re-lists by hand.

## Progress, questions, cancellation

- **Progress.** A tool that reports progress shows up as `AgentEvent::ToolProgress` with
  `progress`, `total` and `message`, before the result. Delivery is best effort: the library
  handles each report on its own task, so a report sent just before the result can be late
  (and is then dropped), a reader that cannot keep up misses reports, and two reports sent at
  the same instant can swap places. Use `progress` to put them in order.
- **Questions.** A server may ask the user something while a tool runs (elicitation). Answer
  with `McpOptions::on_elicit`; without it the question is declined and the server is told the
  client cannot ask. The handler gets the message and a JSON Schema for the answer and returns
  `Accept(value)`, `Decline` or `Cancel`. It runs while the tool call waits, so it should answer
  in reasonable time; it is not the same as a [pause](../4-agents/04-interrupts.md), which survives a restart.
- **Time and cancel.** One call may take 120 seconds, handing the request over included, unless
  `ServerConfig::timeout` says otherwise. On a timeout, when the run is cancelled, or when the
  call is dropped, the server is told to stop. Listing tools, prompts and resources is limited by
  `McpOptions::connect_timeout` (30 seconds).

## Prompts and resources

```rust
let prompts = client.prompts().await?;
let messages = client.get_prompt("review", &BTreeMap::from([("file".into(), "a.rs".into())])).await?;
let resources = client.resources().await?;
let text = client.read_resource("file:///notes.txt").await?;
```

`get_prompt` gives `Message`s to start a conversation with. These are for your code; tati does
not offer them to the model as tools. A server that does not support them gives
`McpError::Unsupported`.

## Not supported

Servers that need OAuth sign-in, sampling requests from the server (they are answered "not
supported"), roots, and resource subscriptions. The deprecated SSE transport is not used.
Use a header with a token from the environment for servers that take one.

## Troubleshooting

- *`cannot connect`*: the program is missing or exits at once. Run it yourself first. Its
  standard error is discarded, so look for the failure by running it in a shell.
- *The tool list is shorter than expected*: check `include`, `exclude` and `client.skipped()`.
- *A tool says arguments are wrong*: the server's schema is applied before the call; the message
  names the field.
- *`looks like a secret`*: put the value in the environment and write `${NAME}`.

## Try it

`cargo run --example mcp_client --features mcp -- --help` shows how to run it against a server
of your own. The tests drive the client against a small server written for them: see
`tests/mcp_server/mod.rs`.
