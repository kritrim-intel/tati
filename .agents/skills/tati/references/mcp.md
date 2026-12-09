# MCP client (feature `mcp`)

```rust
use tati::mcp::{McpClient, McpConfig, McpOptions, ServerConfig};

let config = McpConfig::from_file("mcp.json").await?;            // Claude Desktop format
let server = &config.servers["files"];
let client = McpClient::connect("files", server, McpOptions::new()).await?;
let agent = Agent::builder("a", model).tools(&client).build()?;    // McpClient is a ToolSource
```

- Servers: `ServerConfig::stdio("program").args([..])` or `ServerConfig::http(url)`;
  `.setting(name, value)` is an environment variable (stdio) or a header (HTTP).
- Secrets come from the environment: write `${NAME}`. `mcp.json` refuses a literal value under
  a name such as `Authorization` or `API_KEY`. A started program gets only `PATH`, `HOME`
  and a few more of this process's variables, plus its own settings.
- Tool names: `.prefix("x_")`, `.include([..])`, `.exclude([..])` (`*` wildcard, matched on the
  server's names). Characters outside `A-Za-z0-9_-` become `_`; tools whose name then clashes
  or is over 64 characters are left out (`client.skipped()`).
- `McpOptions`: `.on_elicit(|q| async { ElicitReply::Accept(json) })` (default: decline),
  `.approval(Approval::Always)`, `.environment(|name| ..)`, `.connect_timeout(..)`.
  `ServerConfig::timeout(..)` limits one call (default 120 s); a timeout or a cancelled run
  tells the server to stop.
- `client.watch(&live_tools)` keeps a `LiveTools` in step with `tools/list_changed` (call it
  right after adding the client's tools); a refused swap leaves `live` unchanged; drop the
  returned `McpWatch` or `close()` the client to stop. `client.refresh()` re-lists by hand.
- Progress from the server arrives as `AgentEvent::ToolProgress` with `progress`, `total`,
  `message` (best effort: a late report is dropped, a slow reader misses some).
- Results: text joins into the output; images become image blocks; `structuredContent` a JSON
  block; audio and unreadable resources become notes; `isError` is an error output.
- `prompts()`, `get_prompt(name, &args)` (returns `Message`s), `resources()`,
  `resource_templates()`, `read_resource(uri)`, `close()`.
- `McpClient::connect_io(name, reader, writer, ..)` talks over any async reader and writer.
