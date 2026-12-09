//! Seam: the MCP client against a hand-made server, through tools, agents and prompts.
#![cfg(feature = "mcp")]

mod mcp_server;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures_core::Stream;
use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, Context};
use tati::mcp::{ElicitReply, McpClient, McpConfig, McpError, McpOptions, ServerConfig};
use tati::message::{ContentBlock, ToolCall};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, LiveTools, ToolContext, ToolOutput, ToolSet, ToolSource};
use tokio_util::sync::CancellationToken;

use mcp_server::{Seen, State};

async fn connect_with(config: &ServerConfig, options: McpOptions) -> (McpClient, State) {
    let state: State = Arc::new(Mutex::new(Seen::default()));
    let client = connect_to(&state, config, options).await.unwrap();
    (client, state)
}

async fn connect_to(
    state: &State,
    config: &ServerConfig,
    options: McpOptions,
) -> Result<McpClient, McpError> {
    let (client_end, server_end) = tokio::io::duplex(64 * 1024);
    let (cr, cw) = tokio::io::split(client_end);
    let (sr, sw) = tokio::io::split(server_end);
    tokio::spawn(mcp_server::serve(sr, sw, state.clone()));
    McpClient::connect_io("srv", cr, cw, config, options).await
}

async fn connect() -> (McpClient, State) {
    connect_with(&ServerConfig::stdio("unused"), McpOptions::new()).await
}

fn set(client: &McpClient) -> ToolSet {
    let mut tools = ToolSet::new();
    tools.add_source(client).unwrap();
    tools
}

async fn call(tools: &ToolSet, name: &str, args: Value) -> ToolOutput {
    let call = ToolCall::new("c1", name, args);
    tools.execute(&call, &ToolContext::default()).await
}

#[tokio::test]
async fn the_servers_tools_are_offered_with_usable_names() {
    let (client, _) = connect().await;
    let tools = set(&client);

    let names: Vec<&str> = tools.names().collect();
    assert!(
        names.contains(&"echo") && names.contains(&"dotted_name"),
        "{names:?}"
    );
    // The second spelling of one name and a name over 64 characters are left out.
    assert_eq!(names.iter().filter(|n| **n == "dotted_name").count(), 1);
    assert_eq!(client.skipped().len(), 2, "{:?}", client.skipped());
    // Names that differ only by case are different tools; a blank description falls back to the name.
    assert!(
        names.contains(&"Echo") && names.contains(&"blank"),
        "{names:?}"
    );
    let blank = tools
        .specs()
        .into_iter()
        .find(|s| s.name == "blank")
        .unwrap();
    assert_eq!(blank.description, "blank");
    let echo = tools
        .specs()
        .into_iter()
        .find(|s| s.name == "echo")
        .unwrap();
    assert_eq!(echo.description, "Repeat the text.");
    assert_eq!(echo.parameters["properties"]["text"]["type"], "string");
}

#[tokio::test]
async fn a_call_reaches_the_server_and_its_text_comes_back() {
    let (client, state) = connect().await;
    let tools = set(&client);

    let out = call(&tools, "echo", json!({"text": "hi there"})).await;

    assert_eq!((out.content.as_str(), out.is_error), ("hi there", false));
    assert_eq!(
        state.lock().unwrap().calls[0],
        ("echo".into(), json!({"text": "hi there"}))
    );
}

#[tokio::test]
async fn structured_results_failures_and_pictures_map_to_blocks() {
    let (client, _) = connect().await;
    let tools = set(&client);

    let sum = call(&tools, "add", json!({"a": 1, "b": 2})).await;
    assert_eq!(sum.content, "3");
    assert_eq!(
        sum.blocks,
        vec![ContentBlock::Json {
            json: json!({"sum": 3.0})
        }]
    );

    let failed = call(&tools, "fail", json!({})).await;
    assert!(
        failed.is_error && failed.content == "it broke",
        "{failed:?}"
    );

    let picture = call(&tools, "picture", json!({})).await;
    assert!(
        matches!(picture.blocks[..], [ContentBlock::Image { .. }]),
        "{picture:?}"
    );

    // The server refusing a call is something the model can read and retry.
    let refused = call(&tools, "refuse", json!({})).await;
    assert!(
        refused.is_error && refused.content == "bad things happened",
        "{refused:?}"
    );
}

#[tokio::test]
async fn arguments_are_checked_before_they_are_sent() {
    let (client, state) = connect().await;
    let tools = set(&client);

    let out = call(&tools, "echo", json!({"text": 5})).await;

    assert!(out.is_error && out.content.contains("/text"), "{out:?}");
    assert!(state.lock().unwrap().calls.is_empty());
}

#[tokio::test]
async fn prefix_include_and_exclude_shape_the_list() {
    let config = ServerConfig::stdio("unused")
        .prefix("srv_")
        .include(["echo", "ad*", "count"])
        .exclude(["add_tool"]);
    let (client, _) = connect_with(&config, McpOptions::new()).await;

    let mut names: Vec<String> = set(&client).names().map(str::to_owned).collect();
    names.sort();

    assert_eq!(names, ["srv_add", "srv_count", "srv_echo"]);
    let out = call(&set(&client), "srv_echo", json!({"text": "x"})).await;
    assert_eq!(out.content, "x"); // the server still gets the name it knows
}

#[tokio::test]
async fn annotations_and_approval_follow_the_server_and_the_options() {
    let (client, _) = connect_with(
        &ServerConfig::stdio("unused"),
        McpOptions::new().approval(Approval::Always),
    )
    .await;
    let echo = client
        .tools()
        .into_iter()
        .find(|t| t.name() == "echo")
        .unwrap();

    assert_eq!(echo.annotations().read_only, Some(true));
    assert_eq!(echo.annotations().title.as_deref(), Some("Echo"));
    assert_eq!(echo.approval(), Approval::Always);
}

#[tokio::test]
async fn progress_reaches_the_event_stream_in_order() {
    let (client, _) = connect().await;
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c1", "count", json!({"n": 3}))]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("Count.")
        .tools(&client)
        .build()
        .unwrap();

    let mut events = agent.run_stream("go", Context::new());
    let mut reports = Vec::new();
    while let Some(event) =
        std::future::poll_fn(|cx| std::pin::Pin::new(&mut events).poll_next(cx)).await
    {
        if let AgentEvent::ToolProgress { data, .. } = event {
            reports.push(data);
        }
    }

    let steps: Vec<f64> = reports
        .iter()
        .map(|d| d["progress"].as_f64().unwrap())
        .collect();
    assert_eq!(steps, [1.0, 2.0, 3.0]);
    assert_eq!(reports[2]["total"], 3.0);
    assert_eq!(reports[0]["message"], "step 1");
}

#[tokio::test]
async fn a_question_from_the_server_goes_to_the_handler_or_is_declined() {
    let asked = Arc::new(Mutex::new(Vec::new()));
    let log = asked.clone();
    let options = McpOptions::new().on_elicit(move |question| {
        let log = log.clone();
        async move {
            log.lock().unwrap().push(question.clone());
            ElicitReply::Accept(json!({"color": "green"}))
        }
    });
    let (client, state) = connect_with(&ServerConfig::stdio("unused"), options).await;

    let out = call(&set(&client), "ask", json!({})).await;

    assert!(out.content.contains("green"), "{out:?}");
    {
        let asked = asked.lock().unwrap();
        assert_eq!(asked[0].message, "Which color?");
        assert_eq!(asked[0].schema["required"], json!(["color"]));
        assert_eq!(state.lock().unwrap().elicit_answers[0]["action"], "accept");
    }

    let (plain, state) = connect().await;
    let out = call(&set(&plain), "ask", json!({})).await;
    assert!(out.content.contains("decline"), "{out:?}");
    assert_eq!(state.lock().unwrap().elicit_answers[0]["action"], "decline");
}

#[tokio::test]
async fn a_changed_tool_list_is_picked_up_while_watching() {
    let (client, state) = connect().await;
    let live = LiveTools::new(set(&client));
    let _watch = client.watch(&live);
    assert!(!live.snapshot().names().any(|n| n == "late"));

    let out = call(&live.snapshot(), "add_tool", json!({})).await;
    assert_eq!(out.content, "added");

    let mut found = false;
    for _ in 0..100 {
        if live.snapshot().names().any(|n| n == "late") {
            found = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(found, "list calls: {}", state.lock().unwrap().list_calls);
    // The rest of the list is intact.
    assert!(live.snapshot().names().any(|n| n == "echo"));
}

#[tokio::test]
async fn prompts_and_resources_are_listed_and_fetched() {
    let (client, _) = connect().await;

    let prompts = client.prompts().await.unwrap();
    assert_eq!(
        (prompts[0].name.as_str(), prompts[0].arguments[0].required),
        ("greet", true)
    );
    let args = BTreeMap::from([("who".to_owned(), "Ada".to_owned())]);
    let messages = client.get_prompt("greet", &args).await.unwrap();
    assert_eq!(messages.len(), 2);
    assert!(format!("{:?}", messages[0]).contains("Say hello to Ada."));

    let resources = client.resources().await.unwrap();
    assert_eq!(resources[0].uri, "mem://notes/1");
    assert_eq!(
        client.resource_templates().await.unwrap()[0].uri_template,
        "mem://notes/{n}"
    );
    let read = client.read_resource("mem://notes/1").await.unwrap();
    assert_eq!(read[0].text.as_deref(), Some("buy milk"));
    assert!(matches!(
        client.read_resource("mem://nope").await,
        Err(McpError::Request { .. })
    ));
}

#[tokio::test]
async fn a_call_that_never_answers_ends_at_the_timeout_or_on_cancel() {
    let config = ServerConfig::stdio("unused").timeout(Duration::from_millis(300));
    let (client, state) = connect_with(&config, McpOptions::new()).await;
    let tools = set(&client);

    let out = call(&tools, "hang", json!({})).await;
    assert!(
        out.is_error && out.content.contains("did not answer"),
        "{out:?}"
    );
    for _ in 0..50 {
        if state.lock().unwrap().cancelled {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        state.lock().unwrap().cancelled,
        "the server was not told to stop"
    );

    let (client, state) = connect().await;
    let token = CancellationToken::new();
    let ctx = ToolContext::new("c2", token.clone());
    let hang = client
        .tools()
        .into_iter()
        .find(|t| t.name() == "hang")
        .unwrap();
    let pending = tokio::spawn(async move { hang.call(json!({}), &ctx).await });
    tokio::time::sleep(Duration::from_millis(100)).await;
    token.cancel();
    assert!(pending.await.unwrap().is_err());
    for _ in 0..50 {
        if state.lock().unwrap().cancelled {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(state.lock().unwrap().cancelled);
}

#[test]
fn config_reads_the_common_format_and_keeps_secrets_in_the_environment() {
    let config = McpConfig::from_json(
        r#"{"mcpServers": {
            "files": {"command": "mcp-files", "args": ["--root", "${ROOT}"], "env": {"API_KEY": "${FILES_KEY}"},
                      "prefix": "f_", "include": ["read*"], "timeout_seconds": 5, "autoApprove": ["x"]},
            "web": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ${TOKEN}"}, "disabled": true}
        }}"#,
    )
    .unwrap();

    let files = &config.servers["files"];
    assert_eq!(files.prefix.as_deref(), Some("f_"));
    assert_eq!(files.timeout, Some(Duration::from_secs(5)));
    assert!(config.servers["web"].disabled);
    // What was written is kept as a template, and printing shows names only.
    let tati::mcp::Transport::Stdio { env, .. } = &files.transport else {
        panic!("not a program");
    };
    assert_eq!(env["API_KEY"], "${FILES_KEY}");
    let shown = format!("{config:?}");
    assert!(
        shown.contains("API_KEY") && !shown.contains("FILES_KEY"),
        "{shown}"
    );
}

#[test]
fn config_refuses_a_literal_secret_and_a_server_without_a_way_to_reach_it() {
    let literal = r#"{"mcpServers": {"w": {"url": "http://x", "headers": {"Authorization": "Bearer abc123"}}}}"#;
    assert!(matches!(
        McpConfig::from_json(literal),
        Err(McpError::LiteralSecret { .. })
    ));
    let both = r#"{"mcpServers": {"w": {"url": "http://x", "command": "y"}}}"#;
    assert!(matches!(
        McpConfig::from_json(both),
        Err(McpError::Config(_))
    ));
    assert!(matches!(
        McpConfig::from_json("{"),
        Err(McpError::Config(_))
    ));
}

#[tokio::test]
async fn connecting_to_a_missing_program_or_an_unset_variable_fails_clearly() {
    let missing = ServerConfig::stdio("/nonexistent/tati-mcp-server");
    let err = McpClient::connect("m", &missing, McpOptions::new())
        .await
        .unwrap_err();
    assert!(matches!(err, McpError::Connect { .. }), "{err:?}");

    let unset = ServerConfig::stdio("true").setting("TOKEN", "${TATI_SURELY_UNSET_VARIABLE}");
    let options = McpOptions::new().environment(|_| None);
    let err = McpClient::connect("m", &unset, options).await.unwrap_err();
    assert!(
        matches!(&err, McpError::MissingEnv { variable, .. } if variable == "TATI_SURELY_UNSET_VARIABLE"),
        "{err:?}"
    );
}

#[tokio::test]
async fn closing_ends_the_connection() {
    let (client, _) = connect().await;
    client.close().await;

    let out = call(&set(&client), "echo", json!({"text": "x"})).await;

    assert!(out.is_error, "{out:?}");
}

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

fn local(name: &str, answer: &'static str) -> tati::tool::FunctionTool {
    tati::tool::FunctionTool::new(
        name,
        "A local tool.",
        move |_: NoArgs, _: ToolContext| async move { Ok(ToolOutput::new(answer)) },
    )
}

#[tokio::test]
async fn a_refused_swap_leaves_other_tools_alone() {
    let (client, _) = connect().await;
    let live = LiveTools::new(ToolSet::new());
    live.add(&client).unwrap();
    // A tool of the application that the server is about to want the name of.
    live.add_tool(local("late", "mine")).unwrap();
    let _watch = client.watch(&live);

    call(&live.snapshot(), "add_tool", json!({})).await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    let tools = live.snapshot();
    assert_eq!(call(&tools, "late", json!({})).await.content, "mine");
    assert!(tools.names().any(|n| n == "echo"));
}

#[tokio::test]
async fn watching_catches_a_change_made_before_it_started() {
    let (client, _) = connect().await;
    let live = LiveTools::new(set(&client));
    call(&live.snapshot(), "add_tool", json!({})).await;
    tokio::time::sleep(Duration::from_millis(200)).await;

    let _watch = client.watch(&live);

    for _ in 0..100 {
        if live.snapshot().names().any(|n| n == "late") {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the tool added before watch() never showed up");
}

#[tokio::test]
async fn a_server_that_never_lists_its_tools_ends_connecting_at_the_timeout() {
    let state: State = Arc::new(Mutex::new(Seen::default()));
    state.lock().unwrap().stall_list = true;
    let options = McpOptions::new().connect_timeout(Duration::from_millis(300));

    let started = std::time::Instant::now();
    let err = connect_to(&state, &ServerConfig::stdio("unused"), options)
        .await
        .unwrap_err();

    assert!(matches!(err, McpError::Request { .. }), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(5));
}

#[tokio::test]
async fn dropping_a_call_still_tells_the_server_to_stop() {
    let (client, state) = connect().await;
    let hang = client
        .tools()
        .into_iter()
        .find(|t| t.name() == "hang")
        .unwrap();
    let pending = tokio::spawn(async move { hang.call(json!({}), &ToolContext::default()).await });
    tokio::time::sleep(Duration::from_millis(100)).await;

    pending.abort();

    for _ in 0..100 {
        if state.lock().unwrap().cancelled {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("the server was not told that nobody waits for the call");
}

#[test]
fn configuration_debug_output_shows_names_but_not_values() {
    let server =
        ServerConfig::http("https://example.com/mcp").setting("X-Note", "hand-written-value");

    let shown = format!("{server:?}");

    assert!(
        shown.contains("X-Note") && !shown.contains("hand-written-value"),
        "{shown}"
    );
}

#[tokio::test]
async fn a_literal_credential_set_in_code_is_refused_at_connect() {
    let server =
        ServerConfig::http("http://127.0.0.1:9/mcp").setting("Authorization", "Bearer abc");

    let err = McpClient::connect("w", &server, McpOptions::new())
        .await
        .unwrap_err();

    assert!(matches!(err, McpError::LiteralSecret { .. }), "{err:?}");
}

#[test]
fn an_absurd_timeout_is_an_error_not_a_panic() {
    let text = r#"{"mcpServers": {"s": {"command": "x", "timeout_seconds": 1e30}}}"#;

    assert!(matches!(
        McpConfig::from_json(text),
        Err(McpError::Config(_))
    ));
}
