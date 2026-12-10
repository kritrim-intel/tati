//! Seam: deferred tool loading, seen from an `Agent` with a `MockModel`: what the model is
//! offered on each request, and what it takes to load a tool.

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::json;
use tati::agent::{Agent, Context};
use tati::message::ToolCall;
use tati::model::ChatRequest;
use tati::testing::{MockModel, Turn};
use tati::tool::{DEFERRED_STATE_KEY, FunctionTool, ToolContext, ToolOutput};

#[derive(JsonSchema, Deserialize)]
struct City {
    /// The city to look up.
    city: String,
}

fn weather() -> FunctionTool {
    FunctionTool::new(
        "weather",
        "Current weather of a city.\nSecond line that is long and only shown once loaded.",
        |args: City, _: ToolContext| async move {
            Ok::<_, tati::tool::ToolError>(ToolOutput::new(format!("{}: sunny", args.city)))
        },
    )
}

fn clock() -> FunctionTool {
    FunctionTool::new(
        "clock",
        "The time now.",
        |_: City, _: ToolContext| async move { Ok::<_, tati::tool::ToolError>(ToolOutput::new("noon")) },
    )
}

fn agent(model: Arc<MockModel>) -> Agent {
    Agent::builder("a", model)
        .instructions("Be brief.")
        .deferred_tool(weather())
        .deferred_tool(clock())
        .build()
        .unwrap()
}

fn tool_names(request: &ChatRequest) -> Vec<&str> {
    request.tools.iter().map(|t| t.name.as_str()).collect()
}

fn system(request: &ChatRequest) -> String {
    request.messages[0].content().to_owned()
}

fn call(id: &str, name: &str, args: serde_json::Value) -> Turn {
    Turn::tool_calls(vec![ToolCall::new(id, name, args)])
}

#[tokio::test]
async fn the_model_first_sees_names_and_loads_what_it_needs() {
    let model = Arc::new(MockModel::new([
        call("1", "load_tools", json!({"names": ["weather"]})),
        call("2", "weather", json!({"city": "Oslo"})),
        Turn::text("sunny in Oslo"),
    ]));
    let response = agent(model.clone())
        .run("weather?", Context::new())
        .await
        .unwrap();
    assert_eq!(response.text(), "sunny in Oslo");

    let requests = model.requests();
    // First request: only the loader, and a line for each tool that is not loaded.
    assert_eq!(tool_names(&requests[0]), ["load_tools"]);
    let first = system(&requests[0]);
    assert!(first.starts_with("Be brief."), "{first}");
    assert!(
        first.contains("- weather: Current weather of a city."),
        "{first}"
    );
    assert!(first.contains("- clock: The time now."), "{first}");
    assert!(
        !first.contains("Second line"),
        "only the first line is listed"
    );

    // After loading: weather is offered with its schema, clock is still only listed.
    assert_eq!(tool_names(&requests[1]), ["weather", "load_tools"]);
    let second = system(&requests[1]);
    assert!(
        !second.contains("- weather:") && second.contains("- clock:"),
        "{second}"
    );
    assert!(requests[1].tools[0].parameters["properties"]["city"].is_object());

    // The call ran with the loaded tool.
    let results: Vec<String> = response
        .context
        .messages
        .iter()
        .filter(|m| matches!(m, tati::message::Message::Tool { .. }))
        .map(|m| m.content().to_owned())
        .collect();
    assert_eq!(results[1], "Oslo: sunny");
}

#[tokio::test]
async fn a_call_to_a_tool_that_was_not_loaded_loads_it_and_does_not_run() {
    let model = Arc::new(MockModel::new([
        call("1", "weather", json!({"city": "Oslo"})),
        call("2", "weather", json!({"city": "Oslo"})),
        Turn::text("done"),
    ]));
    let response = agent(model.clone())
        .run("go", Context::new())
        .await
        .unwrap();

    let results: Vec<(String, bool)> = response
        .context
        .messages
        .iter()
        .filter_map(|m| match m {
            tati::message::Message::Tool {
                content, is_error, ..
            } => Some((content.clone(), *is_error)),
            _ => None,
        })
        .collect();
    assert!(
        results[0].1 && results[0].0.contains("was not loaded"),
        "{:?}",
        results[0]
    );
    assert!(
        results[0].0.contains("\"city\""),
        "the error carries the schema"
    );
    assert_eq!(results[1], ("Oslo: sunny".to_owned(), false));
    assert_eq!(tool_names(&model.requests()[1]), ["weather", "load_tools"]);
}

#[tokio::test]
async fn loading_an_unknown_name_is_an_error_and_loads_nothing() {
    let model = Arc::new(MockModel::new([
        call("1", "load_tools", json!({"names": ["weather", "teleport"]})),
        Turn::text("ok"),
    ]));
    let response = agent(model.clone())
        .run("go", Context::new())
        .await
        .unwrap();
    let error = response
        .context
        .messages
        .iter()
        .find_map(|m| match m {
            tati::message::Message::Tool {
                content,
                is_error: true,
                ..
            } => Some(content.clone()),
            _ => None,
        })
        .expect("an error result");
    assert!(
        error.contains("unknown tool teleport") && error.contains("weather, clock"),
        "{error}"
    );
    assert_eq!(tool_names(&model.requests()[1]), ["load_tools"]);
}

#[tokio::test]
async fn what_was_loaded_travels_with_the_context() {
    let first = Arc::new(MockModel::new([
        call("1", "load_tools", json!({"names": ["clock"]})),
        Turn::text("loaded"),
    ]));
    let done = agent(first).run("go", Context::new()).await.unwrap();
    assert_eq!(done.context.state[DEFERRED_STATE_KEY], json!(["clock"]));

    // A later run on that context starts with the tool loaded.
    let second = Arc::new(MockModel::from_texts(["fine"]));
    agent(second.clone())
        .run("again", done.context)
        .await
        .unwrap();
    assert_eq!(tool_names(&second.requests()[0]), ["clock", "load_tools"]);
    assert!(!system(&second.requests()[0]).contains("- clock:"));
}

#[tokio::test]
async fn without_deferred_tools_nothing_changes() {
    let model = Arc::new(MockModel::from_texts(["hi"]));
    let agent = Agent::builder("a", model.clone())
        .instructions("Be brief.")
        .tool(clock())
        .build()
        .unwrap();
    agent.run("hi", Context::new()).await.unwrap();
    assert_eq!(tool_names(&model.requests()[0]), ["clock"]);
    assert_eq!(system(&model.requests()[0]), "Be brief.");
}

#[tokio::test]
async fn deferring_saves_schema_tokens() {
    // Twenty tools with real-sized schemas: the request that lists them by name is far smaller.
    let build = |deferred: bool| {
        let model = Arc::new(MockModel::from_texts(["x"]));
        let mut builder = Agent::builder("a", model.clone()).instructions("Be brief.");
        for i in 0..20 {
            let tool = FunctionTool::new(
                format!("tool_{i}"),
                format!("Does thing number {i} for the user in one short sentence."),
                |_: City, _: ToolContext| async move {
                    Ok::<_, tati::tool::ToolError>(ToolOutput::new("ok"))
                },
            );
            builder = if deferred {
                builder.deferred_tool(tool)
            } else {
                builder.tool(tool)
            };
        }
        (builder.build().unwrap(), model)
    };
    let (plain, plain_model) = build(false);
    plain.run("hi", Context::new()).await.unwrap();
    let (lazy, lazy_model) = build(true);
    lazy.run("hi", Context::new()).await.unwrap();
    let measure = |m: &MockModel| {
        let r = &m.requests()[0];
        serde_json::to_string(&r.tools).unwrap().len() + system(r).len()
    };
    let (full, deferred) = (measure(&plain_model), measure(&lazy_model));
    assert!(
        deferred * 2 < full,
        "full {full} bytes, deferred {deferred} bytes"
    );
}

fn results(response: &tati::agent::AgentResponse) -> Vec<(String, bool)> {
    response
        .context
        .messages
        .iter()
        .filter_map(|m| match m {
            tati::message::Message::Tool {
                content, is_error, ..
            } => Some((content.clone(), *is_error)),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn a_tool_is_not_run_in_the_reply_that_loads_it() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![
            ToolCall::new("1", "load_tools", json!({"names": ["weather"]})),
            ToolCall::new("2", "weather", json!({"city": "Oslo"})),
        ]),
        call("3", "weather", json!({"city": "Oslo"})),
        Turn::text("done"),
    ]));
    let response = agent(model.clone())
        .run("go", Context::new())
        .await
        .unwrap();
    let results = results(&response);
    assert!(results[0].0.starts_with("Loaded"), "{:?}", results[0]);
    assert!(
        results[1].1 && results[1].0.contains("was not loaded"),
        "the model had not seen the schema: {:?}",
        results[1]
    );
    assert_eq!(results[2], ("Oslo: sunny".to_owned(), false));
    // Offered with its schema from the next request on.
    assert_eq!(tool_names(&model.requests()[1]), ["weather", "load_tools"]);
}

#[tokio::test]
async fn a_guess_with_wrong_arguments_still_loads_the_tool() {
    let model = Arc::new(MockModel::new([
        call("1", "weather", json!({})),
        call("2", "weather", json!({"city": "Oslo"})),
        Turn::text("done"),
    ]));
    let response = agent(model.clone())
        .run("go", Context::new())
        .await
        .unwrap();
    let results = results(&response);
    assert!(
        results[0].1 && results[0].0.contains("was not loaded"),
        "{:?}",
        results[0]
    );
    assert_eq!(results[1], ("Oslo: sunny".to_owned(), false));
}

#[tokio::test]
async fn the_loader_follows_the_tools_the_agent_has_now() {
    let model = Arc::new(MockModel::new([
        call("1", "load_tools", json!({"names": ["late"]})),
        Turn::text("done"),
    ]));
    // No deferred tool at build time, so no loader.
    let plain = Agent::builder("a", model.clone())
        .instructions("Be brief.")
        .build()
        .unwrap();
    plain.tools().add_tool(weather()).unwrap();
    let ran = plain.run("go", Context::new()).await.unwrap();
    assert_eq!(tool_names(&model.requests()[0]), ["weather"]);
    assert!(results(&ran)[0].1);

    // A deferred tool added later is loadable.
    let model = Arc::new(MockModel::new([
        call("1", "load_tools", json!({"names": ["late"]})),
        Turn::text("done"),
    ]));
    let agent = agent(model.clone());
    agent
        .tools()
        .update(|set| {
            set.add_deferred(FunctionTool::new(
                "late",
                "Added after the build.",
                |_: City, _: ToolContext| async move {
                    Ok::<_, tati::tool::ToolError>(ToolOutput::new("x"))
                },
            ))
            .map(|_| ())
        })
        .unwrap();
    let ran = agent.run("go", Context::new()).await.unwrap();
    assert!(
        results(&ran)[0].0.starts_with("Loaded: late"),
        "{:?}",
        results(&ran)
    );
}

#[test]
fn the_loader_name_is_reserved_in_every_spelling() {
    let mut set = tati::tool::ToolSet::new();
    for name in ["load_tools", "Load_Tools", "load-tools"] {
        let tool = FunctionTool::new(name, "x", |_: City, _: ToolContext| async move {
            Ok::<_, tati::tool::ToolError>(ToolOutput::new("x"))
        });
        assert!(set.add(tool).is_err(), "{name}");
    }
}

#[tokio::test]
async fn the_loader_can_be_a_stop_tool() {
    let model = Arc::new(MockModel::new([
        call("1", "load_tools", json!({"names": ["weather"]})),
        Turn::text("never reached"),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("Be brief.")
        .deferred_tool(weather())
        .stop_at_tools(["load_tools"])
        .build()
        .unwrap();
    let ran = agent.run("go", Context::new()).await.unwrap();
    assert!(results(&ran)[0].0.starts_with("Loaded: weather"));
}

#[tokio::test]
async fn a_caller_without_the_agent_loop_promotes_what_a_batch_loaded() {
    let mut set = tati::tool::ToolSet::new();
    set.add_deferred(weather()).unwrap();
    let ctx = ToolContext::default();
    let loaded = set
        .execute(
            &ToolCall::new("1", "load_tools", json!({"names": ["weather"]})),
            &ctx,
        )
        .await;
    assert!(!loaded.is_error, "{}", loaded.content);
    let call = ToolCall::new("2", "weather", json!({"city": "Oslo"}));
    // Not yet: the batch is still open.
    assert!(set.execute(&call, &ctx).await.is_error);
    tati::tool::promote_loaded(ctx.state());
    // The guess above loaded it too; either way it now runs.
    let ran = set.execute(&call, &ctx).await;
    assert_eq!(ran.content, "Oslo: sunny");
}
