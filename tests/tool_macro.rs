//! Seam: `#[tool]` on plain async functions, used the way an application uses a tool: added to
//! an `Agent` or a `ToolSet` and called with JSON arguments.
#![cfg(feature = "macros")]

use std::sync::Arc;

use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::message::ToolCall;
use tati::testing::{MockModel, Turn};
use tati::tool;
use tati::tool::{Approval, Tool, ToolContext, ToolError, ToolOutput, ToolSet};

/// Add two whole numbers.
///
/// A second paragraph the model also reads.
///
/// # Errors
///
/// Never. This heading and what follows stay out of the description.
#[tool]
async fn add(
    /// The first number.
    a: i64,
    /// The second number.
    b: i64,
) -> i64 {
    a + b
}

/// Look up the weather.
#[tool]
async fn get_weather(
    /// The city, for example Oslo.
    city: String,
    /// `celsius` or `fahrenheit`.
    unit: Option<String>,
) -> Result<String, std::fmt::Error> {
    Ok(format!(
        "{city}: 7 {}",
        unit.unwrap_or_else(|| "celsius".into())
    ))
}

/// Always fails.
#[tool(name = "fail-now", approval = "always")]
async fn fails() -> Result<(), ToolError> {
    Err(ToolError::msg("disk on fire"))
}

/// Knows its call.
#[tool]
async fn whoami(
    #[tool(context)] ctx: &ToolContext,
    /** Anything. */
    _note: Option<String>,
) -> String {
    ctx.call_id.clone()
}

#[derive(Deserialize, JsonSchema)]
struct Point {
    x: i32,
    y: i32,
}

/// Distance from the origin, squared.
#[tool(description = "Squared distance of a point from the origin.")]
async fn dist(point: Point, #[serde(default)] scale: i32) -> i32 {
    (point.x * point.x + point.y * point.y) * scale.max(1)
}

async fn run(tool: impl Tool + 'static, args: Value) -> ToolOutput {
    let mut set = ToolSet::new();
    set.add(tool).unwrap();
    let name = set.names().next().unwrap().to_owned();
    set.execute(
        &ToolCall::new("c1", name, args),
        &ToolContext::new("c1", Default::default()),
    )
    .await
}

#[tokio::test]
async fn the_function_stays_callable_and_the_tool_calls_it() {
    assert_eq!(add(2, 3).await, 5);
    let out = run(Add, json!({"a": 2, "b": 3})).await;
    assert_eq!(out, ToolOutput::new("5"));
}

#[tokio::test]
async fn doc_comments_become_the_description_and_the_property_descriptions() {
    let tool = Add;
    assert_eq!(tool.name(), "add");
    assert_eq!(
        tool.description(),
        "Add two whole numbers.\n\nA second paragraph the model also reads."
    );
    let schema = tool.parameters();
    assert_eq!(
        schema["properties"]["a"]["description"],
        "The first number."
    );
    assert_eq!(schema["properties"]["b"]["type"], "integer");
    assert_eq!(schema["required"], json!(["a", "b"]));
    assert_eq!(schema["additionalProperties"], json!(false));
}

#[tokio::test]
async fn optional_parameters_are_optional_and_results_are_shown() {
    let schema = GetWeather.parameters();
    assert_eq!(schema["required"], json!(["city"]));
    assert_eq!(
        run(GetWeather, json!({"city": "Oslo"})).await,
        ToolOutput::new("Oslo: 7 celsius")
    );
    assert_eq!(
        run(GetWeather, json!({"city": "Oslo", "unit": "fahrenheit"})).await,
        ToolOutput::new("Oslo: 7 fahrenheit")
    );
}

#[tokio::test]
async fn arguments_are_checked_against_the_schema_before_the_call() {
    let out = run(Add, json!({"a": "two", "b": 3})).await;
    assert!(out.is_error, "{out:?}");
    let out = run(Add, json!({"a": 1})).await;
    assert!(out.is_error && out.content.contains('b'), "{out:?}");
}

#[tokio::test]
async fn a_name_an_error_and_an_approval_can_be_set() {
    assert_eq!(Fails.name(), "fail-now");
    assert_eq!(Fails.approval(), Approval::Always);
    assert_eq!(Add.approval(), Approval::Never);
    assert_eq!(
        run(Fails, json!({})).await,
        ToolOutput::error("Error: disk on fire")
    );
}

#[tokio::test]
async fn the_context_is_passed_and_is_not_in_the_schema() {
    let schema = Whoami.parameters();
    assert!(schema["properties"].get("ctx").is_none(), "{schema}");
    assert!(schema["properties"].get("_note").is_some(), "{schema}");
    assert_eq!(run(Whoami, json!({})).await, ToolOutput::new("c1"));
}

#[tokio::test]
async fn parameters_of_your_own_types_and_serde_attributes_work() {
    let out = run(Dist, json!({"point": {"x": 3, "y": 4}})).await;
    assert_eq!(out, ToolOutput::new("25"));
    let out = run(Dist, json!({"point": {"x": 3, "y": 4}, "scale": 2})).await;
    assert_eq!(out, ToolOutput::new("50"));
    assert_eq!(
        Dist.description(),
        "Squared distance of a point from the origin."
    );
}

#[tokio::test]
async fn a_macro_tool_runs_inside_an_agent() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("1", "add", json!({"a": 17, "b": 25}))]),
        Turn::text("42"),
    ]));
    let agent = Agent::builder("a", model.clone())
        .instructions("Be brief.")
        .tool(Add)
        .tool(GetWeather)
        .build()
        .unwrap();
    let response = agent.run("17 + 25?", Context::new()).await.unwrap();
    assert_eq!(response.text(), "42");
    let seen = &model.requests()[0];
    let names: Vec<&str> = seen.tools.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["add", "get_weather"]);
}

/// Repeat what was said.
#[tool]
async fn echo(
    /// The text.
    echo: String,
) -> String {
    echo
}

/// Needs the context and has a parameter named like the injected one.
#[tool]
async fn shadow(
    #[tool(context)] ctx: &ToolContext,
    /// Any text.
    __ctx: String,
) -> String {
    let _ = ctx;
    __ctx
}

/// A name no derived struct name can come from.
#[tool(struct_name = "Hidden")]
async fn _123() -> &'static str {
    "ok"
}

#[tokio::test]
async fn a_parameter_may_share_the_functions_name_or_the_context_name() {
    assert_eq!(
        run(Echo, json!({"echo": "hi"})).await,
        ToolOutput::new("hi")
    );
    assert_eq!(
        run(Shadow, json!({"__ctx": "x"})).await,
        ToolOutput::new("x")
    );
}

#[tokio::test]
async fn the_struct_name_can_be_set() {
    assert_eq!(run(Hidden, json!({})).await, ToolOutput::new("ok"));
    assert_eq!(Hidden.name(), "_123");
}
