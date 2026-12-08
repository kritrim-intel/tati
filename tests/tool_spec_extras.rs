//! Seam: tool annotations and output schemas, and what reaches the provider.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::tool::{FunctionTool, Tool, ToolAnnotations, ToolContext, ToolOutput, ToolSet};

#[derive(JsonSchema, Deserialize)]
struct NoArgs {}

#[derive(JsonSchema, Serialize)]
struct Weather {
    celsius: f32,
}

fn weather() -> FunctionTool {
    FunctionTool::new("weather", "Weather.", |_: NoArgs, _: ToolContext| async {
        Ok(ToolOutput::new("{}"))
    })
}

#[test]
fn a_tool_declares_nothing_by_default() {
    let tool = weather();

    assert_eq!(tool.output_schema(), None);
    assert_eq!(tool.annotations(), ToolAnnotations::new());
}

#[test]
fn declared_extras_are_readable_from_the_set_and_stay_out_of_the_spec() {
    let plain = weather().spec();
    let mut tools = ToolSet::new();
    tools
        .add(
            weather()
                .with_output::<Weather>()
                .with_annotations(ToolAnnotations::new().title("Weather").read_only(true)),
        )
        .unwrap();

    let tool = tools.get("weather").unwrap();

    assert_eq!(tool.annotations().read_only, Some(true));
    assert_eq!(
        tool.output_schema().unwrap()["properties"]["celsius"]["type"],
        json!("number")
    );
    // The spec is all a provider is told, and it is unchanged.
    assert_eq!(tools.specs(), [plain]);
}
