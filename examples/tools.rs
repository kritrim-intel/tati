//! Tools: derive a schema, write a tool as a type or a closure, run model tool calls safely and
//! return structured results, and describe a tool to your own code.
//!
//! Run with `cargo run --example tools`. No model or network is needed.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tati::{
    message::{ContentBlock, ToolCall},
    tool::{
        FunctionTool, LiveTools, Tool, ToolAnnotations, ToolContext, ToolError, ToolOutput,
        ToolSet, schema_for,
    },
};

#[derive(JsonSchema, Deserialize)]
struct AddArgs {
    /// First number.
    a: i64,
    /// Second number.
    b: i64,
}

struct Add;

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers."
    }
    fn parameters(&self) -> Value {
        schema_for::<AddArgs>()
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let AddArgs { a, b } = serde_json::from_value(args)?;
        Ok(ToolOutput::new((a + b).to_string()))
    }
}

#[tokio::main]
async fn main() -> Result<(), tati::tool::ToolSetError> {
    let mut tools = ToolSet::new();
    tools.add(Add)?;
    // The same kind of tool without a type of its own.
    tools.add(FunctionTool::new(
        "multiply",
        "Multiply two integers.",
        |args: AddArgs, _ctx: ToolContext| async move {
            Ok(ToolOutput::new((args.a.saturating_mul(args.b)).to_string()))
        },
    ))?;

    // A result can carry blocks after its text: JSON, images and documents.
    tools.add(FunctionTool::new(
        "divide",
        "Divide two integers.",
        |args: AddArgs, _ctx: ToolContext| async move {
            let (Some(quotient), Some(remainder)) =
                (args.a.checked_div(args.b), args.a.checked_rem(args.b))
            else {
                return Ok(ToolOutput::error("Error: cannot divide by zero"));
            };
            let data = json!({"quotient": quotient, "remainder": remainder});
            Ok(ToolOutput::new("division").with_block(ContentBlock::json(data)))
        },
    ))?;

    println!(
        "spec: {}",
        serde_json::to_string_pretty(&tools.specs()[0]).unwrap_or_default()
    );

    let ctx = ToolContext::default();
    for args in [
        json!({"a": 2, "b": 3}),
        json!({"a": 2}),
        json!({"a": "x", "b": 1}),
    ] {
        let out = tools
            .execute(&ToolCall::new("call_1", "add", args.clone()), &ctx)
            .await;
        println!("{args} -> is_error={} {:?}", out.is_error, out.content);
    }
    let out = tools
        .execute(
            &ToolCall::new("call_2", "multiply", json!({"a": 4, "b": 5})),
            &ctx,
        )
        .await;
    println!("multiply -> {:?}", out.content);
    let out = tools
        .execute(
            &ToolCall::new("call_4", "divide", json!({"a": 17, "b": 5})),
            &ctx,
        )
        .await;
    println!(
        "divide -> {:?} + {}",
        out.content,
        serde_json::to_string(&out.blocks).unwrap_or_default()
    );

    // A model's near miss still finds the tool.
    println!("`ADD` resolves to {:?}", tools.resolve("ADD"));
    let out = tools
        .execute(&ToolCall::new("call_3", "nope", json!({})), &ctx)
        .await;
    println!("unknown -> {:?}", out.content);

    // What a tool says about itself stays with your code; the model is not told.
    let lookup = FunctionTool::new(
        "lookup",
        "Look a number up.",
        |args: AddArgs, _ctx: ToolContext| async move {
            Ok(ToolOutput::new((args.a - args.b).to_string()))
        },
    )
    .with_output::<i64>()
    .with_annotations(ToolAnnotations::new().read_only(true));
    println!(
        "lookup: read_only={:?}, result schema {}",
        lookup.annotations().read_only,
        lookup.output_schema().unwrap_or_default()
    );

    // A set is also a group of tools, and an agent's list can change while it runs.
    let live = LiveTools::new(ToolSet::new());
    live.add(&tools)?;
    live.remove("divide");
    println!("live: {:?}", live.snapshot().names().collect::<Vec<_>>());
    Ok(())
}
