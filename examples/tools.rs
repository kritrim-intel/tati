//! Tools: derive a schema, build a `ToolSet` and run model tool calls safely.
//!
//! Run with `cargo run --example tools`. No model or network is needed.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use tati::{
    message::ToolCall,
    tool::{Tool, ToolContext, ToolError, ToolOutput, ToolSet, schema_for},
};

#[derive(JsonSchema, Deserialize)]
struct AddArgs {
    /// First addend.
    a: i64,
    /// Second addend.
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
        .execute(&ToolCall::new("call_2", "nope", json!({})), &ctx)
        .await;
    println!("unknown -> {:?}", out.content);
    Ok(())
}
