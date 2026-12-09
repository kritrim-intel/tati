//! Seam: with the `jsonschema` feature, every keyword of a tool's schema is enforced.
#![cfg(feature = "jsonschema")]

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::message::ToolCall;
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput, ToolSet, ToolSetError, validate_args};

struct Fixed(Value);

#[async_trait]
impl Tool for Fixed {
    fn name(&self) -> &str {
        "fixed"
    }
    fn description(&self) -> &str {
        "Has a fixed schema."
    }
    fn parameters(&self) -> Value {
        self.0.clone()
    }
    async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("ran"))
    }
}

fn schema() -> Value {
    json!({"type": "object", "properties": {
        "code": {"type": "string", "pattern": "^[A-Z]{3}$"},
        "when": {"type": "string", "format": "date"},
        "tags": {"type": "array", "uniqueItems": true, "maxItems": 3},
        "step": {"type": "integer", "multipleOf": 5},
        "count": {"type": "integer", "format": "uint32"}
    }})
}

#[tokio::test]
async fn keywords_the_basic_checks_skip_are_enforced_and_name_the_field() {
    let mut tools = ToolSet::new();
    tools.add(Fixed(schema())).unwrap();
    let call = |args| ToolCall::new("c", "fixed", args);

    for (field, value) in [
        ("code", json!("abc")),
        ("when", json!("yesterday")),
        ("tags", json!(["a", "a"])),
        ("step", json!(7)),
    ] {
        let output = tools
            .execute(&call(json!({field: value})), &ToolContext::default())
            .await;
        assert!(output.is_error, "{field}: {output:?}");
        assert!(
            output.content.contains(&format!("/{field}: ")),
            "{output:?}"
        );
    }
    let good = json!({"code": "ABC", "when": "2026-01-31", "tags": ["a"], "step": 10, "count": 4});
    let output = tools.execute(&call(good), &ToolContext::default()).await;
    assert_eq!(output.content, "ran", "{output:?}");
}

#[test]
fn messages_stay_short_however_large_the_value_or_the_list() {
    let schema = json!({"type": "array", "items": {"type": "string", "pattern": "^x$"}});
    let value = json!(vec!["y".repeat(10_000); 50]);

    let error = validate_args(&schema, &value).unwrap_err();

    assert_eq!(error.problems.len(), 8);
    assert!(error.problems.iter().all(|p| p.len() < 250), "{error}");
}

#[test]
fn a_schema_that_cannot_be_checked_is_refused_when_the_tool_is_added() {
    let bad = json!({"type": "object", "properties": {"a": {"type": "string", "pattern": "("}}});

    let added = ToolSet::new().add(Fixed(bad.clone())).map(drop);

    assert!(
        matches!(added, Err(ToolSetError::InvalidSchema { .. })),
        "{added:?}"
    );
    // Nothing is fetched for a reference to another document, and the check says so.
    let remote = json!({"$ref": "https://example.com/a.json"});
    assert!(validate_args(&remote, &json!(1)).is_err());
}

#[test]
fn branches_told_apart_by_a_pattern_are_not_rejected_as_ambiguous() {
    let schema = json!({"oneOf": [
        {"type": "string", "pattern": "^a"},
        {"type": "string", "pattern": "^b"}
    ]});

    assert!(validate_args(&schema, &json!("apple")).is_ok());
    assert!(validate_args(&schema, &json!("cherry")).is_err());
}
