//! Argument validation: required fields and JSON types, checked before a tool runs.

use serde_json::{Map, Value};
use thiserror::Error;

/// The arguments do not match the tool's parameter schema.
#[derive(Debug, Clone, PartialEq, Error)]
#[error("{}", .problems.join("; "))]
pub struct ValidationError {
    /// One entry per problem, each prefixed with the JSON pointer of the offending value
    /// (empty for the arguments object itself).
    pub problems: Vec<String>,
}

/// Check `args` against a (normalized) parameter schema.
///
/// Covers `type`, `required`, `properties`, `items`, `enum`, `const`, `anyOf`/`oneOf`
/// (some branch must match; for `oneOf` exactly one), `minimum`, `maximum`,
/// `exclusiveMinimum`, `exclusiveMaximum` on numbers, `minLength`/`maxLength` on strings
/// (counted in characters), `allOf`, and `additionalProperties: false`. Anything else in
/// the schema is ignored, notably `pattern` and `format`: this catches what a small local model
/// gets wrong. With the `jsonschema` cargo feature, a value that passes is then checked
/// against the whole schema, `pattern` and `format` included. All problems are reported
/// together so the model can fix them in one retry.
pub fn validate_args(schema: &Value, args: &Value) -> Result<(), ValidationError> {
    validate_args_with_formats(schema, args, true)
}

pub(crate) fn validate_args_with_formats(
    schema: &Value,
    args: &Value,
    validate_formats: bool,
) -> Result<(), ValidationError> {
    #[cfg(not(feature = "jsonschema"))]
    let _ = validate_formats;
    let mut problems = Vec::new();
    check(schema, args, "", &mut problems, Validation::JsonSchema);
    // The full validator decides: the checks above ignore keywords such as `pattern`, so
    // they can misjudge a `oneOf`. Their wording is kept for what both refuse.
    #[cfg(feature = "jsonschema")]
    {
        let mut whole = Vec::new();
        full::check(schema, args, validate_formats, &mut whole);
        if whole.is_empty() {
            problems.clear();
        } else if problems.is_empty() {
            problems = whole;
        }
    }
    if problems.is_empty() {
        Ok(())
    } else {
        Err(ValidationError { problems })
    }
}

/// Check a persisted answer with the workflow schema subset and Rust scalar representations.
pub(crate) fn validate_answer(schema: &Value, value: &Value) -> Result<(), ValidationError> {
    let mut problems = Vec::new();
    check(schema, value, "", &mut problems, Validation::WorkflowAnswer);
    if !problems.is_empty() {
        return Err(ValidationError { problems });
    }
    #[cfg(feature = "jsonschema")]
    full::check(schema, value, false, &mut problems);
    if problems.is_empty() {
        Ok(())
    } else {
        Err(ValidationError { problems })
    }
}

#[derive(Clone, Copy)]
enum Validation {
    JsonSchema,
    WorkflowAnswer,
}

/// The whole of JSON Schema, from the `jsonschema` crate. It is built without its default
/// features, so a `$ref` to a file or a URL is never fetched.
#[cfg(feature = "jsonschema")]
pub(super) mod full {
    use jsonschema::Validator;
    use serde_json::Value;

    /// Enough to fix a call with, without flooding a small context.
    const MAX_PROBLEMS: usize = 8;

    /// The validator for `schema`, or why it is not a schema that can be checked.
    pub(crate) fn compile(schema: &Value) -> Result<Validator, String> {
        compile_with_formats(schema, true)
    }

    fn compile_with_formats(schema: &Value, validate_formats: bool) -> Result<Validator, String> {
        jsonschema::options()
            .should_validate_formats(validate_formats)
            .build(schema)
            .map_err(|error| error.masked().to_string())
    }

    pub(super) fn check(
        schema: &Value,
        value: &Value,
        validate_formats: bool,
        out: &mut Vec<String>,
    ) {
        let validator = match compile_with_formats(schema, validate_formats) {
            Ok(validator) => validator,
            Err(error) => return out.push(format!("the schema cannot be checked: {error}")),
        };
        for error in validator.iter_errors(value).take(MAX_PROBLEMS) {
            // Masked: the message names the rule, not the value, which may be huge.
            let message = crate::tool::cap_chars(&error.masked().to_string(), 200);
            let path = error.instance_path().to_string();
            out.push(if path.is_empty() {
                message
            } else {
                format!("{path}: {message}")
            });
        }
    }
}

fn check(schema: &Value, value: &Value, path: &str, out: &mut Vec<String>, validation: Validation) {
    if schema == &Value::Bool(false) {
        out.push(if path.is_empty() {
            "no value is allowed here".to_owned()
        } else {
            format!("{path}: no value is allowed here")
        });
        return;
    }
    let Some(schema) = schema.as_object() else {
        return; // `true`, `{}` or malformed: accept
    };
    let at = |msg: String| {
        if path.is_empty() {
            msg
        } else {
            format!("{path}: {msg}")
        }
    };

    let integer_format = schema.get("format").and_then(Value::as_str);
    if let Some(types) = schema.get("type")
        && !type_matches(types, value, validation, integer_format)
    {
        let message = if matches!(validation, Validation::WorkflowAnswer)
            && type_matches(types, value, Validation::JsonSchema, integer_format)
        {
            "integer encoding or range is invalid for this Rust type".into()
        } else {
            format!(
                "expected {}, got {}",
                describe_types(types),
                type_name(value)
            )
        };
        out.push(at(message));
        return; // deeper checks would only add noise
    }
    if let Some(options) = schema.get("enum").and_then(Value::as_array)
        && !options.contains(value)
    {
        out.push(at(format!(
            "must be one of {}",
            Value::Array(options.clone())
        )));
    }
    if let Some(expected) = schema.get("const")
        && expected != value
    {
        out.push(at(format!("must equal {expected}")));
    }
    if let Some(all) = schema.get("allOf").and_then(Value::as_array) {
        for sub in all {
            check(sub, value, path, out, validation);
        }
    }
    let matching = |branches: &[Value]| {
        branches
            .iter()
            .filter(|b| {
                let mut scratch = Vec::new();
                check(b, value, path, &mut scratch, validation);
                scratch.is_empty()
            })
            .count()
    };
    if let Some(branches) = schema.get("anyOf").and_then(Value::as_array)
        && matching(branches) == 0
    {
        out.push(at("does not match any allowed shape".to_owned()));
    }
    if let Some(branches) = schema.get("oneOf").and_then(Value::as_array) {
        match matching(branches) {
            1 => {}
            0 => out.push(at("does not match any allowed shape".to_owned())),
            _ => out.push(at("matches more than one of the allowed shapes".to_owned())),
        }
    }
    if let Some(n) = value.as_f64() {
        let bound = |key: &str| schema.get(key).and_then(Value::as_f64);
        if let Some(min) = bound("minimum")
            && n < min
        {
            out.push(at(format!("must be at least {min}")));
        }
        if let Some(max) = bound("maximum")
            && n > max
        {
            out.push(at(format!("must be at most {max}")));
        }
        if let Some(min) = bound("exclusiveMinimum")
            && n <= min
        {
            out.push(at(format!("must be greater than {min}")));
        }
        if let Some(max) = bound("exclusiveMaximum")
            && n >= max
        {
            out.push(at(format!("must be less than {max}")));
        }
    }

    match value {
        Value::Object(map) => check_object(schema, map, path, out, validation),
        Value::Array(items) => {
            if let Some(item_schema) = schema.get("items") {
                for (i, item) in items.iter().enumerate() {
                    check(item_schema, item, &format!("{path}/{i}"), out, validation);
                }
            }
        }
        Value::String(text) => {
            if matches!(validation, Validation::WorkflowAnswer) {
                let valid = match schema.get("format").and_then(Value::as_str) {
                    Some("ip") => text.parse::<std::net::IpAddr>().is_ok(),
                    Some("ipv4") => text.parse::<std::net::Ipv4Addr>().is_ok(),
                    Some("ipv6") => text.parse::<std::net::Ipv6Addr>().is_ok(),
                    _ => true,
                };
                if !valid {
                    out.push(at("invalid IP address".into()));
                }
            }
            let length = u64::try_from(text.chars().count()).unwrap_or(u64::MAX);
            if let Some(min) = schema.get("minLength").and_then(Value::as_u64)
                && length < min
            {
                out.push(at(format!("must be at least {min} characters")));
            }
            if let Some(max) = schema.get("maxLength").and_then(Value::as_u64)
                && length > max
            {
                out.push(at(format!("must be at most {max} characters")));
            }
        }
        _ => {}
    }
}

fn check_object(
    schema: &Map<String, Value>,
    map: &Map<String, Value>,
    path: &str,
    out: &mut Vec<String>,
    validation: Validation,
) {
    let at = |msg: String| {
        if path.is_empty() {
            msg
        } else {
            format!("{path}: {msg}")
        }
    };
    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for name in required.iter().filter_map(Value::as_str) {
            if !map.contains_key(name) {
                out.push(at(format!("missing required field `{name}`")));
            }
        }
    }
    let props = schema.get("properties").and_then(Value::as_object);
    for (name, value) in map {
        match props.and_then(|p| p.get(name)) {
            Some(sub) => check(sub, value, &format!("{path}/{name}"), out, validation),
            None => match schema.get("additionalProperties") {
                Some(Value::Bool(false)) => out.push(at(format!("unknown field `{name}`"))),
                Some(sub @ Value::Object(_)) => {
                    check(sub, value, &format!("{path}/{name}"), out, validation)
                }
                _ => {}
            },
        }
    }
}

fn type_matches(
    types: &Value,
    value: &Value,
    validation: Validation,
    format: Option<&str>,
) -> bool {
    match types {
        Value::String(t) => single_type_matches(t, value, validation, format),
        Value::Array(ts) => ts
            .iter()
            .filter_map(Value::as_str)
            .any(|t| single_type_matches(t, value, validation, format)),
        _ => true,
    }
}

fn single_type_matches(
    kind: &str,
    value: &Value,
    validation: Validation,
    format: Option<&str>,
) -> bool {
    match kind {
        "string" => value.is_string(),
        "boolean" => value.is_boolean(),
        "null" => value.is_null(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "number" => value.is_number(),
        "integer" => match value {
            Value::Number(n) => match (validation, format) {
                (Validation::WorkflowAnswer, Some("int32")) => {
                    n.as_i64().is_some_and(|n| i32::try_from(n).is_ok())
                }
                (Validation::WorkflowAnswer, Some("int64")) => n.as_i64().is_some(),
                (Validation::WorkflowAnswer, Some("int")) => {
                    n.as_i64().is_some_and(|n| isize::try_from(n).is_ok())
                }
                (Validation::WorkflowAnswer, Some("uint32")) => {
                    n.as_u64().is_some_and(|n| u32::try_from(n).is_ok())
                }
                (Validation::WorkflowAnswer, Some("uint64" | "uint128")) => n.as_u64().is_some(),
                (Validation::WorkflowAnswer, Some("uint")) => {
                    n.as_u64().is_some_and(|n| usize::try_from(n).is_ok())
                }
                (Validation::WorkflowAnswer, _) => n.is_i64() || n.is_u64(),
                (Validation::JsonSchema, _) => {
                    n.is_i64() || n.is_u64() || n.as_f64().is_some_and(|f| f.fract() == 0.0)
                }
            },
            _ => false,
        },
        _ => true, // unknown type keyword: do not reject
    }
}

fn describe_types(types: &Value) -> String {
    match types {
        Value::String(t) => t.clone(),
        Value::Array(ts) => ts
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join(" or "),
        _ => "a valid value".to_owned(),
    }
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": ["integer", "null"]},
                "unit": {"type": "string", "enum": ["c", "f"]},
                "tags": {"type": "array", "items": {"type": "string"}},
                "pos": {"type": "object", "properties": {"x": {"type": "number"}},
                        "required": ["x"], "additionalProperties": false},
                "either": {"anyOf": [{"type": "string"}, {"type": "boolean"}]}
            },
            "required": ["city"],
            "additionalProperties": false
        })
    }

    #[test]
    fn validate_table() {
        // (name, args, expected problems; empty = valid)
        let cases: Vec<(&str, Value, Vec<&str>)> = vec![
            ("minimal valid", json!({"city": "Rome"}), vec![]),
            (
                "all fields valid",
                json!({"city": "Rome", "days": 3, "unit": "c", "tags": ["a"],
                       "pos": {"x": 1.5}, "either": true}),
                vec![],
            ),
            ("nullable ok", json!({"city": "Rome", "days": null}), vec![]),
            (
                "integral float is an integer",
                json!({"city": "R", "days": 3.0}),
                vec![],
            ),
            (
                "missing required",
                json!({}),
                vec!["missing required field `city`"],
            ),
            (
                "wrong type",
                json!({"city": 5}),
                vec!["/city: expected string, got integer"],
            ),
            (
                "fractional is not an integer",
                json!({"city": "R", "days": 2.5}),
                vec!["/days: expected integer or null, got number"],
            ),
            (
                "enum",
                json!({"city": "R", "unit": "k"}),
                vec!["/unit: must be one of [\"c\",\"f\"]"],
            ),
            (
                "array item type with index",
                json!({"city": "R", "tags": ["a", 2]}),
                vec!["/tags/1: expected string, got integer"],
            ),
            (
                "nested required",
                json!({"city": "R", "pos": {}}),
                vec!["/pos: missing required field `x`"],
            ),
            (
                "unknown field",
                json!({"city": "R", "bogus": 1}),
                vec!["unknown field `bogus`"],
            ),
            (
                "anyOf mismatch",
                json!({"city": "R", "either": 4}),
                vec!["/either: does not match any allowed shape"],
            ),
            (
                "args not an object",
                json!([1]),
                vec!["expected object, got array"],
            ),
            (
                "all problems at once",
                json!({"days": "x", "bogus": 1}),
                vec![
                    "missing required field `city`",
                    "unknown field `bogus`",
                    "/days: expected integer or null, got string",
                ],
            ),
        ];
        let schema = schema();
        for (name, args, expected) in cases {
            let got = validate_args(&schema, &args);
            match (got, expected.is_empty()) {
                (Ok(()), true) => {}
                (Err(e), false) => assert_eq!(e.problems, expected, "case: {name}"),
                (other, _) => panic!("case {name}: unexpected {other:?}"),
            }
        }
    }

    #[test]
    fn empty_schema_accepts_anything() {
        assert!(validate_args(&json!({}), &json!({"a": [1, "x"]})).is_ok());
    }

    #[test]
    fn string_length_bounds_count_characters() {
        let schema = json!({"type": "object", "properties": {
            "name": {"type": "string", "minLength": 2, "maxLength": 3}}});
        let check = |name: &str| validate_args(&schema, &json!({"name": name}));
        assert!(check("ab").is_ok());
        assert!(check("日本語").is_ok(), "3 characters, 9 bytes");
        assert_eq!(
            check("a").unwrap_err().problems,
            vec!["/name: must be at least 2 characters"]
        );
        assert_eq!(
            check("abcd").unwrap_err().problems,
            vec!["/name: must be at most 3 characters"]
        );
    }

    #[cfg(not(feature = "jsonschema"))]
    #[test]
    fn pattern_is_not_enforced() {
        let schema = json!({"type": "string", "pattern": "^[0-9]+$"});
        assert!(validate_args(&schema, &json!("not digits")).is_ok());
    }

    #[test]
    fn display_joins_problems() {
        let err = validate_args(&schema(), &json!({"days": "x"})).unwrap_err();
        assert_eq!(
            err.to_string(),
            "missing required field `city`; /days: expected integer or null, got string"
        );
    }
}
