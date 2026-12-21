//! Build-time check that a step schema only uses what the validator enforces.

use serde_json::Value;

use crate::tool::{ValidationError, validate_args_with_formats};

/// Check workflow edge data with format treated as an annotation.
pub(super) fn validate_edge(schema: &Value, value: &Value) -> Result<(), ValidationError> {
    validate_args_with_formats(schema, value, false)
}

/// Keywords the local validator does not enforce. A schema using one would silently let
/// bad data through, so it is rejected instead.
const UNENFORCED: [&str; 18] = [
    "$ref",
    "$dynamicRef",
    "pattern",
    "patternProperties",
    "not",
    "if",
    "then",
    "else",
    "contains",
    "minItems",
    "maxItems",
    "uniqueItems",
    "minProperties",
    "maxProperties",
    "multipleOf",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
];

/// Keys whose value is a map of name to sub-schema (the names are data).
const SCHEMA_MAPS: [&str; 3] = ["properties", "$defs", "definitions"];
/// Keys whose value is a single sub-schema.
const SCHEMA_SINGLE: [&str; 2] = ["items", "additionalProperties"];
/// Keys whose value is a list of sub-schemas.
const SCHEMA_LISTS: [&str; 4] = ["anyOf", "oneOf", "allOf", "prefixItems"];

/// `Ok` when `schema` is a boolean or an object using only enforced keywords.
pub(super) fn check_enforceable(schema: &Value) -> Result<(), String> {
    match schema {
        Value::Bool(_) => Ok(()),
        Value::Object(map) => {
            if let Some(keyword) = UNENFORCED.iter().find(|k| map.contains_key(**k)) {
                return Err(format!("`{keyword}` is not enforced"));
            }
            for key in SCHEMA_MAPS {
                if let Some(subs) = map.get(key).and_then(Value::as_object) {
                    subs.values().try_for_each(check_enforceable)?;
                }
            }
            for key in SCHEMA_SINGLE {
                if let Some(sub) = map.get(key) {
                    check_enforceable(sub)?;
                }
            }
            for key in SCHEMA_LISTS {
                if let Some(subs) = map.get(key).and_then(Value::as_array) {
                    subs.iter().try_for_each(check_enforceable)?;
                }
            }
            Ok(())
        }
        _ => Err("a schema must be an object or a boolean".into()),
    }
}
