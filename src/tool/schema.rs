//! Parameter schemas: derivation with schemars and the one shared normalization function.

use schemars::JsonSchema;
use serde_json::{Map, Value};

/// Keywords whose value is a map of name to subschema.
const SCHEMA_MAPS: &[&str] = &["properties", "patternProperties"];
/// Keywords whose value is one subschema.
const SCHEMA_VALUES: &[&str] = &[
    "items",
    "additionalProperties",
    "not",
    "contains",
    "propertyNames",
    "if",
    "then",
    "else",
];
/// Keywords whose value is a list of subschemas.
const SCHEMA_LISTS: &[&str] = &["anyOf", "allOf", "oneOf", "prefixItems"];

/// Derive the normalized parameter schema of an argument type.
///
/// `T` is usually a `#[derive(JsonSchema, Deserialize)]` struct, which also deserializes
/// the arguments inside the tool's `call`.
pub fn schema_for<T: JsonSchema>() -> Value {
    let schema = schemars::schema_for!(T);
    // Serializing a schemars schema cannot fail; the fallback keeps the path panic-free.
    let value = serde_json::to_value(&schema).unwrap_or_else(|_| Value::Object(Map::new()));
    normalize_schema(&value)
}

/// Normalize a JSON Schema into the form every model backend accepts.
///
/// - `$schema` is removed.
/// - `$ref`s into `$defs`/`definitions` are inlined and the definition tables removed. A
///   reference that is recursive or cannot be resolved becomes the empty schema `{}`
///   (anything goes), since local servers do not follow references.
/// - Every object schema gets `additionalProperties: false`, unless it already declares a
///   schema for extra properties (a map type).
///
/// Pure, and idempotent: normalizing a normalized schema returns it unchanged. Values under
/// `default`, `enum`, `const` and `examples` are data and are copied verbatim.
pub fn normalize_schema(schema: &Value) -> Value {
    normalize(schema, false)
}

/// Like [`normalize_schema`] for constrained output: an explicit `additionalProperties`
/// (including `true`) is the author's choice and is kept; only an absent one defaults to
/// `false`.
pub(crate) fn normalize_output_schema(schema: &Value) -> Value {
    normalize(schema, true)
}

/// [`schema_for`] with output-schema normalization.
pub(crate) fn schema_for_output<T: JsonSchema>() -> Value {
    let schema = schemars::schema_for!(T);
    let value = serde_json::to_value(&schema).unwrap_or_else(|_| Value::Object(Map::new()));
    normalize_output_schema(&value)
}

fn normalize(schema: &Value, keep_explicit: bool) -> Value {
    let mut defs = Map::new();
    if let Some(root) = schema.as_object() {
        for key in ["definitions", "$defs"] {
            if let Some(table) = root.get(key).and_then(Value::as_object) {
                defs.extend(table.clone());
            }
        }
    }
    let mut walker = Walker {
        defs: &defs,
        stack: Vec::new(),
        nodes: 0,
        keep: keep_explicit,
    };
    let mut out = walker.walk(schema);
    if let Some(obj) = out.as_object_mut() {
        obj.remove("$defs");
        obj.remove("definitions");
        obj.remove("$schema");
    }
    out
}

/// Most schema nodes one normalization visits, and the deepest chain of `$ref`s it follows. A
/// schema from another program can make inlining grow exponentially (each definition naming
/// the next one twice) or nest very deep; past either bound a subschema becomes `{}`.
const MAX_NODES: usize = 20_000;
const MAX_REF_DEPTH: usize = 48;

struct Walker<'a> {
    defs: &'a Map<String, Value>,
    stack: Vec<String>,
    nodes: usize,
    keep: bool,
}

impl Walker<'_> {
    fn walk(&mut self, schema: &Value) -> Value {
        let Some(obj) = schema.as_object() else {
            return schema.clone();
        };
        self.nodes += 1;
        if self.nodes > MAX_NODES || self.stack.len() > MAX_REF_DEPTH {
            return Value::Object(Map::new());
        }

        let mut merged = Map::new();
        let mut pushed = false;
        if let Some(reference) = obj.get("$ref").and_then(Value::as_str) {
            let name = reference
                .strip_prefix("#/$defs/")
                .or_else(|| reference.strip_prefix("#/definitions/"));
            let target = name.and_then(|n| self.defs.get(n).map(|t| (n, t)));
            match target {
                Some((n, t)) if !self.stack.iter().any(|s| s == n) => {
                    self.stack.push(n.to_owned());
                    pushed = true;
                    if let Some(t) = t.as_object() {
                        merged.extend(t.clone());
                    }
                }
                // Recursive or unresolvable: anything goes.
                _ => return Value::Object(Map::new()),
            }
        }
        // Siblings of a `$ref` (a description, say) override the target's keywords.
        for (k, v) in obj {
            if k != "$ref" {
                merged.insert(k.clone(), v.clone());
            }
        }

        let mut out = Map::new();
        for (key, value) in &merged {
            let key = key.as_str();
            let new = if matches!(key, "$schema" | "$defs" | "definitions") {
                continue;
            } else if SCHEMA_MAPS.contains(&key) {
                match value.as_object() {
                    Some(map) => {
                        Value::Object(map.iter().map(|(k, v)| (k.clone(), self.walk(v))).collect())
                    }
                    None => value.clone(),
                }
            } else if SCHEMA_VALUES.contains(&key) {
                self.walk(value)
            } else if SCHEMA_LISTS.contains(&key) {
                match value.as_array() {
                    Some(list) => Value::Array(list.iter().map(|v| self.walk(v)).collect()),
                    None => value.clone(),
                }
            } else {
                value.clone()
            };
            out.insert(key.to_owned(), new);
        }

        let explicit = match out.get("additionalProperties") {
            Some(Value::Object(_)) => true,
            Some(Value::Bool(_)) => self.keep,
            _ => false,
        };
        if is_object_schema(&out) && !explicit {
            out.insert("additionalProperties".into(), Value::Bool(false));
        }
        if self.keep {
            bound_sized_integer(&mut out);
        }
        if pushed {
            self.stack.pop();
        }
        Value::Object(out)
    }
}

/// Add `minimum`/`maximum` to an integer schema whose `format` names a sized integer type
/// (`uint8` .. `uint64`, `int8` .. `int64`), so a constrained decoder cannot run on forever.
/// A bound the author already wrote, an exclusive bound, or schema composition
/// (`allOf`/`anyOf`/`oneOf`/`not`, where the author may bound the value elsewhere) leaves
/// the schema alone.
fn bound_sized_integer(schema: &mut Map<String, Value>) {
    let integer = match schema.get("type") {
        Some(Value::String(t)) => t == "integer",
        Some(Value::Array(ts)) => ts.iter().any(|t| t == "integer"),
        _ => false,
    };
    let Some(format) = schema.get("format").and_then(Value::as_str) else {
        return;
    };
    if !integer
        || ["allOf", "anyOf", "oneOf", "not"]
            .iter()
            .any(|k| schema.contains_key(*k))
    {
        return;
    }
    let (min, max): (Value, Value) = match format {
        "uint8" => (0.into(), u8::MAX.into()),
        "uint16" => (0.into(), u16::MAX.into()),
        "uint32" => (0.into(), u32::MAX.into()),
        "uint64" => (0.into(), u64::MAX.into()),
        "int8" => (i8::MIN.into(), i8::MAX.into()),
        "int16" => (i16::MIN.into(), i16::MAX.into()),
        "int32" => (i32::MIN.into(), i32::MAX.into()),
        "int64" => (i64::MIN.into(), i64::MAX.into()),
        _ => return,
    };
    if !schema.contains_key("minimum") && !schema.contains_key("exclusiveMinimum") {
        schema.insert("minimum".into(), min);
    }
    if !schema.contains_key("maximum") && !schema.contains_key("exclusiveMaximum") {
        schema.insert("maximum".into(), max);
    }
}

fn is_object_schema(schema: &Map<String, Value>) -> bool {
    match schema.get("type") {
        Some(Value::String(t)) => t == "object",
        Some(Value::Array(ts)) => ts.iter().any(|t| t == "object"),
        _ => schema.contains_key("properties"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_exponentially_expanding_schema_is_cut_off_instead_of_filling_memory() {
        // Each definition names the next one twice: 2^40 nodes if inlined in full.
        let mut defs = Map::new();
        for i in 0..40 {
            defs.insert(
                format!("d{i}"),
                json!({"type": "object", "properties": {
                    "a": {"$ref": format!("#/$defs/d{}", i + 1)},
                    "b": {"$ref": format!("#/$defs/d{}", i + 1)}}}),
            );
        }
        defs.insert("d40".into(), json!({"type": "string"}));
        let schema = json!({"$ref": "#/$defs/d0", "$defs": defs});

        let started = std::time::Instant::now();
        let out = normalize_schema(&schema);

        assert!(started.elapsed() < std::time::Duration::from_secs(2));
        assert!(serde_json::to_string(&out).unwrap().len() < 4_000_000);
    }

    #[test]
    fn a_long_chain_of_references_stops_at_the_depth_limit() {
        let mut defs = Map::new();
        for i in 0..200 {
            defs.insert(
                format!("d{i}"),
                json!({"type": "object", "properties": {"n": {"$ref": format!("#/$defs/d{}", i + 1)}}}),
            );
        }
        let schema = json!({"$ref": "#/$defs/d0", "$defs": defs});

        let out = normalize_schema(&schema);

        assert!(serde_json::to_string(&out).unwrap().len() < 100_000);
    }

    use super::*;
    use serde::Deserialize;
    use serde_json::json;

    #[test]
    fn normalize_table() {
        // (name, input, expected)
        let cases: Vec<(&str, Value, Value)> = vec![
            (
                "strips $schema, closes the object",
                json!({"$schema": "http://json-schema.org/draft-07/schema#",
                       "type": "object", "properties": {"a": {"type": "string"}}}),
                json!({"type": "object", "properties": {"a": {"type": "string"}},
                       "additionalProperties": false}),
            ),
            (
                "inlines a $ref and drops $defs",
                json!({"type": "object",
                       "properties": {"p": {"$ref": "#/$defs/Point"}},
                       "$defs": {"Point": {"type": "object",
                                 "properties": {"x": {"type": "integer"}}}}}),
                json!({"type": "object",
                       "properties": {"p": {"type": "object",
                                  "properties": {"x": {"type": "integer"}},
                                  "additionalProperties": false}},
                       "additionalProperties": false}),
            ),
            (
                "draft-07 definitions",
                json!({"type": "object",
                       "properties": {"c": {"$ref": "#/definitions/Color"}},
                       "definitions": {"Color": {"type": "string", "enum": ["red", "blue"]}}}),
                json!({"type": "object",
                       "properties": {"c": {"type": "string", "enum": ["red", "blue"]}},
                       "additionalProperties": false}),
            ),
            (
                "ref siblings override the target",
                json!({"type": "object",
                       "properties": {"c": {"$ref": "#/$defs/S", "description": "mine"}},
                       "$defs": {"S": {"type": "string", "description": "theirs"}}}),
                json!({"type": "object",
                       "properties": {"c": {"type": "string", "description": "mine"}},
                       "additionalProperties": false}),
            ),
            (
                "map types keep their value schema",
                json!({"type": "object", "additionalProperties": {"type": "integer"}}),
                json!({"type": "object", "additionalProperties": {"type": "integer"}}),
            ),
            (
                "additionalProperties true is closed",
                json!({"type": "object", "additionalProperties": true}),
                json!({"type": "object", "additionalProperties": false}),
            ),
            (
                "objects nested in items and anyOf are closed",
                json!({"type": "array",
                       "items": {"anyOf": [{"type": "object", "properties": {}}, {"type": "null"}]}}),
                json!({"type": "array",
                       "items": {"anyOf": [{"type": "object", "properties": {},
                                            "additionalProperties": false},
                                           {"type": "null"}]}}),
            ),
            (
                "recursive ref becomes {}",
                json!({"type": "object",
                       "properties": {"next": {"$ref": "#/$defs/Node"}},
                       "$defs": {"Node": {"type": "object",
                                 "properties": {"next": {"$ref": "#/$defs/Node"}}}}}),
                json!({"type": "object",
                       "properties": {"next": {"type": "object",
                                  "properties": {"next": {}},
                                  "additionalProperties": false}},
                       "additionalProperties": false}),
            ),
            (
                "unresolvable ref becomes {}",
                json!({"type": "object", "properties": {"x": {"$ref": "https://e.com/s"}}}),
                json!({"type": "object", "properties": {"x": {}},
                       "additionalProperties": false}),
            ),
            (
                "enum and default data are not rewritten",
                json!({"type": "object", "properties": {
                    "o": {"type": "object", "default": {"$ref": "x", "type": "object"}}}}),
                json!({"type": "object", "properties": {
                    "o": {"type": "object", "default": {"$ref": "x", "type": "object"},
                          "additionalProperties": false}},
                       "additionalProperties": false}),
            ),
            (
                "a property named $ref is a property",
                json!({"type": "object", "properties": {"$ref": {"type": "string"}}}),
                json!({"type": "object", "properties": {"$ref": {"type": "string"}},
                       "additionalProperties": false}),
            ),
        ];
        for (name, input, expected) in cases {
            let got = normalize_schema(&input);
            assert_eq!(got, expected, "case: {name}");
            assert_eq!(normalize_schema(&got), got, "idempotent: {name}");
        }
    }

    #[test]
    fn normalize_leaves_the_input_untouched() {
        let input = json!({"$schema": "x", "type": "object"});
        let _ = normalize_schema(&input);
        assert_eq!(input, json!({"$schema": "x", "type": "object"}));
    }

    #[derive(JsonSchema, Deserialize)]
    #[expect(dead_code, reason = "fields exist to shape the derived schema")]
    struct Inner {
        unit: Unit,
    }

    #[derive(JsonSchema, Deserialize)]
    enum Unit {
        C,
        F,
    }

    #[derive(JsonSchema, Deserialize)]
    #[expect(dead_code, reason = "fields exist to shape the derived schema")]
    struct Weather {
        /// City name.
        city: String,
        days: Option<u32>,
        inner: Inner,
    }

    #[test]
    fn schema_for_derives_a_normalized_schema() {
        let schema = schema_for::<Weather>();
        assert_eq!(schema["type"], "object");
        assert_eq!(schema["additionalProperties"], false);
        assert!(schema.get("$schema").is_none());
        assert!(schema.get("$defs").is_none());
        assert_eq!(schema["properties"]["city"]["description"], "City name.");
        // The struct field was inlined, not referenced, and is closed too.
        assert_eq!(schema["properties"]["inner"]["type"], "object");
        assert_eq!(schema["properties"]["inner"]["additionalProperties"], false);
        assert_eq!(
            schema["properties"]["inner"]["properties"]["unit"]["enum"],
            json!(["C", "F"])
        );
        let required = schema["required"].as_array().cloned().unwrap_or_default();
        assert!(required.contains(&json!("city")));
        assert!(!required.contains(&json!("days")));
        assert!(!schema.to_string().contains("$ref"));
    }
}
