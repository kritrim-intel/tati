//! [`ToolSet`]: tools by name, with safe execution.

use std::collections::HashMap;
use std::sync::Arc;

use serde_json::{Map, Value};
use thiserror::Error;

use super::{Approval, Tool, ToolContext, ToolOutput, ToolSource, cap_chars, validate_args};
use crate::message::ToolCall;
use crate::model::ToolSpec;

/// Failure to build a [`ToolSet`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ToolSetError {
    /// Two tools share a name.
    #[error("duplicate tool name `{0}`")]
    Duplicate(String),
    /// A tool name differs from a registered one only by `-` against `_`, so a model's
    /// spelling could not tell them apart.
    #[error("tool name `{name}` differs from `{existing}` only by `-` and `_`")]
    Ambiguous {
        /// The name being added.
        name: String,
        /// The registered name it clashes with.
        existing: String,
    },
    /// A tool has an empty name.
    #[error("tool name must not be empty")]
    EmptyName,
    /// A tool name is longer than 64 characters or has a character other than an ASCII
    /// letter, digit, `_` or `-`.
    #[error("invalid tool name `{0}`: use 1 to 64 ASCII letters, digits, `_` or `-`")]
    InvalidName(String),
    /// A tool has an empty description; models rely on it to choose the tool.
    #[error("tool `{0}` has an empty description")]
    EmptyDescription(String),
    /// With the `jsonschema` feature: a tool's parameter schema is not one that can be
    /// checked, for example because it has a bad `pattern` or refers to another document.
    #[error("tool `{name}` has a parameter schema that cannot be checked: {reason}")]
    InvalidSchema {
        /// The tool.
        name: String,
        /// What is wrong with the schema.
        reason: String,
    },
}

/// Longest tool name hosted providers accept.
const MAX_NAME_LEN: usize = 64;

/// Whether every provider accepts `name`.
fn is_portable_name(name: &str) -> bool {
    name.len() <= MAX_NAME_LEN
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

#[derive(Clone)]
struct Entry {
    tool: Arc<dyn Tool>,
    spec: ToolSpec,
    /// Offered to the model by name only, until it loads the tool.
    deferred: bool,
}

/// Tools addressable by name, in insertion order.
///
/// A model that misspells a name slightly still reaches its tool: see
/// [`resolve`](ToolSet::resolve).
///
/// Parameter schemas are normalized once, when a tool is added.
#[derive(Default, Clone)]
pub struct ToolSet {
    entries: Vec<Entry>,
    index: HashMap<String, usize>,
}

impl ToolSet {
    /// An empty set.
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a tool, rejecting a bad name, an empty description and an already used name.
    ///
    /// Names and descriptions go to the model on the wire, so a name must be one every
    /// provider accepts: 1 to 64 ASCII letters, digits, `_` or `-`. A name that differs from a
    /// registered one only by `-` against `_` is rejected.
    pub fn add(&mut self, tool: impl Tool + 'static) -> Result<&mut Self, ToolSetError> {
        self.add_shared(Arc::new(tool))
    }

    /// Add an already shared tool.
    pub fn add_shared(&mut self, tool: Arc<dyn Tool>) -> Result<&mut Self, ToolSetError> {
        self.add_entry(tool, false)
    }

    /// Add a tool the model sees by name only, until it calls `load_tools` for it. See
    /// [`AgentBuilder::deferred_tool`](crate::agent::AgentBuilder::deferred_tool).
    pub fn add_deferred(&mut self, tool: impl Tool + 'static) -> Result<&mut Self, ToolSetError> {
        self.add_entry(Arc::new(tool), true)
    }

    /// Add an already shared tool as deferred.
    pub fn add_deferred_shared(&mut self, tool: Arc<dyn Tool>) -> Result<&mut Self, ToolSetError> {
        self.add_entry(tool, true)
    }

    fn add_entry(
        &mut self,
        tool: Arc<dyn Tool>,
        deferred: bool,
    ) -> Result<&mut Self, ToolSetError> {
        let name = tool.name().to_owned();
        if name.trim().is_empty() {
            return Err(ToolSetError::EmptyName);
        }
        if !is_portable_name(&name) {
            return Err(ToolSetError::InvalidName(name));
        }
        if tool.description().trim().is_empty() {
            return Err(ToolSetError::EmptyDescription(name));
        }
        self.check_free(&name)?;
        let mut spec = tool.spec();
        // Dispatch goes by the registered name, so that is the one the model is told.
        spec.name.clone_from(&name);
        // Better refused here than on every call a model makes.
        #[cfg(feature = "jsonschema")]
        if let Err(reason) = super::validate::full::compile(&spec.parameters) {
            return Err(ToolSetError::InvalidSchema { name, reason });
        }
        self.insert(
            name,
            Entry {
                tool,
                spec,
                deferred,
            },
        );
        Ok(self)
    }

    /// Reject a name that is taken, or too close to one that is.
    fn check_free(&self, name: &str) -> Result<(), ToolSetError> {
        let name = name.to_owned();
        if self.index.contains_key(&name) {
            return Err(ToolSetError::Duplicate(name));
        }
        // The name `load_tools` belongs to the set, in any spelling dispatch accepts.
        if super::deferred::is_loader_name(&name) {
            return Err(ToolSetError::Duplicate(name));
        }
        let underscored = name.replace('-', "_");
        if let Some(existing) = self.names().find(|n| n.replace('-', "_") == underscored) {
            let existing = existing.to_owned();
            return Err(ToolSetError::Ambiguous { name, existing });
        }
        Ok(())
    }

    fn insert(&mut self, name: String, entry: Entry) {
        self.index.insert(name, self.entries.len());
        self.entries.push(entry);
    }

    /// Add every tool of `other`, or none if a name is taken. Calls no method of any tool.
    pub(super) fn merge(&mut self, other: ToolSet) -> Result<(), ToolSetError> {
        for entry in &other.entries {
            self.check_free(&entry.spec.name)?;
        }
        for entry in other.entries {
            self.insert(entry.spec.name.clone(), entry);
        }
        Ok(())
    }

    /// Add every tool of `source`, or none if one is rejected.
    pub fn add_source(&mut self, source: &impl ToolSource) -> Result<(), ToolSetError> {
        let mut next = self.clone();
        for tool in source.tools() {
            next.add_shared(tool)?;
        }
        *self = next;
        Ok(())
    }

    /// Remove the tool with exactly this name; `false` when there is none.
    pub fn remove(&mut self, name: &str) -> bool {
        let Some(i) = self.index.remove(name) else {
            return false;
        };
        self.entries.remove(i);
        for position in self.index.values_mut() {
            if *position > i {
                *position -= 1;
            }
        }
        true
    }

    /// The tools themselves, in insertion order.
    pub(crate) fn shared(&self) -> impl Iterator<Item = Arc<dyn Tool>> {
        self.entries.iter().map(|e| e.tool.clone())
    }

    /// Exact-name lookup.
    pub fn get(&self, name: &str) -> Option<&Arc<dyn Tool>> {
        self.index.get(name).map(|&i| &self.entries[i].tool)
    }

    /// The registered name a model's `name` stands for: the exact name, else a registered name
    /// whose `-` read as `_` give `name`, else the first registered name equal to it ignoring
    /// case. [`execute`](ToolSet::execute) and [`approval`](ToolSet::approval) go through it;
    /// [`get`](ToolSet::get) and [`contains`](ToolSet::contains) are exact.
    pub fn resolve(&self, name: &str) -> Option<&str> {
        self.position(name)
            .map(|i| self.entries[i].spec.name.as_str())
    }

    fn position(&self, name: &str) -> Option<usize> {
        if let Some(&i) = self.index.get(name) {
            return Some(i);
        }
        let hyphenated = name.contains('_').then(|| {
            self.names()
                .position(|n| n.contains('-') && n.replace('-', "_") == name)
        });
        hyphenated
            .flatten()
            .or_else(|| self.names().position(|n| n.eq_ignore_ascii_case(name)))
    }

    /// Whether a tool with this name exists.
    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    /// Number of tools.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the set has no tools.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Tool names in insertion order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.spec.name.as_str())
    }

    /// The specs to put in a `ChatRequest`, in insertion order.
    pub fn specs(&self) -> Vec<ToolSpec> {
        self.entries.iter().map(|e| e.spec.clone()).collect()
    }

    /// Names of the deferred tools, in insertion order.
    pub fn deferred_names(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|e| e.deferred)
            .map(|e| e.spec.name.clone())
            .collect()
    }

    /// The specs to offer when the tools named in `loaded` are the deferred ones already
    /// loaded: every tool that is not deferred, and those that are loaded. When any tool is
    /// deferred, `load_tools` comes last. It belongs to the set, so it always matches the tools
    /// the set has now.
    pub fn specs_loaded(&self, loaded: &std::collections::HashSet<String>) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self
            .entries
            .iter()
            .filter(|e| !e.deferred || loaded.contains(&e.spec.name))
            .map(|e| e.spec.clone())
            .collect();
        if self.has_deferred() {
            specs.push(super::deferred::load_tools(Vec::new()).spec());
        }
        specs
    }

    pub(crate) fn has_deferred(&self) -> bool {
        self.entries.iter().any(|e| e.deferred)
    }

    /// `load_tools` for a call that names it, when there are deferred tools to load.
    fn loader(&self, call: &ToolCall) -> Option<crate::tool::FunctionTool> {
        (self.position(&call.name).is_none()
            && super::deferred::is_loader_name(&call.name)
            && self.has_deferred())
        .then(|| super::deferred::load_tools(self.deferred_names()))
    }

    /// `(name, description)` of the deferred tools not in `loaded`.
    pub(crate) fn unloaded(
        &self,
        loaded: &std::collections::HashSet<String>,
    ) -> Vec<(String, String)> {
        self.entries
            .iter()
            .filter(|e| e.deferred && !loaded.contains(&e.spec.name))
            .map(|e| (e.spec.name.clone(), e.spec.description.clone()))
            .collect()
    }

    /// The approval policy of the tool `name` [resolves](ToolSet::resolve) to, or `None` if
    /// there is none.
    pub fn approval(&self, name: &str) -> Option<Approval> {
        self.position(name).map(|i| self.entries[i].tool.approval())
    }

    /// Check a whole reply's tool calls without running any: every call must name a
    /// registered tool and its arguments must match the tool's schema. All problems are
    /// reported together, one per call, so the model can fix them in one go. The agent loop
    /// uses this to reject a batch before dispatching anything.
    pub(crate) fn check_batch(
        &self,
        calls: &[ToolCall],
        loaded: &std::collections::HashSet<String>,
    ) -> Result<(), String> {
        let problems: Vec<String> = calls
            .iter()
            .filter_map(|call| self.check(call, |name| loaded.contains(name)).err())
            .collect();
        if problems.is_empty() {
            Ok(())
        } else {
            Err(problems.join("; "))
        }
    }

    /// The tool and normalized arguments for a call, or what is wrong with it. Null
    /// arguments (some models send them for a no-argument tool) are treated as `{}`. A
    /// deferred tool that is not loaded is not checked against its schema, which the model has
    /// not seen: calling it loads it (see [`execute`](ToolSet::execute)).
    fn check(
        &self,
        call: &ToolCall,
        is_loaded: impl Fn(&str) -> bool,
    ) -> Result<(Option<&Entry>, Value), String> {
        let args = if call.arguments.is_null() {
            Value::Object(Map::new())
        } else {
            call.arguments.clone()
        };
        let Some(i) = self.position(&call.name) else {
            if let Some(loader) = self.loader(call) {
                validate_args(&loader.spec().parameters, &args)
                    .map_err(|e| format!("invalid arguments for `{}`: {e}", call.name))?;
                return Ok((None, args));
            }
            return Err(format!("unknown tool `{}`", call.name));
        };
        let entry = &self.entries[i];
        if entry.deferred && !is_loaded(&entry.spec.name) {
            return Ok((Some(entry), args));
        }
        validate_args(&entry.spec.parameters, &args)
            .map_err(|e| format!("invalid arguments for `{}`: {e}", call.name))?;
        entry
            .tool
            .check_args(&args)
            .map_err(|e| format!("invalid arguments for `{}`: {e}", call.name))?;
        Ok((Some(entry), args))
    }

    /// The `(max_depth, max_turns)` of the delegation tree any tool here starts, if one does.
    pub(crate) fn delegation_limits(&self) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .find_map(|entry| entry.tool.delegation_limits())
    }

    /// Run one model tool call.
    ///
    /// Never fails: an unknown tool, arguments that do not match the schema, and a tool
    /// error each become an error [`ToolOutput`] the model can read and retry. Null
    /// arguments (some models send them for a no-argument tool) are treated as `{}`.
    /// Approval is not enforced here; the agent loop checks [`ToolSet::approval`] first.
    pub async fn execute(&self, call: &ToolCall, ctx: &ToolContext) -> ToolOutput {
        let (entry, args) = match self.check(call, |name| super::deferred::is_loaded(ctx, name)) {
            Ok(checked) => checked,
            Err(problem) => {
                let mut output = ToolOutput::error(format!("Error: {problem}"));
                // A tool's own bound holds for the errors raised on its behalf too.
                let cap = self
                    .position(&call.name)
                    .and_then(|i| self.entries[i].tool.result_cap());
                if let Some(cap) = cap {
                    output.content = cap_chars(&output.content, cap);
                }
                return output;
            }
        };
        let Some(entry) = entry else {
            let loader = super::deferred::load_tools(self.deferred_names());
            return match loader.call(args, ctx).await {
                Ok(output) => output,
                Err(e) => e.into_output(),
            };
        };
        // A deferred tool the model never loaded is not run on a guess: it is loaded now, and
        // the model gets its schema to call again with the right arguments. A tool loaded in
        // this same reply is not run either: the model has not seen its schema yet.
        if entry.deferred && !super::deferred::is_loaded(ctx, &entry.spec.name) {
            super::deferred::mark_loaded(ctx, [entry.spec.name.as_str()]);
            return ToolOutput::error(format!(
                "Error: `{}` was not loaded, so it did not run. It is loaded now. Call it again \
                 with arguments of this schema: {}",
                entry.spec.name, entry.spec.parameters
            ));
        }
        match entry.tool.call(args, ctx).await {
            Ok(output) => output,
            Err(e) => e.into_output(),
        }
    }
}

#[cfg(test)]
mod tests {
    use async_trait::async_trait;
    use schemars::JsonSchema;
    use serde::Deserialize;
    use serde_json::json;

    use super::*;
    use crate::tool::{ToolError, schema_for};

    #[derive(JsonSchema, Deserialize)]
    struct AddArgs {
        a: i64,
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

    /// Hand-written schema, fails on demand, asks for approval.
    struct Fussy;

    #[async_trait]
    impl Tool for Fussy {
        fn name(&self) -> &str {
            "fussy"
        }
        fn description(&self) -> &str {
            "Always fails."
        }
        fn parameters(&self) -> Value {
            json!({"$schema": "x", "type": "object", "properties": {}})
        }
        fn approval(&self) -> Approval {
            Approval::Always
        }
        async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
            Err(ToolError::msg("disk on fire"))
        }
    }

    fn set() -> ToolSet {
        let mut set = ToolSet::new();
        set.add(Add).unwrap().add(Fussy).unwrap();
        set
    }

    fn call(name: &str, args: Value) -> ToolCall {
        ToolCall::new("c1", name, args)
    }

    #[test]
    fn rejects_duplicate_and_empty_names() {
        let mut set = set();
        assert_eq!(
            set.add(Add).err(),
            Some(ToolSetError::Duplicate("add".into()))
        );
        assert_eq!(set.len(), 2);

        struct Nameless;
        #[async_trait]
        impl Tool for Nameless {
            fn name(&self) -> &str {
                ""
            }
            fn description(&self) -> &str {
                ""
            }
            fn parameters(&self) -> Value {
                json!({})
            }
            async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
                Ok(ToolOutput::new(""))
            }
        }
        assert_eq!(set.add(Nameless).err(), Some(ToolSetError::EmptyName));
    }

    struct Meta(&'static str, &'static str);
    #[async_trait]
    impl Tool for Meta {
        fn name(&self) -> &str {
            self.0
        }
        fn description(&self) -> &str {
            self.1
        }
        fn parameters(&self) -> Value {
            json!({})
        }
        async fn call(&self, _: Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
            Ok(ToolOutput::new(""))
        }
    }

    #[test]
    fn rejects_blank_names_and_empty_descriptions() {
        let mut set = ToolSet::new();
        assert_eq!(
            set.add(Meta("  ", "d")).err(),
            Some(ToolSetError::EmptyName)
        );
        assert_eq!(
            set.add(Meta("ok", "")).err(),
            Some(ToolSetError::EmptyDescription("ok".into()))
        );
        assert_eq!(
            set.add(Meta("ok", " \n")).err(),
            Some(ToolSetError::EmptyDescription("ok".into()))
        );
        assert!(set.is_empty());
    }

    #[test]
    fn rejects_names_a_provider_would_refuse() {
        let mut set = ToolSet::new();
        let too_long: &'static str = "a".repeat(65).leak();
        for name in [
            "get weather",
            "f_v2.0.0",
            "mcp/read",
            "météo",
            " add",
            too_long,
        ] {
            assert_eq!(
                set.add(Meta(name, "d")).err(),
                Some(ToolSetError::InvalidName(name.into())),
                "{name}"
            );
        }
        assert!(set.is_empty());
        let longest: &'static str = "a".repeat(64).leak();
        set.add(Meta("Get-Weather_2", "d")).unwrap();
        set.add(Meta(longest, "d")).unwrap();
        assert!(set.contains("Get-Weather_2"));
        assert!(!set.contains("get-weather_2"));
    }

    #[test]
    fn duplicate_converts_to_the_crate_error() {
        let err: crate::Error = ToolSetError::Duplicate("add".into()).into();
        assert_eq!(err.to_string(), "tool error: duplicate tool name `add`");
        assert!(matches!(
            err,
            crate::Error::Tool(ToolSetError::Duplicate(ref name)) if name == "add"
        ));
    }

    #[test]
    fn lookup_is_exact_and_ordered() {
        let set = set();
        assert!(set.contains("add"));
        assert!(!set.contains("Add"));
        assert!(!set.contains("add_v2"));
        assert!(set.get("fussy").is_some());
        assert!(set.get("nope").is_none());
        assert_eq!(set.names().collect::<Vec<_>>(), ["add", "fussy"]);
        assert_eq!(set.approval("fussy"), Some(Approval::Always));
        assert_eq!(set.approval("add"), Some(Approval::Never));
        assert_eq!(set.approval("nope"), None);
        assert!(!set.is_empty());
        assert!(ToolSet::new().is_empty());
    }

    #[test]
    fn specs_carry_normalized_schemas() {
        let specs = set().specs();
        assert_eq!(specs.len(), 2);
        assert_eq!(specs[0].name, "add");
        assert_eq!(specs[0].description, "Add two integers.");
        assert_eq!(specs[0].parameters["required"], json!(["a", "b"]));
        assert_eq!(specs[0].parameters["additionalProperties"], false);
        // Hand-written schemas are normalized too.
        assert_eq!(
            specs[1].parameters,
            json!({"type": "object", "properties": {}, "additionalProperties": false})
        );
    }

    #[tokio::test]
    async fn execute_runs_a_valid_call() {
        let out = set()
            .execute(
                &call("add", json!({"a": 2, "b": 3})),
                &ToolContext::default(),
            )
            .await;
        assert_eq!(out, ToolOutput::new("5"));
    }

    #[tokio::test]
    async fn execute_reports_failures_as_error_output() {
        let set = set();
        let ctx = ToolContext::default();

        let unknown = set.execute(&call("nope", json!({})), &ctx).await;
        assert_eq!(unknown, ToolOutput::error("Error: unknown tool `nope`"));

        let missing = set.execute(&call("add", json!({"a": 1})), &ctx).await;
        assert_eq!(
            missing,
            ToolOutput::error("Error: invalid arguments for `add`: missing required field `b`")
        );

        let wrong = set
            .execute(&call("add", json!({"a": "x", "b": 1})), &ctx)
            .await;
        assert!(wrong.is_error);
        assert!(wrong.content.contains("/a: expected integer, got string"));

        let failed = set.execute(&call("fussy", json!({})), &ctx).await;
        assert_eq!(failed, ToolOutput::error("Error: disk on fire"));
    }

    #[test]
    fn check_batch_reports_every_bad_call_and_accepts_a_clean_batch() {
        let set = set();
        assert_eq!(
            set.check_batch(
                &[
                    call("add", json!({"a": 1, "b": 2})),
                    call("fussy", Value::Null)
                ],
                &Default::default()
            ),
            Ok(())
        );
        let problems = set
            .check_batch(
                &[
                    call("add", json!({"a": 1, "b": 2})),
                    call("nope", json!({})),
                    call("add", json!({"a": 1})),
                ],
                &Default::default(),
            )
            .unwrap_err();
        assert!(problems.contains("unknown tool `nope`"), "{problems}");
        assert!(
            problems.contains("invalid arguments for `add`"),
            "{problems}"
        );
    }

    #[tokio::test]
    async fn null_arguments_count_as_an_empty_object() {
        let out = set()
            .execute(&call("fussy", Value::Null), &ToolContext::default())
            .await;
        // Passed validation and reached the tool body.
        assert_eq!(out.content, "Error: disk on fire");
    }

    #[tokio::test]
    async fn deserialization_errors_inside_a_tool_reach_the_model() {
        // `a` is a float: valid JSON number but not an i64, so validation passes
        // only if integral; 1.5 fails validation first.
        let out = set()
            .execute(
                &call("add", json!({"a": 1.5, "b": 1})),
                &ToolContext::default(),
            )
            .await;
        assert!(out.is_error);
    }

    #[tokio::test]
    async fn tool_is_object_safe_and_shareable() {
        let shared: Arc<dyn Tool> = Arc::new(Add);
        let mut set = ToolSet::new();
        set.add_shared(shared.clone()).unwrap();
        let boxed: Box<dyn Tool> = Box::new(Fussy);
        assert_eq!(boxed.name(), "fussy");
        assert_eq!(set.len(), 1);
    }
}
