//! [`FunctionTool`]: a tool made from an async closure and a typed argument struct.

use std::fmt;
use std::future::Future;
use std::pin::Pin;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::Value;

use super::{
    Approval, Tool, ToolAnnotations, ToolContext, ToolError, ToolOutput, schema_for,
    schema_for_output,
};

type CallFuture = Pin<Box<dyn Future<Output = Result<ToolOutput, ToolError>> + Send>>;
type Handler = Box<dyn Fn(Value, ToolContext) -> CallFuture + Send + Sync>;
type Checker = fn(&Value) -> Result<(), String>;

/// Whether the arguments deserialize into `A`: what a schema cannot state, such as a number
/// out of the field's range or a rule of a custom deserializer.
fn check_type<A: DeserializeOwned>(args: &Value) -> Result<(), String> {
    A::deserialize(args)
        .map(drop)
        .map_err(|error| error.to_string())
}

/// A [`Tool`] built from an async closure, for tools that need no type of their own.
///
/// The parameter schema is derived from the closure's argument type, which should be a
/// struct with named fields (use an empty struct for a tool without arguments). A
/// [`ToolSet`](super::ToolSet) validates every call against that schema, and the arguments
/// are deserialized into the struct before the closure runs.
///
/// The closure receives its own clone of the [`ToolContext`]; usage reported on it still
/// counts toward the run. Arguments the type refuses fail the call like a schema mismatch, so
/// rules written in a deserializer are part of [`check_args`](Tool::check_args). Implement
/// [`Tool`] instead when a tool needs a [`result_cap`](Tool::result_cap).
///
/// ```
/// use schemars::JsonSchema;
/// use serde::Deserialize;
/// use tati::tool::{FunctionTool, ToolContext, ToolOutput, ToolSet};
///
/// #[derive(JsonSchema, Deserialize)]
/// struct AddArgs {
///     a: i64,
///     b: i64,
/// }
///
/// let add = FunctionTool::new(
///     "add",
///     "Add two integers.",
///     |args: AddArgs, _ctx: ToolContext| async move {
///         Ok(ToolOutput::new((args.a + args.b).to_string()))
///     },
/// );
/// let mut tools = ToolSet::new();
/// tools.add(add)?;
/// # Ok::<(), tati::tool::ToolSetError>(())
/// ```
pub struct FunctionTool {
    name: String,
    description: String,
    parameters: Value,
    approval: Approval,
    output_schema: Option<Value>,
    annotations: ToolAnnotations,
    handler: Handler,
    checker: Checker,
}

impl FunctionTool {
    /// A tool called `name` that runs `handler`. The name and description are checked when
    /// the tool is added to a [`ToolSet`](super::ToolSet).
    pub fn new<A, F, Fut>(
        name: impl Into<String>,
        description: impl Into<String>,
        handler: F,
    ) -> Self
    where
        A: JsonSchema + DeserializeOwned,
        F: Fn(A, ToolContext) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<ToolOutput, ToolError>> + Send + 'static,
    {
        let handler: Handler = Box::new(move |args, ctx| {
            // Deserialize before building the future, so `A` need not be `Send`.
            match serde_json::from_value::<A>(args) {
                Ok(args) => Box::pin(handler(args, ctx)),
                Err(error) => Box::pin(std::future::ready(Err(error.into()))),
            }
        });
        Self::from_handler::<A>(name.into(), description.into(), handler)
    }

    /// Keep the validated JSON for a tool whose result needs the original fields.
    pub(crate) fn new_raw<A, F>(name: &str, description: &str, handler: F) -> Self
    where
        A: JsonSchema + DeserializeOwned,
        F: Fn(Value, ToolContext) -> Result<ToolOutput, ToolError> + Send + Sync + 'static,
    {
        Self::from_handler::<A>(
            name.into(),
            description.into(),
            Box::new(move |args, ctx| {
                let result = serde_json::from_value::<A>(args.clone())
                    .map_err(ToolError::from)
                    .and_then(|_| handler(args, ctx));
                Box::pin(std::future::ready(result))
            }),
        )
    }

    fn from_handler<A: JsonSchema + DeserializeOwned>(
        name: String,
        description: String,
        handler: Handler,
    ) -> Self {
        Self {
            name,
            description,
            parameters: schema_for::<A>(),
            approval: Approval::Never,
            output_schema: None,
            annotations: ToolAnnotations::default(),
            handler,
            checker: check_type::<A>,
        }
    }

    pub(crate) fn with_object_parameters(mut self) -> Self {
        if self.parameters.get("type").is_none() {
            self.parameters["type"] = Value::String("object".into());
            if self.parameters.get("additionalProperties").is_none() {
                // A combinator's arms own the field constraints. Closing the root would
                // instead reject fields defined by the arms.
                self.parameters["additionalProperties"] = Value::Object(Default::default());
            }
        }
        self
    }

    /// Set whether a call needs approval first (default [`Approval::Never`]).
    #[must_use]
    pub fn with_approval(mut self, approval: Approval) -> Self {
        self.approval = approval;
        self
    }

    /// Declare the shape of a successful result as the type `T` (see
    /// [`Tool::output_schema`]).
    #[must_use]
    pub fn with_output<T: JsonSchema>(mut self) -> Self {
        self.output_schema = Some(schema_for_output::<T>());
        self
    }

    /// Set what the tool says about its behavior (see [`ToolAnnotations`]).
    #[must_use]
    pub fn with_annotations(mut self, annotations: ToolAnnotations) -> Self {
        self.annotations = annotations;
        self
    }
}

impl fmt::Debug for FunctionTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FunctionTool")
            .field("name", &self.name)
            .field("approval", &self.approval)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl Tool for FunctionTool {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters(&self) -> Value {
        self.parameters.clone()
    }

    fn approval(&self) -> Approval {
        self.approval
    }

    fn output_schema(&self) -> Option<Value> {
        self.output_schema.clone()
    }

    fn annotations(&self) -> ToolAnnotations {
        self.annotations.clone()
    }

    fn check_args(&self, args: &Value) -> Result<(), String> {
        (self.checker)(args)
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        (self.handler)(args, ctx.clone()).await
    }
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;
    use serde_json::json;

    use super::*;
    use crate::message::ToolCall;
    use crate::tool::ToolSet;

    #[derive(JsonSchema, Deserialize)]
    struct AddArgs {
        a: u8,
        b: u8,
    }

    #[derive(JsonSchema, Deserialize)]
    struct NoArgs {}

    fn add() -> FunctionTool {
        FunctionTool::new(
            "add",
            "Add.",
            |args: AddArgs, ctx: ToolContext| async move {
                let sum = u16::from(args.a) + u16::from(args.b);
                Ok(ToolOutput::new(format!("{}:{sum}", ctx.call_id)))
            },
        )
    }

    async fn run(tool: FunctionTool, args: Value) -> ToolOutput {
        let name = tool.name().to_owned();
        let mut set = ToolSet::new();
        set.add(tool).unwrap();
        let ctx = ToolContext::new("c1", Default::default());
        set.execute(&ToolCall::new("c1", name, args), &ctx).await
    }

    #[test]
    fn schema_comes_from_the_argument_type() {
        assert_eq!(add().parameters(), schema_for::<AddArgs>());
        assert_eq!(add().approval(), Approval::Never);
        assert_eq!(
            add().with_approval(Approval::Always).approval(),
            Approval::Always
        );
    }

    #[tokio::test]
    async fn runs_with_typed_arguments_and_the_context() {
        let out = run(add(), json!({"a": 2, "b": 3})).await;
        assert_eq!(out, ToolOutput::new("c1:5"));
    }

    #[tokio::test]
    async fn arguments_are_validated_before_the_closure_runs() {
        let out = run(add(), json!({"a": 2})).await;
        assert_eq!(
            out,
            ToolOutput::error("Error: invalid arguments for `add`: missing required field `b`")
        );
    }

    #[tokio::test]
    async fn a_value_the_type_cannot_hold_is_an_error_output() {
        let out = run(add(), json!({"a": 300, "b": 1})).await;
        assert!(out.is_error, "{out:?}");
    }

    #[tokio::test]
    async fn a_closure_error_reaches_the_model_and_null_arguments_are_empty() {
        let fail = FunctionTool::new("fail", "Fails.", |_: NoArgs, _: ToolContext| async {
            Err(ToolError::msg("disk on fire"))
        });
        let out = run(fail, Value::Null).await;
        assert_eq!(out, ToolOutput::error("Error: disk on fire"));
    }
}
