//! What the code made by `#[tool]` needs: a way to turn a function's return value into a tool
//! result. Not part of the public API.

use super::{ToolError, ToolOutput};

/// A value a tool function may return, as the text the model reads.
pub trait IntoToolOutput {
    fn into_tool_output(self) -> ToolOutput;
}

impl IntoToolOutput for ToolOutput {
    fn into_tool_output(self) -> ToolOutput {
        self
    }
}

impl IntoToolOutput for () {
    fn into_tool_output(self) -> ToolOutput {
        ToolOutput::new("Done.")
    }
}

impl IntoToolOutput for String {
    fn into_tool_output(self) -> ToolOutput {
        ToolOutput::new(self)
    }
}

impl IntoToolOutput for &str {
    fn into_tool_output(self) -> ToolOutput {
        ToolOutput::new(self)
    }
}

impl IntoToolOutput for serde_json::Value {
    fn into_tool_output(self) -> ToolOutput {
        match self {
            serde_json::Value::String(text) => ToolOutput::new(text),
            other => ToolOutput::new(other.to_string()),
        }
    }
}

macro_rules! displayed {
    ($($ty:ty),*) => {$(
        impl IntoToolOutput for $ty {
            fn into_tool_output(self) -> ToolOutput {
                ToolOutput::new(self.to_string())
            }
        }
    )*};
}

displayed!(
    bool, char, i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize, f32, f64
);

/// A tool function's return value, as the result of the tool call.
pub trait IntoToolResult {
    fn into_tool_result(self) -> Result<ToolOutput, ToolError>;
}

impl<T: IntoToolOutput> IntoToolResult for T {
    fn into_tool_result(self) -> Result<ToolOutput, ToolError> {
        Ok(self.into_tool_output())
    }
}

impl<T: IntoToolOutput, E: Into<ToolError>> IntoToolResult for Result<T, E> {
    fn into_tool_result(self) -> Result<ToolOutput, ToolError> {
        self.map(IntoToolOutput::into_tool_output)
            .map_err(Into::into)
    }
}
