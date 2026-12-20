//! # Tati (তাঁতি)
//!
//! Tati is the Bengali word for a weaver. The library weaves **models**,
//! **tools**, **agents** and **workflows** together into intelligent systems.
//!
//! Design goals: lightweight, local-first, modular, developer-friendly.
//! Each layer depends only on the layers below it:
//!
//! ```text
//! workflow  ->  agent  ->  tool  ->  model  ->  message
//! ```

pub mod agent;
pub mod config;
pub mod error;
#[cfg(feature = "eval")]
pub mod eval;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod memory;
pub mod message;
pub mod model;
pub mod offload;
#[cfg(feature = "orchestration")]
pub mod orchestration;
#[cfg(feature = "otel")]
pub mod otel;
pub mod output;
pub mod runtime;
#[cfg(feature = "tools")]
pub mod sandbox;
pub mod session;
#[cfg(feature = "skills")]
pub mod skills;
mod telemetry;
pub mod testing;
pub mod tool;
#[cfg(feature = "tools")]
pub mod vended_tools;
pub mod workflow;

pub use error::{Error, Result};

#[cfg(feature = "macros")]
pub use tati_macros::tool;

/// What `#[tool]` expands to. Not part of the API: it can change in any release.
#[cfg(feature = "macros")]
#[doc(hidden)]
pub mod __private {
    pub use crate::tool::macro_support::{IntoToolOutput, IntoToolResult};
    pub use async_trait::async_trait;
    pub use schemars;
    pub use serde;
    pub use serde_json;
}
