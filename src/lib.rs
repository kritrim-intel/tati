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
pub mod error;
#[cfg(feature = "mcp")]
pub mod mcp;
pub mod memory;
pub mod message;
pub mod model;
pub mod output;
pub mod runtime;
#[cfg(feature = "tools")]
pub mod sandbox;
pub mod session;
pub mod testing;
pub mod tool;
#[cfg(feature = "tools")]
pub mod vended_tools;
pub mod workflow;

pub use error::{Error, Result};
