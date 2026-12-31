//! Declarative agent configuration: a JSON document over the existing builders.
//!
//! The file describes the agent's name, instructions, model connection, the names of the tools it
//! may use, the iteration cap and token limits. It never holds a secret. Tools and, optionally, the
//! chat model are supplied by code, so the file only selects among components the program owns.
//!
//! Precedence for each setting, highest first:
//!
//! 1. Environment variables `TATI_MODEL`, `TATI_BASE_URL` and `TATI_MAX_ITERATIONS`. An empty
//!    variable counts as unset. A value from the environment is checked in place of the document's
//!    value, so an invalid document value that the environment overrides does not fail the build.
//! 2. The configuration document.
//! 3. The defaults documented on each field.
//!
//! The API key is read only from the environment variable that `model.api_key_env` names. A key
//! written in the document is rejected, even when the key is repeated or the model object is
//! duplicated.
//!
//! ```json
//! {
//!   "name": "support",
//!   "instructions": "Answer order questions with the lookup tool.",
//!   "model": { "provider": "ollama", "name": "qwen3.5:4b", "context_size": 8192 },
//!   "tools": ["lookup_order"],
//!   "max_iterations": 8,
//!   "limits": { "total_tokens": 20000 }
//! }
//! ```

use std::{path::Path, sync::Arc, time::Duration};

use serde::Deserialize;

use crate::agent::{Agent, AgentBuildError};
use crate::error::ModelError;
use crate::model::{
    ChatModel, ConfiguredClient, LlamaServerClient, OllamaClient, OpenAiCompatClient,
};
use crate::runtime::RunLimits;
use crate::tool::Tool;

/// Environment variable that overrides `model.name`.
pub const ENV_MODEL: &str = "TATI_MODEL";
/// Environment variable that overrides `model.base_url`.
pub const ENV_BASE_URL: &str = "TATI_BASE_URL";
/// Environment variable that overrides `max_iterations`.
pub const ENV_MAX_ITERATIONS: &str = "TATI_MAX_ITERATIONS";

/// Source of environment values. Use [`ProcessEnv`] in programs; tests pass a closure.
pub trait Environment {
    /// The value of `name`, if set.
    fn var(&self, name: &str) -> Option<String>;
}

impl<F: Fn(&str) -> Option<String>> Environment for F {
    fn var(&self, name: &str) -> Option<String> {
        self(name)
    }
}

/// The process environment.
#[derive(Debug, Clone, Copy, Default)]
pub struct ProcessEnv;

impl Environment for ProcessEnv {
    fn var(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }
}

/// Why a configuration could not be read or turned into an agent.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// The document is not valid JSON for this schema, including unknown and duplicate fields.
    #[error("invalid configuration: {0}")]
    Parse(#[from] serde_json::Error),
    /// The file could not be read.
    #[error("cannot read configuration: {0}")]
    Read(#[from] std::io::Error),
    /// The document contains a secret. Name an environment variable with `model.api_key_env`.
    #[error(
        "the configuration must not contain `model.api_key`; set it in the environment and name the variable in `model.api_key_env`"
    )]
    SecretInDocument,
    /// A setting has a value the schema does not allow.
    #[error("invalid {field}: {reason}")]
    Invalid {
        /// The setting, by its JSON path or environment variable name.
        field: &'static str,
        /// Why the value is rejected.
        reason: String,
    },
    /// `tools` names a tool the program did not supply.
    #[error("unknown tool `{0}`")]
    UnknownTool(String),
    /// `tools` names the same tool twice.
    #[error("tool `{0}` is listed more than once")]
    DuplicateTool(String),
    /// The model client could not be built.
    #[error(transparent)]
    Model(#[from] ModelError),
    /// The agent could not be built.
    #[error(transparent)]
    Agent(#[from] AgentBuildError),
}

/// The configuration document. Parse it with [`AgentConfig::from_json`] or [`AgentConfig::load`].
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AgentConfig {
    /// Agent name. Default `"agent"`.
    #[serde(default = "default_name")]
    pub name: String,
    /// System instructions. Required; must not be empty.
    pub instructions: String,
    /// Model connection.
    pub model: ModelConfig,
    /// Names of the tools the program supplies that the agent may use. Default none.
    #[serde(default)]
    pub tools: Vec<String>,
    /// Most model calls in one run. `TATI_MAX_ITERATIONS` overrides it. Default: the agent's own
    /// default when omitted.
    #[serde(default)]
    pub max_iterations: Option<usize>,
    /// Token caps for one run. Default: no caps.
    #[serde(default)]
    pub limits: LimitsConfig,
}

fn default_name() -> String {
    "agent".to_owned()
}

/// Which model connection to build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Provider {
    /// Ollama's own API at its default address. Needs `context_size`; `base_url` may override
    /// the address, which takes no `/v1`.
    Ollama,
    /// `llama-server` at its default address. `base_url` may override it.
    LlamaServer,
    /// Any OpenAI-compatible endpoint. `base_url` is required, from the document or the environment.
    #[serde(rename = "openai_compatible")]
    OpenAiCompatible,
}

/// The model connection section.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelConfig {
    /// Connection kind.
    pub provider: Provider,
    /// Model name sent to the server. `TATI_MODEL` overrides it.
    pub name: String,
    /// Endpoint address, for example `http://localhost:11434`. `TATI_BASE_URL` overrides it.
    #[serde(default)]
    pub base_url: Option<String>,
    /// Name of the environment variable that holds the API key. The key itself is never in the
    /// document. An unset or empty variable means no key.
    #[serde(default)]
    pub api_key_env: Option<String>,
    /// Time limit for one call, in seconds. Default: the client's own default.
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// The window in tokens Ollama loads the model with. Required for provider `ollama` and
    /// refused for the others, whose servers set it themselves.
    #[serde(default)]
    pub context_size: Option<u32>,
    /// Present only to reject a secret written in the document; never read.
    #[serde(default, rename = "api_key")]
    api_key: Option<serde::de::IgnoredAny>,
}

/// Token caps for one run, as in [`RunLimits`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimitsConfig {
    /// Most completion tokens.
    #[serde(default)]
    pub output_tokens: Option<u64>,
    /// Most prompt plus completion tokens.
    #[serde(default)]
    pub total_tokens: Option<u64>,
}

/// The settings after the environment has been applied, checked and resolved.
struct Resolved {
    model_name: String,
    base_url: Option<String>,
    max_iterations: Option<usize>,
}

impl AgentConfig {
    /// Parse and check a configuration document. The environment-overridable values are checked
    /// when the agent is built, against the value that will actually be used.
    pub fn from_json(text: &str) -> Result<Self, ConfigError> {
        let config: Self = serde_json::from_str(text)?;
        config.check_document()?;
        Ok(config)
    }

    /// Read, parse and check a configuration file.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        Self::from_json(&std::fs::read_to_string(path)?)
    }

    /// The model client the `model` section and the environment describe, without an agent.
    pub fn model_client(&self, env: &dyn Environment) -> Result<ConfiguredClient, ConfigError> {
        self.check_document()?;
        let resolved = self.resolve(env)?;
        let key = self
            .model
            .api_key_env
            .as_deref()
            .and_then(|var| env_value(env, var));
        let timeout = self.model.timeout_secs.map(Duration::from_secs);
        // The three builders share their setters by name, not by type.
        macro_rules! connect {
            ($builder:expr) => {{
                let mut builder = $builder;
                if let Some(url) = resolved.base_url.clone() {
                    builder = builder.base_url(url);
                }
                if let Some(key) = key {
                    builder = builder.api_key(key);
                }
                if let Some(timeout) = timeout {
                    builder = builder.timeout(timeout);
                }
                ConfiguredClient::from(builder.build()?)
            }};
        }
        let name = &resolved.model_name;
        Ok(match self.model.provider {
            Provider::Ollama => {
                // `check_document` made sure it is there.
                let size = self.model.context_size.unwrap_or_default();
                connect!(OllamaClient::builder(name).context_size(size))
            }
            Provider::LlamaServer => connect!(LlamaServerClient::builder(name)),
            Provider::OpenAiCompatible => {
                let url = resolved.base_url.clone().unwrap_or_default();
                connect!(OpenAiCompatClient::builder(&url, name))
            }
        })
    }

    /// Build an agent, reading environment values from the process, and connect to the model the
    /// document describes. `tools` is the program's tool set; `tools` in the document selects from it.
    pub fn build(&self, tools: &[Arc<dyn Tool>]) -> Result<Agent, ConfigError> {
        self.build_with(&ProcessEnv, tools)
    }

    /// Like [`build`](Self::build), with an injected environment.
    pub fn build_with(
        &self,
        env: &dyn Environment,
        tools: &[Arc<dyn Tool>],
    ) -> Result<Agent, ConfigError> {
        let client = self.model_client(env)?;
        self.assemble(env, Arc::new(client), tools)
    }

    /// Build an agent around a client the program supplies. The `model` section is still checked
    /// but does not connect anywhere; the environment and the other settings apply as usual.
    pub fn build_with_model(
        &self,
        env: &dyn Environment,
        model: Arc<dyn ChatModel>,
        tools: &[Arc<dyn Tool>],
    ) -> Result<Agent, ConfigError> {
        self.check_document()?;
        self.resolve(env)?;
        self.assemble(env, model, tools)
    }

    /// Checks on the document's own values, which apply whatever the environment says.
    fn check_document(&self) -> Result<(), ConfigError> {
        if self.model.api_key.is_some() {
            return Err(ConfigError::SecretInDocument);
        }
        require(!self.name.trim().is_empty(), "name", "must not be empty")?;
        require(
            !self.instructions.trim().is_empty(),
            "instructions",
            "must not be empty",
        )?;
        if let Some(var) = &self.model.api_key_env {
            require(
                !var.trim().is_empty(),
                "model.api_key_env",
                "must not be empty",
            )?;
        }
        if let Some(secs) = self.model.timeout_secs {
            require(secs > 0, "model.timeout_secs", "must be at least 1")?;
        }
        if self.model.provider == Provider::Ollama {
            require(
                self.model.context_size.is_some_and(|n| n > 0),
                "model.context_size",
                "is required for provider `ollama` (the window in tokens, at least 1)",
            )?;
        } else {
            require(
                self.model.context_size.is_none(),
                "model.context_size",
                "only applies to provider `ollama`; this server sets its own window",
            )?;
        }
        require(
            self.limits.output_tokens != Some(0),
            "limits.output_tokens",
            "must be at least 1",
        )?;
        require(
            self.limits.total_tokens != Some(0),
            "limits.total_tokens",
            "must be at least 1",
        )?;
        let mut seen = std::collections::BTreeSet::new();
        for tool in &self.tools {
            if !seen.insert(tool.as_str()) {
                return Err(ConfigError::DuplicateTool(tool.clone()));
            }
        }
        Ok(())
    }

    /// Apply the environment to the values it overrides and check the results.
    fn resolve(&self, env: &dyn Environment) -> Result<Resolved, ConfigError> {
        let model_name = env_value(env, ENV_MODEL).unwrap_or_else(|| self.model.name.clone());
        require(
            !model_name.trim().is_empty(),
            "model.name",
            "must not be empty (set it in the document or in TATI_MODEL)",
        )?;

        let base_url = match env_value(env, ENV_BASE_URL) {
            Some(url) => Some(url),
            None => self.model.base_url.clone(),
        };
        let field = if env_value(env, ENV_BASE_URL).is_some() {
            ENV_BASE_URL
        } else {
            "model.base_url"
        };
        match &base_url {
            Some(url) => check_url(url, field)?,
            None if self.model.provider == Provider::OpenAiCompatible => {
                return Err(ConfigError::Invalid {
                    field: "model.base_url",
                    reason: "is required for provider `openai_compatible` (set it in the document or in TATI_BASE_URL)".into(),
                });
            }
            None => {}
        }

        let max_iterations = match env_value(env, ENV_MAX_ITERATIONS) {
            Some(raw) => {
                let parsed: usize = raw.trim().parse().map_err(|_| ConfigError::Invalid {
                    field: ENV_MAX_ITERATIONS,
                    reason: format!("`{raw}` is not a whole number"),
                })?;
                require(parsed > 0, ENV_MAX_ITERATIONS, "must be at least 1")?;
                Some(parsed)
            }
            None => {
                if let Some(max) = self.max_iterations {
                    require(max > 0, "max_iterations", "must be at least 1")?;
                }
                self.max_iterations
            }
        };

        Ok(Resolved {
            model_name,
            base_url,
            max_iterations,
        })
    }

    fn assemble(
        &self,
        env: &dyn Environment,
        model: Arc<dyn ChatModel>,
        tools: &[Arc<dyn Tool>],
    ) -> Result<Agent, ConfigError> {
        let resolved = self.resolve(env)?;
        let mut builder = Agent::builder(self.name.clone(), model);
        builder = builder.instructions(self.instructions.clone());
        for name in &self.tools {
            let tool = tools
                .iter()
                .find(|tool| tool.name() == name)
                .ok_or_else(|| ConfigError::UnknownTool(name.clone()))?;
            builder = builder.tool_shared(Arc::clone(tool));
        }
        if let Some(max) = resolved.max_iterations {
            builder = builder.max_iterations(max);
        }
        let mut limits = RunLimits::default();
        if let Some(max) = self.limits.output_tokens {
            limits = limits.output_tokens(max);
        }
        if let Some(max) = self.limits.total_tokens {
            limits = limits.total_tokens(max);
        }
        builder = builder.limits(limits);
        Ok(builder.build()?)
    }
}

/// An environment value, where an empty variable counts as unset.
fn env_value(env: &dyn Environment, name: &str) -> Option<String> {
    env.var(name).filter(|value| !value.is_empty())
}

fn require(ok: bool, field: &'static str, reason: &str) -> Result<(), ConfigError> {
    if ok {
        Ok(())
    } else {
        Err(ConfigError::Invalid {
            field,
            reason: reason.to_owned(),
        })
    }
}

/// An endpoint must parse as an absolute `http` or `https` URL with a host, no credentials and no
/// query or fragment.
fn check_url(url: &str, field: &'static str) -> Result<(), ConfigError> {
    let parsed = reqwest::Url::parse(url).map_err(|e| ConfigError::Invalid {
        field,
        reason: format!("is not a valid URL: {e}"),
    })?;
    require(
        matches!(parsed.scheme(), "http" | "https"),
        field,
        "must use http:// or https://",
    )?;
    require(
        parsed.host_str().is_some_and(|host| !host.is_empty()),
        field,
        "must include a host",
    )?;
    // Credentials would be a secret in the document; a query or fragment would be
    // swallowed into the request path the client appends to.
    require(
        parsed.username().is_empty() && parsed.password().is_none(),
        field,
        "must not contain credentials; name an environment variable with `api_key_env` instead",
    )?;
    require(
        parsed.query().is_none() && parsed.fragment().is_none(),
        field,
        "must not contain a query or fragment; give the base path only",
    )
}
