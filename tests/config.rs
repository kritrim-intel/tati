//! Declarative configuration: parsing, validation, environment precedence and injected components.

use std::sync::Arc;

use serde_json::json;
use tati::agent::Context;
use tati::config::{AgentConfig, ConfigError};
use tati::testing::{MockModel, Turn};
use tati::tool::{Tool, ToolContext, ToolError, ToolOutput};

struct Lookup;

#[async_trait::async_trait]
impl Tool for Lookup {
    fn name(&self) -> &str {
        "lookup"
    }
    fn description(&self) -> &str {
        "Look up an order."
    }
    fn parameters(&self) -> serde_json::Value {
        json!({"type": "object", "properties": {}})
    }
    async fn call(&self, _: serde_json::Value, _: &ToolContext) -> Result<ToolOutput, ToolError> {
        Ok(ToolOutput::new("shipped"))
    }
}

fn tools() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(Lookup)]
}

fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
    let map: std::collections::HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
        .collect();
    move |name: &str| map.get(name).cloned()
}

const MINIMAL: &str = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "qwen3.5:4b", "context_size": 4096}}"#;

/// The error from a call that must fail. Panics with a clear message otherwise.
fn error_of<T>(result: Result<T, ConfigError>) -> ConfigError {
    match result {
        Err(err) => err,
        Ok(_) => panic!("expected an error"),
    }
}

fn invalid(json: &str) -> String {
    // Document checks run at parse time; environment-overridable values run at build time.
    let err = match AgentConfig::from_json(json) {
        Err(err) => err,
        Ok(config) => match config.model_client(&env(&[])) {
            Err(err) => err,
            Ok(_) => panic!("expected an invalid-field error"),
        },
    };
    match err {
        ConfigError::Invalid { field, reason } => format!("{field}: {reason}"),
        other => panic!("expected an invalid-field error, got {other:?}"),
    }
}

#[test]
fn minimal_document_gets_documented_defaults() {
    let config = AgentConfig::from_json(MINIMAL).unwrap();
    assert_eq!(config.name, "agent");
    assert_eq!(config.instructions, "Be brief.");
    assert!(config.tools.is_empty());
    assert_eq!(config.max_iterations, None);
    assert_eq!(config.limits, Default::default());
}

#[test]
fn empty_or_missing_instructions_are_rejected() {
    let blank = r#"{"instructions": " ", "model": {"provider": "ollama", "name": "m", "context_size": 4096}}"#;
    assert!(invalid(blank).starts_with("instructions"));
    let missing = r#"{"model": {"provider": "ollama", "name": "m", "context_size": 4096}}"#;
    assert!(matches!(
        AgentConfig::from_json(missing),
        Err(ConfigError::Parse(_))
    ));
}

#[test]
fn unknown_fields_and_secrets_in_the_document_are_rejected() {
    let unknown = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096, "temperature": 0}}"#;
    assert!(matches!(
        AgentConfig::from_json(unknown),
        Err(ConfigError::Parse(_))
    ));
    let secret = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096, "api_key": "sk-test"}}"#;
    assert!(matches!(
        AgentConfig::from_json(secret),
        Err(ConfigError::SecretInDocument)
    ));
    let top_level = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "stream": true}"#;
    assert!(matches!(
        AgentConfig::from_json(top_level),
        Err(ConfigError::Parse(_))
    ));
}

#[test]
fn invalid_values_name_their_field() {
    let cases = [
        (
            r#"{"name": " ", "instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}}"#,
            "name",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "", "context_size": 4096}}"#,
            "model.name",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096, "base_url": "localhost:11434"}}"#,
            "model.base_url",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "openai_compatible", "name": "m"}}"#,
            "model.base_url",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096, "timeout_secs": 0}}"#,
            "model.timeout_secs",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "max_iterations": 0}"#,
            "max_iterations",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "limits": {"total_tokens": 0}}"#,
            "limits.total_tokens",
        ),
        (
            r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096, "api_key_env": ""}}"#,
            "model.api_key_env",
        ),
    ];
    for (json, field) in cases {
        let message = invalid(json);
        assert!(message.starts_with(field), "{message} should name {field}");
    }
}

#[test]
fn duplicate_model_objects_cannot_hide_a_secret() {
    let json = r#"{"instructions": "Be brief.",
        "model": {"provider": "ollama", "name": "m", "context_size": 4096, "api_key": "sk-test"},
        "model": {"provider": "ollama", "name": "m", "context_size": 4096}}"#;
    assert!(matches!(
        AgentConfig::from_json(json),
        Err(ConfigError::Parse(_))
    ));
}

#[test]
fn urls_must_be_absolute_http_endpoints_with_a_host() {
    for url in [
        "http://",
        "http://bad host",
        "localhost:11434",
        "ftp://x",
        "https://user:pw@example.test/v1",
        "https://api.example.test/v1?tenant=1",
        "https://api.example.test/v1#frag",
    ] {
        let json = format!(
            r#"{{"instructions": "Be brief.", "model": {{"provider": "ollama", "name": "m", "context_size": 4096, "base_url": "{url}"}}}}"#
        );
        assert!(invalid(&json).starts_with("model.base_url"), "{url}");
    }
}

#[test]
fn duplicate_tool_names_are_rejected() {
    let json = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "tools": ["lookup", "lookup"]}"#;
    assert!(matches!(
        AgentConfig::from_json(json),
        Err(ConfigError::DuplicateTool(name)) if name == "lookup"
    ));
}

#[test]
fn unknown_tool_names_fail_at_build_and_known_ones_are_selected() {
    let json = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "tools": ["missing"]}"#;
    let config = AgentConfig::from_json(json).unwrap();
    let model = Arc::new(MockModel::new([Turn::text("ok")]));
    assert!(matches!(
        config.build_with_model(&env(&[]), model, &tools()),
        Err(ConfigError::UnknownTool(name)) if name == "missing"
    ));

    let json = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "tools": ["lookup"]}"#;
    let config = AgentConfig::from_json(json).unwrap();
    let model = Arc::new(MockModel::new([Turn::text("ok")]));
    assert!(config.build_with_model(&env(&[]), model, &tools()).is_ok());
}

#[tokio::test]
async fn injected_model_runs_with_the_configured_instructions_and_limits() {
    let json = r#"{
        "name": "support",
        "instructions": "Answer briefly.",
        "model": {"provider": "ollama", "name": "unused", "context_size": 4096},
        "tools": ["lookup"],
        "max_iterations": 3,
        "limits": {"output_tokens": 500}
    }"#;
    let config = AgentConfig::from_json(json).unwrap();
    let model = Arc::new(MockModel::new([Turn::text("hello from the mock")]));
    let agent = config.build_with_model(&env(&[]), model, &tools()).unwrap();
    let response = agent.run("hi", Context::new()).await.unwrap();
    assert_eq!(response.text(), "hello from the mock");
}

#[test]
fn environment_overrides_the_document_and_empty_values_count_as_unset() {
    let config = AgentConfig::from_json(
        r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "from-file", "context_size": 4096, "base_url": "http://file:1"}}"#,
    )
    .unwrap();
    let client = config
        .model_client(&env(&[
            ("TATI_MODEL", "from-env"),
            ("TATI_BASE_URL", "http://env:2"),
        ]))
        .unwrap();
    assert_eq!(client.model(), "from-env");
    assert_eq!(client.base_url(), "http://env:2");

    let client = config
        .model_client(&env(&[("TATI_MODEL", ""), ("TATI_BASE_URL", "")]))
        .unwrap();
    assert_eq!(client.model(), "from-file");
    assert_eq!(client.base_url(), "http://file:1");
}

#[test]
fn environment_overrides_the_iteration_cap() {
    let config = AgentConfig::from_json(
        r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}, "max_iterations": 5}"#,
    )
    .unwrap();
    // A non-empty variable must parse; an empty one falls back to the document.
    assert!(
        config
            .build_with_model(
                &env(&[("TATI_MAX_ITERATIONS", "9")]),
                Arc::new(MockModel::new(Vec::<Turn>::new())),
                &tools()
            )
            .is_ok()
    );
    assert!(
        config
            .build_with_model(
                &env(&[("TATI_MAX_ITERATIONS", "")]),
                Arc::new(MockModel::new(Vec::<Turn>::new())),
                &tools()
            )
            .is_ok()
    );
}

#[test]
fn invalid_environment_values_are_reported_by_name() {
    let config = AgentConfig::from_json(MINIMAL).unwrap();
    let model = || Arc::new(MockModel::new(Vec::<Turn>::new()));
    for (value, reason) in [("nine", "whole number"), ("0", "at least 1")] {
        let err = error_of(config.build_with_model(
            &env(&[("TATI_MAX_ITERATIONS", value)]),
            model(),
            &tools(),
        ));
        assert!(
            matches!(&err, ConfigError::Invalid { field, reason: r }
                if *field == "TATI_MAX_ITERATIONS" && r.contains(reason)),
            "{err}"
        );
    }
    let err = error_of(config.model_client(&env(&[("TATI_BASE_URL", "ftp://x")])));
    assert!(err.to_string().contains("TATI_BASE_URL"), "{err}");
}

#[test]
fn api_key_is_read_only_from_the_named_variable() {
    let json = r#"{"instructions": "Be brief.", "model": {"provider": "openai_compatible", "name": "m", "base_url": "https://api.example.test/v1", "api_key_env": "EXAMPLE_KEY"}}"#;
    let config = AgentConfig::from_json(json).unwrap();
    // Building succeeds with and without the variable; the key itself is never in the document.
    let with_key = env(&[("EXAMPLE_KEY", "test-key")]);
    assert!(
        config
            .build_with_model(
                &with_key,
                Arc::new(MockModel::new(Vec::<Turn>::new())),
                &tools()
            )
            .is_ok()
    );
    assert!(
        config
            .build_with_model(
                &env(&[]),
                Arc::new(MockModel::new(Vec::<Turn>::new())),
                &tools()
            )
            .is_ok()
    );
    assert_eq!(config.model.api_key_env.as_deref(), Some("EXAMPLE_KEY"));
}

#[test]
fn loads_from_a_file_and_reports_io_errors() {
    let dir = std::env::temp_dir().join(format!("tati-config-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("agent.json");
    std::fs::write(&path, MINIMAL).unwrap();
    assert_eq!(AgentConfig::load(&path).unwrap().model.name, "qwen3.5:4b");
    assert!(matches!(
        AgentConfig::load(dir.join("missing.json")),
        Err(ConfigError::Read(_))
    ));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn provider_presets_build_without_a_server() {
    for (provider, window) in [
        ("ollama", r#", "context_size": 4096"#),
        ("llama_server", ""),
    ] {
        let json = format!(
            r#"{{"instructions": "Be brief.", "model": {{"provider": "{provider}", "name": "m"{window}}}}}"#
        );
        let config = AgentConfig::from_json(&json).unwrap();
        assert!(config.build_with(&env(&[]), &tools()).is_ok(), "{provider}");
    }
}

#[test]
fn environment_repairs_document_values_it_overrides() {
    // A document without an endpoint, or with a bad one, is fine when the environment supplies a valid one.
    let missing = AgentConfig::from_json(
        r#"{"instructions": "Be brief.", "model": {"provider": "openai_compatible", "name": "m"}}"#,
    )
    .unwrap();
    let client = missing
        .model_client(&env(&[("TATI_BASE_URL", "https://api.example.test/v1")]))
        .unwrap();
    assert_eq!(client.base_url(), "https://api.example.test/v1");
    assert!(missing.model_client(&env(&[])).is_err());

    let bad = AgentConfig::from_json(
        r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096, "base_url": "not a url"}}"#,
    )
    .unwrap();
    assert!(
        bad.model_client(&env(&[("TATI_BASE_URL", "http://ok:1")]))
            .is_ok()
    );
    assert!(bad.model_client(&env(&[])).is_err());
}

#[test]
fn checks_apply_to_a_configuration_changed_in_code() {
    let mut config = AgentConfig::from_json(MINIMAL_WITH_INSTRUCTIONS).unwrap();
    config.model.timeout_secs = Some(0);
    assert!(matches!(
        config.build_with(&env(&[]), &tools()),
        Err(ConfigError::Invalid {
            field: "model.timeout_secs",
            ..
        })
    ));
    let mut config = AgentConfig::from_json(MINIMAL_WITH_INSTRUCTIONS).unwrap();
    config.tools = vec!["lookup".into(), "lookup".into()];
    assert!(matches!(
        config.build_with(&env(&[]), &tools()),
        Err(ConfigError::DuplicateTool(_))
    ));
}

const MINIMAL_WITH_INSTRUCTIONS: &str = r#"{"instructions": "Be brief.", "model": {"provider": "ollama", "name": "m", "context_size": 4096}}"#;

#[test]
fn context_size_is_required_for_ollama_and_refused_elsewhere() {
    for (model, needs) in [
        (r#"{"provider": "ollama", "name": "m"}"#, "is required"),
        (
            r#"{"provider": "ollama", "name": "m", "context_size": 0}"#,
            "is required",
        ),
        (
            r#"{"provider": "llama_server", "name": "m", "context_size": 4096}"#,
            "only applies",
        ),
    ] {
        let json = format!(r#"{{"instructions": "Be brief.", "model": {model}}}"#);
        let error = AgentConfig::from_json(&json).unwrap_err().to_string();
        assert!(
            error.contains("model.context_size") && error.contains(needs),
            "{error}"
        );
    }
}
