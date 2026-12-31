//! What each model client can and cannot do, shown on a live server.
//!
//! Run with `TATI_MODEL=<model> TATI_BACKEND=<backend> cargo run --example client_scenarios`,
//! where the backend is `ollama` (default), `ollama-openai`, `generic` (Ollama's `/v1` through a
//! client with no dialect, standing for an unknown OpenAI-compatible server) or
//! `llama-server`. `TATI_BASE_URL` overrides the address and `TATI_CTX` the window of
//! `ollama` (default 4096). Run one server at a time. Without `TATI_MODEL` it does nothing.

mod common;

use std::{future::poll_fn, sync::Arc};

use async_trait::async_trait;
use serde_json::{Value, json};
use tati::{
    agent::{Agent, Context},
    message::Message,
    model::{
        ChatModel, ChatRequest, ChatResponse, GenerationOptions, OLLAMA_URL, OpenAiCompatClient,
        ResponseFormat, StreamAccumulator, Thinking, TokenCount, ToolChoice, ToolSpec,
    },
    tool::{Tool, ToolContext, ToolError, ToolOutput},
};

struct Add;

#[async_trait]
impl Tool for Add {
    fn name(&self) -> &str {
        "add"
    }
    fn description(&self) -> &str {
        "Add two integers. Always use it for sums."
    }
    fn parameters(&self) -> Value {
        json!({"type": "object",
               "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
               "required": ["a", "b"]})
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput, ToolError> {
        let number = |key: &str| {
            args[key]
                .as_i64()
                .ok_or_else(|| ToolError::msg("not an integer"))
        };
        Ok(ToolOutput::new((number("a")? + number("b")?).to_string()))
    }
}

fn options(thinking: Option<Thinking>, max_tokens: u32) -> GenerationOptions {
    GenerationOptions {
        thinking,
        max_tokens: Some(max_tokens),
        temperature: Some(0.0),
        seed: Some(7),
        ..Default::default()
    }
}

fn ask(text: &str, options: GenerationOptions) -> ChatRequest {
    ChatRequest::new(vec![Message::user(text)]).with_options(options)
}

/// The first `limit` characters of a reply on one line.
fn short(text: &str, limit: usize) -> String {
    let line = text.trim().replace('\n', " ");
    line.chars().take(limit).collect()
}

fn describe(reply: Result<ChatResponse, tati::error::ModelError>) -> String {
    match reply {
        Err(error) => format!("ERROR {}", short(&error.to_string(), 140)),
        Ok(reply) => {
            let reasoning = match &reply.message {
                Message::Assistant { reasoning, .. } => {
                    reasoning.as_ref().map_or(0, |r| r.chars().count())
                }
                _ => 0,
            };
            format!(
                "{} | text `{}` | reasoning {reasoning} chars | tokens in {} out {}",
                reply.finish_reason,
                short(reply.message.content(), 60),
                reply.usage.input_tokens,
                reply.usage.output_tokens
            )
        }
    }
}

fn row(scenario: &str, outcome: impl std::fmt::Display) {
    println!("{scenario:<28} {outcome}");
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let Ok(name) = std::env::var("TATI_MODEL") else {
        eprintln!("set TATI_MODEL to a model your server has, for example TATI_MODEL=qwen3.5:4b");
        return Ok(());
    };
    let backend = std::env::var("TATI_BACKEND").unwrap_or_else(|_| "ollama".into());
    let url = std::env::var("TATI_BASE_URL").ok();
    let window: u32 = std::env::var("TATI_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4_096);
    let builder = match backend.as_str() {
        "llama-server" => common::llama_server(&name),
        "ollama-openai" => common::ollama_openai(&name),
        "generic" => common::Builder::Compat(OpenAiCompatClient::builder(OLLAMA_URL, &name)),
        "ollama" => {
            common::Builder::Ollama(tati::model::OllamaClient::builder(&name).context_size(window))
        }
        other => return Err(format!("unknown TATI_BACKEND `{other}`").into()),
    };
    let builder = match url {
        Some(url) => builder.base_url(url),
        None => builder,
    };
    let model: Arc<dyn ChatModel> = builder.build()?;
    println!("== {backend}: {name}");

    match model.model_info().await {
        Ok(info) => row(
            "model facts",
            format!(
                "window {:?}, vision {:?}, thinking {:?}, tools {:?}",
                info.context_window, info.vision, info.thinking, info.tools
            ),
        ),
        Err(error) => row("model facts", format!("ERROR {error}")),
    }

    let question = "What is 17 + 18? Answer with the number only.";
    row(
        "plain, server default",
        describe(model.chat(ask(question, options(None, 600))).await),
    );
    row(
        "thinking off",
        describe(
            model
                .chat(ask(question, options(Some(Thinking::Off), 600)))
                .await,
        ),
    );
    row(
        "thinking on",
        describe(
            model
                .chat(ask(question, options(Some(Thinking::On), 600)))
                .await,
        ),
    );
    row(
        "thinking on, 100 tokens",
        describe(
            model
                .chat(ask(question, options(Some(Thinking::On), 100)))
                .await,
        ),
    );

    for (scenario, thinking) in [
        ("agent, cut while thinking", None),
        ("agent, asks for thinking", Some(Thinking::On)),
    ] {
        // The client's own limit cuts the reply; the agent decides what to do about it.
        let limited = Limited {
            inner: model.clone(),
            options: options(thinking, 100),
        };
        let agent = Agent::builder("a", Arc::new(limited))
            .instructions("Answer briefly.")
            .build()?;
        match agent.run(question, Context::new()).await {
            Ok(response) => row(
                scenario,
                format!(
                    "{} | text `{}` | model calls {} | error {:?}",
                    response.finish_reason,
                    short(response.text(), 60),
                    response.iterations,
                    response.error.map(|e| e.to_string())
                ),
            ),
            Err(error) => row(scenario, format!("ERROR {error}")),
        }
    }

    let agent = Agent::builder(
        "a",
        Arc::new(Limited {
            inner: model.clone(),
            options: options(None, 600),
        }),
    )
    .instructions("Answer briefly.")
    .tool(Add)
    .build()?;
    match agent
        .run("Use the add tool: 1234 + 4321.", Context::new())
        .await
    {
        Ok(response) => row(
            "tool call through agent",
            format!(
                "{} | text `{}` | model calls {}",
                response.finish_reason,
                short(response.text(), 60),
                response.iterations
            ),
        ),
        Err(error) => row("tool call through agent", format!("ERROR {error}")),
    }

    let mut schema = ask(
        "Ada is 36 years old. Give the person.",
        options(Some(Thinking::Off), 200),
    );
    if backend == "generic" {
        schema.options.thinking = None;
        schema.options.max_tokens = Some(1_500);
    }
    schema.response_format = Some(ResponseFormat::JsonSchema {
        name: "person".into(),
        schema: json!({"type": "object", "additionalProperties": false,
            "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
            "required": ["name", "age"]}),
        strict: true,
    });
    row("JSON schema reply", describe(model.chat(schema).await));

    let mut streamed = ask(question, options(None, 600));
    streamed.options.seed = Some(8);
    match model.chat_stream(streamed).await {
        Err(error) => row("streaming", format!("ERROR {error}")),
        Ok(mut stream) => {
            let (mut reply, mut events) = (StreamAccumulator::new(), 0);
            let mut failed = None;
            while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
                match event {
                    Ok(event) => {
                        events += 1;
                        reply.push(&event);
                    }
                    Err(error) => failed = Some(error),
                }
            }
            let outcome = failed.map_or_else(|| reply.finish(), Err);
            row(
                "streaming",
                format!("{events} events, {}", describe(outcome)),
            );
        }
    }

    let count_me = ask(
        "Summarise: the meeting moved from Tuesday to Thursday. আমরা বৃহস্পতিবার দেখা করব।",
        options(Some(Thinking::Off), 50),
    );
    let mut count_me = count_me;
    if backend == "generic" {
        count_me.options.thinking = None;
    }
    let counted = model.count_tokens(&count_me).await;
    let sent = model.chat(count_me).await.map(|r| r.usage.input_tokens);
    row(
        "count before sending",
        match counted {
            Ok(TokenCount::Exact(n)) => format!("exact {n}, server then reported {sent:?}"),
            Ok(TokenCount::Estimated(n)) => format!("estimate {n}, server then reported {sent:?}"),
            other => format!("{other:?}"),
        },
    );

    let long = format!(
        "The code word is HERON.\n{}\nWhat is the code word?",
        "The invoice was checked and filed without changes. ".repeat(900)
    );
    let mut too_long = ask(&long, options(Some(Thinking::Off), 40));
    if backend == "generic" {
        too_long.options.thinking = None;
    }
    row(
        "prompt over the window",
        describe(model.chat(too_long).await),
    );

    let mut sampling = ask(question, options(None, 600));
    sampling.options.top_k = Some(1);
    row("top_k = 1", describe(model.chat(sampling).await));

    let forced = ask(question, options(None, 600))
        .with_tools(vec![ToolSpec {
            name: "add".into(),
            description: "Add two integers.".into(),
            parameters: Add.parameters(),
        }])
        .with_tool_choice(ToolChoice::Any);
    row("forced tool call", describe(model.chat(forced).await));
    Ok(())
}

/// Gives every request of an agent the same options, without building a second client.
struct Limited {
    inner: Arc<dyn ChatModel>,
    options: GenerationOptions,
}

#[async_trait]
impl ChatModel for Limited {
    async fn chat(
        &self,
        mut request: ChatRequest,
    ) -> Result<ChatResponse, tati::error::ModelError> {
        // What the agent set on the request, such as thinking off for a retry, wins.
        let asked = request.options.thinking;
        request.options = self.options.clone();
        request.options.thinking = asked.or(self.options.thinking);
        self.inner.chat(request).await
    }

    async fn count_tokens(
        &self,
        request: &ChatRequest,
    ) -> Result<TokenCount, tati::error::ModelError> {
        self.inner.count_tokens(request).await
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        self.inner.model_info().await
    }
}
