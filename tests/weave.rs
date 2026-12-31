//! Smoke test: an agent wired together through the public API.

use std::sync::Arc;

use async_trait::async_trait;
use tati::{
    agent::{Agent, Context},
    error::ModelError,
    message::{Message, Usage},
    model::{ChatModel, ChatRequest, ChatResponse, FinishReason},
};

/// Replies with the content of the last message.
struct EchoModel;

#[async_trait]
impl ChatModel for EchoModel {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, request: ChatRequest) -> std::result::Result<ChatResponse, ModelError> {
        let last = request.messages.last().map(Message::content).unwrap_or("");
        Ok(ChatResponse {
            message: Message::assistant(last),
            usage: Usage::default(),
            model: "echo".into(),
            finish_reason: FinishReason::EndTurn,
            timing: None,
        })
    }
}

#[tokio::test]
async fn agent_runs_one_turn() {
    let agent = Agent::builder("echo", Arc::new(EchoModel))
        .instructions("be brief")
        .build()
        .unwrap();
    let response = agent.run("hello", Context::new()).await.unwrap();
    assert_eq!(response.text(), "hello");
}
