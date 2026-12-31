//! Seam: `Agent::run` with a final reply that holds no answer.

use std::sync::Arc;

use serde_json::json;
use tati::agent::{Agent, Context};
use tati::error::ModelError;
use tati::message::{Message, ToolCall, Usage};
use tati::model::{FinishReason, Thinking};
use tati::runtime::RunLimits;
use tati::testing::{MockModel, Turn};

fn empty() -> Turn {
    Turn::text("").with_reasoning("The answer is 35.")
}

fn agent(model: &Arc<MockModel>) -> tati::agent::AgentBuilder {
    Agent::builder("a", model.clone()).instructions("Answer.")
}

#[tokio::test]
async fn an_empty_reply_is_asked_again_without_thinking() {
    let model = Arc::new(MockModel::new([empty(), Turn::text("35")]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "35");
    assert_eq!(response.iterations, 2);
    let requests = model.requests();
    assert_eq!(requests[0].options.thinking, None);
    assert_eq!(requests[1].options.thinking, Some(Thinking::Off));
    // The empty reply is not part of the conversation.
    assert_eq!(requests[1].messages, requests[0].messages);
    assert_eq!(response.context.messages.len(), 2);
}

#[tokio::test]
async fn a_reply_that_stays_empty_is_an_error_not_a_success() {
    for (retries, calls) in [(1, 2), (0, 1)] {
        let model = Arc::new(MockModel::new([empty(), empty()]));

        let response = agent(&model)
            .empty_reply_retries(retries)
            .build()
            .unwrap()
            .run("go", Context::new())
            .await
            .unwrap();

        assert_eq!(response.finish_reason, FinishReason::Error);
        assert_eq!(
            response.error,
            Some(ModelError::EmptyReply { reasoned: true })
        );
        assert_eq!(model.call_count(), calls);
        assert_eq!(response.context.messages, [Message::user("go")]);
    }
}

/// A turn where thinking used the whole reply limit.
fn cut() -> Turn {
    empty().with_finish_reason(FinishReason::MaxTokens)
}

#[tokio::test]
async fn thinking_that_used_the_whole_reply_is_asked_again_without_it() {
    let model = Arc::new(MockModel::new([cut(), Turn::text("35")]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "35");
    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(model.requests()[1].options.thinking, Some(Thinking::Off));
    assert_eq!(response.context.messages.len(), 2);
}

#[tokio::test]
async fn a_cut_reply_is_asked_again_only_once_and_stays_cut() {
    for (retries, calls) in [(1, 2), (0, 1)] {
        let model = Arc::new(MockModel::new([cut(), cut()]));

        let response = agent(&model)
            .empty_reply_retries(retries)
            .build()
            .unwrap()
            .run("go", Context::new())
            .await
            .unwrap();

        assert_eq!(response.finish_reason, FinishReason::MaxTokens);
        assert_eq!(response.error, None);
        assert_eq!(model.call_count(), calls);
    }
}

#[tokio::test]
async fn a_cut_reply_that_spent_the_token_budget_stays_cut() {
    let model = Arc::new(MockModel::new([cut().with_usage(Usage {
        input_tokens: 10,
        output_tokens: 90,
        cached_tokens: 0,
    })]));

    let response = agent(&model)
        .limits(RunLimits::default().total_tokens(100))
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn a_cut_reply_without_reasoning_is_not_asked_again() {
    let turn = Turn::text("").with_finish_reason(FinishReason::MaxTokens);
    let model = Arc::new(MockModel::new([turn]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(model.call_count(), 1);
}

/// A client that cannot switch thinking off refuses the retry.
fn refused() -> Turn {
    Turn::error(ModelError::InvalidRequest(
        "Off is not supported by GenericDialect".into(),
    ))
}

#[tokio::test]
async fn a_cut_reply_is_kept_when_the_client_cannot_switch_thinking_off() {
    let model = Arc::new(MockModel::new([cut(), refused()]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(response.error, None);
    assert_eq!(response.context.messages.len(), 2);
    // Nothing was sent for the refused retry, so the usage is all there.
    assert!(!response.summary.usage_incomplete);
}

#[tokio::test]
async fn any_other_refusal_of_the_retry_is_an_error_that_keeps_the_cut_reply() {
    let gone = ModelError::InvalidRequest("this model always thinks".into());
    let model = Arc::new(MockModel::new([cut(), Turn::error(gone.clone())]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(response.error, Some(gone));
    assert_eq!(response.context.messages.len(), 2);
}

#[tokio::test]
async fn a_server_error_on_the_retry_is_still_an_error() {
    let down = ModelError::Auth("key revoked".into());
    let model = Arc::new(MockModel::new([cut(), Turn::error(down.clone())]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(response.error, Some(down));
}

#[tokio::test]
async fn an_empty_reply_stays_empty_when_the_retry_is_refused() {
    let model = Arc::new(MockModel::new([empty(), refused()]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(
        response.error,
        Some(ModelError::EmptyReply { reasoned: true })
    );
}

#[tokio::test]
async fn thinking_is_left_alone_when_there_was_no_reasoning() {
    let model = Arc::new(MockModel::new([Turn::text("  "), Turn::text("done")]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "done");
    assert!(
        model
            .requests()
            .iter()
            .all(|r| r.options.thinking.is_none())
    );
}

#[tokio::test]
async fn thinking_is_back_on_for_the_call_after_the_retry() {
    let call = ToolCall::new("c1", "missing", json!({}));
    let model = Arc::new(MockModel::new([
        cut(),
        Turn::tool_calls(vec![call]),
        Turn::text("done"),
    ]));

    let response = agent(&model)
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert_eq!(response.text(), "done");
    let asked: Vec<_> = model
        .requests()
        .iter()
        .map(|r| r.options.thinking)
        .collect();
    assert_eq!(asked, [None, Some(Thinking::Off), None]);
}

#[tokio::test]
async fn a_delegated_agent_with_an_empty_reply_reports_a_failure() {
    let child_model = Arc::new(MockModel::new([empty(), empty()]));
    let child = agent(&child_model).build().unwrap();
    let call = ToolCall::new("p0", "ask", json!({"task": "go"}));
    let root_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![call]),
        Turn::text("sorry"),
    ]));
    let root = agent(&root_model)
        .tool(child.as_tool("ask", "Asks."))
        .build()
        .unwrap();

    let response = root.run("go", Context::new()).await.unwrap();

    let Some(Message::Tool {
        content, is_error, ..
    }) = response.context.messages.get(2)
    else {
        panic!("a tool result");
    };
    assert!(*is_error);
    assert!(content.contains("empty reply"), "{content}");
}
