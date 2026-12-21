//! Seam: `Agent::run`, `run_stream` and `resume` on an agent built with `output_checked`,
//! with `MockModel` turns. Asserts what the model was sent, the history and how runs end.

use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Value, json};
use tati::agent::{Agent, AgentEvent, Context};
use tati::error::ModelError;
use tati::message::{Message, ToolCall};
use tati::model::{FinishReason, ResponseFormat};
use tati::output::{OutputConstraint, OutputError};
use tati::testing::{MockModel, Turn};
use tati::tool::{Approval, FunctionTool, ToolOutput};

#[derive(Debug, Deserialize, PartialEq, schemars::JsonSchema)]
struct Review {
    score: u32,
}

#[derive(Deserialize, schemars::JsonSchema)]
struct NoArgs {}

const GOOD: &str = r#"{"score":7}"#;
const BAD: &str = r#"{"score":"high"}"#;

fn constraint() -> OutputConstraint {
    OutputConstraint::for_type::<Review>("review").unwrap()
}

fn tool(name: &str) -> FunctionTool {
    FunctionTool::new(name, "Does nothing.", |_: NoArgs, _| async {
        Ok(ToolOutput::new("ok"))
    })
}

fn agent(model: &Arc<MockModel>, retries: usize) -> Agent {
    Agent::builder("reviewer", model.clone())
        .instructions("Review.")
        .output_checked(constraint(), retries)
        .build()
        .unwrap()
}

fn last_user(messages: &[Message]) -> &str {
    messages
        .iter()
        .rev()
        .find_map(|m| match m {
            Message::User { content } => Some(content.as_str()),
            _ => None,
        })
        .unwrap()
}

fn invalid_reply(error: Option<&ModelError>) -> (&str, &str) {
    match error {
        Some(ModelError::InvalidOutput { message, reply }) => (message, reply),
        other => panic!("{other:?}"),
    }
}

#[tokio::test]
async fn a_valid_first_reply_and_a_fenced_one_are_accepted_without_a_retry() {
    for reply in [GOOD.to_owned(), format!("```json\n{GOOD}\n```")] {
        let model = Arc::new(MockModel::from_texts([reply]));
        let response = agent(&model, 2).run("go", Context::new()).await.unwrap();

        assert_eq!(response.finish_reason, FinishReason::EndTurn);
        assert_eq!(model.call_count(), 1);
        let review: Review = response.decode_output(&constraint()).unwrap();
        assert_eq!(review, Review { score: 7 });
        assert!(matches!(
            model.requests()[0].response_format,
            Some(ResponseFormat::JsonSchema { .. })
        ));
    }
}

#[tokio::test]
async fn the_model_is_told_what_was_wrong_and_corrects_itself() {
    for bad in [BAD, "seven out of ten"] {
        let model = Arc::new(MockModel::from_texts([bad, GOOD]));
        let mut stream = agent(&model, 2).run_stream("go", Context::new());
        let (mut rejected, mut done) = (Vec::new(), None);
        while let Some(event) = stream.next().await {
            match event {
                AgentEvent::OutputRepair { iteration, problem } => {
                    rejected.push((iteration, problem));
                }
                AgentEvent::Done(response) => done = Some(*response),
                _ => {}
            }
        }
        let response = done.unwrap();

        assert_eq!(response.finish_reason, FinishReason::EndTurn);
        assert_eq!(response.iterations, 2);
        assert_eq!(response.text(), GOOD);
        assert_eq!(rejected.len(), 1);
        assert_eq!(rejected[0].0, 1);
        // The rejected reply stays, followed by the corrective turn.
        let sent = &model.requests()[1].messages;
        assert!(sent.iter().any(|m| m.content() == bad));
        assert!(
            last_user(sent).contains(&rejected[0].1),
            "{}",
            last_user(sent)
        );
        assert_eq!(response.context.messages.len(), 4);
    }
}

#[tokio::test]
async fn when_retries_run_out_the_run_fails_with_the_problem_and_the_reply() {
    for retries in [0, 2] {
        let model = Arc::new(MockModel::from_texts([BAD, BAD, BAD]));
        let response = agent(&model, retries)
            .run("go", Context::new())
            .await
            .unwrap();

        assert_eq!(response.finish_reason, FinishReason::Error);
        assert_eq!(model.call_count(), retries + 1);
        assert!(response.message.is_none());
        let (message, reply) = invalid_reply(response.error.as_ref());
        assert!(message.contains("schema"), "{message}");
        assert_eq!(reply, BAD);
        assert_eq!(response.context.messages.last().unwrap().content(), BAD);
        assert!(matches!(
            response.decode_output::<Value>(&constraint()),
            Err(OutputError::Model(_))
        ));
    }
}

#[tokio::test]
async fn with_no_iteration_left_there_is_no_retry() {
    let model = Arc::new(MockModel::from_texts([BAD, GOOD]));
    let agent = Agent::builder("reviewer", model.clone())
        .instructions("Review.")
        .output_checked(constraint(), 3)
        .max_iterations(1)
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::Error);
    assert_eq!(model.call_count(), 1);
    invalid_reply(response.error.as_ref());
}

#[tokio::test]
async fn tool_turns_are_not_checked_and_a_cut_off_reply_is_not_retried() {
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("a", "noop", json!({}))]),
        Turn::text(r#"{"sco"#).with_finish_reason(FinishReason::MaxTokens),
        Turn::text("never asked"),
    ]));
    let agent = Agent::builder("reviewer", model.clone())
        .instructions("Review.")
        .tool(tool("noop"))
        .output_checked(constraint(), 2)
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::MaxTokens);
    assert_eq!(model.call_count(), 2);
}

#[tokio::test]
async fn the_later_of_output_and_output_checked_wins() {
    let model = Arc::new(MockModel::from_texts([BAD]));
    let agent = Agent::builder("reviewer", model.clone())
        .instructions("Review.")
        .output_checked(constraint(), 2)
        .output(constraint())
        .build()
        .unwrap();
    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.finish_reason, FinishReason::EndTurn);
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn retries_used_before_a_pause_stay_used() {
    let model = Arc::new(MockModel::new([
        Turn::text(BAD),
        Turn::tool_calls(vec![ToolCall::new("a", "guarded", json!({}))]),
        Turn::text(BAD),
        Turn::text(GOOD),
    ]));
    let agent = Agent::builder("reviewer", model.clone())
        .instructions("Review.")
        .tool(tool("guarded").with_approval(Approval::Always))
        .output_checked(constraint(), 1)
        .build()
        .unwrap();
    let paused = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(paused.finish_reason, FinishReason::Interrupt);

    let saved = serde_json::to_string(&paused.context).unwrap();
    let context: Context = serde_json::from_str(&saved).unwrap();
    let answers: Vec<_> = paused
        .interrupts()
        .map(|i| (i.id.clone(), json!(true)))
        .collect();
    let done = agent.resume(context, answers).await.unwrap();

    assert_eq!(done.finish_reason, FinishReason::Error);
    assert_eq!(model.call_count(), 3);
}

#[tokio::test]
async fn corrective_user_message_preserves_the_default_and_honors_the_template_byte_for_byte() {
    let problem = "output is not valid JSON: expected ident at line 1 column 2";
    for (template, expected) in [
        (
            None,
            format!(
                "Your answer was rejected: {problem}. Reply again with only JSON in the required format."
            ),
        ),
        (
            Some("retry  \n({problem}) [{problem}]\n"),
            format!("retry  \n({problem}) [{problem}]\n"),
        ),
    ] {
        let model = Arc::new(MockModel::from_texts(["no", GOOD]));
        let builder = Agent::builder("reviewer", model.clone())
            .instructions("Review.")
            .output_checked(constraint(), 1);
        let builder = match template {
            Some(template) => builder.output_correction(template),
            None => builder,
        };
        let response = builder
            .build()
            .unwrap()
            .run("go", Context::new())
            .await
            .unwrap();
        assert_eq!(response.finish_reason, FinishReason::EndTurn);
        assert_eq!(
            last_user(&model.requests()[1].messages).as_bytes(),
            expected.as_bytes()
        );
    }
}
