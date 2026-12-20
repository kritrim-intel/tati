//! Evaluate a two-turn conversation using an offline mock model.
use std::{num::NonZeroUsize, sync::Arc};
use tati::{
    agent::Agent,
    eval::{
        Check,
        conversation::{ConversationCase, ConversationSuite, ConversationTurn},
    },
    testing::MockModel,
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(MockModel::from_texts(["I'll remember that.", "Oslo"]));
    let agent = Agent::builder("recall", model.clone())
        .instructions("Remember the user's city.")
        .build()?;
    let suite = ConversationSuite {
        cases: vec![ConversationCase {
            name: "remember-city".into(),
            turns: vec![
                ConversationTurn {
                    task: "My city is Oslo.".into(),
                    checks: vec![],
                },
                ConversationTurn {
                    task: "Which city did I tell you?".into(),
                    checks: vec![Check::AnswerEquals("Oslo".into())],
                },
            ],
            rubric: None,
        }],
        judge: None,
    };
    let report = suite.run_repeated(&agent, NonZeroUsize::MIN).await;
    assert!(
        model.requests()[1]
            .messages
            .iter()
            .any(|message| message.content() == "My city is Oslo.")
    );
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}
