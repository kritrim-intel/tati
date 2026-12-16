//! Offline evaluation example. Run with `cargo run --features eval --example eval`.
use std::sync::Arc;
use tati::{
    agent::Agent,
    eval::{Case, Check, Suite},
    testing::{MockModel, Turn},
};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = Arc::new(MockModel::new([Turn::text("Paris")]));
    let judge = Arc::new(MockModel::new([Turn::text(
        r#"{"pass":true,"reason":"Correct answer"}"#,
    )]));
    let agent = Agent::builder("geography", model)
        .instructions("Answer questions.")
        .build()?;
    let suite = Suite {
        cases: vec![Case {
            name: "capital".into(),
            task: "Capital of France?".into(),
            checks: vec![Check::AnswerEquals("Paris".into())],
            rubric: Some("Is the answer correct?".into()),
        }],
        judge: Some(judge),
    };
    let report = suite.run_detailed(&agent).await;
    println!("{}", serde_json::to_string_pretty(&report)?);
    println!("pass rate: {:?}", report.pass_rate());
    Ok(())
}
