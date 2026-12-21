//! Run a typed workflow twice against one file checkpoint.
//! cargo run --example typed_workflow

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tati::workflow::{
    FileCheckpointStore, RunId, Runnable, StepContext, StepError, TypedOutcome, TypedStep,
    TypedWorkflow,
};
use tokio_util::sync::CancellationToken;

#[derive(Deserialize, JsonSchema, Serialize)]
struct RefundRequest {
    amount: u64,
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "outcome")]
enum Decision {
    Approved { amount: u64 },
    Rejected { reason: String },
}

struct RefundPolicy;

#[async_trait]
impl TypedStep for RefundPolicy {
    type Input = RefundRequest;
    type Output = Decision;

    fn name(&self) -> &str {
        "refund_policy"
    }

    async fn run(&self, input: RefundRequest, _: &StepContext) -> Result<Decision, StepError> {
        Ok(if input.amount <= 20 {
            Decision::Approved {
                amount: input.amount,
            }
        } else {
            Decision::Rejected {
                reason: "above the automatic refund limit".into(),
            }
        })
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::temp_dir().join(format!(
        "tati-typed-workflow-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)?
            .as_nanos()
    ));
    let store = FileCheckpointStore::new(dir);
    let workflow = TypedWorkflow::builder("refund")
        .version("refund-v1")
        .then(RefundPolicy)
        .build()?;
    let entry: &dyn Runnable<RefundRequest, Decision> = &workflow;
    let run = RunId::new("refund-1")?;
    let request = RefundRequest { amount: 25 };

    for _ in 0..2 {
        match entry
            .run(&run, &store, &request, CancellationToken::new())
            .await?
        {
            TypedOutcome::Completed(Decision::Rejected { reason }) => {
                println!("Refund rejected: {reason}");
            }
            outcome => println!("{outcome:?}"),
        }
    }

    tokio::fs::remove_dir_all(store.dir()).await?;
    Ok(())
}
