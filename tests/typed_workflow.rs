use std::path::PathBuf;

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::error::ModelError;
use tati::model::FinishReason;
use tati::output::OutputError;
use tati::workflow::{
    CheckpointError, CheckpointStore, FailureKind, FileCheckpointStore, RunId, Runnable,
    StepContext, StepError, TypedOutcome, TypedStep, TypedWorkflow,
};
use tokio_util::sync::CancellationToken;

struct TestStore(PathBuf);

impl TestStore {
    fn new(name: &str) -> Self {
        Self(std::env::temp_dir().join(format!("tati-typed-{}-{name}", std::process::id())))
    }

    fn store(&self) -> FileCheckpointStore {
        FileCheckpointStore::new(&self.0)
    }
}

impl Drop for TestStore {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Debug, Deserialize, JsonSchema, Serialize)]
struct Request {
    amount: u64,
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(tag = "outcome")]
enum Decision {
    Approved { amount: u64 },
    Rejected { reason: String },
}

struct Decide;

#[async_trait]
impl TypedStep for Decide {
    type Input = Request;
    type Output = Decision;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(&self, input: Request, _: &StepContext) -> Result<Decision, StepError> {
        Ok(if input.amount < 25 {
            Decision::Approved {
                amount: input.amount,
            }
        } else {
            Decision::Rejected {
                reason: "above threshold".into(),
            }
        })
    }
}

#[tokio::test]
async fn returns_a_business_rejection_as_a_typed_result() {
    let dir = TestStore::new("rejection");
    let store = dir.store();
    let workflow = TypedWorkflow::builder("refund")
        .then(Decide)
        .build()
        .unwrap();
    let entry: &dyn Runnable<Request, Decision> = &workflow;
    let result = entry
        .run(
            &RunId::new("run").unwrap(),
            &store,
            &Request { amount: 25 },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(
        result,
        TypedOutcome::Completed(Decision::Rejected { reason }) if reason == "above threshold"
    ));
}

struct Arm {
    name: &'static str,
    expected: u64,
}

#[async_trait]
impl TypedStep for Arm {
    type Input = Request;
    type Output = Request;

    fn name(&self) -> &str {
        self.name
    }

    async fn run(&self, input: Request, _: &StepContext) -> Result<Request, StepError> {
        assert_eq!(input.amount, self.expected);
        Ok(input)
    }
}

#[tokio::test]
async fn runs_only_the_selected_typed_branch_arm() {
    let dir = TestStore::new("branch");
    let workflow = TypedWorkflow::builder("refund")
        .branch(
            "route",
            |input: &Request| (input.amount == 9).then(|| "selected".into()),
            vec![
                Box::new(Arm {
                    name: "unselected",
                    expected: 0,
                }),
                Box::new(Arm {
                    name: "selected",
                    expected: 9,
                }),
            ],
        )
        .then(Decide)
        .build()
        .unwrap();
    let result = workflow
        .run(
            &RunId::new("run").unwrap(),
            &dir.store(),
            &Request { amount: 9 },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        result,
        TypedOutcome::Completed(Decision::Approved { amount: 9 })
    );
}

struct ChangedDecision;

#[async_trait]
impl TypedStep for ChangedDecision {
    type Input = Request;
    type Output = String;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(&self, _: Request, _: &StepContext) -> Result<String, StepError> {
        panic!("a schema mismatch must stop before dispatch")
    }
}

#[tokio::test]
async fn changed_branch_arm_schema_refuses_resume_before_dispatch() {
    let dir = TestStore::new("schema");
    let store = dir.store();
    let run = RunId::new("run").unwrap();
    let request = Request { amount: 25 };
    let original = TypedWorkflow::builder("refund")
        .branch("route", |_: &Request| None, vec![Box::new(Decide)])
        .build()
        .unwrap();
    let first = original
        .run(&run, &store, &request, CancellationToken::new())
        .await
        .unwrap();
    assert!(matches!(first, TypedOutcome::Failed { .. }));

    let changed = TypedWorkflow::builder("refund")
        .branch(
            "route",
            |_: &Request| Some("decide".into()),
            vec![Box::new(ChangedDecision)],
        )
        .build()
        .unwrap();
    let error = changed
        .run(&run, &store, &request, CancellationToken::new())
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        CheckpointError::Mismatch(reason) if reason == "step schema changed: decide"
    ));
}

#[derive(Deserialize, JsonSchema, Serialize)]
struct InvalidEdge {
    #[schemars(range(min = 1))]
    amount: u64,
}

struct ProduceEdge(u64);

#[async_trait]
impl TypedStep for ProduceEdge {
    type Input = Request;
    type Output = InvalidEdge;

    fn name(&self) -> &str {
        "produce"
    }

    async fn run(&self, _: Request, _: &StepContext) -> Result<InvalidEdge, StepError> {
        Ok(InvalidEdge { amount: self.0 })
    }
}

struct ReadEdge;

#[async_trait]
impl TypedStep for ReadEdge {
    type Input = InvalidEdge;
    type Output = u64;

    fn name(&self) -> &str {
        "read"
    }

    async fn run(&self, _: InvalidEdge, _: &StepContext) -> Result<u64, StepError> {
        panic!("invalid data must stop before dispatch")
    }
}

#[tokio::test]
async fn invalid_branch_output_stops_at_the_edge() {
    let dir = TestStore::new("invalid-edge");
    let workflow = TypedWorkflow::builder("refund")
        .branch(
            "route",
            |_: &Request| Some("produce".into()),
            vec![Box::new(ProduceEdge(0))],
        )
        .then(ReadEdge)
        .build()
        .unwrap();
    let result = workflow
        .run(
            &RunId::new("run").unwrap(),
            &dir.store(),
            &Request { amount: 9 },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(matches!(
        result,
        TypedOutcome::Failed {
            step,
            kind: FailureKind::InvalidInput,
            error: StepError::InvalidOutput(_),
            ..
        } if step == "route"
    ));
}

struct RetryDecide;

#[async_trait]
impl TypedStep for RetryDecide {
    type Input = Request;
    type Output = Decision;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(&self, input: Request, ctx: &StepContext) -> Result<Decision, StepError> {
        if ctx.attempt() == Some(1) {
            return Err(StepError::RecoveryRequired {
                operation: "refund-write".into(),
            });
        }
        assert_eq!(ctx.attempt(), Some(2));
        Decide.run(input, ctx).await
    }
}

async fn check_retry_without_repeating_completed_work(legacy: bool) {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Intake(Arc<AtomicUsize>);

    #[async_trait]
    impl TypedStep for Intake {
        type Input = Request;
        type Output = Request;

        fn name(&self) -> &str {
            "intake"
        }

        async fn run(&self, input: Request, _: &StepContext) -> Result<Request, StepError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(Request {
                amount: input.amount + 1,
            })
        }
    }

    let dir = TestStore::new(if legacy { "legacy" } else { "retry" });
    let store = dir.store();
    let run = RunId::new("run").unwrap();
    let request = Request { amount: 7 };
    let calls = Arc::new(AtomicUsize::new(0));
    let build = || {
        TypedWorkflow::builder("refund")
            .then(Intake(calls.clone()))
            .then(RetryDecide)
            .build()
            .unwrap()
    };
    let first = build()
        .run(&run, &store, &request, CancellationToken::new())
        .await
        .unwrap();
    assert!(matches!(
        first,
        TypedOutcome::Failed {
            step,
            kind: FailureKind::RecoveryRequired { operation },
            ..
        } if step == "decide" && operation == "refund-write"
    ));

    if legacy {
        let path = dir.0.join("run.json");
        let mut checkpoint: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        assert!(
            checkpoint
                .as_object_mut()
                .unwrap()
                .remove("schemas")
                .is_some()
        );
        std::fs::write(&path, serde_json::to_vec(&checkpoint).unwrap()).unwrap();
    }

    let second = build()
        .run(&run, &dir.store(), &request, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        second,
        TypedOutcome::Completed(Decision::Approved { amount: 8 })
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);

    if legacy {
        let changed = TypedWorkflow::builder("refund")
            .then(Intake(calls.clone()))
            .then(ChangedDecision)
            .build()
            .unwrap();
        assert!(matches!(
            changed.run(&run, &store, &request, CancellationToken::new()).await,
            Err(CheckpointError::Mismatch(reason))
                if reason == "step schema changed: decide"
        ));
    }
}

#[tokio::test]
async fn reuses_completed_outputs_after_failure() {
    check_retry_without_repeating_completed_work(false).await;
}

#[tokio::test]
async fn resumes_legacy_checkpoints_with_no_schema_identity() {
    check_retry_without_repeating_completed_work(true).await;
}

struct CancelInFlight(CancellationToken);

#[async_trait]
impl TypedStep for CancelInFlight {
    type Input = Request;
    type Output = Decision;

    fn name(&self) -> &str {
        "decide"
    }

    async fn run(&self, _: Request, ctx: &StepContext) -> Result<Decision, StepError> {
        assert_eq!(
            ctx.attempt(),
            Some(1),
            "a cancelled run must not dispatch again"
        );
        self.0.cancel();
        std::future::pending().await
    }
}

#[tokio::test]
async fn returns_cancelled_for_in_flight_and_persisted_cancellation() {
    let dir = TestStore::new("cancel");
    let store = dir.store();
    let run = RunId::new("run").unwrap();
    let request = Request { amount: 7 };
    let token = CancellationToken::new();
    let workflow = TypedWorkflow::builder("refund")
        .then(CancelInFlight(token.clone()))
        .build()
        .unwrap();
    let first = workflow.run(&run, &store, &request, token).await.unwrap();
    assert_eq!(first, TypedOutcome::Cancelled);
    let second = workflow
        .run(&run, &store, &request, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(second, TypedOutcome::Cancelled);
}

#[derive(Deserialize, JsonSchema, Serialize)]
struct Label {
    #[schemars(extend("format" = "email"))]
    text: String,
}

struct ReadLabel;

#[async_trait]
impl TypedStep for ReadLabel {
    type Input = Label;
    type Output = String;

    fn name(&self) -> &str {
        "read"
    }

    async fn run(&self, input: Label, _: &StepContext) -> Result<String, StepError> {
        Ok(input.text)
    }
}

#[tokio::test]
async fn formats_are_annotations_even_with_full_schema_validation() {
    let dir = TestStore::new("format");
    let workflow = TypedWorkflow::builder("label")
        .then(ReadLabel)
        .build()
        .unwrap();
    let result = workflow
        .run(
            &RunId::new("run").unwrap(),
            &dir.store(),
            &Label {
                text: "unknown".into(),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(result, TypedOutcome::Completed("unknown".into()));
}

struct ErrorStep(StepError);

#[async_trait]
impl TypedStep for ErrorStep {
    type Input = Request;
    type Output = Decision;

    fn name(&self) -> &str {
        "agent"
    }

    async fn run(&self, _: Request, _: &StepContext) -> Result<Decision, StepError> {
        Err(self.0.clone())
    }
}

#[tokio::test]
async fn keeps_agent_errors_and_pauses_in_distinct_outcomes() {
    let dir = TestStore::new("outcomes");
    let store = dir.store();
    let interrupt = serde_json::from_value(json!({
        "id": "approval-1",
        "name": "approval",
        "reason": "approve refund",
        "call": { "id": "refund-1", "name": "refund", "arguments": {} },
        "agent": "billing",
    }))
    .unwrap();
    let cases = [
        (
            StepError::Model(ModelError::InvalidOutput {
                message: "expected a decision".into(),
                reply: "unknown".into(),
            }),
            Some(FailureKind::InvalidModelOutput {
                reply: Some("unknown".into()),
            }),
        ),
        (
            StepError::Output(OutputError::Empty),
            Some(FailureKind::InvalidModelOutput { reply: None }),
        ),
        (
            StepError::Output(OutputError::Model(ModelError::InvalidOutput {
                message: "expected JSON".into(),
                reply: "plain text".into(),
            })),
            Some(FailureKind::InvalidModelOutput {
                reply: Some("plain text".into()),
            }),
        ),
        (
            StepError::Output(OutputError::Model(ModelError::Transport(
                "connection lost".into(),
            ))),
            Some(FailureKind::Model),
        ),
        (
            StepError::Model(ModelError::Transport("connection lost".into())),
            Some(FailureKind::Model),
        ),
        (
            StepError::Incomplete(FinishReason::IterationLimit),
            Some(FailureKind::Incomplete(FinishReason::IterationLimit)),
        ),
        (StepError::Paused(vec![interrupt]), None),
    ];
    for (index, (error, kind)) in cases.into_iter().enumerate() {
        let workflow = TypedWorkflow::builder("refund")
            .then(ErrorStep(error.clone()))
            .build()
            .unwrap();
        let result = workflow
            .run(
                &RunId::new(format!("run-{index}")).unwrap(),
                &store,
                &Request { amount: 10 },
                CancellationToken::new(),
            )
            .await
            .unwrap();
        let expected = match (kind, error) {
            (Some(kind), error) => TypedOutcome::Failed {
                step: "agent".into(),
                kind,
                error,
            },
            (None, StepError::Paused(questions)) => TypedOutcome::Paused(questions),
            _ => unreachable!("a missing failure kind marks a pause"),
        };
        assert_eq!(result, expected);
    }
}

#[tokio::test]
async fn invalid_saved_edge_stops_before_the_branch_selector() {
    let dir = TestStore::new("saved-edge");
    let store = dir.store();
    let workflow = TypedWorkflow::builder("refund")
        .then(ProduceEdge(1))
        .branch(
            "route",
            |input: &InvalidEdge| {
                assert!(input.amount >= 1, "invalid input reached the selector");
                None
            },
            vec![Box::new(ReadEdge)],
        )
        .build()
        .unwrap();
    let run = RunId::new("run").unwrap();
    let request = Request { amount: 9 };
    let token = CancellationToken::new();
    let first = workflow
        .run(&run, &store, &request, token.clone())
        .await
        .unwrap();
    assert!(matches!(
        first,
        TypedOutcome::Failed {
            kind: FailureKind::Other,
            ..
        }
    ));

    let mut saved = store.load(&run).await.unwrap().unwrap();
    saved.completed[0].output = json!({ "amount": 0 });
    store.save(&run, &saved).await.unwrap();
    let second = workflow.run(&run, &store, &request, token).await.unwrap();
    assert!(matches!(
        second,
        TypedOutcome::Failed {
            step,
            kind: FailureKind::InvalidInput,
            error: StepError::InvalidInput(_),
            ..
        } if step == "route"
    ));
}

#[tokio::test]
async fn invalid_saved_completion_fails_typed_decoding() {
    let dir = TestStore::new("saved-result");
    let store = dir.store();
    let workflow = TypedWorkflow::builder("refund")
        .then(Decide)
        .build()
        .unwrap();
    let run = RunId::new("run").unwrap();
    let request = Request { amount: 9 };
    let token = CancellationToken::new();
    let first = workflow
        .run(&run, &store, &request, token.clone())
        .await
        .unwrap();
    assert_eq!(
        first,
        TypedOutcome::Completed(Decision::Approved { amount: 9 })
    );

    let mut saved = store.load(&run).await.unwrap().unwrap();
    saved.completed[0].output = json!({ "outcome": "unknown" });
    store.save(&run, &saved).await.unwrap();
    let second = workflow.run(&run, &store, &request, token).await.unwrap();
    assert!(matches!(
        second,
        TypedOutcome::Failed {
            step,
            kind: FailureKind::InvalidInput,
            error: StepError::Decode(_),
            ..
        } if step == "decide"
    ));
}
