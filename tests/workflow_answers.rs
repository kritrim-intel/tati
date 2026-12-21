use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tati::workflow::{
    Answers, CheckpointError, CheckpointStatus, CheckpointStore, FileCheckpointStore, RunId,
    Runnable, StepContext, StepError, TypedOutcome, TypedStep, TypedWorkflow,
};
use tokio_util::sync::CancellationToken;

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
struct Verdict {
    approved: bool,
    #[serde(default)]
    amount: Option<i64>,
    #[serde(default)]
    address: Option<std::net::IpAddr>,
}

struct TestDir(std::path::PathBuf);

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Review(&'static AtomicUsize);

#[async_trait]
impl TypedStep for Review {
    type Input = String;
    type Output = Verdict;

    fn name(&self) -> &str {
        "review"
    }

    async fn run(&self, proposal: String, ctx: &StepContext) -> Result<Verdict, StepError> {
        self.0.fetch_add(1, Ordering::SeqCst);
        ctx.request("verdict", "v1", proposal)
    }
}

// An unrelated child can briefly inherit open checkpoint claims between fork and exec.
static PROCESS_TEST: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn validates_a_persisted_request_before_dispatching_the_step_again() {
    let _guard = PROCESS_TEST.lock().await;
    static DISPATCHES: AtomicUsize = AtomicUsize::new(0);
    let dir = TestDir(std::env::temp_dir().join(format!("tati-answers-{}", std::process::id())));
    let run = RunId::new("support-42").unwrap();
    let input = "Refund requested".to_owned();
    let store = FileCheckpointStore::new(&dir.0);
    let workflow = || {
        TypedWorkflow::<String, _>::builder("support")
            .then(Review(&DISPATCHES))
            .build()
            .unwrap()
    };

    let TypedOutcome::AwaitingAnswers(requests) = workflow()
        .run(&run, &store, &input, CancellationToken::new())
        .await
        .unwrap()
    else {
        panic!("expected a human request")
    };
    let request = &requests[0];
    assert_eq!(request.name, "verdict");
    assert_eq!(request.version, "v1");
    assert_eq!(request.reason, json!("Refund requested"));
    assert_eq!(request.schema["properties"]["approved"]["type"], "boolean");

    let store = FileCheckpointStore::new(&dir.0);
    let rebuilt = workflow();
    let runner: &dyn Runnable<String, Verdict> = &rebuilt;
    let approved = json!({"approved": true, "address": "127.0.0.1"});
    for answers in [
        vec![(request.id.clone(), json!({"approved": "yes"}))],
        vec![(
            request.id.clone(),
            json!({"approved": true, "address": "invalid-ip"}),
        )],
        vec![(request.id.clone(), json!({"approved": true, "amount": 1.0}))],
        vec![(
            request.id.clone(),
            json!({"approved": true, "amount": u64::MAX}),
        )],
        vec![("stale".into(), approved.clone())],
        vec![
            (request.id.clone(), approved.clone()),
            (request.id.clone(), approved.clone()),
        ],
    ] {
        let answers: Answers = answers.into_iter().collect();
        assert!(matches!(
            runner
                .resume(&run, &store, &input, answers, CancellationToken::new())
                .await,
            Err(CheckpointError::InvalidAnswers(_))
        ));
    }
    let inspection = store.inspect(&run).await.unwrap().unwrap();
    assert_eq!(inspection.status, CheckpointStatus::Paused);
    assert_eq!(inspection.attempts, [1]);
    assert_eq!(DISPATCHES.load(Ordering::SeqCst), 1);

    let cached = runner
        .run(&run, &store, &input, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(cached, TypedOutcome::AwaitingAnswers(requests.clone()));
    let answer = |value| [(request.id.clone(), value)].into_iter().collect();
    assert_eq!(
        runner
            .resume(
                &run,
                &store,
                &input,
                answer(approved.clone()),
                CancellationToken::new()
            )
            .await
            .unwrap(),
        TypedOutcome::Completed(Verdict {
            approved: true,
            amount: None,
            address: Some("127.0.0.1".parse().unwrap()),
        })
    );
    for value in [approved, json!({"approved": false})] {
        assert!(matches!(
            runner
                .resume(
                    &run,
                    &store,
                    &input,
                    answer(value),
                    CancellationToken::new()
                )
                .await,
            Err(CheckpointError::InvalidAnswers(_))
        ));
    }
    assert_eq!(DISPATCHES.load(Ordering::SeqCst), 2);
}

struct Draft(std::path::PathBuf);

#[async_trait]
impl TypedStep for Draft {
    type Input = String;
    type Output = String;

    fn name(&self) -> &str {
        "draft"
    }

    async fn run(&self, input: String, _: &StepContext) -> Result<String, StepError> {
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(self.0.join("drafted"))
            .expect("the completed draft must be reused");
        Ok(input)
    }
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
enum HumanVerdict {
    Revise { feedback: String },
}

struct HumanReview {
    dir: std::path::PathBuf,
    worker: bool,
}

#[async_trait]
impl TypedStep for HumanReview {
    type Input = String;
    type Output = HumanVerdict;

    fn name(&self) -> &str {
        "human"
    }

    async fn run(&self, candidate: String, ctx: &StepContext) -> Result<Self::Output, StepError> {
        let verdict = ctx.request("verdict", "v1", candidate)?;
        if self.worker {
            let staging = self.dir.join("received.tmp");
            std::fs::write(&staging, serde_json::to_string(&verdict).unwrap()).unwrap();
            std::fs::rename(staging, self.dir.join("received")).unwrap();
            std::future::pending::<()>().await;
        }
        Ok(verdict)
    }
}

#[tokio::test]
async fn accepted_typed_verdict_survives_killing_the_dispatched_process() {
    use std::{process::Command, time::Duration};
    let _guard = PROCESS_TEST.lock().await;

    let launch = "TATI_TYPED_ANSWER_WORKER";
    let worker_path = std::env::var_os(launch);
    let worker = worker_path.is_some();
    let dir = TestDir(worker_path.map(Into::into).unwrap_or_else(|| {
        std::env::temp_dir().join(format!("tati-answer-kill-{}", std::process::id()))
    }));
    std::fs::create_dir_all(&dir.0).unwrap();
    let runner = TypedWorkflow::<String, _>::builder("durable-review")
        .then(Draft(dir.0.clone()))
        .then(HumanReview {
            dir: dir.0.clone(),
            worker,
        })
        .build()
        .unwrap();
    let store = FileCheckpointStore::new(&dir.0);
    let run = RunId::new("repair-42").unwrap();
    let input = "proposed".to_owned();
    let verdict = HumanVerdict::Revise {
        feedback: "Add a source".into(),
    };
    let run_workflow = || runner.run(&run, &store, &input, CancellationToken::new());
    let TypedOutcome::AwaitingAnswers(requests) = run_workflow().await.unwrap() else {
        panic!("expected an active verdict request");
    };
    if worker {
        let answers = [(
            requests[0].id.clone(),
            serde_json::to_value(&verdict).unwrap(),
        )]
        .into_iter()
        .collect();
        let _ = runner
            .resume(&run, &store, &input, answers, CancellationToken::new())
            .await
            .unwrap();
        panic!("the worker should block after receiving its answer");
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "accepted_typed_verdict_survives_killing_the_dispatched_process",
        ])
        .env(launch, &dir.0)
        .spawn()
        .unwrap();
    let marker = dir.0.join("received");
    let reached = tokio::time::timeout(Duration::from_secs(10), async {
        while !marker.exists() && child.try_wait().unwrap().is_none() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let _ = child.kill();
    assert!(!child.wait().unwrap().success());
    reached.expect("worker must reach its crash boundary");
    assert_eq!(
        serde_json::from_slice::<HumanVerdict>(&std::fs::read(marker).unwrap()).unwrap(),
        verdict
    );
    let inspection = store.inspect(&run).await.unwrap().unwrap();
    assert_eq!(inspection.status, CheckpointStatus::Running);
    assert_eq!(inspection.attempts, [1, 2]);
    assert_eq!(
        run_workflow().await.unwrap(),
        TypedOutcome::Completed(verdict)
    );
    assert_eq!(store.inspect(&run).await.unwrap().unwrap().attempts, [1, 3]);
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
struct Confirmed {
    #[serde(deserialize_with = "confirmation")]
    #[schemars(with = "String")]
    confirmation: String,
}

fn confirmation<'de, D: serde::Deserializer<'de>>(input: D) -> Result<String, D::Error> {
    let value = String::deserialize(input)?;
    if value == "confirm" {
        Ok(value)
    } else {
        Err(serde::de::Error::custom("expected the word confirm"))
    }
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Serialize)]
struct Confirmation {
    reviewer: String,
    verdict: Confirmed,
}

struct Confirm;

#[async_trait]
impl TypedStep for Confirm {
    type Input = String;
    type Output = Confirmation;

    fn name(&self) -> &str {
        "confirm"
    }

    async fn run(&self, proposal: String, ctx: &StepContext) -> Result<Self::Output, StepError> {
        let reviewer = ctx.request("reviewer", "v1", &proposal)?;
        let verdict = ctx.request("verdict", "v1", &proposal)?;
        Ok(Confirmation { reviewer, verdict })
    }
}

#[tokio::test]
async fn a_decode_rejected_answer_can_be_replaced_without_resubmitting_previous_answers() {
    let _guard = PROCESS_TEST.lock().await;
    let dir =
        TestDir(std::env::temp_dir().join(format!("tati-decode-answer-{}", std::process::id())));
    let workflow = || {
        TypedWorkflow::builder("confirm")
            .then(Confirm)
            .build()
            .unwrap()
    };
    let store = FileCheckpointStore::new(&dir.0);
    let run = RunId::new("one").unwrap();
    let input = "Refund.".to_owned();
    let TypedOutcome::AwaitingAnswers(reviewer) = workflow()
        .run(&run, &store, &input, CancellationToken::new())
        .await
        .unwrap()
    else {
        panic!("expected reviewer request")
    };
    let TypedOutcome::AwaitingAnswers(verdict) = workflow()
        .resume(
            &run,
            &store,
            &input,
            [(reviewer[0].id.clone(), json!("Alex"))]
                .into_iter()
                .collect(),
            CancellationToken::new(),
        )
        .await
        .unwrap()
    else {
        panic!("expected verdict request")
    };
    let answer = |text| {
        [(verdict[0].id.clone(), json!({"confirmation": text}))]
            .into_iter()
            .collect()
    };
    assert!(matches!(
        workflow().resume(&run, &store, &input, answer("maybe"), CancellationToken::new()).await,
        Err(CheckpointError::InvalidAnswers(message))
            if message.contains(&verdict[0].id) && message.contains("expected the word confirm")
    ));

    let store = FileCheckpointStore::new(&dir.0);
    assert_eq!(
        store.inspect(&run).await.unwrap().unwrap().status,
        CheckpointStatus::Paused
    );
    assert_eq!(
        workflow()
            .run(&run, &store, &input, CancellationToken::new())
            .await
            .unwrap(),
        TypedOutcome::AwaitingAnswers(verdict.clone())
    );
    assert_eq!(
        workflow()
            .resume(
                &run,
                &store,
                &input,
                answer("confirm"),
                CancellationToken::new()
            )
            .await
            .unwrap(),
        TypedOutcome::Completed(Confirmation {
            reviewer: "Alex".into(),
            verdict: Confirmed {
                confirmation: "confirm".into()
            }
        })
    );
}
