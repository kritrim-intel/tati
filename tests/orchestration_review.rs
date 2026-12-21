#![cfg(feature = "orchestration")]

use std::sync::{Arc, Mutex};

use serde_json::json;
use tati::orchestration::{GenerationInput, Review, ReviewResult, Revision, Verdict};
use tati::workflow::{Workflow, function_step};
use tokio_util::sync::CancellationToken;

// An unrelated child can briefly inherit open checkpoint claims between fork and exec.
static PROCESS_TEST: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

#[tokio::test]
async fn revision_feedback_reaches_the_generator_and_only_an_accepted_candidate_completes() {
    let calls = Arc::new(Mutex::new(Vec::new()));
    let recorded = calls.clone();
    let review = Review::new(
        function_step("draft", move |input, _| {
            let input: GenerationInput = serde_json::from_value(input).unwrap();
            let recorded = recorded.clone();
            async move {
                recorded.lock().unwrap().push(input.clone());
                Ok(json!(if input.revision.is_some() {
                    "source quote"
                } else {
                    "invented quote"
                }))
            }
        }),
        |candidate, _| {
            Ok(if candidate == "source quote" {
                Verdict::Accept
            } else {
                Verdict::Revise {
                    feedback: "quote the source".into(),
                }
            })
        },
    );
    let events = Arc::new(Mutex::new(Vec::new()));
    let observed = events.clone();
    let workflow = review
        .max_revisions(1)
        .append_to(Workflow::builder("extract").observer(move |event| {
            if matches!(
                event.kind,
                tati::workflow::WorkflowEventKind::StepFinished(_)
            ) {
                observed.lock().unwrap().push(event.clone());
            }
        }))
        .build()
        .unwrap();
    let dir = std::env::temp_dir().join(format!("tati-review-trace-{}", std::process::id()));
    let store = tati::workflow::FileCheckpointStore::new(&dir);
    let run = tati::workflow::RunId::new("review-trace").unwrap();
    let result = workflow
        .run_resumable(&run, &store, json!("context"), CancellationToken::new())
        .await
        .unwrap();
    std::fs::remove_dir_all(dir).unwrap();
    {
        let events = events.lock().unwrap();
        let reviewed: Vec<_> = events
            .iter()
            .filter(|event| event.step.starts_with("draft.review."))
            .collect();
        assert_eq!(
            reviewed
                .iter()
                .map(|event| event.step.as_str())
                .collect::<Vec<_>>(),
            ["draft.review.1", "draft.review.2"]
        );
        assert!(reviewed.iter().all(|event| event.workflow == "extract"
            && event.run_id.as_ref() == Some(&run)
            && event.attempt == Some(1)));
        assert!(!format!("{reviewed:?}").contains("source quote"));
    }
    let result: ReviewResult = serde_json::from_value(result.value().unwrap().clone()).unwrap();
    assert_eq!(
        result,
        ReviewResult::Accepted {
            candidate: json!("source quote"),
            rounds: 2
        }
    );
    assert_eq!(
        *calls.lock().unwrap(),
        [
            GenerationInput {
                input: json!("context"),
                revision: None
            },
            GenerationInput {
                input: json!("context"),
                revision: Some(Revision {
                    candidate: json!("invented quote"),
                    feedback: "quote the source".into()
                })
            },
        ]
    );
}

#[tokio::test]
async fn the_review_budget_counts_model_usage_and_blocks_unreviewed_output() {
    use tati::{
        agent::Agent,
        message::Usage,
        orchestration::OnExhausted,
        runtime::RunLimits,
        testing::{MockModel, Turn},
        workflow::{AgentStep, StepError, StepOutcome},
    };

    let usage = Usage {
        input_tokens: 4,
        output_tokens: 2,
        cached_tokens: 1,
    };
    let model = Arc::new(MockModel::new([Turn::text("unreviewed").with_usage(usage)]));
    let agent = Arc::new(
        Agent::builder("budget", model)
            .instructions("Draft a response.")
            .build()
            .unwrap(),
    );
    let workflow = Review::new(AgentStep::new("draft", agent), |_, _| {
        panic!("a candidate produced at the budget limit cannot be accepted")
    })
    .token_limits(RunLimits::default().total_tokens(6))
    .on_exhausted(OnExhausted::ReturnLast)
    .append_to(Workflow::builder("budget"))
    .build()
    .unwrap();

    let result = workflow
        .run_measured(json!("input"), CancellationToken::new())
        .await;
    assert_eq!(result.usage, usage);
    assert!(!result.usage_incomplete);
    assert_eq!(
        result.outcome.step("draft.review.1"),
        Some(&StepOutcome::Failed(StepError::ReviewBudgetExhausted))
    );
}

#[tokio::test]
async fn revision_cap_and_identical_candidate_stalls_return_explicit_exhaustion() {
    use tati::{
        orchestration::{Exhaustion, OnExhausted},
        workflow::{StepError, StepOutcome},
    };

    let revise = |_: &serde_json::Value, _: &tati::workflow::StepContext| {
        Ok(Verdict::Revise {
            feedback: "change it".into(),
        })
    };
    let capped = Review::new(
        function_step("draft", |_, _| async { Ok(json!(null)) }),
        revise,
    )
    .max_revisions(0)
    .append_to(Workflow::builder("capped"))
    .build()
    .unwrap();
    let result = capped.run(json!("context"), CancellationToken::new()).await;
    assert_eq!(
        result.step("draft.review.1"),
        Some(&StepOutcome::Failed(StepError::ReviewRoundLimit))
    );

    let stalled = Review::new(
        function_step("draft", |_, _| async { Ok(json!(null)) }),
        move |candidate, ctx| {
            assert_eq!(
                ctx.step(),
                "draft.review.1",
                "same candidate must not be reviewed again"
            );
            revise(candidate, ctx)
        },
    )
    .on_exhausted(OnExhausted::ReturnLast)
    .append_to(Workflow::builder("stalled"))
    .build()
    .unwrap();
    let result = stalled
        .run(json!("context"), CancellationToken::new())
        .await;
    assert_eq!(
        serde_json::from_value::<ReviewResult>(result.value().unwrap().clone()).unwrap(),
        ReviewResult::Unaccepted {
            candidate: json!(null),
            rounds: 2,
            cause: Exhaustion::Stalled
        }
    );
}

#[tokio::test]
async fn a_reject_verdict_and_reviewer_error_fail_even_when_return_last_is_configured() {
    use tati::{
        orchestration::OnExhausted,
        workflow::{StepError, StepOutcome},
    };
    for (verdict, expected) in [
        (
            Ok(Verdict::Reject {
                reason: "policy".into(),
            }),
            StepError::ReviewRejected {
                reason: "policy".into(),
            },
        ),
        (
            Err(StepError::Failed("rule engine unavailable".into())),
            StepError::ReviewerFailed("rule engine unavailable".into()),
        ),
    ] {
        let workflow = Review::new(
            function_step("draft", |_, _| async { Ok(json!("draft")) }),
            move |_, _| verdict.clone(),
        )
        .on_exhausted(OnExhausted::ReturnLast)
        .append_to(Workflow::builder("fail-closed"))
        .build()
        .unwrap();
        let result = workflow
            .run(json!("context"), CancellationToken::new())
            .await;
        assert_eq!(
            result.step("draft.review.1"),
            Some(&StepOutcome::Failed(expected))
        );
        assert!(result.value().is_none());
    }
}

#[tokio::test]
async fn a_human_revision_saved_before_a_kill_is_reused_and_the_next_round_gets_a_new_request() {
    let _guard = PROCESS_TEST.lock().await;
    use std::{process::Command, time::Duration};
    use tati::workflow::{FileCheckpointStore, RunId, StepOutcome};

    let launch = "TATI_REVIEW_ROUND_WORKER";
    let worker_path = std::env::var_os(launch);
    let worker = worker_path.is_some();
    let dir = worker_path
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::env::temp_dir().join(format!("tati-review-kill-{}", std::process::id()))
        });
    let store = FileCheckpointStore::new(&dir);
    let run = RunId::new("recover-review").unwrap();
    let input = json!("context");
    let generator_dir = dir.clone();
    let generator = function_step("draft", move |input, _| {
        let dir = generator_dir.clone();
        async move {
            let input: GenerationInput = serde_json::from_value(input).unwrap();
            match input.revision {
                None => {
                    std::fs::OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(dir.join("first-draft"))
                        .expect("reuse the completed initial generation");
                    Ok(json!("initial"))
                }
                Some(revision) => {
                    assert_eq!(
                        revision,
                        Revision {
                            candidate: json!("initial"),
                            feedback: "Use source text".into()
                        }
                    );
                    if worker {
                        std::fs::write(dir.join("revising"), "").unwrap();
                        std::future::pending::<()>().await;
                    }
                    Ok(json!("with source"))
                }
            }
        }
    });
    let workflow = Review::new(generator, |value, ctx| ctx.request("verdict", "v1", value))
        .append_to(Workflow::builder("durable-review"))
        .build()
        .unwrap();
    let run_workflow =
        || workflow.run_resumable(&run, &store, input.clone(), CancellationToken::new());
    let first = run_workflow().await.unwrap();
    let Some(StepOutcome::AwaitingAnswers(requests)) = first.step("draft.review.1") else {
        panic!("expected first human verdict");
    };
    let first_id = &requests[0].id;

    if worker {
        let answer = [(
            first_id.clone(),
            json!({"verdict": "revise", "feedback": "Use source text"}),
        )]
        .into_iter()
        .collect();
        let _ = workflow
            .resume(&run, &store, input, answer, CancellationToken::new())
            .await
            .unwrap();
        panic!("worker must block during second generation");
    }
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "a_human_revision_saved_before_a_kill_is_reused_and_the_next_round_gets_a_new_request",
        ])
        .env(launch, &dir)
        .spawn()
        .unwrap();
    let reached = tokio::time::timeout(Duration::from_secs(10), async {
        while !dir.join("revising").exists() && child.try_wait().unwrap().is_none() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    let _ = child.kill();
    assert!(!child.wait().unwrap().success());
    reached.expect("worker must reach its crash boundary");
    assert!(
        dir.join("revising").is_file(),
        "worker exited before reaching round two"
    );
    let second = run_workflow().await.unwrap();
    let Some(StepOutcome::AwaitingAnswers(requests)) = second.step("draft.review.2") else {
        panic!("expected a new human verdict");
    };
    assert_ne!(&requests[0].id, first_id);
    assert_eq!(requests[0].reason, json!("with source"));
    let stale = [(first_id.clone(), json!({"verdict": "accept"}))]
        .into_iter()
        .collect();
    assert!(matches!(
        workflow
            .resume(&run, &store, input.clone(), stale, CancellationToken::new())
            .await,
        Err(tati::workflow::CheckpointError::InvalidAnswers(_))
    ));
    let answer = [(requests[0].id.clone(), json!({"verdict": "accept"}))]
        .into_iter()
        .collect();
    let result = workflow
        .resume(&run, &store, input, answer, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        serde_json::from_value::<ReviewResult>(result.value().unwrap().clone()).unwrap(),
        ReviewResult::Accepted {
            candidate: json!("with source"),
            rounds: 2
        }
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn review_token_limits_include_generations_saved_before_a_human_pause() {
    let _guard = PROCESS_TEST.lock().await;
    use tati::{
        agent::Agent,
        message::Usage,
        runtime::RunLimits,
        testing::{MockModel, Turn},
        workflow::{AgentStep, FileCheckpointStore, RunId, StepError, StepOutcome},
    };

    let dir = std::env::temp_dir().join(format!("tati-review-budget-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let run = RunId::new("durable-budget").unwrap();
    let input = json!("context");
    let spend = Usage {
        input_tokens: 3,
        output_tokens: 1,
        cached_tokens: 0,
    };
    let workflow = |candidate| {
        let model = Arc::new(MockModel::new([Turn::text(candidate).with_usage(spend)]));
        let agent = Arc::new(
            Agent::builder("budget", model)
                .instructions("Draft a response.")
                .build()
                .unwrap(),
        );
        Review::new(AgentStep::new("draft", agent), |value, ctx| {
            assert_eq!(
                ctx.step(),
                "draft.review.1",
                "the second generation exceeds the budget"
            );
            ctx.request("verdict", "v1", value)
        })
        .token_limits(RunLimits::default().total_tokens(8))
        .append_to(Workflow::builder("durable-budget"))
        .build()
        .unwrap()
    };
    let first = workflow("initial")
        .run_resumable_measured(&run, &store, input.clone(), CancellationToken::new())
        .await
        .unwrap();
    let Some(StepOutcome::AwaitingAnswers(requests)) = first.outcome.step("draft.review.1") else {
        panic!("expected human review before reaching the budget");
    };
    assert_eq!(first.usage, spend);
    let answers = [(
        requests[0].id.clone(),
        json!({"verdict": "revise", "feedback": "make it shorter"}),
    )]
    .into_iter()
    .collect();
    let second = workflow("shorter")
        .resume_measured(&run, &store, input, answers, CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(
        second.usage, spend,
        "only new usage is forwarded to the workflow"
    );
    assert!(second.usage_incomplete);
    assert_eq!(
        second.outcome.step("draft.review.2"),
        Some(&StepOutcome::Failed(StepError::ReviewBudgetExhausted))
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn nonconsecutive_candidates_apply_the_stall_policy() {
    use tati::orchestration::{Exhaustion, OnExhausted};
    let generated = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls = generated.clone();
    let workflow = Review::new(
        function_step("cyclic", move |_, _| {
            let count = calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            async move { Ok(json!(["A", "B"][count % 2])) }
        }),
        |_, ctx| {
            Ok(Verdict::Revise {
                feedback: format!("Revise {}", ctx.step()),
            })
        },
    )
    .max_revisions(3)
    .on_exhausted(OnExhausted::ReturnLast)
    .append_to(Workflow::builder("cyclic"))
    .build()
    .unwrap();
    let result = workflow
        .run(json!("context"), CancellationToken::new())
        .await;
    assert_eq!(
        serde_json::from_value::<ReviewResult>(result.value().unwrap().clone()).unwrap(),
        ReviewResult::Unaccepted {
            candidate: json!("A"),
            rounds: 3,
            cause: Exhaustion::Stalled
        }
    );
    assert_eq!(generated.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn cached_generation_after_a_failed_checkpoint_save_counts_against_the_review_budget() {
    use async_trait::async_trait;
    use std::sync::atomic::{AtomicBool, Ordering};
    use tati::{
        agent::Agent,
        message::Usage,
        runtime::RunLimits,
        session::FileSessionStore,
        testing::{MockModel, Turn},
        workflow::{
            AgentStep, Checkpoint, CheckpointClaim, CheckpointError, CheckpointStore,
            FileCheckpointStore, RunId, StepError, StepOutcome,
        },
    };

    struct FailGenerationSave {
        store: FileCheckpointStore,
        fail: AtomicBool,
    }

    #[async_trait]
    impl CheckpointStore for FailGenerationSave {
        async fn claim(&self, run: &RunId) -> Result<Box<dyn CheckpointClaim>, CheckpointError> {
            self.store.claim(run).await
        }

        async fn load(&self, run: &RunId) -> Result<Option<Checkpoint>, CheckpointError> {
            self.store.load(run).await
        }

        async fn save(&self, run: &RunId, checkpoint: &Checkpoint) -> Result<(), CheckpointError> {
            if checkpoint
                .completed
                .last()
                .is_some_and(|entry| entry.name == "draft.generate.1")
                && self.fail.swap(false, Ordering::SeqCst)
            {
                return Err(CheckpointError::Store(
                    "generation checkpoint interrupted".into(),
                ));
            }
            self.store.save(run, checkpoint).await
        }
    }

    let _guard = PROCESS_TEST.lock().await;
    let dir = std::env::temp_dir().join(format!("tati-review-cache-{}", std::process::id()));
    let store = FailGenerationSave {
        store: FileCheckpointStore::new(dir.join("workflow")),
        fail: AtomicBool::new(true),
    };
    let sessions = Arc::new(FileSessionStore::new(dir.join("sessions")));
    let spend = Usage {
        input_tokens: 3,
        output_tokens: 1,
        cached_tokens: 0,
    };
    let model = Arc::new(MockModel::new([
        Turn::text("initial").with_usage(spend),
        Turn::text("shorter").with_usage(spend),
    ]));
    let agent = Arc::new(
        Agent::builder("budget", model.clone())
            .instructions("Draft.")
            .build()
            .unwrap(),
    );
    let workflow = Review::new(
        AgentStep::new("draft", agent).durable(sessions),
        |value, _| {
            Ok(if value == "initial" {
                Verdict::Revise {
                    feedback: "shorter".into(),
                }
            } else {
                Verdict::Accept
            })
        },
    )
    .token_limits(RunLimits::default().total_tokens(6))
    .append_to(Workflow::builder("cached-review-budget"))
    .build()
    .unwrap();
    let run = RunId::new("cached-round").unwrap();
    let execute = || {
        workflow.run_resumable_measured(&run, &store, json!("context"), CancellationToken::new())
    };
    assert!(matches!(execute().await, Err(CheckpointError::Store(_))));
    assert_eq!(model.call_count(), 1);
    let resumed = execute().await.unwrap();
    assert_eq!(resumed.usage, spend);
    assert!(resumed.usage_incomplete);
    assert_eq!(model.call_count(), 2);
    assert_eq!(
        resumed.outcome.step("draft.review.2"),
        Some(&StepOutcome::Failed(StepError::ReviewBudgetExhausted))
    );
    std::fs::remove_dir_all(dir).unwrap();
}

#[tokio::test]
async fn a_human_reviewer_can_replace_a_schema_valid_but_undecodable_verdict() {
    use tati::workflow::{CheckpointError, FileCheckpointStore, RunId, StepOutcome};

    #[derive(serde::Deserialize, schemars::JsonSchema)]
    #[serde(try_from = "String")]
    struct HumanApproval(String);

    impl TryFrom<String> for HumanApproval {
        type Error = &'static str;

        fn try_from(value: String) -> Result<Self, Self::Error> {
            if value == "approve" {
                Ok(Self(value))
            } else {
                Err("enter approve to accept the draft")
            }
        }
    }

    let _guard = PROCESS_TEST.lock().await;
    let dir = std::env::temp_dir().join(format!("tati-review-reopen-{}", std::process::id()));
    let store = FileCheckpointStore::new(&dir);
    let run = RunId::new("one").unwrap();
    let input = json!("context");
    let workflow = Review::new(
        function_step("draft", |_, _| async { Ok(json!("candidate")) }),
        |candidate, ctx| {
            let approval = ctx.request::<HumanApproval>("verdict", "v1", candidate)?;
            assert_eq!(approval.0, "approve");
            Ok(Verdict::Accept)
        },
    )
    .max_revisions(0)
    .append_to(Workflow::builder("decode"))
    .build()
    .unwrap();
    let initial = workflow
        .run_resumable(&run, &store, input.clone(), CancellationToken::new())
        .await
        .unwrap();
    let Some(StepOutcome::AwaitingAnswers(requests)) = initial.step("draft.review.1") else {
        panic!("expected a human verdict");
    };
    let answer = |text| {
        [(requests[0].id.clone(), json!(text))]
            .into_iter()
            .collect()
    };
    let invalid = workflow
        .resume(
            &run,
            &store,
            input.clone(),
            answer("maybe"),
            CancellationToken::new(),
        )
        .await;
    let result = workflow
        .resume(
            &run,
            &store,
            input,
            answer("approve"),
            CancellationToken::new(),
        )
        .await;
    std::fs::remove_dir_all(dir).unwrap();
    assert!(matches!(
        invalid,
        Err(CheckpointError::InvalidAnswers(message))
            if message.contains("enter approve to accept the draft")
    ));
    assert_eq!(
        serde_json::from_value::<ReviewResult>(result.unwrap().value().unwrap().clone()).unwrap(),
        ReviewResult::Accepted {
            candidate: json!("candidate"),
            rounds: 1
        }
    );
}
