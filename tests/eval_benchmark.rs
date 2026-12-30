#![cfg(feature = "eval")]

use std::{
    num::NonZeroUsize,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use async_trait::async_trait;
use tati::{
    agent::Agent,
    error::ModelError,
    eval::{
        Case, Check,
        benchmark::{
            BenchmarkCase, BenchmarkCounts, BenchmarkError, BenchmarkPairwise, BenchmarkPlan,
            BenchmarkRegistry, BenchmarkResult, BenchmarkSelection, BenchmarkVariant,
            VariantOutcome,
        },
        conversation::{ConversationCase, ConversationTurn},
        datasets::{DatasetBundle, EvalSet},
        import::{ImportedCase, ImportedDataset},
    },
    model::{ChatModel, ChatRequest, ChatResponse},
    testing::MockModel,
};

fn variant(id: &str) -> BenchmarkVariant {
    BenchmarkVariant {
        id: id.into(),
        factory: id.into(),
    }
}

fn plan() -> BenchmarkPlan {
    let record = |id: &str| ImportedCase {
        case: Case {
            name: id.into(),
            task: id.into(),
            checks: vec![Check::AnswerEquals("correct".into())],
            rubric: None,
        },
        metadata: None,
        source: "fixture".into(),
        row: 1,
    };
    let bundle = DatasetBundle {
        dataset: ImportedDataset {
            name: "fixture".into(),
            cases: vec![record("train"), record("question"), record("recall")],
        },
        sets: [(
            "held-out".into(),
            EvalSet {
                case_ids: vec!["recall".into(), "question".into()],
                selection: None,
            },
        )]
        .into(),
    };
    let recall = ConversationCase {
        name: "recall".into(),
        rubric: None,
        turns: vec![
            ConversationTurn {
                task: "Remember Oslo".into(),
                checks: vec![],
            },
            ConversationTurn {
                task: "Which city?".into(),
                checks: vec![Check::AnswerEquals("Oslo".into())],
            },
        ],
    };
    BenchmarkPlan {
        name: "benchmark".into(),
        selection: BenchmarkSelection::from_eval_set(&bundle, "held-out", vec![recall]).unwrap(),
        variants: vec![variant("first"), variant("second")],
        repeats: NonZeroUsize::new(2).unwrap(),
        max_concurrent: NonZeroUsize::MIN,
        judge: None,
        pairwise: None,
    }
}

fn agent(model: Arc<dyn ChatModel>) -> Result<Agent, String> {
    Agent::builder("bench", model)
        .instructions("Answer the case.")
        .build()
        .map_err(|error| error.to_string())
}

#[tokio::test]
async fn freezes_mixed_cases_and_compares_saved_results_without_rerunning() {
    let mut plan = plan();
    let BenchmarkCase::Conversation(script) = &mut plan.selection.cases[0] else {
        panic!("expected conversation")
    };
    script.rubric = Some("Did the second answer recall Oslo?".into());
    plan.judge = Some("recall-judge".into());
    plan.pairwise = Some(BenchmarkPairwise {
        judge: "judge".into(),
        fallback_rubric: "Prefer correctness.".into(),
    });
    let mut wire = serde_json::to_value(&plan).unwrap();
    wire.as_object_mut().unwrap().remove("max_concurrent");
    let restored_plan: BenchmarkPlan = serde_json::from_value(wire).unwrap();
    assert_eq!(restored_plan, plan);

    let order = Arc::new(Mutex::new(Vec::new()));
    let first = Arc::new(MockModel::from_texts([
        "Noted", "Oslo", "wrong", "Noted", "Oslo", "wrong",
    ]));
    let second = Arc::new(MockModel::from_texts([
        "Noted", "Oslo", "correct", "Noted", "Oslo", "correct",
    ]));
    let mut registry = BenchmarkRegistry::default();
    // Registration order differs from the plan order.
    for (id, model) in [("second", second.clone()), ("first", first.clone())] {
        let order = order.clone();
        registry
            .register_variant(id, format!("{id}-config-v1"), move || {
                order.lock().unwrap().push(id);
                agent(model.clone())
            })
            .unwrap();
    }
    let rubric_factories = Arc::new(AtomicUsize::new(0));
    let calls = rubric_factories.clone();
    registry
        .register_judge("recall-judge", move || {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(Arc::new(MockModel::from_texts(std::iter::repeat_n(
                r#"{"pass":true,"reason":"The city was recalled."}"#,
                2,
            ))))
        })
        .unwrap();
    registry
        .register_judge("judge", || {
            Ok(Arc::new(MockModel::from_texts([
                r#"{"winner":"right","reason":"Correct"}"#,
                r#"{"winner":"left","reason":"Correct again"}"#,
            ])))
        })
        .unwrap();
    let result = registry.run(&restored_plan).await.unwrap();
    assert_eq!(*order.lock().unwrap(), ["first", "second"]);
    assert_eq!(rubric_factories.load(Ordering::SeqCst), 2);
    for variant in &result.variants {
        let VariantOutcome::Completed(report) = &variant.outcome else {
            panic!("variant failed")
        };
        assert!(
            report
                .conversations
                .as_ref()
                .unwrap()
                .runs
                .iter()
                .flatten()
                .all(|case| {
                    matches!(
                        case.judge,
                        Some(tati::eval::JudgeResult::Verdict { pass: true, .. })
                    )
                })
        );
    }
    assert_eq!(result.variants[0].configuration_id, "first-config-v1");
    assert_eq!(result.plan.selection.eval_set.as_deref(), Some("held-out"));
    for model in [&first, &second] {
        let requests = model.requests();
        assert_eq!(
            requests
                .iter()
                .map(|request| request.messages.last().unwrap().content())
                .collect::<Vec<_>>(),
            [
                "Remember Oslo",
                "Which city?",
                "question",
                "Remember Oslo",
                "Which city?",
                "question"
            ]
        );
        assert_eq!(requests[1].messages[1].content(), "Remember Oslo");
        assert_eq!(requests[2].messages.len(), 2);
    }
    let restored: BenchmarkResult =
        serde_json::from_slice(&serde_json::to_vec(&result).unwrap()).unwrap();
    assert_eq!(restored, result);
    assert_eq!(
        restored.counts("first"),
        Some(BenchmarkCounts {
            passed: 2,
            attempted: 4
        })
    );
    assert_eq!(
        restored.case_counts("second").unwrap()["question"],
        BenchmarkCounts {
            passed: 2,
            attempted: 2
        }
    );
    assert_eq!(
        restored
            .compare("first", "second")
            .unwrap()
            .overall
            .candidate_passed,
        2
    );
    assert_eq!(
        restored.pairwise[0]
            .outcome
            .as_ref()
            .unwrap()
            .counts("second")
            .unwrap()
            .wins,
        2
    );
    assert_eq!(first.call_count(), 6);
    assert_eq!(second.call_count(), 6);
}

#[tokio::test]
async fn validates_registrations_before_invoking_any_factory() {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut registry = BenchmarkRegistry::default();
    let called = calls.clone();
    registry
        .register_variant("first", "first-v1", move || {
            called.fetch_add(1, Ordering::SeqCst);
            Err("not expected".into())
        })
        .unwrap();
    assert!(matches!(
        registry.register_variant("first", "first-v2", || Err("overwrite".into())),
        Err(BenchmarkError::InvalidRegistration(_))
    ));
    assert!(
        matches!(registry.run(&plan()).await, Err(BenchmarkError::UnknownVariant(name)) if name == "second")
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    registry
        .register_variant("second", "second-v1", || Err("not expected".into()))
        .unwrap();
    let mut plan = plan();
    plan.judge = Some("unregistered".into());
    assert!(matches!(
        registry.run(&plan).await,
        Err(BenchmarkError::UnknownJudge(_))
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    plan.judge = None;
    plan.variants[1].id = "first".into();
    assert!(matches!(
        registry.run(&plan).await,
        Err(BenchmarkError::InvalidPlan(_))
    ));
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn failed_factory_and_failed_case_do_not_discard_successful_variants() {
    let mut plan = plan();
    plan.selection
        .cases
        .retain(|case| matches!(case, BenchmarkCase::Single(_)));
    plan.variants.push(variant("third"));
    plan.pairwise = Some(BenchmarkPairwise {
        judge: "pair".into(),
        fallback_rubric: "Prefer correctness.".into(),
    });
    let mut registry = BenchmarkRegistry::default();
    registry
        .register_variant("first", "broken-v1", || Err("missing model".into()))
        .unwrap();
    registry
        .register_variant("second", "mixed-v1", || {
            agent(Arc::new(MockModel::new([
                ModelError::Transport("offline".into()).into(),
                tati::testing::Turn::text("correct"),
            ])))
        })
        .unwrap();
    registry
        .register_variant("third", "healthy-v1", || {
            agent(Arc::new(MockModel::from_texts(["correct", "correct"])))
        })
        .unwrap();
    registry
        .register_judge("pair", || Err("judge unavailable".into()))
        .unwrap();
    let report = registry.run(&plan).await.unwrap();
    assert!(
        matches!(&report.variants[0].outcome, VariantOutcome::Failed(error) if error.contains("missing model"))
    );
    assert_eq!(report.variants[0].configuration_id, "broken-v1");
    assert_eq!(report.counts("first"), None);
    assert_eq!(
        report.counts("second"),
        Some(BenchmarkCounts {
            passed: 1,
            attempted: 2
        })
    );
    assert_eq!(
        report.counts("third"),
        Some(BenchmarkCounts {
            passed: 2,
            attempted: 2
        })
    );
    assert!(
        report
            .pairwise
            .iter()
            .all(|pair| { pair.outcome.as_ref().unwrap_err().contains("failed to run") })
    );
    let loaded: BenchmarkResult =
        serde_json::from_slice(&serde_json::to_vec(&report).unwrap()).unwrap();
    assert_eq!(loaded, report);
}

struct GatedModel {
    inner: MockModel,
    entered: tokio::sync::mpsc::UnboundedSender<String>,
    label: String,
    gate: Arc<tokio::sync::Semaphore>,
}

#[async_trait]
impl ChatModel for GatedModel {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, request: ChatRequest) -> Result<ChatResponse, ModelError> {
        self.entered.send(self.label.clone()).unwrap();
        let permit = self.gate.acquire().await.unwrap();
        permit.forget();
        self.inner.chat(request).await
    }
}

fn one_single_case() -> BenchmarkPlan {
    let mut plan = plan();
    plan.selection
        .cases
        .retain(|case| matches!(case, BenchmarkCase::Single(_)));
    plan.repeats = NonZeroUsize::MIN;
    plan
}

#[tokio::test]
async fn limits_parallel_variants_and_preserves_output_order() {
    let mut plan = one_single_case();
    plan.variants.push(variant("third"));
    plan.variants.push(variant("fourth"));
    plan.max_concurrent = NonZeroUsize::new(2).unwrap();
    let (factory_started, mut factories) = tokio::sync::mpsc::unbounded_channel();
    let (model_entered, mut models) = tokio::sync::mpsc::unbounded_channel();
    let mut gates = std::collections::BTreeMap::new();
    let mut registry = BenchmarkRegistry::default();
    for variant in &plan.variants {
        let gate = Arc::new(tokio::sync::Semaphore::new(0));
        gates.insert(variant.id.clone(), gate.clone());
        let id = variant.id.clone();
        let factory_started = factory_started.clone();
        let model_entered = model_entered.clone();
        registry
            .register_variant(&variant.factory, &variant.id, move || {
                factory_started.send(id.clone()).unwrap();
                agent(Arc::new(GatedModel {
                    inner: MockModel::from_texts(["correct"]),
                    entered: model_entered.clone(),
                    label: id.clone(),
                    gate: gate.clone(),
                }))
            })
            .unwrap();
    }
    let run = tokio::spawn(async move { registry.run(&plan).await });
    let receive = |label: Option<String>| label.expect("a variant must start");
    let mut first = Vec::new();
    for _ in 0..2 {
        receive(
            tokio::time::timeout(Duration::from_secs(3), factories.recv())
                .await
                .unwrap(),
        );
        first.push(receive(
            tokio::time::timeout(Duration::from_secs(3), models.recv())
                .await
                .unwrap(),
        ));
    }
    first.sort();
    assert_eq!(first, ["first", "second"]);
    assert!(
        tokio::time::timeout(Duration::from_millis(30), factories.recv())
            .await
            .is_err()
    );
    // Complete the second variant first, while the first remains gated.
    gates["second"].add_permits(1);
    assert_eq!(
        receive(
            tokio::time::timeout(Duration::from_secs(3), factories.recv())
                .await
                .unwrap()
        ),
        "third"
    );
    gates["third"].add_permits(1);
    assert_eq!(
        receive(
            tokio::time::timeout(Duration::from_secs(3), factories.recv())
                .await
                .unwrap()
        ),
        "fourth"
    );
    gates["fourth"].add_permits(1);
    gates["first"].add_permits(1);
    let report = tokio::time::timeout(Duration::from_secs(3), run)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(
        report
            .variants
            .iter()
            .map(|result| result.id.as_str())
            .collect::<Vec<_>>(),
        ["first", "second", "third", "fourth"]
    );
}

struct PendingModel {
    entered: Arc<tokio::sync::Notify>,
    dropped: Arc<tokio::sync::Notify>,
}

struct CallGuard(Arc<tokio::sync::Notify>);

impl Drop for CallGuard {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

#[async_trait]
impl ChatModel for PendingModel {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
        let _guard = CallGuard(self.dropped.clone());
        self.entered.notify_one();
        std::future::pending().await
    }
}

#[tokio::test]
async fn cancelling_a_run_drops_active_calls_and_does_not_start_queued_variants() {
    let plan = one_single_case();
    let entered = Arc::new(tokio::sync::Notify::new());
    let dropped = Arc::new(tokio::sync::Notify::new());
    let queued = Arc::new(AtomicUsize::new(0));
    let mut registry = BenchmarkRegistry::default();
    let model = Arc::new(PendingModel {
        entered: entered.clone(),
        dropped: dropped.clone(),
    });
    registry
        .register_variant("first", "first-v1", move || agent(model.clone()))
        .unwrap();
    let called = queued.clone();
    registry
        .register_variant("second", "second-v1", move || {
            called.fetch_add(1, Ordering::SeqCst);
            Err("the queued factory should never run".into())
        })
        .unwrap();
    let run = tokio::spawn(async move { registry.run(&plan).await });
    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .unwrap();
    run.abort();
    assert!(run.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(3), dropped.notified())
        .await
        .unwrap();
    assert_eq!(queued.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn a_pairwise_worker_panic_retains_completed_reports() {
    let mut plan = one_single_case();
    plan.pairwise = Some(BenchmarkPairwise {
        judge: "panicking".into(),
        fallback_rubric: "Prefer correctness.".into(),
    });
    let mut registry = BenchmarkRegistry::default();
    for id in ["first", "second"] {
        registry
            .register_variant(id, id, || {
                agent(Arc::new(MockModel::from_texts(["correct"])))
            })
            .unwrap();
    }
    registry
        .register_judge("panicking", || panic!("test panic"))
        .unwrap();
    let result = registry.run(&plan).await.unwrap();
    assert_eq!(
        result.pairwise[0].outcome,
        Err("pairwise worker panicked".into())
    );
    assert_eq!(result.counts("first").unwrap().passed, 1);
    assert_eq!(result.counts("second").unwrap().passed, 1);

    let independent = tati::eval::Dataset {
        name: "held-out".into(),
        cases: plan
            .selection
            .cases
            .iter()
            .filter_map(|case| match case {
                BenchmarkCase::Single(case) => Some(case.clone()),
                BenchmarkCase::Conversation(_) => None,
            })
            .collect(),
    }
    .run_snapshot(
        &agent(Arc::new(MockModel::from_texts(["correct"]))).unwrap(),
        None,
        NonZeroUsize::MIN,
    )
    .await;
    let VariantOutcome::Completed(report) = &result.variants[0].outcome else {
        panic!("variant failed")
    };
    assert!(independent.compare(report.single.as_ref().unwrap()).is_ok());
}

struct PanicsOnChat;

#[async_trait]
impl ChatModel for PanicsOnChat {
    async fn count_tokens(
        &self,
        _request: &tati::model::ChatRequest,
    ) -> Result<tati::model::TokenCount, tati::error::ModelError> {
        Ok(tati::model::TokenCount::Estimated(0))
    }

    async fn model_info(&self) -> Result<tati::model::ModelInfo, tati::error::ModelError> {
        Ok(tati::model::ModelInfo::default())
    }

    async fn chat(&self, _: ChatRequest) -> Result<ChatResponse, ModelError> {
        panic!("test pairwise judge panic")
    }
}

#[tokio::test]
async fn one_pairwise_judge_panic_does_not_discard_other_comparisons() {
    let mut plan = one_single_case();
    plan.variants.extend([variant("third"), variant("fourth")]);
    plan.pairwise = Some(BenchmarkPairwise {
        judge: "judge".into(),
        fallback_rubric: "Prefer correctness.".into(),
    });
    let mut registry = BenchmarkRegistry::default();
    for variant in &plan.variants {
        registry
            .register_variant(&variant.factory, &variant.id, || {
                agent(Arc::new(MockModel::from_texts(["correct"])))
            })
            .unwrap();
    }
    let factory_calls = AtomicUsize::new(0);
    registry
        .register_judge("judge", move || {
            if factory_calls.fetch_add(1, Ordering::SeqCst) == 1 {
                Ok(Arc::new(PanicsOnChat))
            } else {
                Ok(Arc::new(MockModel::from_texts([
                    r#"{"winner":"tie","reason":"The answers match."}"#,
                ])))
            }
        })
        .unwrap();
    let result = registry.run(&plan).await.unwrap();
    assert_eq!(
        result.pairwise[0]
            .outcome
            .as_ref()
            .unwrap()
            .counts("second")
            .unwrap()
            .ties,
        1
    );
    assert_eq!(
        result.pairwise[1].outcome,
        Err("pairwise worker panicked".into())
    );
    assert_eq!(
        result.pairwise[2]
            .outcome
            .as_ref()
            .unwrap()
            .counts("fourth")
            .unwrap()
            .ties,
        1
    );
}

#[tokio::test]
async fn cancelling_a_run_drops_an_active_pairwise_judge() {
    let mut plan = one_single_case();
    plan.pairwise = Some(BenchmarkPairwise {
        judge: "pending".into(),
        fallback_rubric: "Prefer correctness.".into(),
    });
    let mut registry = BenchmarkRegistry::default();
    for variant in &plan.variants {
        registry
            .register_variant(&variant.factory, &variant.id, || {
                agent(Arc::new(MockModel::from_texts(["correct"])))
            })
            .unwrap();
    }
    let entered = Arc::new(tokio::sync::Notify::new());
    let dropped = Arc::new(tokio::sync::Notify::new());
    let model = Arc::new(PendingModel {
        entered: entered.clone(),
        dropped: dropped.clone(),
    });
    registry
        .register_judge("pending", move || Ok(model.clone()))
        .unwrap();
    let run = tokio::spawn(async move { registry.run(&plan).await });
    tokio::time::timeout(Duration::from_secs(3), entered.notified())
        .await
        .unwrap();
    run.abort();
    assert!(run.await.unwrap_err().is_cancelled());
    tokio::time::timeout(Duration::from_secs(3), dropped.notified())
        .await
        .unwrap();
}
