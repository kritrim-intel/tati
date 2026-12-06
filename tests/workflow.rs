//! Sequential workflows through the public API.

use serde_json::{Value, json};
use tati::workflow::{StepError, StepOutcome, Workflow, function_step};
use tokio_util::sync::CancellationToken;

fn add(name: &'static str, n: i64) -> impl tati::workflow::Step + 'static {
    function_step(name, move |input: Value, _ctx| async move {
        let v = input
            .as_i64()
            .ok_or_else(|| StepError::Failed("not a number".into()))?;
        Ok(json!(v + n))
    })
}

#[tokio::test]
async fn function_steps_pass_json_in_order() {
    let wf = Workflow::builder("math")
        .step(add("one", 1))
        .step(add("ten", 10))
        .build()
        .unwrap();
    let out = wf.run(json!(5), CancellationToken::new()).await;
    assert_eq!(out.workflow, "math");
    assert_eq!(out.value(), Some(&json!(16)));
    assert!(out.is_completed());
    assert_eq!(out.steps.len(), 2);
    assert_eq!(out.steps[0].name, "one");
    assert_eq!(out.steps[0].outcome, StepOutcome::Completed(json!(6)));
    assert_eq!(out.step("ten"), Some(&StepOutcome::Completed(json!(16))));
}

#[tokio::test]
async fn failure_stops_later_steps_and_keeps_earlier_outcomes() {
    let wf = Workflow::builder("math")
        .step(add("one", 1))
        .step(function_step("boom", |_, _| async {
            Err(StepError::Failed("bad".into()))
        }))
        .step(add("last", 1))
        .build()
        .unwrap();
    let out = wf.run(json!(1), CancellationToken::new()).await;
    assert_eq!(out.step("one"), Some(&StepOutcome::Completed(json!(2))));
    assert_eq!(
        out.step("boom"),
        Some(&StepOutcome::Failed(StepError::Failed("bad".into())))
    );
    assert_eq!(out.step("last"), Some(&StepOutcome::NotRun));
    assert_eq!(out.value(), None);
    assert!(!out.is_completed());
}

#[tokio::test]
async fn cancellation_reaches_the_step_and_stops_the_rest() {
    let cancel = CancellationToken::new();
    let wf = Workflow::builder("w")
        .step(add("one", 1))
        .step(function_step("wait", |_, ctx| async move {
            ctx.cancel().cancelled().await;
            Err(StepError::Cancelled)
        }))
        .step(add("last", 1))
        .build()
        .unwrap();
    let trigger = cancel.clone();
    tokio::spawn(async move {
        tokio::task::yield_now().await;
        trigger.cancel();
    });
    let out = wf.run(json!(1), cancel).await;
    assert_eq!(out.step("one"), Some(&StepOutcome::Completed(json!(2))));
    assert_eq!(out.step("wait"), Some(&StepOutcome::Cancelled));
    assert_eq!(out.step("last"), Some(&StepOutcome::NotRun));
}

#[tokio::test]
async fn cancelled_between_steps_does_not_start_the_next() {
    let cancel = CancellationToken::new();
    let trigger = cancel.clone();
    let wf = Workflow::builder("w")
        .step(function_step("first", move |v, _| {
            let trigger = trigger.clone();
            async move {
                trigger.cancel();
                Ok(v)
            }
        }))
        .step(add("second", 1))
        .build()
        .unwrap();
    let out = wf.run(json!(1), cancel).await;
    assert_eq!(out.step("first"), Some(&StepOutcome::Completed(json!(1))));
    assert_eq!(out.step("second"), Some(&StepOutcome::Cancelled));
}

#[test]
fn builder_rejects_bad_workflows() {
    use tati::workflow::WorkflowBuildError as E;
    assert_eq!(Workflow::builder("w").build().err(), Some(E::NoSteps));
    assert_eq!(
        Workflow::builder("w")
            .step(add("a", 1))
            .step(add("a", 2))
            .build()
            .err(),
        Some(E::DuplicateStep("a".into()))
    );
    assert_eq!(
        Workflow::builder("w").step(add("", 1)).build().err(),
        Some(E::EmptyName)
    );
}

mod schemas {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;
    use tati::workflow::StepSchemas;

    fn obj(field: &str) -> Value {
        json!({"type":"object","properties":{field:{"type":"string"}},"required":[field],"additionalProperties":false})
    }

    fn constant(name: &'static str, value: Value) -> impl tati::workflow::Step + 'static {
        function_step(name, move |_, _| {
            let value = value.clone();
            async move { Ok(value) }
        })
    }

    #[tokio::test]
    async fn bad_output_fails_the_step_before_the_next_runs() {
        let ran = Arc::new(AtomicUsize::new(0));
        let counter = ran.clone();
        let wf = Workflow::builder("w")
            .step_checked(
                constant("make", json!({"title": 3})),
                StepSchemas::new().output(obj("title")),
            )
            .step(function_step("use", move |v, _| {
                counter.fetch_add(1, Ordering::SeqCst);
                async move { Ok(v) }
            }))
            .build()
            .unwrap();
        let out = wf.run(json!(null), CancellationToken::new()).await;
        match out.step("make") {
            Some(StepOutcome::Failed(StepError::InvalidOutput(e))) => {
                assert!(e.to_string().contains("/title"), "{e}");
            }
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(out.step("use"), Some(&StepOutcome::NotRun));
        assert_eq!(ran.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn bad_input_fails_without_running_the_step() {
        let ran = Arc::new(AtomicUsize::new(0));
        let counter = ran.clone();
        let wf = Workflow::builder("w")
            .step(constant("make", json!({"wrong": "x"})))
            .step_checked(
                function_step("use", move |v, _| {
                    counter.fetch_add(1, Ordering::SeqCst);
                    async move { Ok(v) }
                }),
                StepSchemas::new().input(obj("title")),
            )
            .build()
            .unwrap();
        let out = wf.run(json!(null), CancellationToken::new()).await;
        assert!(matches!(
            out.step("use"),
            Some(StepOutcome::Failed(StepError::InvalidInput(_)))
        ));
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        assert_eq!(
            out.step("make"),
            Some(&StepOutcome::Completed(json!({"wrong": "x"})))
        );
    }

    #[tokio::test]
    async fn valid_handoff_passes() {
        let wf = Workflow::builder("w")
            .step_checked(
                constant("make", json!({"title": "t"})),
                StepSchemas::new().output(obj("title")),
            )
            .step_checked(
                function_step("use", |v, _| async move { Ok(v["title"].clone()) }),
                StepSchemas::new()
                    .input(obj("title"))
                    .output(json!({"type":"string"})),
            )
            .build()
            .unwrap();
        let out = wf.run(json!(null), CancellationToken::new()).await;
        assert_eq!(out.value(), Some(&json!("t")));
    }
}

mod hardening {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use super::*;
    use tati::workflow::{StepSchemas, WorkflowBuildError, WorkflowEvent, WorkflowEventKind};

    fn pass(name: &'static str) -> impl tati::workflow::Step + 'static {
        function_step(name, |v, _| async move { Ok(v) })
    }

    #[tokio::test]
    async fn explicit_open_objects_accept_extra_properties() {
        let schema = json!({"type":"object","properties":{"a":{"type":"string"}},"required":["a"],"additionalProperties":true});
        let wf = Workflow::builder("w")
            .step_checked(pass("p"), StepSchemas::new().output(schema))
            .build()
            .unwrap();
        let out = wf
            .run(json!({"a":"x","extra":1}), CancellationToken::new())
            .await;
        assert!(out.is_completed(), "{out:?}");
    }

    #[tokio::test]
    async fn a_false_schema_blocks_advancement() {
        let wf = Workflow::builder("w")
            .step_checked(pass("p"), StepSchemas::new().output(json!(false)))
            .step(pass("next"))
            .build()
            .unwrap();
        let out = wf.run(json!(1), CancellationToken::new()).await;
        assert!(matches!(
            out.step("p"),
            Some(StepOutcome::Failed(StepError::InvalidOutput(_)))
        ));
        assert_eq!(out.step("next"), Some(&StepOutcome::NotRun));
    }

    #[test]
    fn schemas_that_cannot_be_enforced_are_rejected_at_build() {
        for bad in [
            json!({"$ref": "#/$defs/x"}),
            json!({"type":"object","properties":{"a":{"type":"string","pattern":"^a"}}}),
            json!({"type":"array","minItems": 1}),
            json!("not a schema"),
        ] {
            let err = Workflow::builder("w")
                .step_checked(pass("p"), StepSchemas::new().output(bad))
                .build()
                .err();
            assert!(
                matches!(err, Some(WorkflowBuildError::UnsupportedSchema { ref step, .. }) if step == "p"),
                "{err:?}"
            );
        }
        // Property names and enum data are not keywords.
        let ok = json!({"type":"object","properties":{"pattern":{"enum":["pattern"]}}});
        assert!(
            Workflow::builder("w")
                .step_checked(pass("p"), StepSchemas::new().input(ok))
                .build()
                .is_ok()
        );
    }

    #[tokio::test]
    async fn an_observer_that_cancels_stops_the_step_before_it_runs() {
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        let ran = Arc::new(AtomicUsize::new(0));
        let counter = ran.clone();
        let wf = Workflow::builder("w")
            .observer(move |e: &WorkflowEvent| {
                if matches!(e.kind, WorkflowEventKind::StepStarted) {
                    trigger.cancel();
                }
            })
            .step(function_step("s", move |v, _| {
                counter.fetch_add(1, Ordering::SeqCst);
                async move { Ok(v) }
            }))
            .build()
            .unwrap();
        let out = wf.run(json!(1), cancel).await;
        assert_eq!(out.step("s"), Some(&StepOutcome::Cancelled));
        assert_eq!(ran.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_value_returned_after_cancellation_still_completes_its_step() {
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        let wf = Workflow::builder("w")
            .step(function_step("slow", move |v, _| {
                let trigger = trigger.clone();
                async move {
                    trigger.cancel();
                    Ok(v)
                }
            }))
            .step(pass("next"))
            .build()
            .unwrap();
        let out = wf.run(json!(1), cancel).await;
        assert_eq!(out.step("slow"), Some(&StepOutcome::Completed(json!(1))));
        assert_eq!(out.step("next"), Some(&StepOutcome::Cancelled));
    }

    #[tokio::test]
    async fn a_panicking_step_fails_and_keeps_earlier_outcomes() {
        let wf = Workflow::builder("w")
            .step(pass("ok"))
            .step(function_step("boom", |_, _| async move {
                if true {
                    panic!("kaboom");
                }
                Ok(json!(null))
            }))
            .step(pass("after"))
            .build()
            .unwrap();
        let out = wf.run(json!(1), CancellationToken::new()).await;
        assert_eq!(out.step("ok"), Some(&StepOutcome::Completed(json!(1))));
        match out.step("boom") {
            Some(StepOutcome::Failed(StepError::Panicked(m))) => assert!(m.contains("kaboom")),
            other => panic!("unexpected {other:?}"),
        }
        assert_eq!(out.step("after"), Some(&StepOutcome::NotRun));
    }

    #[tokio::test]
    async fn a_panicking_observer_is_ignored() {
        let calls = Arc::new(Mutex::new(0));
        let seen = calls.clone();
        let wf = Workflow::builder("w")
            .observer(move |_: &WorkflowEvent| {
                *seen.lock().unwrap_or_else(|e| e.into_inner()) += 1;
                panic!("observer bug");
            })
            .step(pass("a"))
            .step(pass("b"))
            .build()
            .unwrap();
        let out = wf.run(json!(1), CancellationToken::new()).await;
        assert!(out.is_completed());
        assert!(*calls.lock().unwrap_or_else(|e| e.into_inner()) >= 4);
    }

    struct Shifty(AtomicUsize);

    #[async_trait::async_trait]
    impl tati::workflow::Step for Shifty {
        fn name(&self) -> &str {
            if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                "first"
            } else {
                "later"
            }
        }
        async fn run(
            &self,
            input: Value,
            ctx: &tati::workflow::StepContext,
        ) -> Result<Value, StepError> {
            assert_eq!(ctx.step(), "first");
            Ok(input)
        }
    }

    #[tokio::test]
    async fn step_names_are_fixed_at_build() {
        let wf = Workflow::builder("w")
            .step(Shifty(AtomicUsize::new(0)))
            .build()
            .unwrap();
        let out = wf.run(json!(1), CancellationToken::new()).await;
        assert_eq!(out.steps[0].name, "first");
        assert!(out.is_completed());
    }
}
