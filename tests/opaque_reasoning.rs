use serde_json::json;
use tati::message::{Message, OpaqueReasoning};

#[test]
fn opaque_reasoning_is_origin_scoped_and_serde_compatible() {
    let opaque = OpaqueReasoning {
        provider: "anthropic".into(),
        model: "model-a".into(),
        data: json!({"signature":"opaque"}),
    };
    assert_eq!(
        opaque.for_origin("anthropic", "model-a"),
        Some(&json!({"signature":"opaque"}))
    );
    assert_eq!(opaque.for_origin("other", "model-a"), None);
    assert_eq!(opaque.for_origin("anthropic", "model-b"), None);
    let mut message = Message::assistant("answer");
    if let Message::Assistant {
        opaque_reasoning, ..
    } = &mut message
    {
        *opaque_reasoning = Some(Box::new(opaque));
    }
    let value = serde_json::to_value(&message).unwrap();
    assert_eq!(serde_json::from_value::<Message>(value).unwrap(), message);
    assert_eq!(
        serde_json::from_value::<Message>(json!({"role":"assistant","content":"answer"})).unwrap(),
        Message::assistant("answer")
    );
}

#[test]
fn streamed_response_preserves_opaque_reasoning() {
    use tati::message::Usage;
    use tati::model::{ChatResponse, FinishReason, StreamAccumulator, response_to_events};
    let opaque = OpaqueReasoning {
        provider: "anthropic".into(),
        model: "model-a".into(),
        data: json!({"signature":"opaque"}),
    };
    let mut message = Message::assistant("answer");
    if let Message::Assistant {
        opaque_reasoning, ..
    } = &mut message
    {
        *opaque_reasoning = Some(Box::new(opaque));
    }
    let response = ChatResponse {
        message,
        model: "model-a".into(),
        usage: Usage::default(),
        finish_reason: FinishReason::EndTurn,
        timing: None,
    };
    let mut accumulator = StreamAccumulator::new();
    for event in response_to_events(&response) {
        accumulator.push(&event);
    }
    assert_eq!(accumulator.finish().unwrap().message, response.message);
}

#[test]
fn multiple_opaque_stream_payloads_fail_closed() {
    use tati::model::{FinishReason, StreamAccumulator, StreamEvent};
    let opaque = OpaqueReasoning {
        provider: "p".into(),
        model: "m".into(),
        data: json!({"signature":"a"}),
    };
    let mut acc = StreamAccumulator::new();
    acc.push(&StreamEvent::OpaqueReasoning(opaque.clone()));
    acc.push(&StreamEvent::OpaqueReasoning(opaque));
    acc.push(&StreamEvent::MessageStop {
        finish_reason: FinishReason::EndTurn,
    });
    assert!(acc.finish().is_err());
}
