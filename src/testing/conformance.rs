//! Conformance checks: what every [`ChatModel`] must do, whatever server is behind it.
//!
//! Each [`Scenario`] says what the server has to answer. You supply a model whose server (or
//! stub) gives that answer, and [`check`] holds the model to it through both `chat` and
//! `chat_stream`. How a request looks on the wire, timeouts and cancellation differ between
//! wire formats and are not covered here.

use std::future::poll_fn;
use std::sync::Arc;

use serde_json::{Value, json};

use crate::error::ModelError;
use crate::message::{Message, ToolCall, Usage};
use crate::model::{
    ChatModel, ChatRequest, ChatResponse, FinishReason, StreamAccumulator, StreamEvent, ToolSpec,
};

/// The answer text a server gives in [`Scenario::Text`]. It has multi-byte characters.
pub const TEXT: &str = "Grüße, 你好, ওহে!";
/// The reasoning a server gives ahead of [`TEXT`] in [`Scenario::Thinking`].
pub const REASONING: &str = "Greet in three languages.";
/// The tool the server calls.
pub const TOOL: &str = "add";
/// The ids the server gives its tool calls, first and second.
pub const CALL_IDS: [&str; 2] = ["call_1", "call_2"];
/// The text a server gives ahead of the cut in [`Scenario::CutAtLimit`].
pub const CUT_TEXT: &str = "Grü";
/// The prompt tokens a server reports, where it reports them.
pub const INPUT_TOKENS: u64 = 12;
/// The reply tokens a server reports, where it reports them.
pub const OUTPUT_TOKENS: u64 = 7;

/// One thing a server answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Scenario {
    /// [`TEXT`], a normal end of turn, and [`INPUT_TOKENS`] and [`OUTPUT_TOKENS`].
    Text,
    /// [`REASONING`], then [`TEXT`], a normal end of turn and both token counts.
    Thinking,
    /// One call of [`TOOL`] with `{"a": 2, "b": 3}` and the first of [`CALL_IDS`].
    ToolCall,
    /// Two calls of [`TOOL`]: `{"a": 2, "b": 3}`, then `{"a": 4, "b": 5}`, with [`CALL_IDS`].
    TwoToolCalls,
    /// One call of [`TOOL`] with `{"a": 2, "b": 3}` and no id.
    ToolCallWithoutId,
    /// One call of [`TOOL`] whose arguments are not valid JSON.
    BrokenToolArguments,
    /// [`CUT_TEXT`], then a cut at the output limit.
    CutAtLimit,
    /// A refusal because the prompt does not fit the window.
    PromptTooLong,
    /// A reply that breaks off before its end. It may hold a tool call.
    UnfinishedReply,
    /// [`TEXT`] with no token counts.
    NoUsage,
    /// [`TEXT`] with [`INPUT_TOKENS`] and no count of the reply.
    PartialUsage,
}

impl Scenario {
    /// Every scenario.
    pub const ALL: [Scenario; 11] = [
        Scenario::Text,
        Scenario::Thinking,
        Scenario::ToolCall,
        Scenario::TwoToolCalls,
        Scenario::ToolCallWithoutId,
        Scenario::BrokenToolArguments,
        Scenario::CutAtLimit,
        Scenario::PromptTooLong,
        Scenario::UnfinishedReply,
        Scenario::NoUsage,
        Scenario::PartialUsage,
    ];
}

/// The request the checks send: one user message and the tool.
pub fn request() -> ChatRequest {
    let mut request = ChatRequest::new(vec![Message::user("Greet me, or add two numbers.")]);
    request.tools = vec![ToolSpec {
        name: TOOL.into(),
        description: "Add two integers a and b.".into(),
        parameters: json!({"type": "object",
            "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
            "required": ["a", "b"]}),
    }];
    request
}

async fn streamed(model: &dyn ChatModel) -> Result<ChatResponse, ModelError> {
    let mut stream = model.chat_stream(request()).await?;
    let mut reply = StreamAccumulator::new();
    let mut order = Lifecycle::default();
    while let Some(event) = poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        let event = event?;
        order.see(&event);
        reply.push(&event);
    }
    let reply = reply.finish();
    // A reply that is whole enough to judge, good or not, must also have come in order.
    if matches!(reply, Ok(_) | Err(ModelError::InvalidToolCall { .. }))
        && let Some(fault) = order.fault()
    {
        return Err(ModelError::Decode(format!("stream events: {fault}")));
    }
    reply
}

/// The order a stream's events must have: a message start, blocks that open and close, and
/// one message stop at the end.
#[derive(Default)]
struct Lifecycle {
    started: bool,
    stopped: bool,
    open: Vec<usize>,
    broken: Option<&'static str>,
}

impl Lifecycle {
    fn see(&mut self, event: &StreamEvent) {
        // These may come anywhere in a stream.
        if matches!(
            event,
            StreamEvent::Usage(_)
                | StreamEvent::UsageIncomplete
                | StreamEvent::Timing(_)
                | StreamEvent::OpaqueReasoning(_)
        ) {
            return;
        }
        let fault = if self.stopped {
            Some("an event after the message stop")
        } else if !self.started && !matches!(event, StreamEvent::MessageStart { .. }) {
            Some("an event before the message start")
        } else {
            match event {
                StreamEvent::MessageStart { .. } => {
                    std::mem::replace(&mut self.started, true).then_some("two message starts")
                }
                StreamEvent::ContentStart { index, .. } => {
                    let twice = self.open.contains(index);
                    self.open.push(*index);
                    twice.then_some("a block that is already open was started again")
                }
                StreamEvent::ContentDelta { index, .. } => {
                    (!self.open.contains(index)).then_some("a delta outside an open block")
                }
                StreamEvent::ContentStop { index } => {
                    let open = self.open.iter().position(|i| i == index);
                    if let Some(at) = open {
                        self.open.remove(at);
                    }
                    open.is_none()
                        .then_some("a stop for a block that is not open")
                }
                StreamEvent::MessageStop { .. } => {
                    self.stopped = true;
                    None
                }
                _ => None,
            }
        };
        self.broken = self.broken.or(fault);
    }

    fn fault(&self) -> Option<&'static str> {
        self.broken
            .or((!self.stopped).then_some("no message stop"))
            .or((!self.open.is_empty()).then_some("a block was never closed"))
    }
}

fn require(ok: bool, what: &str) -> Result<(), String> {
    ok.then_some(()).ok_or_else(|| what.to_owned())
}

/// The usage the reply's message carries, present only when both counts were reported.
fn message_usage(reply: &ChatResponse) -> Option<Usage> {
    match &reply.message {
        Message::Assistant { usage, .. } => *usage,
        _ => None,
    }
}

fn reasoning(reply: &ChatResponse) -> Option<&str> {
    match &reply.message {
        Message::Assistant { reasoning, .. } => reasoning.as_deref(),
        _ => None,
    }
}

/// Whether `chat` and `chat_stream` gave the same reply. Ids the client made up, because
/// the server gave none, may differ.
fn agree(scenario: Scenario, a: &ChatResponse, b: &ChatResponse) -> bool {
    let calls = |r: &ChatResponse| -> Vec<ToolCall> {
        let mut calls = r.message.tool_calls().to_vec();
        if scenario == Scenario::ToolCallWithoutId {
            calls.iter_mut().for_each(|c| c.id.clear());
        }
        calls
    };
    a.message.content() == b.message.content()
        && reasoning(a) == reasoning(b)
        && calls(a) == calls(b)
        && a.finish_reason == b.finish_reason
        && a.usage == b.usage
        && message_usage(a) == message_usage(b)
}

fn expect(scenario: Scenario, outcome: &Result<ChatResponse, ModelError>) -> Result<(), String> {
    if let Scenario::BrokenToolArguments = scenario {
        return require(
            matches!(outcome, Err(ModelError::InvalidToolCall { .. })),
            "broken arguments must be `InvalidToolCall`",
        );
    }
    if let Scenario::PromptTooLong = scenario {
        return require(
            matches!(outcome, Err(ModelError::ContextOverflow(_))),
            "a prompt that does not fit must be `ContextOverflow`",
        );
    }
    if let Scenario::UnfinishedReply = scenario {
        return require(outcome.is_err(), "a reply that broke off must be an error");
    }
    let reply = outcome.as_ref().map_err(|e| format!("failed: {e}"))?;
    let text = reply.message.content();
    let calls = reply.message.tool_calls();
    let finish = &reply.finish_reason;
    let args: Vec<&Value> = calls.iter().map(|c| &c.arguments).collect();
    let (first, second) = (json!({"a": 2, "b": 3}), json!({"a": 4, "b": 5}));
    let counted = |input_tokens, output_tokens| Usage {
        input_tokens,
        output_tokens,
        cached_tokens: 0,
    };
    let both = counted(INPUT_TOKENS, OUTPUT_TOKENS);
    let usage_is = |usage: Usage, complete: bool| {
        require(reply.usage == usage, "the token counts differ")?;
        require(
            message_usage(reply) == complete.then_some(usage),
            "the message must carry usage only when both counts were given",
        )
    };
    match scenario {
        Scenario::Text | Scenario::Thinking => {
            require(text == TEXT, "the text differs")?;
            require(
                *finish == FinishReason::EndTurn,
                "the turn must end normally",
            )?;
            usage_is(both, true)?;
            let want = (scenario == Scenario::Thinking).then_some(REASONING);
            require(
                reasoning(reply) == want,
                "reasoning differs or is mixed into the text",
            )
        }
        Scenario::ToolCall | Scenario::ToolCallWithoutId | Scenario::TwoToolCalls => {
            let want = if scenario == Scenario::TwoToolCalls {
                vec![&first, &second]
            } else {
                vec![&first]
            };
            require(args == want, "the tool calls differ")?;
            require(
                calls.iter().all(|c| c.name == TOOL),
                "the tool name differs",
            )?;
            if scenario == Scenario::ToolCallWithoutId {
                require(calls.iter().all(|c| !c.id.is_empty()), "a call has no id")?;
            } else {
                require(
                    calls
                        .iter()
                        .map(|c| c.id.as_str())
                        .eq(CALL_IDS.into_iter().take(calls.len())),
                    "the server's call ids were not kept",
                )?;
            }
            require(
                *finish == FinishReason::ToolUse,
                "the turn must end for tool use",
            )
        }
        Scenario::CutAtLimit => {
            require(text == CUT_TEXT, "the text before the cut was lost")?;
            require(
                *finish == FinishReason::MaxTokens,
                "a cut reply must be `MaxTokens`",
            )
        }
        Scenario::NoUsage | Scenario::PartialUsage => {
            require(text == TEXT, "the text differs")?;
            let input = if scenario == Scenario::PartialUsage {
                INPUT_TOKENS
            } else {
                0
            };
            usage_is(counted(input, 0), false)
        }
        Scenario::BrokenToolArguments | Scenario::PromptTooLong | Scenario::UnfinishedReply => {
            Ok(())
        }
    }
}

/// Hold `model` to one scenario, through `chat` and `chat_stream`. The server must answer
/// the scenario both times.
pub async fn check(model: &dyn ChatModel, scenario: Scenario) -> Result<(), String> {
    let whole = model.chat(request()).await;
    expect(scenario, &whole).map_err(|e| format!("{scenario:?}, chat: {e}"))?;
    let stream = streamed(model).await;
    expect(scenario, &stream).map_err(|e| format!("{scenario:?}, stream: {e}"))?;
    if let (Ok(whole), Ok(stream)) = (&whole, &stream) {
        require(
            agree(scenario, whole, stream),
            &format!("{scenario:?}: chat and stream disagree"),
        )?;
    }
    Ok(())
}

/// Check that counting and model facts answer: a count of the request is never zero.
pub async fn check_count_and_info(model: &dyn ChatModel) -> Result<(), String> {
    let count = model
        .count_tokens(&request())
        .await
        .map_err(|e| format!("count_tokens: {e}"))?;
    require(count.tokens() > 0, "count_tokens answered zero")?;
    let info = model
        .model_info()
        .await
        .map_err(|e| format!("model_info: {e}"))?;
    require(
        info.context_window != Some(0),
        "a window of zero is not a fact",
    )
}

/// Run every scenario with a model made for it, then [`check_count_and_info`] on the model
/// for [`Scenario::Text`], and return what failed.
pub async fn run(model_for: impl Fn(Scenario) -> Arc<dyn ChatModel>) -> Vec<String> {
    let mut failures = Vec::new();
    for scenario in Scenario::ALL {
        if let Err(failure) = check(model_for(scenario).as_ref(), scenario).await {
            failures.push(failure);
        }
    }
    if let Err(failure) = check_count_and_info(model_for(Scenario::Text).as_ref()).await {
        failures.push(failure);
    }
    failures
}
