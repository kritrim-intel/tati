//! Granular stream events, a channel-backed stream and an accumulator that rebuilds the
//! final response.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use super::types::{ChatResponse, FinishReason, Timing};
use crate::error::ModelError;
use crate::message::{Message, OpaqueReasoning, ToolCall, Usage, call_note, reply_text};

/// A boxed stream of model events, as returned by `ChatModel::chat_stream`.
pub type ChatStream = Pin<Box<dyn Stream<Item = Result<StreamEvent, ModelError>> + Send>>;

/// What kind of content block is starting.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
#[non_exhaustive]
pub enum BlockStart {
    /// Answer text.
    Text,
    /// Thinking text from a reasoning model.
    Reasoning,
    /// A tool call; id and name are known when the block opens.
    ToolCall {
        /// Call id.
        id: String,
        /// Tool name.
        name: String,
    },
}

/// An incremental piece of a content block.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "text", rename_all = "snake_case")]
#[non_exhaustive]
pub enum BlockDelta {
    /// More answer text.
    Text(String),
    /// More thinking text.
    Reasoning(String),
    /// More of a tool call's JSON arguments, as raw text fragments.
    ToolArguments(String),
}

/// One event of a streamed model reply. Events arrive in order: `MessageStart`, then for
/// each block `ContentStart`, any number of `ContentDelta`, `ContentStop`; `Usage` may
/// appear anywhere, as may `Timing` and `OpaqueReasoning`; `MessageStop` ends the reply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
#[non_exhaustive]
pub enum StreamEvent {
    /// The reply begins.
    MessageStart {
        /// Model name the server reported, when known.
        model: Option<String>,
    },
    /// A content block opens at `index`.
    ContentStart {
        /// Block index within the reply.
        index: usize,
        /// Block kind.
        block: BlockStart,
    },
    /// New content for the block at `index`.
    ContentDelta {
        /// Block index within the reply.
        index: usize,
        /// The increment.
        delta: BlockDelta,
    },
    /// The block at `index` is complete.
    ContentStop {
        /// Block index within the reply.
        index: usize,
    },
    /// Complete provider-specific reasoning for this reply.
    OpaqueReasoning(OpaqueReasoning),
    /// Usage metadata, usually sent once near the end.
    Usage(Usage),
    /// One or more token counts were not reported; numeric usage may be incomplete.
    UsageIncomplete,
    /// How long the call took, sent by a client that measures it, before `MessageStop`.
    Timing(Timing),
    /// The reply is complete.
    MessageStop {
        /// Why generation stopped.
        finish_reason: FinishReason,
    },
}

/// Sending half of a [`ChannelStream`].
pub type EventSender = mpsc::Sender<Result<StreamEvent, ModelError>>;

/// A [`Stream`] over a tokio channel receiver. This is the hand-written bridge that lets a
/// spawned task feed a `chat_stream` result without `tokio-stream`. Dropping the stream
/// closes the channel, so a producer sees `send` fail and can stop.
pub struct ChannelStream {
    rx: mpsc::Receiver<Result<StreamEvent, ModelError>>,
}

impl ChannelStream {
    /// Wrap a receiver.
    pub fn new(rx: mpsc::Receiver<Result<StreamEvent, ModelError>>) -> Self {
        Self { rx }
    }

    /// Create a bounded channel and the stream over its receiving end.
    pub fn channel(buffer: usize) -> (EventSender, ChannelStream) {
        let (tx, rx) = mpsc::channel(buffer);
        (tx, ChannelStream::new(rx))
    }

    /// Box into a [`ChatStream`].
    pub fn boxed(self) -> ChatStream {
        Box::pin(self)
    }
}

impl Stream for ChannelStream {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

#[derive(Debug)]
enum Block {
    Text(String),
    Reasoning(String),
    Tool {
        id: String,
        name: String,
        args: String,
    },
}

/// Folds [`StreamEvent`]s back into a [`ChatResponse`]. Streaming and non-streaming paths
/// therefore produce the same shape.
#[derive(Debug, Default)]
pub struct StreamAccumulator {
    model: String,
    opaque_reasoning: Option<OpaqueReasoning>,
    duplicate_opaque_reasoning: bool,
    blocks: Vec<Option<Block>>,
    usage: Usage,
    usage_seen: bool,
    usage_incomplete: bool,
    finish_reason: Option<FinishReason>,
    timing: Option<Timing>,
}

impl StreamAccumulator {
    /// An empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Apply one event. Deltas for an unopened block are ignored.
    pub fn push(&mut self, event: &StreamEvent) {
        match event {
            StreamEvent::MessageStart { model } => {
                if let Some(m) = model {
                    self.model = m.clone();
                }
            }
            StreamEvent::ContentStart { index, block } => {
                if self.blocks.len() <= *index {
                    self.blocks.resize_with(index + 1, || None);
                }
                self.blocks[*index] = Some(match block {
                    BlockStart::Text => Block::Text(String::new()),
                    BlockStart::Reasoning => Block::Reasoning(String::new()),
                    BlockStart::ToolCall { id, name } => Block::Tool {
                        id: id.clone(),
                        name: name.clone(),
                        args: String::new(),
                    },
                });
            }
            StreamEvent::ContentDelta { index, delta } => {
                match (self.blocks.get_mut(*index).and_then(Option::as_mut), delta) {
                    (Some(Block::Text(s)), BlockDelta::Text(d))
                    | (Some(Block::Reasoning(s)), BlockDelta::Reasoning(d))
                    | (Some(Block::Tool { args: s, .. }), BlockDelta::ToolArguments(d)) => {
                        s.push_str(d);
                    }
                    _ => {}
                }
            }
            StreamEvent::ContentStop { .. } => {}
            StreamEvent::OpaqueReasoning(value) => {
                if self.opaque_reasoning.is_some() {
                    self.duplicate_opaque_reasoning = true;
                } else {
                    self.opaque_reasoning = Some(value.clone());
                }
            }
            StreamEvent::Usage(u) => {
                self.usage_incomplete |= self
                    .usage
                    .input_tokens
                    .checked_add(u.input_tokens)
                    .is_none()
                    || self
                        .usage
                        .output_tokens
                        .checked_add(u.output_tokens)
                        .is_none()
                    || self
                        .usage
                        .cached_tokens
                        .checked_add(u.cached_tokens)
                        .is_none();
                self.usage += *u;
                self.usage_seen = true;
            }
            StreamEvent::UsageIncomplete => self.usage_incomplete = true,
            StreamEvent::Timing(timing) => self.timing = Some(*timing),
            StreamEvent::MessageStop { finish_reason } => {
                self.finish_reason = Some(finish_reason.clone());
            }
        }
    }

    /// Usage seen so far, so a reply that fails to build can still be counted.
    pub(crate) fn usage(&self) -> Usage {
        self.usage
    }

    /// Build the response. Fails with [`ModelError::Decode`] if the stream never stopped,
    /// or with [`ModelError::InvalidToolCall`] if a tool call's arguments are not valid
    /// JSON. If the finish reason is
    /// [`FinishReason::MaxTokens`] and any tool call's arguments were cut off, the outcome
    /// stays `MaxTokens` and the response carries no tool calls.
    pub fn finish(self) -> Result<ChatResponse, ModelError> {
        if self.duplicate_opaque_reasoning {
            return Err(ModelError::Decode(
                "multiple opaque reasoning payloads in one stream".into(),
            ));
        }
        let finish_reason = self
            .finish_reason
            .ok_or_else(|| ModelError::Decode("stream ended without a message stop".into()))?;
        let truncated = finish_reason == FinishReason::MaxTokens;
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut tool_calls = Vec::new();
        let mut cut_off = false;
        let mut notes = Vec::new();
        let mut problems = Vec::new();
        for block in self.blocks.into_iter().flatten() {
            match block {
                Block::Text(s) => content.push_str(&s),
                Block::Reasoning(s) => reasoning.push_str(&s),
                Block::Tool { id, name, args } => {
                    notes.push(call_note(&id, &name, &args));
                    let arguments = if args.trim().is_empty() {
                        serde_json::json!({})
                    } else {
                        match serde_json::from_str(&args) {
                            Ok(v) => v,
                            // Arguments cut by the token limit are not a decode fault:
                            // keep the max-tokens outcome and dispatch no tool at all.
                            Err(_) if truncated => {
                                cut_off = true;
                                continue;
                            }
                            // Keep going: the error reports every call of the reply.
                            Err(e) => {
                                problems.push(format!(
                                    "the arguments of tool call `{name}` are not valid JSON: {e}"
                                ));
                                continue;
                            }
                        }
                    };
                    tool_calls.push(ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        if !problems.is_empty() {
            return Err(ModelError::InvalidToolCall {
                message: problems.join("; "),
                reply: reply_text(&content, notes),
            });
        }
        if cut_off {
            tool_calls.clear();
        }
        Ok(ChatResponse {
            message: Message::Assistant {
                opaque_reasoning: if cut_off {
                    None
                } else {
                    self.opaque_reasoning.map(Box::new)
                },
                content,
                reasoning: (!reasoning.is_empty()).then_some(reasoning),
                tool_calls,
                usage: (self.usage_seen && !self.usage_incomplete).then_some(self.usage),
            },
            usage: self.usage,
            model: self.model,
            finish_reason,
            timing: self.timing,
        })
    }
}

/// Replay a complete response as stream events. Used by the default `chat_stream`.
pub fn response_to_events(response: &ChatResponse) -> Vec<StreamEvent> {
    let mut events = vec![StreamEvent::MessageStart {
        model: Some(response.model.clone()),
    }];
    let mut index = 0;
    if let Message::Assistant {
        content,
        reasoning,
        opaque_reasoning,
        tool_calls,
        ..
    } = &response.message
    {
        if let Some(value) = opaque_reasoning {
            events.push(StreamEvent::OpaqueReasoning(value.as_ref().clone()));
        }
        if let Some(r) = reasoning {
            push_block(
                &mut events,
                &mut index,
                BlockStart::Reasoning,
                BlockDelta::Reasoning(r.clone()),
            );
        }
        if !content.is_empty() {
            push_block(
                &mut events,
                &mut index,
                BlockStart::Text,
                BlockDelta::Text(content.clone()),
            );
        }
        for call in tool_calls {
            push_block(
                &mut events,
                &mut index,
                BlockStart::ToolCall {
                    id: call.id.clone(),
                    name: call.name.clone(),
                },
                BlockDelta::ToolArguments(call.arguments.to_string()),
            );
        }
    }
    events.push(StreamEvent::Usage(response.usage));
    if !matches!(&response.message, Message::Assistant { usage: Some(usage), .. } if *usage == response.usage)
    {
        events.push(StreamEvent::UsageIncomplete);
    }
    events.extend(response.timing.map(StreamEvent::Timing));
    events.push(StreamEvent::MessageStop {
        finish_reason: response.finish_reason.clone(),
    });
    events
}

fn push_block(
    events: &mut Vec<StreamEvent>,
    index: &mut usize,
    start: BlockStart,
    delta: BlockDelta,
) {
    events.push(StreamEvent::ContentStart {
        index: *index,
        block: start,
    });
    events.push(StreamEvent::ContentDelta {
        index: *index,
        delta,
    });
    events.push(StreamEvent::ContentStop { index: *index });
    *index += 1;
}

#[cfg(test)]
mod tests {
    #[test]
    fn overflowed_usage_is_not_complete() {
        use super::*;
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::Usage(Usage {
            input_tokens: u64::MAX,
            ..Usage::default()
        }));
        acc.push(&StreamEvent::Usage(Usage {
            input_tokens: 1,
            ..Usage::default()
        }));
        acc.push(&StreamEvent::MessageStop {
            finish_reason: FinishReason::EndTurn,
        });
        let response = acc.finish().unwrap();
        assert!(matches!(
            response.message,
            Message::Assistant { usage: None, .. }
        ));
    }
    use std::future::poll_fn;

    use serde_json::json;

    use super::*;

    async fn next(s: &mut ChatStream) -> Option<Result<StreamEvent, ModelError>> {
        poll_fn(|cx| s.as_mut().poll_next(cx)).await
    }

    #[tokio::test]
    async fn channel_stream_yields_events_in_order_then_ends() {
        let (tx, stream) = ChannelStream::channel(4);
        let mut stream = stream.boxed();
        tx.send(Ok(StreamEvent::MessageStart { model: None }))
            .await
            .unwrap();
        tx.send(Err(ModelError::Transport("cut".into())))
            .await
            .unwrap();
        drop(tx);
        assert_eq!(
            next(&mut stream).await,
            Some(Ok(StreamEvent::MessageStart { model: None }))
        );
        assert_eq!(
            next(&mut stream).await,
            Some(Err(ModelError::Transport("cut".into())))
        );
        assert_eq!(next(&mut stream).await, None);
    }

    #[tokio::test]
    async fn dropping_the_stream_closes_the_producer() {
        let (tx, stream) = ChannelStream::channel(1);
        drop(stream);
        assert!(
            tx.send(Ok(StreamEvent::MessageStart { model: None }))
                .await
                .is_err()
        );
    }

    #[test]
    fn accumulator_rebuilds_text_reasoning_tool_call_and_usage() {
        let response = ChatResponse {
            message: Message::Assistant {
                opaque_reasoning: None,
                content: "hello".into(),
                reasoning: Some("hmm".into()),
                tool_calls: vec![ToolCall::new("c1", "add", json!({"a": 1}))],
                usage: Some(Usage {
                    input_tokens: 4,
                    output_tokens: 2,
                    cached_tokens: 0,
                }),
            },
            usage: Usage {
                input_tokens: 4,
                output_tokens: 2,
                cached_tokens: 0,
            },
            model: "m".into(),
            finish_reason: FinishReason::ToolUse,
            timing: None,
        };
        let mut acc = StreamAccumulator::new();
        for e in response_to_events(&response) {
            acc.push(&e);
        }
        assert_eq!(acc.finish().unwrap(), response);
    }

    #[test]
    fn accumulator_joins_split_argument_fragments() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ContentStart {
            index: 0,
            block: BlockStart::ToolCall {
                id: "c".into(),
                name: "t".into(),
            },
        });
        for part in ["{\"a\":", " 1", "}"] {
            acc.push(&StreamEvent::ContentDelta {
                index: 0,
                delta: BlockDelta::ToolArguments(part.into()),
            });
        }
        acc.push(&StreamEvent::MessageStop {
            finish_reason: FinishReason::ToolUse,
        });
        let resp = acc.finish().unwrap();
        assert_eq!(resp.message.tool_calls()[0].arguments, json!({"a": 1}));
    }

    #[test]
    fn accumulator_errors_without_message_stop_or_with_bad_arguments() {
        assert!(matches!(
            StreamAccumulator::new().finish(),
            Err(ModelError::Decode(_))
        ));
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ContentStart {
            index: 0,
            block: BlockStart::ToolCall {
                id: "c".into(),
                name: "t".into(),
            },
        });
        acc.push(&StreamEvent::ContentDelta {
            index: 0,
            delta: BlockDelta::ToolArguments("{oops".into()),
        });
        acc.push(&StreamEvent::MessageStop {
            finish_reason: FinishReason::ToolUse,
        });
        assert!(matches!(
            acc.finish(),
            Err(ModelError::InvalidToolCall { .. })
        ));
    }

    fn truncated_tool_stream(finish_reason: FinishReason) -> StreamAccumulator {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ContentStart {
            index: 0,
            block: BlockStart::Text,
        });
        acc.push(&StreamEvent::ContentDelta {
            index: 0,
            delta: BlockDelta::Text("let me".into()),
        });
        acc.push(&StreamEvent::ContentStart {
            index: 1,
            block: BlockStart::ToolCall {
                id: "c".into(),
                name: "t".into(),
            },
        });
        acc.push(&StreamEvent::ContentDelta {
            index: 1,
            delta: BlockDelta::ToolArguments("{\"a\": 1, \"b".into()),
        });
        acc.push(&StreamEvent::MessageStop { finish_reason });
        acc
    }

    #[test]
    fn truncated_tool_arguments_at_the_token_limit_dispatch_nothing() {
        let resp = truncated_tool_stream(FinishReason::MaxTokens)
            .finish()
            .unwrap();
        assert_eq!(resp.finish_reason, FinishReason::MaxTokens);
        assert!(resp.message.tool_calls().is_empty());
        assert_eq!(resp.message.content(), "let me");
    }

    #[test]
    fn truncated_tool_arguments_with_a_tool_use_finish_are_an_invalid_tool_call() {
        assert!(matches!(
            truncated_tool_stream(FinishReason::ToolUse).finish(),
            Err(ModelError::InvalidToolCall { .. })
        ));
    }

    #[test]
    fn complete_tool_calls_at_the_token_limit_are_kept() {
        let mut acc = StreamAccumulator::new();
        acc.push(&StreamEvent::ContentStart {
            index: 0,
            block: BlockStart::ToolCall {
                id: "c".into(),
                name: "t".into(),
            },
        });
        acc.push(&StreamEvent::ContentDelta {
            index: 0,
            delta: BlockDelta::ToolArguments("{\"a\": 1}".into()),
        });
        acc.push(&StreamEvent::MessageStop {
            finish_reason: FinishReason::MaxTokens,
        });
        assert_eq!(acc.finish().unwrap().message.tool_calls().len(), 1);
    }

    #[test]
    fn events_serialize_with_event_tag() {
        let v = serde_json::to_value(StreamEvent::ContentDelta {
            index: 1,
            delta: BlockDelta::Reasoning("x".into()),
        })
        .unwrap();
        assert_eq!(v["event"], "content_delta");
        assert_eq!(v["delta"], json!({"kind": "reasoning", "text": "x"}));
    }
}
