//! The OpenAI-compatible wire format: request building, response parsing and incremental
//! server-sent-event decoding. Pure functions and small state machines, no I/O. This is the
//! one place that converts between tati's types and the wire JSON.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value, json};

use super::dialect::Dialect;
use super::stream::{BlockDelta, BlockStart, StreamEvent};
use super::types::{ChatRequest, ChatResponse, FinishReason, ResponseFormat, ToolChoice};
use super::types::{ModelInfo, ServerTiming};
use super::wire::{Facts, StreamDecoder, Wire};
use crate::error::ModelError;
use crate::message::{
    ContentBlock, ImageSource, Message, OpaqueReasoning, ToolCall, Usage, call_note,
    current_turn_start, reply_text, result_text,
};

/// Wire keys owned by typed fields (set or not), which `extra` may never use.
const RESERVED_KEYS: &[&str] = &[
    "model",
    "stream",
    "stream_options",
    "messages",
    "tools",
    "temperature",
    "top_p",
    "max_tokens",
    "stop",
    "seed",
    "response_format",
];

/// Build the JSON body of a chat completions request.
fn request_body(
    model: &str,
    request: &ChatRequest,
    stream: bool,
    include_usage: bool,
    dialect: &dyn Dialect,
) -> Result<Value, ModelError> {
    let mut body = Map::new();
    body.insert("model".into(), json!(model));
    body.insert("stream".into(), json!(stream));
    if include_usage {
        body.insert("stream_options".into(), json!({"include_usage": true}));
    }
    let messages = messages_to_wire(&request.messages, model, dialect)?;
    body.insert("messages".into(), messages);
    if !request.tools.is_empty() {
        let tools = request.tools.iter().map(|t| {
            json!({"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters,
            }})
        });
        body.insert("tools".into(), Value::Array(tools.collect()));
    }
    if let Some(choice) = forced_choice(request)? {
        dialect.tool_choice(choice, &mut body)?;
    }
    dialect.sampling(&request.options, &mut body)?;
    if let Some(mode) = request.options.thinking {
        dialect.thinking(mode, &mut body)?;
    }
    match &request.response_format {
        None | Some(ResponseFormat::Text) => {}
        Some(ResponseFormat::JsonObject) => {
            body.insert("response_format".into(), json!({"type": "json_object"}));
        }
        Some(ResponseFormat::JsonSchema {
            name,
            schema,
            strict,
        }) => {
            body.insert(
                "response_format".into(),
                json!({"type": "json_schema", "json_schema": {
                    "name": name, "schema": schema, "strict": strict,
                }}),
            );
        }
    }
    // Precedence: typed fields own their wire keys. A colliding `extra` key is an error,
    // never a silent overwrite (or a silent drop).
    for (k, v) in &request.extra {
        if body.contains_key(k) || RESERVED_KEYS.contains(&k.as_str()) {
            return Err(ModelError::InvalidRequest(format!(
                "`extra` key `{k}` collides with a typed request field; \
                 set it through the typed API instead"
            )));
        }
        body.insert(k.clone(), v.clone());
    }
    Ok(Value::Object(body))
}

/// The choice the server has to enforce, if any, checked against the offered tools.
pub(super) fn forced_choice(request: &ChatRequest) -> Result<Option<&ToolChoice>, ModelError> {
    let problem = match &request.tool_choice {
        None | Some(ToolChoice::Auto) => return Ok(None),
        Some(ToolChoice::Any) if request.tools.is_empty() => "no tool is offered".to_owned(),
        Some(ToolChoice::Tool(name)) if !request.tools.iter().any(|t| &t.name == name) => {
            format!("`{name}` is not an offered tool")
        }
        Some(choice) => return Ok(Some(choice)),
    };
    Err(ModelError::InvalidRequest(format!(
        "invalid tool choice: {problem}"
    )))
}

fn opaque_reasoning_survives_projection(message: &Message, dialect: &dyn Dialect) -> bool {
    let Message::Assistant {
        reasoning: Some(reasoning),
        ..
    } = message
    else {
        return true;
    };
    let mut fields = Map::new();
    dialect.reasoning(reasoning, &mut fields);
    !fields.is_empty()
}

/// The `messages` array. A `tool` message holds only text, so the images of a batch of
/// results follow it in one user message, after the last `tool` message of the batch.
fn messages_to_wire(
    messages: &[Message],
    model: &str,
    dialect: &dyn Dialect,
) -> Result<Value, ModelError> {
    let mut wire = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    let current = current_turn_start(messages);
    for (i, message) in messages.iter().enumerate() {
        if !matches!(message, Message::Tool { .. }) {
            flush_images(&mut wire, &mut images);
        }
        let mut out = message_to_wire(message, &mut images)?;
        if i >= current
            && let Message::Assistant {
                reasoning: Some(reasoning),
                ..
            } = message
            && let Some(out) = out.as_object_mut()
        {
            dialect.reasoning(reasoning, out);
        }
        if i >= current
            && let Message::Assistant {
                opaque_reasoning: Some(opaque),
                ..
            } = message
            && opaque_reasoning_survives_projection(message, dialect)
            && let Some(provider) = dialect.provider_id()
            && let Some(data) = opaque.for_origin(provider, model)
            && let Some(out) = out.as_object_mut()
        {
            dialect.opaque_reasoning(data, out);
        }
        wire.push(out);
    }
    flush_images(&mut wire, &mut images);
    Ok(Value::Array(wire))
}

fn flush_images(wire: &mut Vec<Value>, images: &mut Vec<Value>) {
    if !images.is_empty() {
        wire.push(json!({"role": "user", "content": std::mem::take(images)}));
    }
}

/// The text of a `tool` message, with the result's images appended to `images`.
fn tool_content(
    call_id: &str,
    tool_name: &str,
    content: &str,
    blocks: &[ContentBlock],
    images: &mut Vec<Value>,
) -> String {
    let mut labelled = false;
    for block in blocks {
        if let ContentBlock::Image { format, source } = block {
            let url = match source {
                ImageSource::Base64(data) => {
                    format!("data:{};base64,{data}", format.mime_type())
                }
                ImageSource::Url(url) => url.clone(),
            };
            if !labelled {
                let label = format!("Images from tool call {call_id} ({tool_name}):");
                images.push(json!({"type": "text", "text": label}));
                labelled = true;
            }
            images.push(json!({"type": "image_url", "image_url": {"url": url}}));
        }
    }
    // Images travel on their own; a binary document has no way to this server.
    let text = result_text(content, blocks, |b| {
        matches!(b, ContentBlock::Document { .. })
    });
    if text.is_empty() && labelled {
        "(the result is the attached image)".to_owned()
    } else {
        text
    }
}

fn message_to_wire(message: &Message, images: &mut Vec<Value>) -> Result<Value, ModelError> {
    Ok(match message {
        Message::System { content } => json!({"role": "system", "content": content}),
        Message::User { content } => json!({"role": "user", "content": content}),
        Message::Assistant {
            content,
            tool_calls,
            ..
        } => {
            let mut m = Map::new();
            m.insert("role".into(), json!("assistant"));
            if content.is_empty() && !tool_calls.is_empty() {
                m.insert("content".into(), Value::Null);
            } else {
                m.insert("content".into(), json!(content));
            }
            if !tool_calls.is_empty() {
                let calls = tool_calls.iter().map(|c| {
                    json!({"id": c.id, "type": "function", "function": {
                        "name": c.name, "arguments": c.arguments.to_string(),
                    }})
                });
                m.insert("tool_calls".into(), Value::Array(calls.collect()));
            }
            Value::Object(m)
        }
        Message::Tool {
            call_id,
            tool_name,
            content,
            blocks,
            ..
        } => {
            let content = tool_content(call_id, tool_name, content, blocks, images);
            json!({"role": "tool", "tool_call_id": call_id, "content": content})
        }
    })
}

/// A server that says `stop` while returning tool calls still means "tool use".
pub(super) fn finish_reason(raw: Option<&str>, has_tool_calls: bool) -> FinishReason {
    let reason = raw.map_or(FinishReason::EndTurn, FinishReason::from_provider);
    if has_tool_calls && reason == FinishReason::EndTurn {
        FinishReason::ToolUse
    } else {
        reason
    }
}

fn parse_usage(v: &Value) -> Option<Usage> {
    let obj = v.as_object()?;
    let count = |k: &str| obj.get(k).and_then(Value::as_u64).unwrap_or(0);
    let cached = obj
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Some(Usage {
        input_tokens: count("prompt_tokens"),
        output_tokens: count("completion_tokens"),
        cached_tokens: cached,
    })
}

fn complete_usage(value: &Value) -> bool {
    value.get("prompt_tokens").and_then(Value::as_u64).is_some()
        && value
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .is_some()
}

/// `llama-server`'s `timings` object. Fields it leaves out, or reports as nonsense, stay unset.
fn parse_server_timing(v: &Value) -> Option<ServerTiming> {
    let obj = v.get("timings")?.as_object()?;
    let number = |k: &str| {
        obj.get(k)
            .and_then(Value::as_f64)
            .filter(|n| n.is_finite() && *n >= 0.0)
    };
    let time = |k: &str| number(k).and_then(|ms| Duration::try_from_secs_f64(ms / 1000.0).ok());
    let timing = ServerTiming {
        prompt: time("prompt_ms"),
        generation: time("predicted_ms"),
        prompt_tokens_per_second: number("prompt_per_second"),
        output_tokens_per_second: number("predicted_per_second"),
    };
    (timing != ServerTiming::default()).then_some(timing)
}

/// Arguments arrive as a JSON string (OpenAI) or occasionally an object (some servers).
pub(super) fn parse_arguments(name: &str, raw: &Value) -> Result<Value, String> {
    match raw {
        Value::String(s) if s.trim().is_empty() => Ok(json!({})),
        Value::String(s) => serde_json::from_str(s)
            .map_err(|e| format!("the arguments of tool call `{name}` are not valid JSON: {e}")),
        Value::Null => Ok(json!({})),
        other => Ok(other.clone()),
    }
}

fn reasoning_of(obj: &Value) -> Option<&str> {
    ["reasoning_content", "reasoning"]
        .iter()
        .find_map(|k| obj.get(*k).and_then(Value::as_str))
        .filter(|s| !s.is_empty())
}

/// Parse a non-streaming chat completion body.
fn parse_response(
    body: &str,
    requested_model: &str,
    dialect: &dyn Dialect,
) -> Result<ChatResponse, ModelError> {
    let v: Value = serde_json::from_str(body)
        .map_err(|e| ModelError::Decode(format!("response is not JSON: {e}")))?;
    let choice = v
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|c| c.first())
        .ok_or_else(|| ModelError::Decode("response has no choices".into()))?;
    let message = choice
        .get("message")
        .ok_or_else(|| ModelError::Decode("choice has no message".into()))?;

    let truncated = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .map(FinishReason::from_provider)
        == Some(FinishReason::MaxTokens);
    let mut tool_calls = Vec::new();
    let mut cut_off = false;
    let mut notes = Vec::new();
    let mut problems = Vec::new();
    for (i, call) in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let function = call.get("function").unwrap_or(&Value::Null);
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| ModelError::Decode("tool call without a name".into()))?;
        let id = call
            .get("id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map_or_else(|| generated_id(i), str::to_owned);
        let raw = function.get("arguments").unwrap_or(&Value::Null);
        notes.push(call_note(
            &id,
            name,
            &raw.as_str().map_or_else(|| raw.to_string(), str::to_owned),
        ));
        match parse_arguments(name, raw) {
            Ok(arguments) => tool_calls.push(ToolCall::new(id, name, arguments)),
            // Arguments cut by the token limit: keep max-tokens, dispatch nothing.
            Err(_) if truncated => cut_off = true,
            // Keep going: the error reports every call of the reply.
            Err(e) => problems.push(e),
        }
    }
    if !problems.is_empty() {
        let text = message
            .get("content")
            .and_then(Value::as_str)
            .unwrap_or_default();
        return Err(ModelError::InvalidToolCall {
            message: problems.join("; "),
            reply: reply_text(text, notes),
        });
    }
    if cut_off {
        tool_calls.clear();
    }

    let reported_usage = v.get("usage");
    let usage = reported_usage.and_then(parse_usage).unwrap_or_default();
    // Keep the numeric accounting contract, while retaining whether both counts were
    // actually reported. A missing field is not evidence that the count was zero.
    let complete_usage = reported_usage.is_some_and(complete_usage);
    let finish = finish_reason(
        choice.get("finish_reason").and_then(Value::as_str),
        !tool_calls.is_empty(),
    );
    Ok(ChatResponse {
        message: Message::Assistant {
            opaque_reasoning: (!cut_off)
                .then(|| {
                    dialect.provider_id().and_then(|provider| {
                        dialect.read_opaque_reasoning(message).map(|data| {
                            Box::new(OpaqueReasoning {
                                provider: provider.to_owned(),
                                model: requested_model.to_owned(),
                                data,
                            })
                        })
                    })
                })
                .flatten(),
            content: message
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
            reasoning: reasoning_of(message).map(str::to_owned),
            tool_calls,
            usage: complete_usage.then_some(usage),
        },
        usage,
        model: v
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or(requested_model)
            .to_owned(),
        finish_reason: finish,
        timing: None,
    })
}

pub(super) fn generated_id(index: usize) -> String {
    format!("call_{index}")
}

/// Reassembles server-sent-event lines from arbitrary byte packets and yields the payload
/// of each `data:` line. A partial line, even one split inside a UTF-8 character, is
/// buffered until its newline arrives.
#[derive(Debug, Default)]
struct SseDecoder {
    buf: Vec<u8>,
}

impl SseDecoder {
    /// Feed bytes; returns the `data:` payloads of every line completed by them.
    pub(super) fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            out.extend(data_payload(&line));
        }
        out
    }

    /// Flush a final line that had no trailing newline.
    pub(super) fn finish(&mut self) -> Option<String> {
        let line = std::mem::take(&mut self.buf);
        data_payload(&line)
    }
}

fn data_payload(line: &[u8]) -> Option<String> {
    let line = String::from_utf8_lossy(line);
    let line = line.trim_end_matches(['\n', '\r']);
    let rest = line.strip_prefix("data:")?;
    let rest = rest.strip_prefix(' ').unwrap_or(rest);
    (!rest.is_empty()).then(|| rest.to_owned())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum BlockKey {
    Text,
    Reasoning,
    Tool(u64),
}

/// Turns streamed `chat.completion.chunk` payloads into [`StreamEvent`]s, merging tool-call
/// fragments by their `index` and holding the final usage and finish reason until the
/// stream ends (usage arrives in a chunk after the finish reason).
#[derive(Debug, Default)]
struct ChunkTranslator {
    started: bool,
    blocks: HashMap<BlockKey, usize>,
    current: Option<usize>,
    next_block: usize,
    finish: Option<String>,
    usage: Option<Usage>,
    usage_incomplete: bool,
    server_timing: Option<ServerTiming>,
    has_tool_calls: bool,
    has_opaque_reasoning: bool,
}

impl ChunkTranslator {
    /// Translate a chunk and retain complete opaque data provided by the dialect.
    pub(super) fn push_with_dialect(
        &mut self,
        payload: &str,
        model: &str,
        dialect: &dyn Dialect,
    ) -> Result<Vec<StreamEvent>, ModelError> {
        let mut events = self.push(payload)?;
        let Some(provider) = dialect.provider_id() else {
            return Ok(events);
        };
        let value: Value = serde_json::from_str(payload)
            .map_err(|e| ModelError::Decode(format!("bad stream chunk: {e}")))?;
        if let Some(delta) = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|v| v.first())
            .and_then(|v| v.get("delta"))
            && let Some(data) = dialect.read_opaque_reasoning(delta)
        {
            if self.has_opaque_reasoning {
                return Err(ModelError::Decode(
                    "stream contained multiple opaque reasoning payloads".into(),
                ));
            }
            self.has_opaque_reasoning = true;
            events.push(StreamEvent::OpaqueReasoning(OpaqueReasoning {
                provider: provider.to_owned(),
                model: model.to_owned(),
                data,
            }));
        }
        Ok(events)
    }

    /// Translate one `data:` payload (not `[DONE]`).
    pub(super) fn push(&mut self, payload: &str) -> Result<Vec<StreamEvent>, ModelError> {
        let v: Value = serde_json::from_str(payload)
            .map_err(|e| ModelError::Decode(format!("bad stream chunk: {e}")))?;
        if v.get("error").is_some() {
            return Err(ModelError::from_http(500, payload, None));
        }
        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(StreamEvent::MessageStart {
                model: v.get("model").and_then(Value::as_str).map(str::to_owned),
            });
        }
        if let Some(u) = v.get("usage").and_then(parse_usage) {
            self.usage = Some(u);
            self.usage_incomplete = !v.get("usage").is_some_and(complete_usage);
        }
        if let Some(timing) = parse_server_timing(&v) {
            self.server_timing = Some(timing);
        }
        let Some(choice) = v
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|c| c.first())
        else {
            return Ok(events);
        };
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish = Some(reason.to_owned());
        }
        let delta = choice.get("delta").unwrap_or(&Value::Null);
        if let Some(text) = reasoning_of(delta) {
            self.delta(
                &mut events,
                BlockKey::Reasoning,
                BlockStart::Reasoning,
                BlockDelta::Reasoning(text.to_owned()),
            );
        }
        if let Some(text) = delta
            .get("content")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            self.delta(
                &mut events,
                BlockKey::Text,
                BlockStart::Text,
                BlockDelta::Text(text.to_owned()),
            );
        }
        for (pos, frag) in delta
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
            self.tool_fragment(&mut events, pos, frag);
        }
        Ok(events)
    }

    /// The server's own figures, if any chunk carried them.
    pub(super) fn server_timing(&self) -> Option<ServerTiming> {
        self.server_timing
    }

    pub(super) fn take_usage_events(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if let Some(usage) = self.usage.take() {
            events.push(StreamEvent::Usage(usage));
            if self.usage_incomplete {
                events.push(StreamEvent::UsageIncomplete);
            }
        }
        events
    }

    /// End of stream: close the open block, then usage and the message stop.
    pub(super) fn finish(&mut self) -> Result<Vec<StreamEvent>, ModelError> {
        let reason = self
            .finish
            .take()
            .ok_or_else(|| ModelError::Decode("stream ended without a finish reason".into()))?;
        let mut events = Vec::new();
        self.close_current(&mut events);
        events.extend(self.take_usage_events());
        events.push(StreamEvent::MessageStop {
            finish_reason: finish_reason(Some(&reason), self.has_tool_calls),
        });
        Ok(events)
    }

    fn close_current(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some(index) = self.current.take() {
            events.push(StreamEvent::ContentStop { index });
        }
    }

    /// Switch to the block for `key` (opening it on first use) and push a delta.
    fn enter(&mut self, events: &mut Vec<StreamEvent>, key: BlockKey, start: BlockStart) -> usize {
        if let Some(&index) = self.blocks.get(&key) {
            if self.current != Some(index) {
                self.close_current(events);
                self.current = Some(index);
            }
            return index;
        }
        self.close_current(events);
        let index = self.next_block;
        self.next_block += 1;
        self.blocks.insert(key, index);
        self.current = Some(index);
        events.push(StreamEvent::ContentStart {
            index,
            block: start,
        });
        index
    }

    fn delta(
        &mut self,
        events: &mut Vec<StreamEvent>,
        key: BlockKey,
        start: BlockStart,
        delta: BlockDelta,
    ) {
        let index = self.enter(events, key, start);
        events.push(StreamEvent::ContentDelta { index, delta });
    }

    fn tool_fragment(&mut self, events: &mut Vec<StreamEvent>, pos: usize, frag: &Value) {
        self.has_tool_calls = true;
        let tool_index = frag
            .get("index")
            .and_then(Value::as_u64)
            .unwrap_or(pos as u64);
        let function = frag.get("function").unwrap_or(&Value::Null);
        let key = BlockKey::Tool(tool_index);
        let start = BlockStart::ToolCall {
            id: frag
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(|| generated_id(tool_index as usize), str::to_owned),
            name: function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned(),
        };
        let args = match function.get("arguments") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Object(o)) => Value::Object(o.clone()).to_string(),
            _ => String::new(),
        };
        let index = self.enter(events, key, start);
        if !args.is_empty() {
            events.push(StreamEvent::ContentDelta {
                index,
                delta: BlockDelta::ToolArguments(args),
            });
        }
    }
}

/// The OpenAI chat-completions format, with the provider's [`Dialect`].
#[derive(Debug)]
pub(super) struct OpenAiWire {
    pub(super) dialect: Arc<dyn Dialect>,
    /// Ask for token usage on streamed calls.
    pub(super) stream_usage: bool,
}

impl Wire for OpenAiWire {
    fn path(&self) -> &'static str {
        "/chat/completions"
    }

    fn body(&self, model: &str, request: &ChatRequest, stream: bool) -> Result<Value, ModelError> {
        request_body(
            model,
            request,
            stream,
            stream && self.stream_usage,
            self.dialect.as_ref(),
        )
    }

    fn reply(&self, text: &str, model: &str) -> Result<ChatResponse, ModelError> {
        parse_response(text, model, self.dialect.as_ref())
    }

    fn reply_timing(&self, text: &str) -> Option<ServerTiming> {
        serde_json::from_str(text)
            .ok()
            .and_then(|v| parse_server_timing(&v))
    }

    fn decoder(&self, model: &str) -> Box<dyn StreamDecoder> {
        Box::new(OpenAiStream {
            lines: SseDecoder::default(),
            translator: ChunkTranslator::default(),
            model: model.to_owned(),
            dialect: self.dialect.clone(),
        })
    }

    fn project(&self, model: &str, request: &mut ChatRequest) {
        let provider = self.dialect.provider_id();
        for message in &mut request.messages {
            let keep_reasoning =
                opaque_reasoning_survives_projection(message, self.dialect.as_ref());
            if let Message::Assistant {
                reasoning,
                opaque_reasoning,
                ..
            } = message
            {
                if !keep_reasoning {
                    *reasoning = None;
                    *opaque_reasoning = None;
                }
                if opaque_reasoning.as_ref().is_some_and(|opaque| {
                    provider.is_none_or(|provider| opaque.for_origin(provider, model).is_none())
                }) {
                    *opaque_reasoning = None;
                }
            }
        }
    }

    fn count_path(&self) -> Option<&'static str> {
        self.dialect.count_path()
    }

    fn read_count(&self, reply: &Value) -> Option<usize> {
        self.dialect.read_count(reply)
    }

    fn facts_request(&self, _model: &str) -> Option<Facts> {
        self.dialect.facts_path().map(Facts::Get)
    }

    fn read_facts(&self, reply: &Value) -> ModelInfo {
        self.dialect.read_facts(reply)
    }

    fn sends_reasoning(&self) -> bool {
        let mut probe = Map::new();
        self.dialect.reasoning("probe", &mut probe);
        !probe.is_empty() || self.dialect.provider_id().is_some()
    }
}

/// One streamed reply: server-sent events, ended by `[DONE]`.
struct OpenAiStream {
    lines: SseDecoder,
    translator: ChunkTranslator,
    model: String,
    dialect: Arc<dyn Dialect>,
}

impl StreamDecoder for OpenAiStream {
    fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        self.lines.feed(bytes)
    }

    fn flush(&mut self) -> Option<String> {
        self.lines.finish()
    }

    fn decode(&mut self, frame: &str) -> Result<(Vec<StreamEvent>, bool), ModelError> {
        if frame == "[DONE]" {
            return Ok((Vec::new(), true));
        }
        self.translator
            .push_with_dialect(frame, &self.model, self.dialect.as_ref())
            .map(|events| (events, false))
    }

    fn take_usage_events(&mut self) -> Vec<StreamEvent> {
        self.translator.take_usage_events()
    }

    fn server_timing(&self) -> Option<ServerTiming> {
        self.translator.server_timing()
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, ModelError> {
        self.translator.finish()
    }
}

#[cfg(test)]
mod usage_presence_tests {
    use super::*;

    #[test]
    fn response_distinguishes_complete_missing_and_partial_usage() {
        for (usage_json, expected_input, expected_output, complete) in [
            (serde_json::Value::Null, 0, 0, false),
            (json!({"prompt_tokens": 9}), 9, 0, false),
            (json!({"completion_tokens": 4}), 0, 4, false),
            (
                json!({"prompt_tokens": 0, "completion_tokens": 0}),
                0,
                0,
                true,
            ),
            (
                json!({"prompt_tokens": 9, "completion_tokens": 4}),
                9,
                4,
                true,
            ),
        ] {
            let body = json!({
                "choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": usage_json
            });
            let response = parse_response(
                &body.to_string(),
                "model",
                &super::super::dialect::GenericDialect,
            )
            .unwrap();
            assert_eq!(response.usage.input_tokens, expected_input);
            assert_eq!(response.usage.output_tokens, expected_output);
            let Message::Assistant { usage, .. } = response.message else {
                panic!("expected assistant response");
            };
            assert_eq!(usage.is_some(), complete);
        }
    }

    #[test]
    fn streamed_usage_marks_partial_but_accepts_reported_zero() {
        for (usage, complete) in [
            (json!({"prompt_tokens": 9}), false),
            (json!({"prompt_tokens": 0, "completion_tokens": 0}), true),
        ] {
            let mut translator = ChunkTranslator::default();
            let chunk =
                json!({"choices": [{"delta": {}, "finish_reason": "stop"}], "usage": usage});
            let mut events = translator.push(&chunk.to_string()).unwrap();
            events.extend(translator.finish().unwrap());
            let mut acc = crate::model::StreamAccumulator::new();
            for event in &events {
                acc.push(event);
            }
            let response = acc.finish().unwrap();
            let Message::Assistant { usage, .. } = response.message else {
                panic!("expected assistant response")
            };
            assert_eq!(usage.is_some(), complete);
        }
    }
}
