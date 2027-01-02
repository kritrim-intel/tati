//! Ollama's own `/api/chat` format: request body, reply and the stream of JSON lines. Pure
//! functions and a small state machine, no I/O.

use super::types::WindowShrink;
use std::time::Duration;

use serde_json::{Map, Value, json};

use super::openai_wire::{finish_reason, forced_choice, generated_id, parse_arguments};
use super::stream::{BlockDelta, BlockStart, StreamEvent};
use super::types::{
    ChatRequest, ChatResponse, FinishReason, ModelInfo, ResponseFormat, ServerTiming, Thinking,
};
use super::wire::{Facts, StreamDecoder, Wire};
use crate::error::ModelError;
use crate::message::{
    ContentBlock, ImageSource, Message, ToolCall, Usage, call_note, current_turn_start, reply_text,
    result_text,
};

/// Wire keys the client owns, which `extra` may never use.
const RESERVED_KEYS: &[&str] = &[
    "model",
    "messages",
    "stream",
    "tools",
    "format",
    "options",
    "think",
    "truncate",
    "shift",
    "keep_alive",
    // Spellings of typed fields, which Ollama would ignore here without a word.
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "max_tokens",
    "num_predict",
    "num_ctx",
    "stop",
    "seed",
    "presence_penalty",
    "frequency_penalty",
    "response_format",
    "tool_choice",
    "stream_options",
];

/// The native format of one Ollama client.
#[derive(Debug)]
pub(super) struct OllamaWire {
    pub(super) context_size: u32,
    pub(super) keep_alive: Option<Duration>,
}

/// The smallest window a client is shrunk to.
const SMALLEST_WINDOW: u32 = 2_048;

impl OllamaWire {
    /// The client's window, or the smaller one the request asks for.
    fn window(&self, asked: Option<u32>) -> u32 {
        asked.map_or(self.context_size, |w| w.min(self.context_size))
    }

    fn options(&self, request: &ChatRequest) -> Value {
        let o = &request.options;
        let mut out = Map::new();
        out.insert("num_ctx".into(), json!(self.window(request.context_window)));
        let mut set = |key: &str, value: Option<Value>| {
            if let Some(value) = value {
                out.insert(key.into(), value);
            }
        };
        set("temperature", o.temperature.map(number));
        set("top_p", o.top_p.map(number));
        set("top_k", o.top_k.map(|v| json!(v)));
        set("min_p", o.min_p.map(number));
        set("num_predict", o.max_tokens.map(|v| json!(v)));
        set("stop", (!o.stop.is_empty()).then(|| json!(o.stop)));
        set("seed", o.seed.map(|v| json!(v)));
        set("presence_penalty", o.presence_penalty.map(number));
        set("frequency_penalty", o.frequency_penalty.map(number));
        Value::Object(out)
    }
}

/// An `f32` as a JSON number without widening noise (`0.7` stays `0.7`).
fn number(v: f32) -> Value {
    v.to_string()
        .parse::<f64>()
        .ok()
        .and_then(serde_json::Number::from_f64)
        .map_or(Value::Null, Value::Number)
}

/// The `messages` array. A result's images follow the last `tool` message of its batch, in
/// one user message.
fn messages_to_wire(messages: &[Message]) -> Result<Value, ModelError> {
    let mut wire = Vec::with_capacity(messages.len());
    let mut images = Vec::new();
    let mut labels = Vec::new();
    let current = current_turn_start(messages);
    for (i, message) in messages.iter().enumerate() {
        if !matches!(message, Message::Tool { .. }) {
            flush_images(&mut wire, &mut labels, &mut images);
        }
        wire.push(match message {
            Message::System { content } => json!({"role": "system", "content": content}),
            Message::User { content } => json!({"role": "user", "content": content}),
            Message::Assistant {
                content,
                reasoning,
                tool_calls,
                ..
            } => {
                let mut m = Map::new();
                m.insert("role".into(), json!("assistant"));
                m.insert("content".into(), json!(content));
                // Only a turn still working through its tools needs its thinking back.
                if i >= current
                    && let Some(reasoning) = reasoning
                {
                    m.insert("thinking".into(), json!(reasoning));
                }
                if !tool_calls.is_empty() {
                    let calls = tool_calls.iter().enumerate().map(|(index, c)| {
                        json!({"id": c.id, "function": {
                            "index": index, "name": c.name, "arguments": c.arguments,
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
                let before = images.len();
                for block in blocks {
                    if let ContentBlock::Image { source, .. } = block {
                        match source {
                            ImageSource::Base64(data) => images.push(json!(data)),
                            ImageSource::Url(_) => {
                                return Err(ModelError::InvalidRequest(
                                    "native Ollama takes images as base64 data, not as a URL"
                                        .into(),
                                ));
                            }
                        }
                    }
                }
                let attached = images.len() > before;
                if attached {
                    labels.push(format!("Images from tool call {call_id} ({tool_name}):"));
                }
                // Images travel on their own; a binary document has no way to this server.
                let mut text = result_text(content, blocks, |b| {
                    matches!(b, ContentBlock::Document { .. })
                });
                if text.is_empty() && attached {
                    text = "(the result is the attached image)".to_owned();
                }
                json!({"role": "tool", "content": text,
                    "tool_name": tool_name, "tool_call_id": call_id})
            }
        });
    }
    flush_images(&mut wire, &mut labels, &mut images);
    Ok(Value::Array(wire))
}

fn flush_images(wire: &mut Vec<Value>, labels: &mut Vec<String>, images: &mut Vec<Value>) {
    if !images.is_empty() {
        wire.push(
            json!({"role": "user", "content": std::mem::take(labels).join("\n"),
            "images": std::mem::take(images)}),
        );
    }
}

/// The reply or one line of its stream, refusing what is an error in disguise.
fn parse_line(text: &str) -> Result<Value, ModelError> {
    let v: Value = serde_json::from_str(text)
        .map_err(|e| ModelError::Decode(format!("response is not JSON: {e}")))?;
    if v.get("error").is_some() {
        return Err(ModelError::from_http(500, text, None));
    }
    Ok(v)
}

/// The counts Ollama reported, and whether it reported both.
fn parse_usage(v: &Value) -> Option<(Usage, bool)> {
    let count = |k: &str| v.get(k).and_then(Value::as_u64);
    let (input, output) = (count("prompt_eval_count"), count("eval_count"));
    if input.is_none() && output.is_none() {
        return None;
    }
    let usage = Usage {
        input_tokens: input.unwrap_or(0),
        output_tokens: output.unwrap_or(0),
        cached_tokens: count("prompt_eval_cached_count").unwrap_or(0),
    };
    Some((usage, input.is_some() && output.is_some()))
}

/// Ollama's durations are in nanoseconds.
fn parse_timing(v: &Value) -> Option<ServerTiming> {
    let count = |k: &str| v.get(k).and_then(Value::as_u64);
    let time = |k: &str| count(k).map(Duration::from_nanos);
    let rate = |tokens: Option<u64>, time: Option<Duration>| {
        let seconds = time?.as_secs_f64();
        (seconds > 0.0).then(|| tokens.unwrap_or(0) as f64 / seconds)
    };
    let prompt = time("prompt_eval_duration");
    let generation = time("eval_duration");
    let evaluated = count("prompt_eval_count")
        .map(|n| n.saturating_sub(count("prompt_eval_cached_count").unwrap_or(0)));
    let timing = ServerTiming {
        prompt,
        generation,
        prompt_tokens_per_second: evaluated.and_then(|n| rate(Some(n), prompt)),
        output_tokens_per_second: count("eval_count").and_then(|n| rate(Some(n), generation)),
    };
    (timing != ServerTiming::default()).then_some(timing)
}

/// The calls in one message: id, name and the arguments as they arrived.
fn calls_of(message: &Value, first: usize) -> Result<Vec<(String, &str, &Value)>, ModelError> {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
        .map(|(i, call)| {
            let function = call.get("function").unwrap_or(&Value::Null);
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| ModelError::Decode("tool call without a name".into()))?;
            let id = call
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map_or_else(|| generated_id(first + i), str::to_owned);
            Ok((id, name, function.get("arguments").unwrap_or(&Value::Null)))
        })
        .collect()
}

fn text_of<'a>(message: &'a Value, key: &str) -> Option<&'a str> {
    message
        .get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
}

fn parse_response(body: &str, requested_model: &str) -> Result<ChatResponse, ModelError> {
    let v = parse_line(body)?;
    if v.get("done").and_then(Value::as_bool) != Some(true) {
        return Err(ModelError::Decode("the reply is not finished".into()));
    }
    let message = v
        .get("message")
        .ok_or_else(|| ModelError::Decode("response has no message".into()))?;
    let reason = v.get("done_reason").and_then(Value::as_str);
    let truncated = reason.map(FinishReason::from_provider) == Some(FinishReason::MaxTokens);
    let mut tool_calls = Vec::new();
    let mut notes = Vec::new();
    let mut problems = Vec::new();
    let mut cut_off = false;
    for (id, name, raw) in calls_of(message, 0)? {
        notes.push(call_note(
            &id,
            name,
            &raw.as_str().map_or_else(|| raw.to_string(), str::to_owned),
        ));
        match parse_arguments(name, raw) {
            Ok(arguments) => tool_calls.push(ToolCall::new(id, name, arguments)),
            // Cut by the token limit: keep max-tokens, dispatch nothing.
            Err(_) if truncated => cut_off = true,
            Err(e) => problems.push(e),
        }
    }
    if !problems.is_empty() {
        return Err(ModelError::InvalidToolCall {
            message: problems.join("; "),
            reply: reply_text(text_of(message, "content").unwrap_or_default(), notes),
        });
    }
    if cut_off {
        tool_calls.clear();
    }
    let (usage, complete) = parse_usage(&v).unwrap_or_default();
    let finish = finish_reason(reason, !tool_calls.is_empty());
    Ok(ChatResponse {
        message: Message::Assistant {
            opaque_reasoning: None,
            content: text_of(message, "content").unwrap_or_default().to_owned(),
            reasoning: text_of(message, "thinking").map(str::to_owned),
            tool_calls,
            usage: complete.then_some(usage),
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Block {
    Text,
    Reasoning,
    Tool,
}

/// A stream of JSON lines, ending with `done: true`.
#[derive(Debug, Default)]
struct OllamaStream {
    buf: Vec<u8>,
    started: bool,
    open: Option<(Block, usize)>,
    blocks: usize,
    calls: usize,
    /// The reason of the `done: true` line, once it came.
    done: Option<Option<String>>,
    usage: Option<(Usage, bool)>,
    timing: Option<ServerTiming>,
}

impl OllamaStream {
    fn close(&mut self, events: &mut Vec<StreamEvent>) {
        if let Some((_, index)) = self.open.take() {
            events.push(StreamEvent::ContentStop { index });
        }
    }

    fn start(&mut self, events: &mut Vec<StreamEvent>, kind: Block, block: BlockStart) -> usize {
        self.close(events);
        let index = self.blocks;
        self.blocks += 1;
        self.open = Some((kind, index));
        events.push(StreamEvent::ContentStart { index, block });
        index
    }

    /// Add to the open block of this kind, opening one if there is none.
    fn text(
        &mut self,
        events: &mut Vec<StreamEvent>,
        kind: Block,
        block: BlockStart,
        delta: BlockDelta,
    ) {
        let index = match self.open {
            Some((open, index)) if open == kind => index,
            _ => self.start(events, kind, block),
        };
        events.push(StreamEvent::ContentDelta { index, delta });
    }
}

impl StreamDecoder for OllamaStream {
    fn feed(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=pos).collect();
            out.extend(frame(&line));
        }
        out
    }

    fn flush(&mut self) -> Option<String> {
        frame(&std::mem::take(&mut self.buf))
    }

    fn decode(&mut self, frame: &str) -> Result<(Vec<StreamEvent>, bool), ModelError> {
        let v = parse_line(frame)?;
        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(StreamEvent::MessageStart {
                model: v.get("model").and_then(Value::as_str).map(str::to_owned),
            });
        }
        // Every line of a chat reply holds a message, the last one an empty one.
        let message = v
            .get("message")
            .filter(|m| m.is_object())
            .ok_or_else(|| ModelError::Decode("stream line has no message".into()))?;
        if let Some(text) = text_of(message, "thinking") {
            self.text(
                &mut events,
                Block::Reasoning,
                BlockStart::Reasoning,
                BlockDelta::Reasoning(text.to_owned()),
            );
        }
        if let Some(text) = text_of(message, "content") {
            self.text(
                &mut events,
                Block::Text,
                BlockStart::Text,
                BlockDelta::Text(text.to_owned()),
            );
        }
        // Ollama sends a call whole, so each is a block of its own.
        for (id, name, raw) in calls_of(message, self.calls)? {
            self.calls += 1;
            let index = self.start(
                &mut events,
                Block::Tool,
                BlockStart::ToolCall {
                    id,
                    name: name.to_owned(),
                },
            );
            let arguments = match raw {
                Value::Null => continue,
                Value::String(s) => s.clone(),
                other => other.to_string(),
            };
            events.push(StreamEvent::ContentDelta {
                index,
                delta: BlockDelta::ToolArguments(arguments),
            });
        }
        if let Some(usage) = parse_usage(&v) {
            self.usage = Some(usage);
        }
        let done = v.get("done").and_then(Value::as_bool) == Some(true);
        if done {
            self.done = Some(
                v.get("done_reason")
                    .and_then(Value::as_str)
                    .map(str::to_owned),
            );
            self.timing = parse_timing(&v);
        }
        Ok((events, done))
    }

    fn take_usage_events(&mut self) -> Vec<StreamEvent> {
        let Some((usage, complete)) = self.usage.take() else {
            return Vec::new();
        };
        let mut events = vec![StreamEvent::Usage(usage)];
        if !complete {
            events.push(StreamEvent::UsageIncomplete);
        }
        events
    }

    fn server_timing(&self) -> Option<ServerTiming> {
        self.timing
    }

    fn finish(&mut self) -> Result<Vec<StreamEvent>, ModelError> {
        let reason = self
            .done
            .take()
            .ok_or_else(|| ModelError::Decode("stream ended before `done: true`".into()))?;
        let mut events = Vec::new();
        self.close(&mut events);
        events.extend(self.take_usage_events());
        events.push(StreamEvent::MessageStop {
            finish_reason: finish_reason(reason.as_deref(), self.calls > 0),
        });
        Ok(events)
    }
}

fn frame(line: &[u8]) -> Option<String> {
    let line = String::from_utf8_lossy(line);
    let line = line.trim();
    (!line.is_empty()).then(|| line.to_owned())
}

impl Wire for OllamaWire {
    /// Ollama's MLX runner takes `num_ctx` as a hint and reads a longer prompt anyway.
    fn prompt_limit(&self, request: &ChatRequest) -> Option<u64> {
        Some(u64::from(self.window(request.context_window)))
    }

    fn smaller_window(&self, current: Option<u32>) -> Option<WindowShrink> {
        let from = self.window(current);
        let to = (from / 2).max(SMALLEST_WINDOW);
        (to < from).then_some(WindowShrink { from, to })
    }

    fn path(&self) -> &'static str {
        "/api/chat"
    }

    fn body(&self, model: &str, request: &ChatRequest, stream: bool) -> Result<Value, ModelError> {
        if let Some(choice) = forced_choice(request)? {
            return Err(ModelError::InvalidRequest(format!(
                "tool choice {choice:?} is not supported by Ollama"
            )));
        }
        let mut body = Map::new();
        body.insert("model".into(), json!(model));
        body.insert("stream".into(), json!(stream));
        body.insert("messages".into(), messages_to_wire(&request.messages)?);
        body.insert("options".into(), self.options(request));
        // A prompt or a chat that does not fit is an error, never a silent cut.
        body.insert("truncate".into(), json!(false));
        body.insert("shift".into(), json!(false));
        if !request.tools.is_empty() {
            let tools = request.tools.iter().map(|t| {
                json!({"type": "function", "function": {
                    "name": t.name, "description": t.description, "parameters": t.parameters,
                }})
            });
            body.insert("tools".into(), Value::Array(tools.collect()));
        }
        if let Some(mode) = request.options.thinking {
            let think = match mode {
                Thinking::Off => false,
                Thinking::On => true,
            };
            body.insert("think".into(), json!(think));
        }
        match &request.response_format {
            None | Some(ResponseFormat::Text) => {}
            Some(ResponseFormat::JsonObject) => {
                body.insert("format".into(), json!("json"));
            }
            // Ollama always holds the reply to the schema, so `strict` needs no field.
            Some(ResponseFormat::JsonSchema { schema, .. }) => {
                body.insert("format".into(), schema.clone());
            }
        }
        if let Some(keep_alive) = self.keep_alive {
            body.insert("keep_alive".into(), json!(keep_alive.as_secs()));
        }
        for (k, v) in &request.extra {
            if RESERVED_KEYS.contains(&k.as_str()) {
                return Err(ModelError::InvalidRequest(format!(
                    "`extra` key `{k}` collides with a field the client sets"
                )));
            }
            body.insert(k.clone(), v.clone());
        }
        Ok(Value::Object(body))
    }

    fn reply(&self, text: &str, model: &str) -> Result<ChatResponse, ModelError> {
        parse_response(text, model)
    }

    fn reply_timing(&self, text: &str) -> Option<ServerTiming> {
        serde_json::from_str(text)
            .ok()
            .and_then(|v| parse_timing(&v))
    }

    fn decoder(&self, _model: &str) -> Box<dyn StreamDecoder> {
        Box::new(OllamaStream::default())
    }

    fn project(&self, _model: &str, request: &mut ChatRequest) {
        for message in &mut request.messages {
            if let Message::Assistant {
                opaque_reasoning, ..
            } = message
            {
                *opaque_reasoning = None;
            }
        }
    }

    fn count_path(&self) -> Option<&'static str> {
        None
    }

    fn read_count(&self, _reply: &Value) -> Option<usize> {
        None
    }

    fn facts_request(&self, model: &str) -> Option<Facts> {
        Some(Facts::Post("/api/show", json!({"model": model})))
    }

    fn read_facts(&self, reply: &Value) -> ModelInfo {
        let capabilities = reply.get("capabilities").and_then(Value::as_array);
        let has = |name: &str| capabilities.map(|c| c.iter().any(|v| v == name));
        // The server runs the size it was asked for, up to what the model can hold.
        let model_limit = reply
            .get("model_info")
            .and_then(Value::as_object)
            .and_then(|info| {
                info.iter()
                    .find(|(k, _)| k.ends_with(".context_length"))
                    .and_then(|(_, v)| v.as_u64())
            })
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0);
        let asked = usize::try_from(self.context_size).unwrap_or(usize::MAX);
        ModelInfo {
            context_window: Some(model_limit.map_or(asked, |limit| asked.min(limit))),
            vision: has("vision"),
            thinking: has("thinking"),
            tools: has("tools"),
        }
    }

    fn sends_reasoning(&self) -> bool {
        true
    }
}
