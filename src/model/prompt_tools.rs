//! The prompt-based JSON tool protocol (`ToolCallMode::PromptJson`) for models whose chat
//! template has no native tool calling.
//!
//! One pure codec, used by both `chat` and `chat_stream`:
//!
//! - [`project`] rewrites a [`ChatRequest`] for the wire: tool specs move into the system
//!   prompt as a small text-or-call JSON protocol, and prior tool calls and results become
//!   ordinary `assistant` and `user` messages (so templates with strict role alternation
//!   still work).
//! - [`decode`] reads the complete reply text back into a canonical [`ChatResponse`] with
//!   real [`ToolCall`]s and stable ids (`call_0`, `call_1`, ...).
//!
//! Canonical history is never changed; this projection exists only on the way out.

use serde_json::{Value, json};

use super::types::{ChatRequest, ChatResponse, FinishReason, ToolChoice};
use crate::error::ModelError;
use crate::message::{Message, ToolCall, result_text};

const PROTOCOL: &str = "You can use tools. Reply with exactly one JSON object and nothing else.\n\
\n\
To use tools: {\"tool_calls\":[{\"name\":\"<tool name>\",\"arguments\":{...}}]}\n\
To answer the user: {\"answer\":\"<your answer>\"}\n\
\n\
List several entries in \"tool_calls\" to call several tools at once. Tool results arrive \
in the next user message. Use only these tools:";

/// Rewrite `request` for a server without native tool calling. A request with no tools and
/// no tool history comes back unchanged. Offering tools together with a `response_format`
/// is rejected, because the format would forbid the envelope.
pub(super) fn project(request: &ChatRequest) -> Result<ChatRequest, ModelError> {
    if !matches!(request.tool_choice, None | Some(ToolChoice::Auto)) {
        return Err(ModelError::InvalidRequest(
            "a forced tool choice cannot be enforced in prompt-JSON mode".into(),
        ));
    }
    let envelope = !request.tools.is_empty();
    if envelope && request.response_format.is_some() {
        return Err(ModelError::InvalidRequest(
            "response_format cannot be combined with tools in prompt-JSON mode: \
             the reply must be the call-or-answer envelope"
                .into(),
        ));
    }
    let mut messages: Vec<Message> = Vec::with_capacity(request.messages.len() + 1);
    let mut pending_results: Vec<String> = Vec::new();
    // True while the last pushed message is a merged tool-result user message.
    let mut last_is_results = false;
    for message in &request.messages {
        if let Message::Tool {
            call_id,
            tool_name,
            content,
            is_error,
            blocks,
        } = message
        {
            // These results travel inside a plain user message, which holds text only.
            let text = result_text(content, blocks, |_| true);
            pending_results.push(render_result(call_id, tool_name, &text, *is_error));
            continue;
        }
        if !pending_results.is_empty() {
            flush_results(&mut messages, &mut pending_results);
            last_is_results = true;
        }
        if let (Message::User { content: next }, true, Some(Message::User { content })) =
            (message, last_is_results, messages.last_mut())
        {
            // Resuming after tool results: keep roles strictly alternating.
            content.push_str("\n\n");
            content.push_str(next);
            last_is_results = false;
            continue;
        }
        last_is_results = false;
        messages.push(match message {
            Message::Assistant {
                content,
                tool_calls,
                ..
            } => Message::Assistant {
                content: render_assistant(content, tool_calls, envelope),
                reasoning: None,
                opaque_reasoning: None,
                tool_calls: Vec::new(),
                usage: None,
            },
            other => other.clone(),
        });
    }
    flush_results(&mut messages, &mut pending_results);

    if envelope {
        let instructions = protocol_text(request);
        match messages.first_mut() {
            Some(Message::System { content }) => {
                content.push_str("\n\n");
                content.push_str(&instructions);
            }
            _ => messages.insert(0, Message::system(instructions)),
        }
    }

    let mut projected = request.clone();
    projected.messages = messages;
    projected.tools = Vec::new();
    Ok(projected)
}

fn flush_results(messages: &mut Vec<Message>, pending: &mut Vec<String>) {
    if !pending.is_empty() {
        messages.push(Message::user(pending.join("\n\n")));
        pending.clear();
    }
}

fn render_result(call_id: &str, tool_name: &str, content: &str, is_error: bool) -> String {
    let label = if is_error {
        "Tool error"
    } else {
        "Tool result"
    };
    format!("{label} for {call_id} ({tool_name}):\n{content}")
}

/// An assistant turn as the model should see it. With the protocol active it is echoed in
/// the protocol's own format; on a tool-free turn calls are described in prose so the model
/// is not invited to answer in an envelope nobody will decode.
fn render_assistant(content: &str, tool_calls: &[ToolCall], envelope: bool) -> String {
    if tool_calls.is_empty() {
        return if envelope {
            json!({"answer": content}).to_string()
        } else {
            content.to_owned()
        };
    }
    if envelope {
        let calls: Vec<Value> = tool_calls
            .iter()
            .map(|c| json!({"name": c.name, "arguments": c.arguments}))
            .collect();
        let mut envelope = json!({"tool_calls": calls});
        if !content.is_empty() {
            envelope["answer"] = json!(content);
        }
        return envelope.to_string();
    }
    let mut lines: Vec<String> = Vec::new();
    if !content.is_empty() {
        lines.push(content.to_owned());
    }
    lines.extend(tool_calls.iter().map(|c| {
        format!(
            "[I called tool `{}` ({}) with {}]",
            c.name, c.id, c.arguments
        )
    }));
    lines.join("\n")
}

fn protocol_text(request: &ChatRequest) -> String {
    let mut text = String::from(PROTOCOL);
    for tool in &request.tools {
        text.push_str(&format!(
            "\n\n- {}: {}\n  arguments (JSON Schema): {}",
            tool.name, tool.description, tool.parameters
        ));
    }
    text
}

/// Turn a complete reply to a projected request into a canonical response: the envelope
/// becomes tool calls (or plain answer text). Call it only for requests that offered tools.
pub(super) fn decode(response: ChatResponse) -> Result<ChatResponse, ModelError> {
    let Message::Assistant {
        content,
        reasoning,
        usage,
        ..
    } = response.message
    else {
        return Ok(response);
    };
    let truncated = response.finish_reason == FinishReason::MaxTokens;
    let (content, tool_calls) = decode_text(&content, truncated)?;
    let finish_reason = if !tool_calls.is_empty() && response.finish_reason == FinishReason::EndTurn
    {
        FinishReason::ToolUse
    } else {
        response.finish_reason
    };
    Ok(ChatResponse {
        message: Message::Assistant {
            opaque_reasoning: None,
            content,
            reasoning,
            tool_calls,
            usage,
        },
        usage: response.usage,
        model: response.model,
        finish_reason,
        timing: response.timing,
    })
}

/// Reply text to `(answer text, calls)`.
///
/// Text that does not start with `{` (after an optional code fence) is a plain answer, the
/// honest outcome when a small model ignores the format. Text that does start with `{` is
/// an attempted envelope and must be valid, otherwise it is a [`ModelError::InvalidToolCall`],
/// unless the token limit cut it off: then the text is kept, no call is made, and the
/// caller's `MaxTokens` finish reason stands.
fn decode_text(text: &str, truncated: bool) -> Result<(String, Vec<ToolCall>), ModelError> {
    match decode_envelope(text) {
        Ok(decoded) => Ok(decoded),
        // Whatever is wrong with a reply the token limit cut off, dispatch nothing.
        Err(_) if truncated => Ok((text.to_owned(), Vec::new())),
        Err(detail) => Err(ModelError::InvalidToolCall {
            message: format!("malformed tool-call envelope: {detail}"),
            reply: text.to_owned(),
        }),
    }
}

fn decode_envelope(text: &str) -> Result<(String, Vec<ToolCall>), String> {
    let body = strip_fence(text.trim());
    if !body.starts_with('{') {
        return Ok((text.to_owned(), Vec::new()));
    }
    let parsed = serde_json::Deserializer::from_str(body)
        .into_iter::<Value>()
        .next();
    let value = match parsed {
        Some(Ok(value)) => value,
        Some(Err(e)) => return Err(format!("not valid JSON: {e}")),
        None => return Err("empty".to_owned()),
    };
    let Value::Object(object) = value else {
        return Err("not a JSON object".to_owned());
    };

    let calls = match object.get("tool_calls") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(i, item)| decode_call(i, item))
            .collect::<Result<Vec<_>, _>>()?,
        Some(_) => return Err("`tool_calls` must be an array".to_owned()),
    };
    let answer = match object.get("answer") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => return Err("`answer` must be a string".to_owned()),
    };
    if calls.is_empty() && answer.is_none() {
        return Err("it has neither a non-empty `tool_calls` nor an `answer`".to_owned());
    }
    Ok((answer.unwrap_or_default(), calls))
}

fn decode_call(index: usize, item: &Value) -> Result<ToolCall, String> {
    let name = item
        .get("name")
        .and_then(Value::as_str)
        .filter(|n| !n.is_empty())
        .ok_or_else(|| format!("tool call {index} has no `name`"))?;
    let arguments = match item.get("arguments") {
        None | Some(Value::Null) => json!({}),
        Some(Value::String(s)) if s.trim().is_empty() => json!({}),
        Some(Value::String(s)) => serde_json::from_str(s)
            .map_err(|e| format!("tool call `{name}` arguments are not valid JSON: {e}"))?,
        Some(other) => other.clone(),
    };
    Ok(ToolCall::new(format!("call_{index}"), name, arguments))
}

/// Remove one surrounding Markdown code fence, with or without a language tag.
fn strip_fence(text: &str) -> &str {
    let Some(rest) = text.strip_prefix("```") else {
        return text;
    };
    let rest = rest.split_once('\n').map_or(rest, |(_, body)| body);
    rest.trim_end().strip_suffix("```").unwrap_or(rest).trim()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ToolSpec;

    fn spec() -> ToolSpec {
        ToolSpec {
            name: "add".into(),
            description: "Add numbers".into(),
            parameters: json!({"type": "object"}),
        }
    }

    #[test]
    fn answer_envelope_becomes_text() {
        let (text, calls) = decode_text(r#"{"answer":"hi"}"#, false).unwrap();
        assert_eq!((text.as_str(), calls.len()), ("hi", 0));
    }

    #[test]
    fn decoding_an_envelope_drops_opaque_reasoning() {
        let mut message = Message::assistant(r#"{"answer":"hi"}"#);
        if let Message::Assistant {
            opaque_reasoning, ..
        } = &mut message
        {
            *opaque_reasoning = Some(Box::new(crate::message::OpaqueReasoning {
                provider: "test".into(),
                model: "model".into(),
                data: json!({"signature": "draft"}),
            }));
        }
        let decoded = decode(ChatResponse {
            message,
            model: "model".into(),
            usage: Default::default(),
            finish_reason: FinishReason::EndTurn,
            timing: None,
        })
        .unwrap();
        assert_eq!(decoded.message, Message::assistant("hi"));
    }

    #[test]
    fn string_arguments_are_parsed_and_missing_ones_default_to_an_object() {
        let (_, calls) = decode_text(
            r#"{"tool_calls":[{"name":"a","arguments":"{\"x\":1}"},{"name":"b"}]}"#,
            false,
        )
        .unwrap();
        assert_eq!(calls[0], ToolCall::new("call_0", "a", json!({"x": 1})));
        assert_eq!(calls[1], ToolCall::new("call_1", "b", json!({})));
    }

    #[test]
    fn trailing_text_after_the_envelope_is_ignored() {
        let (_, calls) = decode_text(
            r#"{"tool_calls":[{"name":"a","arguments":{}}]} Done."#,
            false,
        )
        .unwrap();
        assert_eq!(calls.len(), 1);
    }

    #[test]
    fn non_array_calls_and_non_string_answers_are_rejected() {
        assert!(decode_text(r#"{"tool_calls":{}}"#, false).is_err());
        assert!(decode_text(r#"{"answer":3}"#, false).is_err());
        assert!(decode_text(r#"{"tool_calls":[]}"#, false).is_err());
    }

    #[test]
    fn fences_are_stripped_with_or_without_a_language_tag() {
        assert_eq!(strip_fence("```json\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fence("```\n{\"a\":1}\n```"), "{\"a\":1}");
        assert_eq!(strip_fence("{\"a\":1}"), "{\"a\":1}");
    }

    #[test]
    fn projection_without_tools_or_history_is_identity() {
        let request = ChatRequest::new(vec![Message::system("s"), Message::user("u")]);
        assert_eq!(project(&request).unwrap(), request);
    }

    #[test]
    fn projection_inserts_a_system_message_when_there_is_none() {
        let request = ChatRequest::new(vec![Message::user("u")]).with_tools(vec![spec()]);
        let projected = project(&request).unwrap();
        assert!(projected.tools.is_empty());
        assert!(matches!(projected.messages[0], Message::System { .. }));
        assert!(projected.messages[0].content().contains("add: Add numbers"));
        assert_eq!(projected.messages[1], Message::user("u"));
    }

    #[test]
    fn plain_assistant_turns_are_wrapped_only_while_the_protocol_is_active() {
        let history = vec![
            Message::user("u"),
            Message::assistant("hello"),
            Message::user("again"),
        ];
        let with_tools =
            project(&ChatRequest::new(history.clone()).with_tools(vec![spec()])).unwrap();
        assert_eq!(with_tools.messages[2].content(), r#"{"answer":"hello"}"#);
        let without = project(&ChatRequest::new(history)).unwrap();
        assert_eq!(without.messages[1].content(), "hello");
    }
}
