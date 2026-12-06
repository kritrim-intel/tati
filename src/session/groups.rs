//! Tool-call/result group integrity for snapshots.

use std::collections::HashSet;

use crate::message::Message;

/// Check that every assistant tool call is answered by exactly one result placed right after
/// it, and that no tool result stands without its call. Returns what is wrong, if anything.
pub(super) fn check(messages: &[Message]) -> Result<(), String> {
    let mut i = 0;
    while i < messages.len() {
        match &messages[i] {
            Message::Assistant { tool_calls, .. } if !tool_calls.is_empty() => {
                let mut wanted: HashSet<&str> = HashSet::new();
                for call in tool_calls {
                    if !wanted.insert(call.id.as_str()) {
                        return Err(format!(
                            "message {i} repeats tool call id `{}` in one reply",
                            call.id
                        ));
                    }
                }
                let mut j = i + 1;
                while let Some(Message::Tool { call_id, .. }) = messages.get(j) {
                    if !wanted.remove(call_id.as_str()) {
                        return Err(format!(
                            "message {j} is a result for `{call_id}`, which the preceding tool calls did not request or already answered"
                        ));
                    }
                    j += 1;
                }
                if let Some(missing) = tool_calls.iter().find(|c| wanted.contains(c.id.as_str())) {
                    return Err(format!(
                        "tool call `{}` in message {i} has no result",
                        missing.id
                    ));
                }
                i = j;
            }
            Message::Tool { call_id, .. } => {
                return Err(format!(
                    "message {i} is a result for `{call_id}` with no tool call before it"
                ));
            }
            _ => i += 1,
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::message::ToolCall;

    fn call(id: &str) -> ToolCall {
        ToolCall::new(id, "t", json!({}))
    }

    #[test]
    fn complete_exchanges_pass_in_any_result_order() {
        let ok = vec![
            Message::user("q"),
            Message::assistant_with_tools("", vec![call("a"), call("b")]),
            Message::tool("b", "t", "x"),
            Message::tool("a", "t", "y"),
            Message::assistant("done"),
        ];
        assert_eq!(check(&ok), Ok(()));
    }

    #[test]
    fn missing_orphan_duplicate_and_misplaced_results_fail() {
        let missing = vec![Message::assistant_with_tools("", vec![call("a")])];
        let orphan = vec![Message::user("q"), Message::tool("a", "t", "x")];
        let duplicate = vec![
            Message::assistant_with_tools("", vec![call("a")]),
            Message::tool("a", "t", "x"),
            Message::tool("a", "t", "x"),
        ];
        let misplaced = vec![
            Message::assistant_with_tools("", vec![call("a")]),
            Message::user("interrupt"),
            Message::tool("a", "t", "x"),
        ];
        for bad in [missing, orphan, duplicate, misplaced] {
            assert!(check(&bad).is_err(), "{bad:?}");
        }
    }
}
