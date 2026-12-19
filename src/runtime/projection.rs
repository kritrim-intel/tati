//! Pure selection for the request projection: group messages, shorten oversized tool
//! results and keep the newest groups that fit the budget. Canonical history is never
//! touched; everything here works on copies.

use std::ops::Range;

use super::budget::{ContextPolicy, TokenEstimator};
use crate::message::{ContentBlock, DocumentSource, Message, current_turn_start};
use crate::model::{ResponseFormat, ToolSpec};

/// The request view of a history: what to send, and what it cost to get there.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Projection {
    pub messages: Vec<Message>,
    /// Estimated tokens of the whole request: fixed part plus these messages.
    pub tokens: usize,
    pub dropped_messages: usize,
    pub shortened_results: usize,
    /// Estimated tokens the protected payload needs (fixed part plus the task group).
    pub required: usize,
    /// Tokens the request may use.
    pub available: usize,
}

/// The protected payload alone does not fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Preflight {
    pub required: usize,
    pub available: usize,
}

/// Build the request view of `history` (the conversation without the system prompt).
///
/// `fixed` is the estimated cost of everything that is not history (system prompt, tool
/// schemas, response format). The task message at `task_index` is always kept; so are the
/// newest groups (see [`group_messages`]) that fit what is left, with no gap. `level` is
/// the overflow-recovery depth: each level halves the tool-result limit, and `cap` (when
/// set) lowers the available budget below the configured one.
pub(crate) fn project(
    policy: &ContextPolicy,
    reasoning: bool,
    fixed: usize,
    history: &[Message],
    task_index: usize,
    level: u32,
    cap: Option<usize>,
) -> Result<Projection, Preflight> {
    let estimator = policy.estimator();
    let configured = policy.budget().available();
    let capped = cap.map_or(configured, |cap| cap.min(configured));
    let base_limit = policy
        .window()
        .max_tool_result_tokens()
        .unwrap_or(configured / 4)
        .max(1);
    let limit = base_limit.checked_shr(level).unwrap_or(0).max(1);

    let mut view = history.to_vec();
    let shortened = shorten_tool_results(&mut view, limit, estimator);
    let groups = group_messages(&view);
    let task_group = groups.iter().position(|g| g.contains(&task_index));
    let cost_of = |range: &Range<usize>| -> usize {
        history_tokens(estimator, &view, range.clone(), reasoning)
    };

    let protected = task_group.map_or(0, |g| cost_of(&groups[g]));
    let required = fixed + protected;
    // A cap only asks for a smaller request: it never goes below the protected payload,
    // which stays sendable while it fits the configured budget.
    let available = capped.max(required.min(configured));
    if required > available {
        return Err(Preflight {
            required,
            available,
        });
    }
    let mut remaining = available - required;
    let mut keep = vec![false; groups.len()];
    if let Some(g) = task_group {
        keep[g] = true;
    }
    for (g, range) in groups.iter().enumerate().rev() {
        if keep[g] {
            continue;
        }
        let cost = cost_of(range);
        if cost > remaining {
            break; // a window has no gaps: everything older goes too
        }
        remaining -= cost;
        keep[g] = true;
    }

    let mut messages = Vec::new();
    let mut tokens = fixed;
    let mut shortened_results = 0;
    for (range, kept) in groups.iter().zip(&keep) {
        if *kept {
            tokens += cost_of(range);
            shortened_results += range.clone().filter(|i| shortened.contains(i)).count();
            messages.extend_from_slice(&view[range.clone()]);
        }
    }
    Ok(Projection {
        tokens,
        dropped_messages: history.len() - messages.len(),
        shortened_results,
        messages,
        required,
        available,
    })
}

/// Estimated tokens of everything in a request that is not conversation history: the
/// system prompt, the tool schemas and the response format.
pub(crate) fn fixed_tokens(
    estimator: &dyn TokenEstimator,
    system: &str,
    tools: &[ToolSpec],
    format: Option<&ResponseFormat>,
) -> usize {
    let system = if system.is_empty() {
        0
    } else {
        message_tokens(estimator, &Message::system(system))
    };
    let tools: usize = tools
        .iter()
        .map(|t| {
            estimator.count(&t.name)
                + estimator.count(&t.description)
                + estimator.count(&t.parameters.to_string())
        })
        .sum();
    let format = format
        .and_then(|f| serde_json::to_string(f).ok())
        .map_or(0, |f| estimator.count(&f));
    system + tools + format
}

/// Tokens the messages at `range` cost in a request made of `messages`: each message, plus
/// the reasoning that goes back to the server with it, if the model sends any (`reasoning`).
pub(crate) fn history_tokens(
    estimator: &dyn TokenEstimator,
    messages: &[Message],
    range: Range<usize>,
    reasoning: bool,
) -> usize {
    let current = if reasoning {
        current_turn_start(messages)
    } else {
        messages.len()
    };
    range
        .map(|i| {
            let reasoning = match &messages[i] {
                Message::Assistant {
                    reasoning,
                    opaque_reasoning,
                    ..
                } if i >= current => {
                    reasoning.as_ref().map_or(0, |r| estimator.count(r))
                        + opaque_reasoning
                            .as_ref()
                            .map_or(0, |r| estimator.count(&r.data.to_string()))
                }
                _ => 0,
            };
            message_tokens(estimator, &messages[i]) + reasoning
        })
        .sum()
}

/// Tokens one message costs in a request: its text, any tool calls, plus a fixed per-message
/// framing cost.
pub(crate) fn message_tokens(estimator: &dyn TokenEstimator, message: &Message) -> usize {
    const FRAMING: usize = 4;
    let extra = match message {
        Message::Assistant { tool_calls, .. } => tool_calls
            .iter()
            .map(|c| {
                estimator.count(&c.id)
                    + estimator.count(&c.name)
                    + estimator.count(&c.arguments.to_string())
            })
            .sum(),
        Message::Tool {
            call_id,
            tool_name,
            blocks,
            ..
        } => {
            estimator.count(call_id)
                + estimator.count(tool_name)
                + blocks
                    .iter()
                    .map(|b| block_tokens(estimator, b))
                    .sum::<usize>()
        }
        _ => 0,
    };
    estimator.count(message.content()) + extra + FRAMING
}

/// Tokens charged for one image. The estimator reads text, and the real cost depends on the
/// image size and the model, so this is a flat figure for an image of about a megapixel.
const IMAGE_TOKENS: usize = 1_024;

fn block_tokens(estimator: &dyn TokenEstimator, block: &ContentBlock) -> usize {
    match (block.as_text(), block) {
        (Some(text), _) => estimator.count(&text),
        (None, ContentBlock::Document { source, .. }) => match source {
            DocumentSource::Base64(data) | DocumentSource::Text(data) => estimator.count(data),
        },
        (None, _) => IMAGE_TOKENS,
    }
}

/// Shorten every tool result longer than `limit` tokens, in place, and return the indices
/// of the ones shortened. The call id, tool name and error flag are kept. The leading text
/// is served first, then each block in order from what is left: a text-like block that does
/// not fit keeps its head, and anything else is replaced by a note saying it was omitted.
pub(crate) fn shorten_tool_results(
    messages: &mut [Message],
    limit: usize,
    estimator: &dyn TokenEstimator,
) -> Vec<usize> {
    let mut shortened = Vec::new();
    for (i, message) in messages.iter_mut().enumerate() {
        let Message::Tool {
            content, blocks, ..
        } = message
        else {
            continue;
        };
        let mut changed = false;
        if let Some(cut) = shorten_text(content, limit, estimator) {
            *content = cut;
            changed = true;
        }
        let mut left = limit.saturating_sub(estimator.count(content));
        for block in blocks {
            let cost = block_tokens(estimator, block);
            if cost <= left {
                left -= cost;
                continue;
            }
            let cut = block
                .as_text()
                .filter(|_| left > 0)
                .and_then(|text| shorten_text(&text, left, estimator));
            let smaller = cut.unwrap_or_else(|| {
                format!("[{} omitted to fit the context budget]", block.label())
            });
            // A replacement that is not smaller than the block is no use.
            if estimator.count(&smaller) < cost {
                *block = ContentBlock::text(smaller);
                changed = true;
            }
            left = 0;
        }
        if changed {
            shortened.push(i);
        }
    }
    shortened
}

/// `text` cut to about `limit` tokens plus a marker, or `None` when it already fits.
pub(crate) fn shorten_text(
    text: &str,
    limit: usize,
    estimator: &dyn TokenEstimator,
) -> Option<String> {
    let total = estimator.count(text);
    if total <= limit {
        return None;
    }
    // Largest character prefix that fits, found by bisection (cost grows with length).
    let offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    let (mut lo, mut hi) = (0, offsets.len());
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if estimator.count(&text[..offsets[mid - 1] + char_len(text, offsets[mid - 1])]) <= limit {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let end = if lo == 0 {
        0
    } else {
        offsets[lo - 1] + char_len(text, offsets[lo - 1])
    };
    let cut = format!(
        "{}\n[truncated: showing about {limit} of {total} tokens]",
        &text[..end]
    );
    // A cut that is not smaller than the original (marker included) is no use.
    (estimator.count(&cut) < total).then_some(cut)
}

fn char_len(text: &str, at: usize) -> usize {
    text[at..].chars().next().map_or(0, char::len_utf8)
}

/// Split `messages` into groups that must stay together: an assistant message with tool
/// calls plus the tool results that answer its call ids; every other message alone.
pub(crate) fn group_messages(messages: &[Message]) -> Vec<Range<usize>> {
    let mut groups = Vec::new();
    let mut i = 0;
    while i < messages.len() {
        let start = i;
        i += 1;
        let calls = messages[start].tool_calls();
        if !calls.is_empty() {
            while let Some(Message::Tool { call_id, .. }) = messages.get(i)
                && calls.iter().any(|c| &c.id == call_id)
            {
                i += 1;
            }
        }
        groups.push(start..i);
    }
    groups
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::message::ToolCall;
    use crate::runtime::{CharTokenEstimator, ContextBudget, SlidingWindow};

    /// One token per 4 chars; each message also costs MESSAGE_OVERHEAD.
    fn policy(window: usize) -> ContextPolicy {
        ContextPolicy::new(ContextBudget::below_floor(window, 0))
            .with_window(SlidingWindow::default().with_max_tool_result_tokens(20))
    }

    fn text(tokens: usize) -> String {
        "x".repeat(tokens * 4)
    }

    fn exchange(id: &str, result_tokens: usize) -> Vec<Message> {
        vec![
            Message::assistant_with_tools("", vec![call(id)]),
            Message::tool(id, "t", text(result_tokens)),
        ]
    }

    #[test]
    fn protected_payload_exactly_at_budget_fits() {
        let history = vec![Message::user("task")];
        let tokens = message_tokens(&CharTokenEstimator::default(), &history[0]);
        let exact = ContextPolicy::new(ContextBudget::new(tokens, 0));
        assert!(project(&exact, true, 0, &history, 0, 0, None).is_ok());
        let short = ContextPolicy::new(ContextBudget::new(tokens - 1, 0));
        assert!(project(&short, true, 0, &history, 0, 0, None).is_err());
    }

    #[test]
    fn blocks_are_counted_and_shortened_to_the_same_limit() {
        let est = crate::runtime::CharTokenEstimator::default();
        let image = ContentBlock::image(crate::message::ImageFormat::Png, "x".repeat(100_000));
        let mut message = Message::tool("c", "t", "head");
        let plain = message_tokens(&est, &message);
        if let Message::Tool { blocks, .. } = &mut message {
            blocks.push(image.clone());
        }
        assert_eq!(message_tokens(&est, &message), plain + IMAGE_TOKENS);

        let mut roomy = vec![message.clone()];
        assert!(shorten_tool_results(&mut roomy, 2_000, &est).is_empty());
        assert_eq!(roomy[0].blocks(), std::slice::from_ref(&image));

        let mut tight = vec![message];
        assert_eq!(shorten_tool_results(&mut tight, 100, &est), vec![0]);
        assert_eq!(tight[0].content(), "head");
        assert_eq!(
            tight[0].blocks(),
            [ContentBlock::text(
                "[image omitted to fit the context budget]"
            )]
        );
    }

    #[test]
    fn a_long_text_block_keeps_its_head() {
        let est = crate::runtime::CharTokenEstimator::default();
        let mut messages = vec![Message::Tool {
            call_id: "c".into(),
            tool_name: "t".into(),
            content: String::new(),
            is_error: false,
            blocks: vec![
                ContentBlock::json(serde_json::json!({"k": "v".repeat(4_000)})),
                ContentBlock::text("w".repeat(4_000)),
            ],
        }];
        assert_eq!(shorten_tool_results(&mut messages, 50, &est), vec![0]);
        let blocks = messages[0].blocks();
        let first = blocks[0].as_text().unwrap_or_default();
        assert!(first.starts_with("{\"k\":\"vvv"), "{first}");
        assert!(first.contains("[truncated"), "{first}");
        assert_eq!(
            blocks[1],
            ContentBlock::text("[text omitted to fit the context budget]")
        );
    }

    #[test]
    fn keeps_the_task_and_the_newest_whole_exchanges_that_fit() {
        let mut history = vec![Message::user("old task"), Message::assistant("old answer")];
        history.extend(exchange("a", 20));
        history.push(Message::user("task"));
        history.extend(exchange("b", 20));
        let task = 4;
        let all = project(&policy(100_000), true, 0, &history, task, 0, None).unwrap();
        assert_eq!(all.messages, history);
        assert_eq!((all.dropped_messages, all.shortened_results), (0, 0));

        // room for the task and one 20-token exchange, not two
        let tight = project(&policy(50), true, 0, &history, task, 0, None).unwrap();
        assert_eq!(tight.messages, history[task..].to_vec());
        assert_eq!(tight.dropped_messages, 4);
        assert!(tight.tokens <= 50, "{}", tight.tokens);
    }

    #[test]
    fn a_protected_payload_over_the_budget_is_a_preflight_error() {
        let history = vec![Message::user(text(40))];
        let err = project(&policy(100), true, 70, &history, 0, 0, None).unwrap_err();
        assert_eq!(err.available, 100);
        assert!(err.required > 100, "{err:?}");
        assert!(err.required >= 70 + 40);
    }

    #[test]
    fn an_oversized_latest_result_is_shortened_not_dropped() {
        let mut history = vec![Message::user("task")];
        history.extend(exchange("a", 5_000));
        let out = project(&policy(400), true, 0, &history, 0, 0, None).unwrap();
        assert_eq!(out.shortened_results, 1);
        assert_eq!(out.dropped_messages, 0);
        assert_eq!(out.messages.len(), 3);
        assert!(out.messages[2].content().contains("[truncated"));
        assert!(out.tokens <= 400);
        assert_eq!(history[2].content().len(), 20_000, "input is untouched");
    }

    #[test]
    fn a_cap_below_the_protected_payload_shrinks_to_the_protected_floor() {
        let mut history = vec![Message::user("task")];
        history.extend(exchange("a", 20));
        let policy = policy(1_000);
        let full = project(&policy, true, 100, &history, 0, 0, None).unwrap();
        let cap = full.tokens * 3 / 4;
        assert!(cap < 100 + 5, "the cap is below the protected floor: {cap}");
        let floor = project(&policy, true, 100, &history, 0, 1, Some(cap)).unwrap();
        assert_eq!(floor.messages, vec![Message::user("task")]);
        assert_eq!(floor.tokens, 105);
    }

    #[test]
    fn call_ids_and_tool_names_count_toward_the_estimate() {
        let est = CharTokenEstimator::default();
        let short = Message::tool("c", "t", "r");
        let long = Message::tool("c".repeat(400), "n".repeat(400), "r");
        assert!(message_tokens(&est, &long) >= message_tokens(&est, &short) + 190);
        let calls = |id: &str| Message::assistant_with_tools("", vec![call(id)]);
        assert!(
            message_tokens(&est, &calls(&"i".repeat(400)))
                >= message_tokens(&est, &calls("i")) + 99
        );
    }

    #[test]
    fn only_results_still_in_the_request_count_as_shortened() {
        let mut history = vec![Message::user("old")];
        history.extend(exchange("a", 500)); // shortened, then dropped by the window
        history.push(Message::user("task"));
        history.extend(exchange("b", 5));
        let out = project(&policy(60), true, 0, &history, 4, 0, None).unwrap();
        assert_eq!(out.messages.len(), 3, "task and the small exchange");
        assert_eq!(out.shortened_results, 0);
    }

    #[test]
    fn a_lower_cap_and_deeper_level_shrink_the_projection() {
        let mut history = vec![Message::user("task")];
        history.extend(exchange("a", 60));
        history.extend(exchange("b", 60));
        let policy = policy(100);
        let l0 = project(&policy, true, 0, &history, 0, 0, None).unwrap();
        let cap = Some(l0.tokens * 3 / 4);
        let l1 = project(&policy, true, 0, &history, 0, 1, cap).unwrap();
        assert!(l1.tokens < l0.tokens, "{} !< {}", l1.tokens, l0.tokens);
    }

    #[test]
    fn oversized_results_are_cut_on_char_boundaries_and_keep_their_metadata() {
        let est = CharTokenEstimator::default();
        let long = "日本語".repeat(100); // 300 chars = 75 tokens
        let mut messages = vec![
            Message::tool("c1", "fetch", "short"),
            Message::tool_error("c2", "fetch", long.clone()),
            Message::user(long.clone()),
        ];
        let shortened = shorten_tool_results(&mut messages, 10, &est);
        assert_eq!(shortened, vec![1]);
        assert_eq!(messages[0], Message::tool("c1", "fetch", "short"));
        let Message::Tool {
            call_id,
            tool_name,
            content,
            is_error,
            ..
        } = &messages[1]
        else {
            panic!("tool message expected");
        };
        assert_eq!((call_id.as_str(), tool_name.as_str()), ("c2", "fetch"));
        assert!(*is_error);
        assert!(content.starts_with("日本語日本語"));
        assert!(content.contains("[truncated"), "{content}");
        assert!(content.len() < long.len());
        assert!(
            est.count(content) <= 10 + 25,
            "marker stays small: {content}"
        );
        assert_eq!(messages[2], Message::user(long), "only tool results shrink");
    }

    fn call(id: &str) -> ToolCall {
        ToolCall::new(id, "t", json!({}))
    }

    #[test]
    fn a_result_barely_over_the_limit_is_left_alone_when_cutting_would_not_shrink_it() {
        let est = CharTokenEstimator::default();
        let mut messages = vec![Message::tool("c", "t", text(12))];
        assert_eq!(shorten_tool_results(&mut messages, 10, &est).len(), 0);
        assert_eq!(messages[0].content(), text(12));
    }

    #[test]
    fn only_reasoning_the_server_will_read_counts() {
        let turn = |reasoning: &str| Message::Assistant {
            opaque_reasoning: None,
            content: "done".into(),
            reasoning: Some(reasoning.into()),
            tool_calls: Vec::new(),
            usage: None,
        };
        let history = |old: &str, new: &str| {
            vec![
                Message::user("old"),
                turn(old),
                Message::user("task"),
                turn(new),
            ]
        };
        let count = |sends, h: &[Message]| {
            project(&policy(100_000), sends, 0, h, 2, 0, None)
                .unwrap()
                .tokens
        };
        let tokens = |h: &[Message]| count(true, h);
        let plain = tokens(&history("", ""));

        assert_eq!(tokens(&history(&text(200), "")), plain);
        assert!(tokens(&history("", &text(200))) >= plain + 190);
        // A model that sends none back is not charged for it.
        assert_eq!(count(false, &history("", &text(200))), plain);
    }

    #[test]
    fn a_call_and_its_results_form_one_group() {
        let messages = vec![
            Message::user("q"),
            Message::assistant_with_tools("", vec![call("a"), call("é-日本")]),
            Message::tool("é-日本", "t", "r2"),
            Message::tool("a", "t", "r1"),
            Message::assistant("done"),
            Message::tool("stray", "t", "orphan"),
        ];
        assert_eq!(group_messages(&messages), vec![0..1, 1..4, 4..5, 5..6]);
    }

    #[test]
    fn results_for_other_ids_are_not_pulled_into_a_group() {
        let messages = vec![
            Message::assistant_with_tools("", vec![call("a")]),
            Message::tool("a", "t", "r1"),
            Message::tool("b", "t", "other"),
        ];
        assert_eq!(group_messages(&messages), vec![0..2, 2..3]);
    }
}
