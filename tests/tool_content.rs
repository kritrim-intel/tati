//! Seam: `Agent::run` with tools whose results carry content blocks, against the stub
//! HTTP server and `MockModel`.

mod common;

use std::sync::Arc;

use serde_json::{Value, json};
use tati::agent::{Agent, Context};
use tati::message::{
    ContentBlock, DocumentFormat, DocumentSource, ImageFormat, ImageSource, Message, ToolCall,
};
use tati::model::{ChatModel, OpenAiCompatClient, ToolCallMode};
use tati::session::{FileSessionStore, SessionId, SessionStore};
use tati::testing::{MockModel, Turn};
use tati::tool::{FunctionTool, ToolContext, ToolOutput};

use common::{StubReply, StubServer, chunk};

#[derive(schemars::JsonSchema, serde::Deserialize)]
struct NoArgs {}

fn returning(name: &str, output: ToolOutput) -> FunctionTool {
    FunctionTool::new(
        name,
        "Returns a result.",
        move |_: NoArgs, _: ToolContext| {
            let output = output.clone();
            async move { Ok(output) }
        },
    )
}

fn client(stub: &StubServer, mode: ToolCallMode) -> Arc<dyn ChatModel> {
    Arc::new(
        OpenAiCompatClient::builder(&stub.base_url(), "m")
            .tool_call_mode(mode)
            .build()
            .unwrap(),
    )
}

fn sse_calls(names: &[&str]) -> StubReply {
    let mut events: Vec<Value> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let call = json!({"index": i, "id": format!("c{i}"), "type": "function",
                              "function": {"name": name, "arguments": "{}"}});
            chunk("m", json!({"tool_calls": [call]}), None)
        })
        .collect();
    events.push(chunk("m", json!({}), Some("tool_calls")));
    StubReply::sse(events)
}

fn sse_text(text: &str) -> StubReply {
    StubReply::sse(vec![
        chunk("m", json!({"role": "assistant", "content": text}), None),
        chunk("m", json!({}), Some("stop")),
    ])
}

fn every_kind() -> ToolOutput {
    ToolOutput::new("head")
        .with_block(ContentBlock::text("more"))
        .with_block(ContentBlock::json(json!({"n": 1})))
        .with_block(ContentBlock::image(ImageFormat::Png, "aGk="))
        .with_block(ContentBlock::document("a.md", DocumentFormat::Md, "# A"))
}

fn binary_document() -> ContentBlock {
    ContentBlock::Document {
        name: "b.pdf".into(),
        format: DocumentFormat::Pdf,
        source: DocumentSource::Base64("aGk=".into()),
    }
}

#[tokio::test]
async fn text_goes_in_the_tool_message_and_images_follow_the_batch() {
    let url = ContentBlock::Image {
        format: ImageFormat::Jpeg,
        source: ImageSource::Url("https://example.com/a.jpg".into()),
    };
    let stub = StubServer::start(vec![sse_calls(&["all", "photo"]), sse_text("done")]).await;
    let agent = Agent::builder("a", client(&stub, ToolCallMode::Native))
        .instructions("Use the tools.")
        .tool(returning("all", every_kind()))
        .tool(returning("photo", ToolOutput::new("").with_block(url)))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(response.text(), "done");

    let sent = stub.requests()[1].body["messages"].clone();
    let sent = sent.as_array().unwrap();
    let tail = &sent[sent.len() - 3..];
    assert_eq!(
        tail[0],
        json!({"role": "tool", "tool_call_id": "c0",
               "content": "head\nmore\n{\"n\":1}\n[document a.md]\n# A"})
    );
    assert_eq!(
        tail[1],
        json!({"role": "tool", "tool_call_id": "c1",
               "content": "(the result is the attached image)"})
    );
    assert_eq!(
        tail[2],
        json!({"role": "user", "content": [
            {"type": "text", "text": "Images from tool call c0 (all):"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
            {"type": "text", "text": "Images from tool call c1 (photo):"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}},
        ]})
    );
}

#[tokio::test]
async fn a_binary_document_becomes_a_note_and_later_requests_still_work() {
    let stub = StubServer::start(vec![
        sse_calls(&["pdf"]),
        sse_text("done"),
        sse_text("again"),
    ])
    .await;
    let agent = Agent::builder("a", client(&stub, ToolCallMode::Native))
        .instructions("Use the tools.")
        .tool(returning(
            "pdf",
            ToolOutput::new("see file").with_block(binary_document()),
        ))
        .build()
        .unwrap();

    let first = agent.run("go", Context::new()).await.unwrap();
    assert_eq!(first.text(), "done");
    let second = agent.run("more", first.context).await.unwrap();

    assert_eq!(second.text(), "again");
    let sent = stub.requests()[2].body["messages"].to_string();
    assert!(
        sent.contains("[document `b.pdf` not shown: this model cannot read it]"),
        "{sent}"
    );
    assert!(!sent.contains("aGk="), "{sent}");
}

#[tokio::test]
async fn prompt_json_mode_sends_text_blocks_and_notes_images() {
    let envelope = |name: &str| {
        sse_text(&json!({"tool_calls": [{"name": name, "arguments": {}}]}).to_string())
    };
    let stub = StubServer::start(vec![
        envelope("data"),
        envelope("photo"),
        sse_text(&json!({"answer": "done"}).to_string()),
    ])
    .await;
    let agent = Agent::builder("a", client(&stub, ToolCallMode::PromptJson))
        .instructions("Use the tools.")
        .tool(returning(
            "data",
            ToolOutput::new("").with_block(ContentBlock::json(json!({"n": 1}))),
        ))
        .tool(returning(
            "photo",
            ToolOutput::new("").with_block(ContentBlock::image(ImageFormat::Png, "aGk=")),
        ))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();

    assert_eq!(response.text(), "done");
    let sent = stub.requests()[2].body["messages"].to_string();
    assert!(sent.contains(r#"{\"n\":1}"#), "{sent}");
    assert!(
        sent.contains("[image not shown: this model cannot read it]"),
        "{sent}"
    );
}

#[tokio::test]
async fn blocks_stay_in_history_and_survive_a_session_round_trip() {
    let output = every_kind().with_block(binary_document());
    let model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c0", "all", json!({}))]),
        Turn::text("done"),
    ]));
    let agent = Agent::builder("a", model)
        .instructions("Use the tools.")
        .tool(returning("all", output.clone()))
        .build()
        .unwrap();

    let response = agent.run("go", Context::new()).await.unwrap();
    let result = response
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap();
    assert_eq!(result.content(), "head");
    assert_eq!(result.blocks(), output.blocks);

    let dir = std::env::temp_dir().join(format!("tati-blocks-{}", std::process::id()));
    let store = FileSessionStore::new(&dir);
    let id = SessionId::new("blocks").unwrap();
    store.save(&id, &response.context, 0).await.unwrap();
    let loaded = store.load(&id).await.unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(loaded.context.messages, response.context.messages);
}

#[tokio::test]
async fn a_delegated_stop_tool_hands_back_the_text_of_its_blocks() {
    let child_model = Arc::new(MockModel::new([Turn::tool_calls(vec![ToolCall::new(
        "k0",
        "report",
        json!({}),
    )])]));
    let child = Agent::builder("child", child_model)
        .instructions("Use the tools.")
        .tool(returning(
            "report",
            ToolOutput::new("").with_block(ContentBlock::json(json!({"n": 1}))),
        ))
        .stop_at_tools(["report"])
        .build()
        .unwrap();
    let lead_model = Arc::new(MockModel::new([
        Turn::tool_calls(vec![ToolCall::new("c0", "ask", json!({"task": "t"}))]),
        Turn::text("done"),
    ]));
    let lead = Agent::builder("lead", lead_model)
        .instructions("Use the tools.")
        .tool(child.as_tool("ask", "Ask the child."))
        .build()
        .unwrap();

    let response = lead.run("go", Context::new()).await.unwrap();

    let result = response
        .context
        .messages
        .iter()
        .find(|m| matches!(m, Message::Tool { .. }))
        .unwrap();
    assert_eq!(result.content(), r#"{"n":1}"#);
}
