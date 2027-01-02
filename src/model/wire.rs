//! What differs between wire formats: the path, the request body, the reply and the stream.
//! Private, so it can change freely; the client above it shares everything else.

use super::types::WindowShrink;
use std::fmt;

use serde_json::Value;

use super::stream::StreamEvent;
use super::types::{ChatRequest, ChatResponse, ModelInfo, ServerTiming};
use crate::error::ModelError;

/// One wire format. Pure: no I/O.
pub(super) trait Wire: fmt::Debug + Send + Sync {
    /// Path of the chat endpoint, after the base URL.
    fn path(&self) -> &'static str;

    /// The JSON body of one call.
    fn body(&self, model: &str, request: &ChatRequest, stream: bool) -> Result<Value, ModelError>;

    /// A complete, non-streamed reply, with the server's own timing when it sends one.
    fn reply(&self, text: &str, model: &str) -> Result<ChatResponse, ModelError>;

    /// The server's figures in a complete reply.
    fn reply_timing(&self, text: &str) -> Option<ServerTiming>;

    /// A decoder for one streamed reply.
    fn decoder(&self, model: &str) -> Box<dyn StreamDecoder>;

    /// Remove from `request` what this format would not send.
    fn project(&self, model: &str, request: &mut ChatRequest);

    /// A smaller window for a request now asking for `current`, if the client sets it.
    fn smaller_window(&self, _current: Option<u32>) -> Option<WindowShrink> {
        None
    }

    /// The most prompt tokens a reply to `request` may report. More means the server read
    /// past the window it was asked for, so the reply is refused as an overflow.
    fn prompt_limit(&self, _request: &ChatRequest) -> Option<u64> {
        None
    }

    /// Path that counts a request's tokens, if this server can.
    fn count_path(&self) -> Option<&'static str>;

    /// The count in the reply from that path.
    fn read_count(&self, reply: &Value) -> Option<usize>;

    /// How to ask the server about the model, if it can be asked.
    fn facts_request(&self, model: &str) -> Option<Facts>;

    /// The facts in the reply from that path.
    fn read_facts(&self, reply: &Value) -> ModelInfo;

    /// Whether the reasoning of earlier turns can go back to the server.
    fn sends_reasoning(&self) -> bool;
}

/// The request that describes a model.
pub(super) enum Facts {
    /// `GET` this path from the server's root.
    Get(&'static str),
    /// `POST` this body to this path, after the base URL.
    Post(&'static str, Value),
}

/// Turns the bytes of one streamed reply into events. A frame is one unit of the format,
/// such as one server-sent event.
pub(super) trait StreamDecoder: Send {
    /// Take bytes; returns the frames completed by them.
    fn feed(&mut self, bytes: &[u8]) -> Vec<String>;

    /// The last frame of a body that ended without its delimiter.
    fn flush(&mut self) -> Option<String>;

    /// The events of one frame, and whether it ends the reply. Never emits
    /// [`StreamEvent::MessageStop`]: that is left to [`finish`](Self::finish).
    fn decode(&mut self, frame: &str) -> Result<(Vec<StreamEvent>, bool), ModelError>;

    /// Usage seen so far, to report ahead of a failure.
    fn take_usage_events(&mut self) -> Vec<StreamEvent>;

    /// The server's own figures, if the stream carried them.
    fn server_timing(&self) -> Option<ServerTiming>;

    /// The closing events, the last of them [`StreamEvent::MessageStop`], ahead of which the
    /// pump puts the timing. An error when the reply was cut off.
    fn finish(&mut self) -> Result<Vec<StreamEvent>, ModelError>;
}
