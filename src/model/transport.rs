//! The HTTP side every wire format shares: authentication, timeouts, error mapping, and the
//! task that pumps a streamed reply into its channel.

use std::time::{Duration, Instant, SystemTime};

use reqwest::header::RETRY_AFTER;
use serde_json::Value;

use super::stream::{BlockDelta, BlockStart, EventSender, StreamEvent};
use super::types::Timing;
use super::wire::StreamDecoder;
use crate::error::ModelError;

/// One server: where it is, how to reach it and how long to wait.
#[derive(Clone)]
pub(super) struct Transport {
    pub(super) client: reqwest::Client,
    pub(super) base_url: String,
    pub(super) api_key: Option<String>,
    pub(super) timeout: Duration,
}

impl Transport {
    /// The whole body of a successful response, within the time limit.
    pub(super) async fn text(&self, response: reqwest::Response) -> Result<String, ModelError> {
        tokio::time::timeout(self.timeout, response.text())
            .await
            .map_err(|_| ModelError::Transport("timed out reading the response".into()))?
            .map_err(|e| ModelError::Transport(e.to_string()))
    }

    pub(super) async fn post(
        &self,
        path: &str,
        body: &Value,
    ) -> Result<reqwest::Response, ModelError> {
        let url = format!("{}{path}", self.base_url);
        self.send(self.client.post(url).json(body)).await
    }

    /// Ask the server's root, which is the base URL without a trailing `/v1`, about one
    /// model. A `llama-server` that routes several needs the name; one model ignores it.
    pub(super) async fn get_root(
        &self,
        path: &str,
        model: &str,
    ) -> Result<reqwest::Response, ModelError> {
        let root = self.base_url.strip_suffix("/v1").unwrap_or(&self.base_url);
        let model: String = model.bytes().map(percent).collect();
        self.send(self.client.get(format!("{root}{path}?model={model}")))
            .await
    }

    async fn send(
        &self,
        mut req: reqwest::RequestBuilder,
    ) -> Result<reqwest::Response, ModelError> {
        if let Some(key) = &self.api_key {
            req = req.bearer_auth(key);
        }
        let response = tokio::time::timeout(self.timeout, req.send())
            .await
            .map_err(|_| ModelError::Transport("timed out waiting for the response".into()))?
            .map_err(|e| ModelError::Transport(e.to_string()))?;
        let status = response.status();
        if status.is_success() {
            return Ok(response);
        }
        let retry_after = response
            .headers()
            .get(RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|v| super::retry_after::parse(v, SystemTime::now()));
        let text = self.text(response).await?;
        Err(ModelError::from_http(status.as_u16(), &text, retry_after))
    }
}

/// One byte of a query value.
fn percent(byte: u8) -> String {
    if byte.is_ascii_alphanumeric() || b"-._~".contains(&byte) {
        char::from(byte).to_string()
    } else {
        format!("%{byte:02X}")
    }
}

/// Whether this event carries something the model generated.
fn is_output(event: &StreamEvent) -> bool {
    matches!(
        event,
        StreamEvent::ContentDelta {
            delta: BlockDelta::Text(_) | BlockDelta::Reasoning(_) | BlockDelta::ToolArguments(_),
            ..
        } | StreamEvent::ContentStart {
            block: BlockStart::ToolCall { .. },
            ..
        }
    )
}

/// Send events; `false` means the consumer dropped the stream and the pump should stop.
async fn emit(tx: &EventSender, events: Vec<StreamEvent>) -> bool {
    for event in events {
        if tx.send(Ok(event)).await.is_err() {
            return false;
        }
    }
    true
}

/// Read the body and feed decoded events into the channel until the reply ends, fails,
/// stalls past `idle`, or the consumer drops it.
pub(super) async fn pump(
    mut response: reqwest::Response,
    tx: EventSender,
    idle: Duration,
    started: Instant,
    mut decoder: Box<dyn StreamDecoder>,
) {
    let mut first_token = None;
    let mut done = false;
    while !done {
        // Select against the receiver closing, so a consumer that drops the stream aborts
        // a request stalled between chunks instead of waiting out the idle timeout.
        let next = tokio::select! {
            () = tx.closed() => return,
            next = tokio::time::timeout(idle, response.chunk()) => next,
        };
        let bytes = match next {
            Err(_) => {
                let _ = tx
                    .send(Err(ModelError::Transport("stream stalled".into())))
                    .await;
                return;
            }
            Ok(Err(e)) => {
                let _ = tx.send(Err(ModelError::Transport(e.to_string()))).await;
                return;
            }
            Ok(Ok(None)) => break,
            Ok(Ok(Some(bytes))) => bytes,
        };
        for frame in decoder.feed(&bytes) {
            match forward(&tx, decoder.as_mut(), &frame, started, &mut first_token).await {
                Some(false) => {}
                Some(true) => {
                    done = true;
                    break;
                }
                None => return,
            }
        }
    }
    if !done
        && let Some(frame) = decoder.flush()
        && forward(&tx, decoder.as_mut(), &frame, started, &mut first_token)
            .await
            .is_none()
    {
        return;
    }
    let mut timing = Timing::new(started.elapsed());
    timing.time_to_first_token = first_token;
    timing.server = decoder.server_timing();
    match decoder.finish() {
        Ok(mut events) => {
            // Before the message stop, which ends the reply.
            let end = events.len().saturating_sub(1);
            events.insert(end, StreamEvent::Timing(timing));
            emit(&tx, events).await;
        }
        Err(e) => {
            let _ = tx.send(Err(e)).await;
        }
    }
}

/// Decode one frame and send its events. Returns whether the reply has ended, or `None`
/// when the stream is over: the frame failed or the consumer is gone.
async fn forward(
    tx: &EventSender,
    decoder: &mut dyn StreamDecoder,
    frame: &str,
    started: Instant,
    first_token: &mut Option<Duration>,
) -> Option<bool> {
    match decoder.decode(frame) {
        Ok((events, done)) => {
            if first_token.is_none() && events.iter().any(is_output) {
                *first_token = Some(started.elapsed());
            }
            emit(tx, events).await.then_some(done)
        }
        Err(e) => {
            if emit(tx, decoder.take_usage_events()).await {
                let _ = tx.send(Err(e)).await;
            }
            None
        }
    }
}
