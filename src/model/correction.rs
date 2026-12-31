//! How far the character estimate is off for one server and model, learned from the input
//! tokens it reports. Used where the server cannot count a request itself.

use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};

use futures_core::Stream;

use super::stream::{ChatStream, StreamEvent};
use crate::error::ModelError;

/// Smaller requests say nothing: the chat template is most of them.
const MIN_ESTIMATE: usize = 256;
/// No server's tokenizer is this far from the estimate.
const RANGE: (f64, f64) = (0.5, 3.0);
/// How much of the way down one lower figure moves the ratio.
const FALL: f64 = 0.1;

/// Reported input tokens over estimated ones, shared by the clones of a client.
#[derive(Debug, Clone)]
pub(super) struct Correction(Arc<Mutex<f64>>);

impl Default for Correction {
    fn default() -> Self {
        Self(Arc::new(Mutex::new(1.0)))
    }
}

impl Correction {
    /// Learn from one reply. Rises at once, falls slowly.
    pub(super) fn observe(&self, estimated: usize, reported: u64) {
        if estimated < MIN_ESTIMATE || reported == 0 {
            return;
        }
        let seen = (reported as f64 / estimated as f64).clamp(RANGE.0, RANGE.1);
        let mut ratio = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *ratio = if seen > *ratio {
            seen
        } else {
            *ratio + (seen - *ratio) * FALL
        };
    }

    /// An estimate, corrected.
    pub(super) fn apply(&self, estimated: usize) -> usize {
        let ratio = *self.0.lock().unwrap_or_else(PoisonError::into_inner);
        (estimated as f64 * ratio).ceil() as usize
    }

    /// The same stream, learning from its usage when the reply ends.
    pub(super) fn watch(&self, stream: ChatStream, estimated: usize) -> ChatStream {
        Box::pin(Watched {
            stream,
            correction: self.clone(),
            estimated,
            input: 0,
            partial: false,
        })
    }
}

struct Watched {
    stream: ChatStream,
    correction: Correction,
    estimated: usize,
    input: u64,
    partial: bool,
}

impl Stream for Watched {
    type Item = Result<StreamEvent, ModelError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let next = self.stream.as_mut().poll_next(cx);
        if let Poll::Ready(Some(Ok(event))) = &next {
            match event {
                StreamEvent::Usage(usage) => self.input = usage.input_tokens,
                StreamEvent::UsageIncomplete => self.partial = true,
                StreamEvent::MessageStop { .. } if !self.partial => {
                    self.correction.observe(self.estimated, self.input);
                }
                _ => {}
            }
        }
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rises_at_once_and_falls_slowly() {
        let correction = Correction::default();
        correction.observe(1_000, 1_500);
        assert_eq!(correction.apply(1_000), 1_500);
        correction.observe(1_000, 500);
        assert_eq!(correction.apply(1_000), 1_400);
    }

    #[test]
    fn small_and_uncounted_requests_change_nothing() {
        let correction = Correction::default();
        correction.observe(100, 900);
        correction.observe(1_000, 0);
        assert_eq!(correction.apply(1_000), 1_000);
    }

    #[test]
    fn a_wild_figure_is_bounded() {
        let correction = Correction::default();
        correction.observe(1_000, 90_000);
        assert_eq!(correction.apply(1_000), 3_000);
    }
}
