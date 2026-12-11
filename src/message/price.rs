//! [`TokenPrice`]: what token usage would have cost at a provider's rates.

use thiserror::Error;

use super::Usage;

const MILLION: f64 = 1_000_000.0;

/// A price that is negative or not a finite number.
#[derive(Debug, Clone, PartialEq, Error)]
#[error("a token price must be finite and not negative, got {0}")]
pub struct PriceError(
    /// The rejected price.
    pub f64,
);

/// Prices per million tokens, usually those of a hosted model you would otherwise use, to see
/// what a local run saved. tati ships no prices: they go stale.
///
/// ```
/// use tati::message::{TokenPrice, Usage};
///
/// let price = TokenPrice::new(2.0, 10.0)?.cached_input(0.5)?;
/// let usage = Usage {
///     input_tokens: 1_000_000,
///     output_tokens: 100_000,
///     cached_tokens: 400_000,
/// };
/// // 600k input at 2.0, 400k cached at 0.5, 100k output at 10.0.
/// assert!((usage.cost(&price) - 2.4).abs() < 1e-9);
/// # Ok::<(), tati::message::PriceError>(())
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TokenPrice {
    input: f64,
    output: f64,
    cached_input: f64,
}

fn checked(price: f64) -> Result<f64, PriceError> {
    if price.is_finite() && price >= 0.0 {
        Ok(price)
    } else {
        Err(PriceError(price))
    }
}

impl TokenPrice {
    /// Prices per million input and output tokens, in any one currency. Cached input costs
    /// the input price until [`cached_input`](Self::cached_input) says otherwise.
    pub fn new(input: f64, output: f64) -> Result<Self, PriceError> {
        let input = checked(input)?;
        Ok(Self {
            input,
            output: checked(output)?,
            cached_input: input,
        })
    }

    /// The price per million input tokens served from a cache.
    pub fn cached_input(mut self, price: f64) -> Result<Self, PriceError> {
        self.cached_input = checked(price)?;
        Ok(self)
    }
}

impl Usage {
    /// What these tokens cost at `price`, in the currency of the price. Cached tokens are
    /// part of the input tokens and are charged once, at the cached price.
    ///
    /// An estimate of another provider's bill: its model counts tokens differently and may
    /// need more or fewer calls. For embeddings, pass their tokens as input tokens.
    pub fn cost(&self, price: &TokenPrice) -> f64 {
        let cached = self.cached_tokens.min(self.input_tokens);
        #[expect(
            clippy::cast_precision_loss,
            reason = "an estimate; exact up to 2^53 tokens"
        )]
        let at = |tokens: u64, per_million: f64| tokens as f64 / MILLION * per_million;
        at(self.input_tokens - cached, price.input)
            + at(cached, price.cached_input)
            + at(self.output_tokens, price.output)
    }
}
