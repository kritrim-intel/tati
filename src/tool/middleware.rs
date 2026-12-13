//! Tool middleware: code around the execution of every tool call an agent makes.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use async_trait::async_trait;

use super::{ToolContext, ToolOutput, ToolSet};

const CANCELLED: &str = "Error: cancelled before the tool finished";
use crate::message::ToolCall;

/// Wraps the execution of a tool call: time it, cache it, rate limit it, or answer it without
/// running the tool.
///
/// Register one with `AgentBuilder::tool_middleware`, or ship it in a
/// [`Plugin`](crate::agent::Plugin). The first one registered is the outermost. For one call
/// the order is: before-call hooks, approval, middleware, the tool, after-call hooks. A hook
/// that denies the call, or an approval that is refused, means no middleware runs, so
/// middleware cannot get around either. Middleware cannot change the call; a hook does that.
///
/// It runs on the task that runs the tool, so cancellation and panics behave as they do for
/// a tool: the future is dropped when the call is cancelled, and `ctx.cancellation` is
/// available to watch. It wraps every execution, including a run again after a retry hook and
/// the run after an approval is given, but not the wait for the answer.
///
/// ```ignore
/// struct Timing;
///
/// #[async_trait]
/// impl ToolMiddleware for Timing {
///     async fn call(&self, call: &ToolCall, _ctx: &ToolContext, next: Next<'_>) -> ToolOutput {
///         let started = std::time::Instant::now();
///         let output = next.run().await;
///         println!("{} took {:?}", call.name, started.elapsed());
///         output
///     }
/// }
/// ```
#[async_trait]
pub trait ToolMiddleware: Send + Sync {
    /// Handle `call`. Call `next.run()` to run the rest of the chain and the tool, or return
    /// an output without doing so.
    async fn call(&self, call: &ToolCall, ctx: &ToolContext, next: Next<'_>) -> ToolOutput;
}

/// The rest of the chain: the middleware after this one, then the tool.
pub struct Next<'a> {
    rest: &'a [Arc<dyn ToolMiddleware>],
    tools: &'a ToolSet,
    call: &'a ToolCall,
    ctx: &'a ToolContext,
}

impl<'a> Next<'a> {
    /// Run the rest of the chain and the tool, and return what it answers.
    pub fn run(self) -> Pin<Box<dyn Future<Output = ToolOutput> + Send + 'a>> {
        Box::pin(async move {
            // A run that was cancelled while this waited must not start more work.
            if self.ctx.cancellation.is_cancelled() {
                return ToolOutput::error(CANCELLED);
            }
            match self.rest.split_first() {
                Some((first, rest)) => {
                    let next = Next {
                        rest,
                        tools: self.tools,
                        call: self.call,
                        ctx: self.ctx,
                    };
                    first.call(self.call, self.ctx, next).await
                }
                None => self.tools.execute(self.call, self.ctx).await,
            }
        })
    }
}

/// Run `call` through `middleware` and then `tools`.
pub(crate) async fn run_chain(
    middleware: &[Arc<dyn ToolMiddleware>],
    tools: &ToolSet,
    call: &ToolCall,
    ctx: &ToolContext,
) -> ToolOutput {
    Next {
        rest: middleware,
        tools,
        call,
        ctx,
    }
    .run()
    .await
}

struct MapOutput<F>(F);

#[async_trait]
impl<F> ToolMiddleware for MapOutput<F>
where
    F: Fn(ToolOutput) -> ToolOutput + Send + Sync,
{
    async fn call(&self, _: &ToolCall, _: &ToolContext, next: Next<'_>) -> ToolOutput {
        (self.0)(next.run().await)
    }
}

/// A middleware that changes the output of every tool call with `change`, and nothing else.
pub fn map_output(
    change: impl Fn(ToolOutput) -> ToolOutput + Send + Sync + 'static,
) -> impl ToolMiddleware {
    MapOutput(change)
}
