//! Tools that run in the background of a run.

use std::collections::HashSet;

/// Which tools run in the background, and how many may at once. The application decides this,
/// never the model. See [`AgentBuilder::background`](crate::agent::AgentBuilder::background).
///
/// ```
/// use tati::runtime::BackgroundPolicy;
///
/// let policy = BackgroundPolicy::new(["research", "crawl"]).with_max_concurrent(2);
/// assert_eq!(policy.max_concurrent(), 2);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackgroundPolicy {
    tools: HashSet<String>,
    max_concurrent: usize,
}

impl BackgroundPolicy {
    /// The tools named run in the background, at most four at a time.
    pub fn new<S: Into<String>>(tools: impl IntoIterator<Item = S>) -> Self {
        Self {
            tools: tools.into_iter().map(Into::into).collect(),
            max_concurrent: 4,
        }
    }

    /// Most tasks running or waiting to be delivered at once. A call over the cap gets an
    /// error result and does not run. At least 1.
    #[must_use]
    pub fn with_max_concurrent(mut self, max: usize) -> Self {
        self.max_concurrent = max.max(1);
        self
    }

    /// The cap.
    pub fn max_concurrent(&self) -> usize {
        self.max_concurrent
    }

    /// Whether `name` runs in the background.
    pub fn contains(&self, name: &str) -> bool {
        self.tools.contains(name)
    }

    pub(crate) fn names(&self) -> impl Iterator<Item = &String> {
        self.tools.iter()
    }
}
