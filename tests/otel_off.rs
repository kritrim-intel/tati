//! With the `otel` feature compiled in and `TATI_ENABLE_OTEL` unset, building and running an
//! agent starts nothing: no subscriber is installed and shutdown is a no-op.

use std::sync::Arc;

use tati::agent::{Agent, Context};
use tati::testing::MockModel;

#[tokio::test]
async fn without_the_variable_nothing_is_started() {
    if std::env::var("TATI_ENABLE_OTEL").is_ok() {
        // This case is about the variable being unset; the environment here sets it.
        return;
    }
    Agent::builder("quiet", Arc::new(MockModel::from_texts(["ok"])))
        .instructions("Be brief.")
        .build()
        .unwrap()
        .run("go", Context::new())
        .await
        .unwrap();

    assert!(!tracing::dispatcher::has_been_set());
    tati::otel::shutdown();
}
