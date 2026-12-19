// Run the example's deterministic checks with the workspace test suite.
#[expect(
    dead_code,
    reason = "the example's executable entry point is not called by tests"
)]
#[path = "../examples/small_model_eval.rs"]
mod small_model_eval;
