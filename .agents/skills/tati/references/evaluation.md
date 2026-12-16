# Evaluation

Enable `eval`. Define `Case` values with deterministic `Check` assertions and optionally a rubric. Run a `Suite` on an agent and inspect every `CaseResult` and `Report::pass_rate`. A rubric requires an injected judge model returning JSON with `pass` and `reason`. The judge receives conversation history and model replies. Contexts are fresh, but models and tools may retain state. See `docs/guide/6-quality/05-evaluation.md` and `examples/eval.rs`.

`DetailedReport` is serializable and includes each trajectory, per-check outcomes and judge result. Captured events are a subset of runtime events. Treat reports as potentially sensitive.
