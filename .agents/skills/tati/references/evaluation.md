# Evaluation

Enable `eval`. Define `Case` values with deterministic `Check` assertions and optionally a rubric. Run a `Suite` on an agent and inspect every `CaseResult` and `Report::pass_rate`. A rubric requires an injected judge model returning JSON with `pass` and `reason`. The judge receives conversation history and model replies. Contexts are fresh, but models and tools may retain state. See `docs/guide/6-quality/05-evaluation.md` and `examples/eval.rs`.

Use `evaluate_trajectory` with named `Criterion` values to apply checks and multiple rubrics to a saved `Trajectory` without rerunning the agent. Each result contains a verdict or an error; inspect the trajectory's execution error separately. Rubric judges receive the saved trajectory's task, conversation, model replies and recorded events, including sensitive data.

Serialize `Dataset { name, cases }` with `serde_json` for reuse. `Dataset::run_repeated` takes the agent, an optional judge, and a `NonZeroUsize`, and returns a serializable `RepeatedReport` with each detailed attempt, `pass_rate()` across attempts, and zero-based `case_pass_rate(index)`. Contexts are fresh for each case, but the model, tools and judge can retain state. Dataset cases use the suite's checks and optional single rubric; named criteria can be applied afterward to each trajectory.

Use `eval::import::import_dataset` to map named JSON, JSON Lines, CSV or in-memory sources. Use `ImportedDataset::to_dataset` to run the cases and serialize the imported dataset separately to retain metadata and provenance.

Persist an imported dataset and named ID selections as a `DatasetBundle` through `EvalDatasetStore`. Use `JsonDatasetStore` under `eval` or `SqliteDatasetStore` under `eval-sqlite`. Use `DatasetBundle::eval_set` to project a saved selection into the runner. SQLite stores queryable JSONB including nested metadata.

Use `eval::splits::holdout_split` or `kfold` for seeded case-ID selections. Set `group_by` to prevent leakage and `stratify_by` to balance metadata classes. Save the resulting `EvalSet` values with the dataset bundle.

Use `eval::conversation::ConversationSuite` for scripted turns that share context within a case. Each attempted turn keeps its own trajectory and check outcomes. A pause or execution error skips the rest of the case. Serialize `ConversationReport` and use `judge_conversation` to apply a new rubric to a complete saved conversation.

Use `Dataset::run_snapshot` to retain the dataset definition alongside a report, then `baseline.compare(&candidate)` for overall and per-case pass counts, rates, fractional deltas and directions. Snapshots must have identical datasets and valid, nonempty reports, but may use different repeat counts. Old reports lack dataset definitions; do not assume their criteria match. Snapshots are not tamper-proof, and comparison does not verify model, judge, tool or environment settings. See the evaluation guide and example.

`DetailedReport` is serializable and includes each trajectory, per-check outcomes and judge result. Captured events are a subset of runtime events. Treat reports as potentially sensitive.

Use `eval::pairwise::PairwisePlan::from_snapshots` to align two saved variants by case ID and repeat. `judge` compares blinded final answers with one rubric per case and preserves the stable variant mapping. Serialize `PairwiseComparison` to keep its compact replay plan. Pairwise errors and missing evidence are counted separately from ties.

Use `eval::benchmark` to freeze an eval set and evaluate named local variants on the same ordered cases and repeats. Register agent and judge factories in `BenchmarkRegistry`, then serialize `BenchmarkResult` to retain reports and effective configuration IDs. Default concurrency is one. Pairwise settings apply to saved single-turn evidence.

Use `SnapshotStore::new(directory)` with async `save`, `load` and `list` to manage named local JSON snapshots. Names allow ASCII letters, digits, underscores and hyphens, 1–128 characters. Files contain trajectory data; protect the directory. Loading parses JSON; `compare` checks report consistency.

For interchangeable persistence, accept `&dyn EvalSnapshotStore`; implement its async save/load/list methods for custom backends. `SnapshotStore` implements it. Enable `eval-sqlite`, import the trait, and use `SqliteSnapshotStore::open(path).await` for file-backed SQLite. SQLite uses an optional bundled dependency and stores complete JSON snapshots; the database parent must exist. Protect stored trajectory data.

`Check::ToolCallsWithArguments` compares the ordered model-requested names and exact JSON arguments, ignoring IDs; recognized tool names are normalized by the runtime before recording; incomplete or repaired evidence cannot pass. `Check::ToolResultEquals` requires a successful named tool result with exact text, without linking it to a particular call. These checks do not establish that the answer is grounded in the result. See `examples/support_eval.rs`.

Background-start events distinguish acknowledgments from results, including when a hook changes
the acknowledgment text. Detailed tool checks require provenance events and counts recorded by
current runs (`ToolSelected`, `BackgroundStarted`, model response count and tool selections);
older or manually built trajectories without it return an error for these checks. Inspect
`CheckResult::error` to distinguish insufficient evidence from a failed check. A case with a
check error has no failure entry and is not counted as passed; `Suite::run` flattens check errors
into failure strings, so use `run_detailed` for the distinction. Comparison rejects snapshots
with unevaluable checks; recapture them.

Use `Check::MaxInputTokens`, `MaxOutputTokens`, or `MaxTotalTokens` for inclusive
usage limits. Missing or partial usage and old trajectories produce check errors.
Tools report model usage and call `report_usage_incomplete` when unknown; custom model streams signal incomplete usage with
`StreamEvent::UsageIncomplete`. See the evaluation guide for scope and limitations.

With feature `eval-ui`, `eval::ui::serve(Arc<dyn EvalSnapshotStore>, port)` serves an embedded read-only snapshot browser and comparison UI on `127.0.0.1`. Local users can read the stored trajectories. See `examples/eval_ui.rs`; `serve` is read-only. To launch trusted suites, use `eval::ui::serve_with_suites` with `RegisteredSuite` values (name, dataset, injected agent, optional judge, nonzero repeats). Runs are sequential with per-case progress, one active run, cancellation, and a snapshot saved after each completed repeat. At most 500 attempts are allowed; unfinished repeats and in-memory progress are lost on interruption. Job status is not durable; local processes can invoke the registered tools. See `examples/eval_ui_run.rs`.
