# Evaluating an agent

Enable the `eval` feature to run named cases against an agent. Each case starts with a
fresh context. `Check` can compare the final answer, check the exact ordered sequence of model-requested tool calls, and reject tool errors. Incomplete runs fail even if their checks pass. If the agent repairs a malformed call, tool-order checks fail because the malformed request may be unavailable. Synthetic background results do not count as model requests.
`Report` contains failure messages and a pass rate. An empty suite has no pass rate.

Each case may include a rubric. Supply a `ChatModel` as the suite's judge to evaluate
its recorded messages. The judge must return a JSON object with boolean `pass` and string
`reason`. Invalid responses, model errors, and missing judges fail the case. A model judge
can be inconsistent or manipulated by task data, so use deterministic checks where possible.
The judge receives completed conversation history and model replies, including tool inputs and outputs. Runtime events such as timing and tool progress are not sent. Only use a judge trusted with that data.

Run the offline example with `cargo run --features eval --example eval`. Replace its
`MockModel` with an `OpenAiCompatClient` to evaluate a local model. The same agent and judge
instances are reused across cases. Stateful models and tools may retain state even though
contexts are fresh. Running a suite does not store its report (see
[saved snapshots](#comparing-runs)) and does not enforce test isolation for tools.

## Results and captured evidence

`Suite::run_detailed` returns a `DetailedReport` whose cases retain a `Trajectory`, individual `CheckResult` values and an optional
`JudgeResult`. A trajectory contains the task, completed response and usage when available,
model responses, tool starts, tool results and repair events. Partial events remain available
when a hook fails. `tool_calls_incomplete` marks repairs that may have hidden malformed calls.
The captured events are a subset of runtime events and exclude tool progress and timing.

`DetailedReport` serializes with `serde_json`, so callers can save or transport it. The library does
not write files. Reports may contain sensitive prompts, model output and tool data. Handle
stored reports accordingly. Stateful models and tools may retain state across cases.

## Re-evaluate saved trajectories

`evaluate_trajectory` accepts a saved `Trajectory`, a slice of named `Criterion` values,
and an optional judge. Use `CriterionKind::Check` for deterministic checks and
`CriterionKind::Rubric` for independent model verdicts. Results preserve criterion order,
names, verdicts and reasons. Missing evidence or a missing or invalid judge produces an
error for that criterion; other criteria still run. Rubrics can examine partial trajectories,
and the judge receives the saved trajectory's task, conversation, model replies and recorded
events, including sensitive data. Those events are a captured subset of runtime events, not
every runtime event; timing and tool progress are excluded. Evaluation verdicts
do not erase `execution_error`: inspect it separately when deciding whether a run succeeded.
See the runnable example for saving and re-evaluating a trajectory.

## Datasets and repeated runs

`Dataset` names a collection of cases and can be serialized with `serde_json` for reuse.
Call `run_repeated` with an agent, an optional judge, and a `NonZeroUsize` repeat count.
Each repeat executes all cases in dataset order. Every case starts with a fresh context,
but the same agent, model, tools and judge are reused and may retain state across attempts.

The serializable `RepeatedReport` keeps a detailed report and trajectory for each attempt.
`pass_rate()` is the fraction of all case attempts that passed; `case_pass_rate(index)`
uses a zero-based case position, so duplicate names remain distinct. An empty dataset has
no pass rate. Inspect failures and execution errors as well as aggregate rates. Running a
suite saves nothing by itself; callers choose whether to save datasets and snapshots (both
are described below) and where to keep sensitive evidence.
Dataset cases use the suite's checks and optional single rubric; named criteria can be
applied separately to each saved trajectory with `evaluate_trajectory`.

## Comparing runs

Use `Dataset::run_snapshot` to retain the complete dataset definition with each repeated
report. Save snapshots with `serde_json`, then call `baseline.compare(&candidate)` to get
overall and per-case pass counts, rates, deltas and directions. Rates range from zero to
one; a delta of `0.25` means 25 percentage points. Different repeat counts are supported.
Case positions distinguish duplicate names. A regression means the pass rate fell; inspect
the underlying attempts for evidence, particularly when sample sizes are small.

Comparison rejects different dataset definitions, empty datasets or reports, and structural
or contradictory result evidence. Previously saved `RepeatedReport` values do not contain
the full dataset definition, so they cannot prove which checks or rubrics were used; capture
new snapshots for comparison. Snapshots are caller-owned data, not tamper-proof provenance.
Comparison cannot verify model, judge, tool, or environment configuration. Record those
separately and consider them when interpreting changes. No files are written automatically.

## Local snapshot history

`SnapshotStore::new(directory)` saves named snapshots with `save(name, &snapshot).await`,
loads them with `load(name).await`, and lists available names in sorted order with
`list().await`. Names contain 1–128 ASCII letters, digits, underscores or hyphens. Saving
creates the directory and replaces the same name using a temporary file and rename. Atomic
replacement depends on the filesystem; writes are not guaranteed durable after a crash.
A missing directory lists as empty. Missing snapshots, invalid names, nonregular files, corrupt JSON and I/O
failures return distinct errors. Loading does not validate report consistency; `compare`
performs that check. See `examples/eval.rs` for a save, load and comparison.

Snapshot files include task, conversation and tool data. Choose a directory with appropriate
access controls and retention for that data. The store assumes its directory is not modified
by untrusted processes while operations are in progress.

## Browse saved snapshots

Enable `eval-ui` to serve the compiled React UI from the crate on loopback. Supply an
`Arc<dyn EvalSnapshotStore>`; the UI lists snapshots, shows repeats, checks, judge results,
token usage and trajectories, and compares snapshots using `EvaluationSnapshot::compare`.
`ui::serve` is read-only. Snapshots can
contain sensitive prompts and tool data; any local process that can connect can read them.
The host check helps protect against DNS rebinding; it is not authentication.

```bash
cargo run --features eval-ui --example eval_ui -- ./snapshots
# Open http://127.0.0.1:8090/
```

The URL uses `127.0.0.1`, not `localhost`; the server checks the request host against the
bound address. `serve` requires a nonzero port. Stop the example with Ctrl-C. The embedded React bundle’s licenses are available at `/licenses`. The source and build instructions are in the repository under
`tools/eval-viewer/`; compiled assets are embedded in the crate at build time.

## Run registered suites in the UI

Applications can use `ui::serve_with_suites` to register `RegisteredSuite` values with
an injected `Agent`, optional judge, dataset and repeat count. Names follow snapshot name
rules and must be unique; a suite has at most 100 repeats and 500 case attempts.
The UI runs only registered suites, one run at a time, showing progress after each case.
A snapshot is saved after every completed repeat. Names beginning `ui-partial-` are
partial; the completed result begins `ui-complete-`. Partial snapshots remain accessible
if a later repeat fails or the run is cancelled. A failure during the first repeat or its
save leaves no saved result, and attempts in an unfinished repeat are lost. Save failures
are shown as failed runs. Jobs and progress are in memory and do not survive restart.
The UI can cancel a run, and dropping the server also requests cancellation; an already-started
storage write is allowed to finish before the run reports cancellation. The run shows `cancelling` and blocks new runs until that write returns; a stalled store can delay cancellation indefinitely. Cancellation cannot
undo tool side effects already performed. Large trajectories may
still consume substantial memory.

```bash
cargo run --features eval-ui --example eval_ui_run -- ./snapshots
# Open http://127.0.0.1:8090/ and run geography.
```

The example uses a scripted model with 100 replies; restart it when exhausted. The agent,
model and tools are reused for every case and run and may retain state. Register only
trusted agents and tools: any local process that can connect can invoke them, including
any side effects. Browser state-changing endpoints require the exact same Origin; Host and
Origin checks do not authenticate local processes. Run status is not a durable job record.

## Pluggable storage and SQLite

`EvalSnapshotStore` is an object-safe async trait with `save`, `load` and `list` methods.
Pass `&dyn EvalSnapshotStore` to code that should work with a file store, SQLite or your own
backend. Implementations use the same name rules, sorted listing, missing-name error and
atomic replacement contract. Use `SnapshotStoreError::Io` for backend-specific errors.
The existing `SnapshotStore` implements the trait and retains its inherent methods.

Enable `eval-sqlite` to use `SqliteSnapshotStore::open(path).await`; it also enables `eval`.
Tati currently uses bundled `rusqlite` 0.44; applications with an incompatible SQLite
native dependency can align their `rusqlite` version or use `eval` with a custom
`EvalSnapshotStore`. Verify dependency resolution in your application.
Import `EvalSnapshotStore` to call the trait methods. The store uses a file-backed SQLite
database, opens a connection per operation and stores complete snapshots as JSON blobs.
Writes replace a name in a SQLite transaction. The database parent must exist, and
SQLite URIs and `:memory:` are unsupported. SQLite database errors are returned as I/O errors. Protect
the database and its directory because snapshots may contain sensitive trajectory data.
Run [the evaluation example](../../../examples/eval.rs) with `cargo run --features eval-sqlite --example eval` to see both backends.

## Synthetic support-agent exercise

Run [the support example](../../../examples/support_eval.rs) with
`cargo run --features eval --example support_eval` for a complete offline example.
A support agent uses a synthetic `lookup_order` tool for two orders. The scripted baseline
calls the tool but reports the wrong status for one order; the candidate reports both
correctly. Each case checks the exact answer, ordered tool names and JSON arguments, the successful tool result text, and tool errors. Two
repeats are saved to a temporary file store, reloaded and compared; the example removes the
files on exit. The baseline passes 2 of 4 attempts and the candidate passes 4 of 4.

Both models are scripted: the repeat results demonstrate evaluation and storage, not real
model reliability or a measured improvement. The tool checks match recorded inputs and outputs, but do not prove the agent used the tool result; inspect trajectory evidence or add application-specific checks when that matters. Use a real model and representative cases for a quality
assessment.

`Check::ToolCallsWithArguments` matches the entire ordered sequence of model-requested
tool names and exact JSON arguments, ignoring call IDs. The runtime normalizes recognized
tool names before recording them. Incomplete evidence or a repaired
request cannot pass. `Check::ToolResultEquals` requires a successful result from the named
tool whose text equals the expected content; it does not inspect additional content blocks or
associate the result with a particular call. A completed run with no matching result fails.
Saved partial trajectories without enough evidence return an error when re-evaluated.
Background starts are recorded explicitly, so acknowledgments are not mistaken for results,
even when hooks change their text. Detailed tool checks (`ToolCallsWithArguments` and
`ToolResultEquals`) require the provenance events and counts recorded by current runs
(`ToolSelected`, `BackgroundStarted`, model response count and tool selections). Trajectories
saved before that provenance was recorded, or constructed manually without it, return an error
for these checks rather than a guessed verdict. Snapshots containing such unevaluable checks
fail validation and comparison instead of counting them as regressions; recapture them.
`CheckResult::error` distinguishes insufficient evidence from a failed assertion in detailed
suite reports. A case with a check error has no failure entry and is not counted as passed in
pass rates. `Suite::run` is the compact legacy report; it flattens check errors into failure
strings, so use `Suite::run_detailed` to distinguish them.
When a hook redirects a call to a different tool, result attribution is ambiguous; a result
check without another unambiguous match reports insufficient evidence.

## Token usage checks

`Check::MaxInputTokens`, `Check::MaxOutputTokens`, and `Check::MaxTotalTokens` apply
inclusive limits to run usage. The limits use provider-reported counts and include usage
reported by delegated agents and tools. Unknown or partial usage returns a check error;
older trajectories without completeness information must be recaptured. A failed or
retried model call can make usage incomplete even when the final answer succeeds.
Model middleware accounts for usage read from each downstream model stream. Dropped or failed streams can leave usage incomplete. Custom middleware must opt in with `usage_tracked` when all its model calls go through `Next`.

Custom tools must report model usage through `ToolContext::report_usage` and call
`report_usage_incomplete` when they cannot measure it. A custom
`ChatModel` using the default stream adapter should set the assistant message's `usage`
to `Some` only when both token counts are known. A streaming implementation can emit
`StreamEvent::UsageIncomplete` when a `Usage` event omits a count. These checks do not
estimate usage omitted by the provider or by custom tools.

## Import labeled cases

Use `eval::import::import_dataset` to combine named sources with per-source
`FieldMapping` values. Inputs can be a JSON array, JSON Lines, header-based CSV,
or a slice of JSON values from an application-owned store. Read files with the
I/O API of your choice and pass their contents to the importer.

Map a unique string ID and a task for every record. Optionally map checks,
a rubric, and metadata. A mapped field must exist on every row. Use TaTi's
serialized `Check` format for checks and encode checks and metadata as JSON
inside CSV cells. An empty CSV rubric or a JSON null rubric means the case
has no rubric. CSV cells containing quotes, commas or newlines must be quoted,
and literal quotes inside a quoted cell are doubled.

The ID becomes the case name in reports. Serialize the `ImportedDataset` to
keep the metadata, source names and row coordinates for later use.
`to_dataset()` projects the cases into the existing runner.
A malformed record or duplicate ID rejects the import with the source name
and row. JSON Lines and CSV diagnostics use physical line numbers.

Run the offline [JSON Lines example](../../../examples/eval_import.rs) with
`cargo run --features eval --example eval_import`.

A CSV checks cell uses `[]` for no checks, and a metadata cell uses `null`
for explicit null metadata. Empty CSV lines between records are skipped. The
imported row is the record's starting line, while CSV syntax errors report
the line where parsing failed.

## Save datasets and named eval sets

Use `eval::datasets::DatasetBundle` to keep an imported dataset and named
`EvalSet` selections together. Each selection lists case IDs in execution
order and can retain the JSON configuration that produced those IDs.
`bundle.eval_set("held-out")?` returns a `Dataset` ready for the runner.

Both backends implement `EvalDatasetStore`. `JsonDatasetStore` writes
`<name>.dataset.json` in a caller-owned directory. `SqliteDatasetStore`
requires `eval-sqlite` and stores queryable JSONB in `tati_eval_datasets`.
For example, `json_extract(bundle, '$.dataset.cases[0].metadata.country')`
reads the first case's country label. Explicit JSON null and omitted metadata
remain distinct in both backends. Saving replaces the bundle as a unit and
rejects references to missing cases and duplicate case IDs before replacement.

Run the offline [persistence example](../../../examples/eval_dataset_store.rs)
with `cargo run --features eval --example eval_dataset_store -- ./datasets`.

File-based JSON stores use atomic rename for concurrent readers. They do
not sync the temporary file or its parent directory before replacement.

## Split a dataset

Use `eval::splits::holdout_split` for train/test or train/validation/test
partitions. Use `kfold` when every case should appear in exactly one outer
test fold, with a train and validation split inside each fold. A fixed seed,
case IDs, metadata, and configuration reproduce membership across source row
orders. Persist the generated `EvalSet` values in a `DatasetBundle` to reuse
the exact membership across runs.

Use `group_by` to keep related records together and `stratify_by` to balance
classes from one or more metadata fields. Ratios are targets when assigning
whole groups. With `strict_metadata`, any missing key is an error. Otherwise,
missing stratification values form a separate class and cases without a group
are assigned individually.

Run the [grouped holdout example](../../../examples/eval_splits.rs) with
`cargo run --features eval --example eval_splits -- ./datasets`.

## Evaluate a conversation

Use `eval::conversation::ConversationSuite` for a script where later turns
depend on earlier turns. Give each `ConversationCase` its ordered user turns,
optional per-turn checks, and optional conversation rubric. The runner passes
the context returned by one turn into the next and starts each case and repeat
with an empty context. The caller still owns any state shared by model or tool
implementations.

Each attempted turn retains its answer, new messages, execution error,
events and check outcomes. Checks that fail can still be followed by later
turns. A paused or failed execution ends the script and marks later turns as
skipped. A script needs at least one completed turn to pass. When all turns
complete, the optional rubric is applied across the saved evidence, including
earlier turns. Use `judge_conversation` to apply a new rubric to a serialized
report after loading it. Only pass trusted judges the conversation data.

Run the offline [city recall example](../../../examples/eval_conversation.rs)
with `cargo run --features eval --example eval_conversation`.

## Judge two saved variants side by side

Load two `EvaluationSnapshot` values and pass them to
`eval::pairwise::PairwisePlan::from_snapshots` with stable variant IDs.
Cases align by ID and repeat, regardless of case order in the report.
Intact snapshots use zero-based repeat positions. Supply original IDs via
`SavedVariant::with_repeat_ids` if a snapshot omitted or reordered runs.
Each pair uses a shared task and rubric. A nonblank case rubric takes
precedence over the fallback rubric, and definitions must match.

`PairwisePlan::judge` sends the task, rubric and two final text answers to
an injected judge. Variant IDs and the rest of each trajectory stay out of
that request. The answers may themselves contain identifying text. Scoreable
pairs alternate the left and right labels within each case. Starting sides
balance total exposure across the comparison. The report records each
label's variant ID. Missing attempts and incomplete
answers are unscored. Judge failures and malformed verdicts are also
unscored, with their own reasons.

Serialize the `PairwiseComparison` to save the answer evidence, judge
configuration ID, model metadata, verdicts and rationales. Load it and call
`comparison.plan.judge(...)` to use another judge without rerunning the agents.
Use `comparison.counts(variant_id)` to get wins, losses, ties and unscored counts.

Run the offline [pairwise example](../../../examples/eval_pairwise.rs) with
`cargo run --features eval --example eval_pairwise`.

## Benchmark named variants

Use `eval::benchmark::BenchmarkSelection::from_eval_set` to freeze the
ordered cases in a held-out set. Supply conversation scripts under matching
case IDs to include multi-turn cases in the same benchmark. Build a
`BenchmarkPlan` with that frozen selection, named variants, repeat count
and optional judges. The plan references factories by name. Configure model
endpoints, credentials and tools in the registered factories.

Register factories with `BenchmarkRegistry` and give each agent configuration
a stable ID, such as a versioned configuration name. Every variant receives
the same case order and repeat indices. If a serialized plan omits
`max_concurrent`, variants run one at a time. Raising that limit allows
variants to overlap, while each variant still executes its own cases
sequentially.

Serialize `BenchmarkResult` to retain the plan, effective configuration IDs,
reports and per-variant failures. Use `counts` and `case_counts` across both
single- and multi-turn cases. `compare` reuses saved single-turn snapshot
comparison. Optional pairwise settings judge saved single-turn answers
against the first variant in the plan. Each pairwise comparison gets a fresh
judge from the registered factory. These operations need no agent rerun.

Run the offline [held-out benchmark example](../../../examples/eval_benchmark.rs)
with `cargo run --features eval --example eval_benchmark`.
