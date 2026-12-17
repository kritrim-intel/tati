# 01: Correct tool evidence evaluation

**What to build:** Evaluate tool calls and results accurately across repeated IDs, background
tasks and partial trajectories, both during a run and when evaluating saved evidence.

**Blocked by:** None.

**Status:** complete (GitHub migration blocked: GitHub authentication unavailable)

- [x] Match tool requests and results correctly when call IDs are reused in different turns.
- [x] Never treat a background acknowledgment as an actual result; evaluate delivered results
  correctly or report insufficient evidence.
- [x] Report missing or ambiguous evidence as an error rather than an incorrect verdict.
- [x] Cover saved trajectories, partial runs, causal ordering and repeated calls with tests.
- [x] Update affected documentation; complete local checks and the global OpenCode-first review.
- [ ] Migrate this ticket to GitHub after authentication becomes available.

## Comments

The initial implementation passed the focused regression and both workspace test suites, but
read-only Codex review found unresolved issues: orphaned results, background event ordering, missing
model-requested calls, and insufficient-evidence errors becoming failed checks in suite and
snapshot results. The repeated-ID test needs two actual requests across turns. Background
acknowledgments can be altered by hooks, so text matching alone is not reliable provenance.

A regression test now covers a model request whose call and result events are both missing;
the result check reports insufficient evidence for that case. The focused test passes. The
other review findings remain open, and the checks are not ready for use. Full workspace tests
passed before this latest change; they have not been repeated since it. The changes are being
saved and pushed as work in progress at the user's request, not marked complete.

Further work adds occurrence-aware matching for ordinary results and rejects a background
delivery that precedes its acknowledgment or call. Focused regression tests pass. The
repeated-ID fixture is constructed from trajectory events and still needs an end-to-end run.
Hook-modified acknowledgments need explicit provenance rather than text recognition, and
suite/snapshot results still conflate insufficient evidence with a failing verdict. These
changes need the full checks and OpenCode review before this ticket can be resolved.

OpenCode free review did not return after an extended attempt or a 100-second retry. The
configured read-only Codex fallback was started; record its findings and disposition before
closing the implementation work.

Resolution: explicit `ToolSelected` and `BackgroundStarted` events record selection and
background provenance independently of acknowledgment text; result checks match outstanding
call occurrences and reject out-of-order background delivery; detailed checks report
insufficient or ambiguous evidence through `CheckResult::error`; `DetailedCaseResult::passed`,
pass rates and snapshot validation distinguish check errors from failed assertions; compact
`Suite::run` flattens check errors into failure strings and documents that `run_detailed` is
needed for the distinction. Public result types changed in this ticket (`Trajectory`,
`CheckResult`, `TrajectoryEvent`) are `#[non_exhaustive]`, and manually constructed or legacy
trajectories without provenance return errors for detailed tool checks.

OpenCode first review ran on `opencode/deepseek-v4.1-flash-fast` after the free model did not
return. Findings and dispositions: legacy snapshots with detailed checks failed validation —
kept fail-closed as intended and documented, with a serialized-legacy-snapshot regression test;
public API compatibility — added `#[non_exhaustive]` to changed result types and documented
manual-trajectory provenance requirements; docs overstated legacy behavior — corrected;
insufficient-evidence errors counted as failures in compact/repeated results — separated check
errors from `failures`, added `passed()`, documented counting and compact flattening. A follow-up
review found `passed()` and validation should also consider non-`EndTurn` finish reasons and
that new regression tests should assert `passed()` rather than only empty failures; both fixed.
No findings remain open. Full workspace tests, all-features tests, clippy and fmt pass locally.
GitHub migration remains blocked because `gh` is unauthenticated and no token is configured.
