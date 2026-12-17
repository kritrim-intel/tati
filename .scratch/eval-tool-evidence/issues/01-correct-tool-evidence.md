# 01: Correct tool evidence evaluation

**What to build:** Evaluate tool calls and results accurately across repeated IDs, background
tasks and partial trajectories, both during a run and when evaluating saved evidence.

**Blocked by:** None.

**Status:** ready-for-agent

- [ ] Match tool requests and results correctly when call IDs are reused in different turns.
- [ ] Never treat a background acknowledgment as an actual result; evaluate delivered results
  correctly or report insufficient evidence.
- [ ] Report missing or ambiguous evidence as an error rather than an incorrect verdict.
- [ ] Cover saved trajectories, partial runs, causal ordering and repeated calls with tests.
- [ ] Update affected documentation; complete local checks and a read-only review.
- [ ] Migrate this ticket to GitHub after authentication becomes available.

## Comments

The initial implementation passed the focused regression and both workspace test suites, but
read-only review found unresolved issues: orphaned results, background event ordering, missing
model-requested calls, and insufficient-evidence errors becoming failed checks in suite and
snapshot results. The repeated-ID test needs two actual requests across turns. Background
acknowledgments can be altered by hooks, so text matching alone is not reliable provenance.

A regression test now covers a model request whose call and result events are both missing;
the result check reports insufficient evidence for that case. The focused test passes. The
other review findings remain open, and the checks are not ready for use. Full workspace tests
passed before this latest change; they have not been repeated since it. The changes are being
saved and pushed as work in progress at the user's request, not marked complete.
