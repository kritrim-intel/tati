# Issue tracker: GitHub

GitHub Issues in `kritrim-intel/tati` are the sole tracker for new issues and specifications.
There is no local ticket directory. Use the `gh` CLI (`gh issue create`, `gh issue view`,
`gh issue list`, `gh issue comment`, `gh issue close`); verify each created issue by reading
it back. Read the issue and comments before starting work. Close an issue only after its
acceptance criteria are met.

The earlier GitLab tracker is `kritrim-intelligence/core-libs/tati`. Its open tickets were
migrated to GitHub and closed there with a note linking the new issue: GitLab #75 maps to GitHub
#9, #77 to #10, #78 to #11, #79 to #12, #80 to #13, #81 to #14, #82 to #15 and #83 to #16.
GitLab #75 was reopened after migration because its acceptance is not verified, so it stays
open there with a note pointing to GitHub #9. Closed GitLab tickets were not copied; they remain
as historical references only. Do not use GitLab for new work. Issue numbers are not shared
across trackers.

## Pull requests as a triage surface

Pull requests are not a request surface for triage. If this policy changes, apply the same
labels and states as issues and distinguish external contributors from maintainers.

## Wayfinding

A map is an issue labelled `wayfinder:map`; its child issues link to the map and carry a
`wayfinder:<type>` label. Record blockers using GitHub issue relationships when available,
or a `Blocked by: #...` line otherwise. Select an unassigned child with no open blockers,
assign it before work, and record its result on the map when it is resolved.
