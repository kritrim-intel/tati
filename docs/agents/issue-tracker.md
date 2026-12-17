# Issue tracker: GitHub

Until GitHub authentication is available, create local specifications and tickets under
`.scratch/<feature>/spec.md` and `.scratch/<feature>/issues/<NN>-<slug>.md`, respectively.
Migrate them to GitHub when authentication is available, retaining their status and context.

Use GitHub Issues in `kritrim-intel/tati` for new issues and specifications. Use an
authenticated GitHub connector, API or `gh`; verify each created issue by reading it back.
Read the issue and comments before starting work. Close an issue only after its acceptance
criteria are met.

The earlier GitLab tracker is `kritrim-intelligence/core-libs/tati`; it contains existing tickets
that have not yet been migrated. Use `glab api` with project path
`kritrim-intelligence%2Fcore-libs%2Ftati` to read, comment on or close those legacy tickets.
Its issue numbers are not GitHub issue numbers. Keep links to those tickets as historical
references; do not treat them as migrated or closed without verification.

## Pull requests as a triage surface

Pull requests are not a request surface for triage. If this policy changes, apply the same
labels and states as issues and distinguish external contributors from maintainers.

## Wayfinding

A map is an issue labelled `wayfinder:map`; its child issues link to the map and carry a
`wayfinder:<type>` label. Record blockers using GitHub issue relationships when available,
or a `Blocked by: #...` line otherwise. Select an unassigned child with no open blockers,
assign it before work, and record its result on the map when it is resolved.
