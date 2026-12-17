# Correct evaluation of tool-call evidence

Tool argument and result checks must provide reliable verdicts for saved and live trajectories,
including repeated call IDs, background tasks, and incomplete evidence. When the evidence is
ambiguous or missing, evaluation must report an error rather than an incorrect verdict.

Historical context: [GitLab issue #75](https://gitlab.com/kritrim-intelligence/core-libs/tati/-/issues/75).
Migrate the local ticket to GitHub when authentication becomes available.
