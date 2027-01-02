# Settle the release and the evidence conflicts first

Status: checked 2026-12-22, see [Resolution](#resolution-2026-12-22); the table below is the original record. Written 2026-12-22 for the owner to pick up before TaTi is adopted by Kritrim OS (GitLab #139). This page lists conflicts between sources. It decides nothing; each row names what must be confirmed and who should confirm it.

Evidence labels: **verified in live tree** means read in the current `core-libs/tati` checkout on 2026-12-22. **reported** means taken from the 2026-12-21 research run, which read staged copies and a crates.io index. Those reports were not re-checked here. **inference** means reasoning, not a test.

## Conflicts

| # | Topic | One source says | Other evidence says | Status and action |
| --- | --- | --- | --- | --- |
| 1 | Publication of 0.3.0 | `CHANGELOG.md` has a 0.3.0 entry. The research run reports that the crates.io index lists `tati` 0.1.0, 0.1.1, 0.2.0 and 0.3.0, none yanked, and that the downloaded `tati-0.3.0.crate` matches the index checksum. | `docs/roadmap/status.md:18` (verified in live tree) says 0.3.0 "has not been tagged or published". The research brief says the tag was pushed. | Conflict. Owner: check crates.io directly, and decide whether 0.3.0 should be published at all. A crates.io version can be yanked but never deleted, so decide before any further publish. |
| 2 | Git tag `0.3.0` | Research brief says the release tag was pushed. Published crate metadata names commit `3a8e42a545f670bae9e83f37f5994a9ca94d7ad1` (reported). | No `.git` directory in the live checkout, so the tag cannot be checked here. GitLab, GitHub and the crates.io API returned HTTP 403 to the research run. | Unverified. Owner: run `git tag` and `git rev-parse 0.3.0` on the release machine and compare with the commit above. |
| 3 | Repository host | `Cargo.toml:3,9` (verified in live tree) gives version 0.3.0 and `repository = "https://github.com/kritrim-intel/tati"`. `status.md` links issues on GitHub (`kritrim-intel/tati`). | Some older roadmap links point to GitLab (`gitlab.com/kritrim-intelligence/core-libs/tati`). An earlier staged manifest (version 0.1.0) named that GitLab URL (reported). | Owner: name one canonical host and update the older links. |
| 4 | Default build compiles? | `Cargo.toml` `default = []`, and the crate is described as usable. | `src/lib.rs` declares modules with no feature gate that are **missing** from `src/` (verified in live tree): `config`, `memory`, `offload`, `telemetry`, `testing`. The default build fails to compile. Gated modules (`mcp`, `otel`, `sandbox`, `skills`, `vended_tools`) are also missing but only break builds that enable their features. | Blocker for any release or pin. Owner: restore the five modules or remove their declarations, then run `cargo build` and `cargo test` on a clean checkout. |
| 5 | Workspace member `tati-macros` | `Cargo.toml` lists `[workspace] members = ["tati-macros"]` (verified in live tree). `lib.rs` re-exports `tati_macros::tool` under `macros`. | No `tati-macros/` directory exists in the live checkout. Cargo will not load the manifest. | Blocker. Owner: restore `tati-macros` or remove the member and the `macros` feature. |
| 6 | Feature names used in code | `lib.rs` gates modules on `eval`, `macros`, `mcp`, `orchestration`, `otel`, `skills`, `tools` (verified in live tree). | Every one of these is declared in `Cargo.toml` `[features]` (verified in live tree). Declared names are not the problem; the gated modules are missing from `src/` (row 4). | Resolved for feature names. Owner: check the gated modules once row 4 is fixed. |
| 7 | Orchestration status | `docs/roadmap/orchestration-design.md` and the research run's earlier reading describe handoff, planner, fan-out, synthesis and review as absent. | `status.md` P2 row and `CHANGELOG.md` 0.3.0 say these are implemented behind `orchestration`. `src/orchestration/` exists (verified in live tree). | Design doc is stale. Owner: update it or mark it superseded. |
| 8 | Evaluation status | `docs/guide/6-quality/05-evaluation.md` lines 16 and 54 say the library does not store or persist reports (reported; not re-read here). | `status.md` P2 and `CHANGELOG.md` 0.3.0 say persistence and `eval-sqlite` exist. `src/eval.rs` declares `pub mod datasets` and `mod sqlite` (verified in live tree). | Probably stale guide. Owner: re-read the guide and fix the earlier lines. |
| 9 | Dependency weight | Live `Cargo.toml` `[dependencies]` (verified in live tree) makes `reqwest` 0.13.5, `schemars` 1.2.3, `serde`, `serde_json`, `tokio` and `tokio-util` non-optional. | `default = []` suggests a light default, but the default build still pulls these crates in. | Owner: decide whether those dependencies are acceptable for Kritrim OS. Measure with `cargo tree` on the Kritrim workspace. |
| 10 | SQLite versions | Kritrim OS brain copy (reported, staged copy): `rusqlite` 0.41.1 and `libsqlite3-sys` 0.39.1. | TaTi `eval-sqlite` uses `rusqlite` 0.44.0 and `libsqlite3-sys` 0.41.0 (reported, published lock). A newer staged Kritrim copy pins `rusqlite` 0.44 with `bundled` (reported). Two different `links = "sqlite3"` crates cannot coexist. | Inference from Cargo's `links` rule, not reproduced. Owner: align versions in the Kritrim repository and keep `eval-sqlite` off until a build proves it. |
| 11 | `harness::agent` rollback path | Kritrim spec 0005 row 2026-12-16 says the agent module is built (reported). | Kritrim `crates/harness/src/lib.rs` declares no `pub mod agent` in the staged copy, although `brain_runner.rs` calls it (reported). | Kritrim-side conflict, not TaTi. Owner: declare the module in the live Kritrim repository before using it as a rollback. |
| 12 | Brain episodic memory | Kritrim brain plan says episodic memory is missing (reported). | `JobKind::Episode` exists in the staged brain copy (reported). The staged `brain/src/lib.rs` does not declare `episode`. | Kritrim-side, unresolved. Owner: check the live Kritrim tree. |
| 13 | Spec 0005 deferral | First dependency note: not found in staged docs. | Kritrim `docs/specs/0005-local-server-and-agent-runs.md:231`, 2026-12-16 row, says the tati dependency is deferred (reported, not re-read here). | Reported only. Kritrim owner: decide whether to supersede it. |
| 14 | Research sandbox versus live paths | Earlier research notes cite absolute local paths. | The research sandbox could not read those paths and used staged mirrors that were partly stale. | Line numbers in those notes may be wrong. Re-anchor them on a fresh checkout before relying on them. |

## What I checked in the live tree

- `Cargo.toml`: version `0.3.0` (line 3), `repository` on GitHub (line 9), workspace member `tati-macros`, features as listed above, `[dependencies]` as in row 9.
- `src/lib.rs`: module list. Five ungated modules are missing from `src/`: `config`, `memory`, `offload`, `telemetry`, `testing`.
- `src/`: present modules are `agent`, `error`, `eval`, `message`, `model`, `orchestration`, `output`, `runtime`, `session`, `tool`, `workflow`.
- `docs/roadmap/status.md:18`: says 0.3.0 is not tagged or published.
- `CHANGELOG.md`: 0.3.0 entry describes the features above.
- `tests/`: integration test files exist (for example `workflow.rs`, `orchestration_handoff.rs`, `eval_benchmark.rs`). They were not counted or run.
- No `.git` directory, so tags and commit history cannot be checked from this checkout.

## Suggested order for the owner

1. Decide publication status and check the tag (rows 1, 2). Nothing else should be pinned until this is answered.
2. Make the default build compile (rows 4, 5, 6). Run `cargo build` and `cargo test` on a clean clone.
3. Settled: GitHub is the canonical repository host (row 3).
4. Fix the stale docs (rows 7, 8).
5. Re-check the dependency weight and SQLite versions (rows 9, 10) with `cargo tree -d` on the Kritrim workspace.

Kritrim-side rows (11, 12) belong to the Kritrim repository.

## Not verified here

No build, test, `cargo tree`, binary-size measurement or live model run was done for this page. Registry facts come from the research run, not from this session. Nothing was published.

## Resolution (2026-12-22)

Checked in the Git checkout of `core-libs/tati`, a clean clone of tag `v0.3.0`, the crates.io
sparse index, and Kritrim OS `release-0.0.2` at `cf271684`. Rows 2, 4 and 5 and the "no `.git`"
note do not hold there: the page was written from an incomplete copy.

| # | Result |
| --- | --- |
| 1 | Resolved. `tati` and `tati-macros` 0.3.0 are published and not yanked. The published `tati` crate records commit `3a8e42a`, and its sources and original manifest match the tag. |
| 2 | Resolved. `v0.3.0` exists locally and on GitHub, at `3a8e42a`. |
| 3 | Resolved. GitHub `kritrim-intel/tati` is the single source of truth for the manifest, tags and issues. GitLab is archived, so no mirror is kept, and older GitLab links should be updated. |
| 4, 5, 6 | Not reproduced. On the clean clone `cargo build`, `cargo test --workspace` (default and all features), clippy with `-D warnings` (both) and `cargo fmt --check` pass. |
| 7 | Fixed: the design report is marked superseded. |
| 8 | Fixed: the two guide sentences now match the snapshot and dataset stores. |
| 9 | Measured. A trial `tati = 0.3.0` in `crates/harness` passes `cargo check` and adds 22 lock entries, including `tati`, `schemars` 1.2.3 and `aws-lc-sys`. C compilation is not new: Kritrim already compiles SQLite from C through `rusqlite` with `bundled`. The new cost is a second crypto backend. Kritrim's `Cargo.lock` already has `ring` 0.17.14, and TaTi would add `aws-lc-sys` alongside it. The staged Kritrim lock also already has `reqwest` 0.13.5 and `rustls` 0.23.46, so recount the 22 entries against the current lock. Windows and macOS builds were not tried. Accepted by the owner: adding a library brings its dependencies, so the second crypto backend is not a blocker. |
| 10 | Resolved. Kritrim OS and `tati` both resolve `rusqlite` 0.44.0 and `libsqlite3-sys` 0.41.0. `cargo check -p harness -p brain` passes with `eval-sqlite,orchestration`. |
| 11 | Resolved. `crates/harness/src/lib.rs` declares `pub mod agent`. |
| 12 | Resolved. `crates/brain/src/lib.rs` declares `episode`, `episode_graph`, `episode_levels` and `episodes`. |
| 13 | Confirmed: the 2026-12-16 entry in spec 0005 defers the dependency (also `docs/progress.md:181`). Adoption needs a new decision entry in Kritrim OS. |
