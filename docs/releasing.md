# Releasing TaTi

The GitHub Actions workflow `.github/workflows/publish.yml` runs for protected
`v*` tags in `kritrim-intel/tati`. It verifies the code and packages before the
`release` environment publishes `tati-macros`, then `tati`, using crates.io
trusted publishing. A tag triggers permanent publication: tag only a reviewed
commit on `main`.

## Check locally

Use stable Rust with rustfmt and Clippy, Python 3.11 or newer, and a clean checkout.
Replace the example version with the one in both manifests. Workspace packaging
checks both crates together. An individual dry run of `tati` requires the matching
`tati-macros` version to be available on crates.io first.

```sh
python3 -B -m unittest discover -s scripts
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo test --locked --workspace --all-features
cargo package --workspace --locked
python3 scripts/release.py check v0.1.0
```

Inspect the archives in `target/package`, including their licenses and contents.
The checkout-only skills example and repository agent skills are excluded.

## First publication and GitHub setup

1. Confirm both crate names are available, review ownership, licenses and package
   contents, and ensure the public repository is accessible.
2. The first publication of each crate requires a crates.io token; trusted
   publishing can be configured only after the crate exists. Sign in as
   `kritrim-intel`, create a short-lived token, and use `cargo login` locally.
3. Publish `cargo publish --locked -p tati-macros`. Once its version is available
   in the registry, run the workspace package and archive checks above and
   `cargo publish --dry-run --locked -p tati`, then publish
   `cargo publish --locked -p tati`. Revoke the token
   and run `cargo logout`.
4. Configure a GitHub tag ruleset protecting `v*` and a `release` environment
   with appropriate reviewers and tag deployment restrictions. In each crate's
   settings on crates.io, configure a GitHub trusted publisher for owner
   `kritrim-intel`, repository `tati`, workflow `publish.yml`, and environment
   `release`. Both crates need a matching configuration.
5. Record the bootstrap version on GitHub. Do not push its tag until the trusted
   publisher and protections are configured: the workflow publishes on tag push.

## Subsequent releases

The GitHub workflow publishes both crates directly and does not check whether a prior
attempt already published either version. Before retrying a failed or partial release,
verify registry state and resolve any version or checksum conflict; do not blindly rerun it.


Bump both crate versions and the root macro dependency together, refresh
`Cargo.lock`, and add a nonempty `## X.Y.Z` section to `CHANGELOG.md`. Run the
local checks and commit the reviewed changes. Push a protected `vMAJOR.MINOR.PATCH`
tag matching both manifests, such as `v0.1.1`, to start verification and publication.
Prerelease versions supported by Cargo, such as `v0.2.0-beta.1`, can also be used.

If the macros crate publishes but the SDK fails, inspect crates.io and the job log
before proceeding. A rerun starts with the macros publication again and can fail
because that version already exists. Complete the remaining publication manually
after verifying the package contents and version; never move a published tag.

`scripts/release.py check` validates version, changelog, and archive contents.
Its `publish` action is the legacy GitLab implementation and is not used by
GitHub Actions.
