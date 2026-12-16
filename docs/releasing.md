# Releasing Tati

Only a push of a protected version tag starts the release pipeline. Branch pushes,
merge requests, schedules and web runs are excluded. Maintainers control both
`v*` tags and the `release` environment on GitLab.com. Treat a version tag as
authorization to publish both crates permanently. Tag only reviewed commits on main.

## Check locally without publishing

Use stable Rust with rustfmt and Clippy, Python 3.11 or newer and a clean checkout.
Replace the example version with the one in both manifests.

```sh
python3 -B -m unittest discover -s scripts
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo clippy --workspace --locked --all-targets --all-features -- -D warnings
cargo test --workspace --locked --all-features
cargo package --workspace --locked
python3 scripts/release.py check v0.1.0
```

Inspect both archives under `target/package`. Cargo warns that the checkout-only
skills example is omitted. Its sample instruction files and the repository's
agent skills must stay out of both packages. The SDK's skills API is still available.

## First publication

1. Review the archives, license, author information and repository links. A private
   GitLab project can publish public source archives. Verify the intended public
   documentation is accessible before releasing.
2. Sign in to crates.io, verify the account email and create a short-lived token
   with permission to publish new crates. Use `cargo login` locally. Keep this
   credential out of GitLab.
3. On the reviewed release commit, publish `cargo publish --locked -p tati-macros`.
   Confirm the version is available, then run `cargo publish --locked -p tati`.
   Revoke the bootstrap token and run `cargo logout`.
4. In each crate's settings, add a [GitLab trusted publisher](https://crates.io/docs/trusted-publishing).
   Use namespace `kritrim-intelligence/core-libs`, project `tati`, workflow
   `.gitlab-ci.yml` and environment `release`. Confirm both entries match.
   The job exchanges a GitLab ID token with audience `crates.io` for a temporary
   publishing token. No stored crates.io CI variable is required.
5. Record the bootstrap version with a GitLab release on the same commit.
   Push its tag with `git push -o ci.skip origin v0.1.0` after creating it locally
   to avoid triggering a second publication.

## Subsequent releases

Bump both package versions and the root macro dependency together, refresh
`Cargo.lock`, and add a nonempty `## X.Y.Z` section to `CHANGELOG.md`. Run the
local checks, commit and push. Tag that commit with the exact version prefixed
by `v`, for example `v0.1.1` or `v0.2.0-beta.1`. Pushing that tag runs verification,
publishes macros before the SDK and creates GitLab release notes from the changelog.

Retry a failed deployment on the original tag. The job skips matching, unyanked
archives and refuses a conflicting checksum. If package contents must change,
choose a new version. Never move a published tag.
