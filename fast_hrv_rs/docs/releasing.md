# Releasing

[← README](../README.md)

Publishing is manual and needs the owner. Nothing is published by CI on its own.

## One-time setup (repository owner)

1. **Names.** The crate is `fast-hrv` on crates.io and the wheel is `fast_hrv_rs` on PyPI (`pyproject.toml`
   `name`). Decide the PyPI name before the first upload; it cannot be renamed later. Both names were free on
   2026-11-28.
2. **GitHub environment `release`** (Settings → Environments): add yourself as a required reviewer, so every
   publish waits for an explicit approval.
3. **PyPI trusted publishing** (pypi.org → Your projects → Publishing → add a pending publisher):
   repository `omrylcn/fast_hrv`, workflow `release.yml`, environment `release`. No token is stored.
4. **crates.io token:** create an API token with the `publish-new` and `publish-update` scopes and save it as
   the `release` environment secret `CARGO_REGISTRY_TOKEN`.

## Each release

1. On `main`: set `version` in `fast_hrv_rs/Cargo.toml`, move the CHANGELOG entry from "unreleased" to the
   date, and merge.
2. Check locally: `cargo publish --dry-run` (in `fast_hrv_rs/`) and the wheel smoke test
   (`maturin build --release`, install, `python tests/python/smoke.py` from outside the repository).
3. Tag and push: `git tag fast-hrv-v<version> && git push origin fast-hrv-v<version>`.
4. The `release` workflow builds the wheels (Linux x86_64/aarch64, macOS arm64/x86_64, Windows x64; CPython
   3.10–3.14) and the sdist, then waits for your approval in the `release` environment before uploading to
   PyPI and crates.io.
5. Create a GitHub release from the tag with the CHANGELOG entry.

A manual run of the workflow (Actions → release → Run workflow) only builds and uploads the artifacts, which is
a way to test the matrix without publishing.
