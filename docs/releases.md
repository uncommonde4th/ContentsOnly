# Preparing a GitHub release

Run **Release (runtime-only)** manually for a rehearsal. It uses the selected
revision's package version, runs CI and both native builds, verifies the two
archives and produces the `verified-runtime-only` workflow artifact. It never
creates a tag or release. Check the preflight log for source archive warnings.

For an actual candidate, review the entire source tree first. GitHub provides
source downloads for tags independently of the files uploaded by the workflow.
Run `git ls-tree -r HEAD` and check file contents, licenses and distribution rights.
The preflight screens paths and file modes, not the contents of allowed files.
A warning on rehearsal blocks the corresponding tag workflow. Resolve it **before**
pushing a tag. The workflow cannot retract a tag or hide existing Git history.

Restrict creation and updates of `v*` tags to trusted maintainers. Use a new
tag on a reviewed commit with the exact `project.version` from `pyproject.toml`,
prefixed by `v`. Examples include `v0.4.0a2`, `v0.4.0b1`, `v0.4.0rc1` and
`v0.4.0`. Alpha, beta and RC drafts are marked as prereleases. Tag updates
and deletions do not create drafts.

Only a new matching tag can create a **draft** after all checks pass. The draft
contains Linux and Windows x86_64 runtime-only archives and `SHA256SUMS`.
The native builds include ONNX Runtime CPU and heuristics without model weights.
The Python wheel stays in CI. No automatic publication or PyPI upload occurs.

Before publishing manually, the owner should review the tag and commit, source
downloads, notes, prerelease flag, licenses and both binaries. Download the three
assets to one folder and run `sha256sum --check SHA256SUMS` or compare each
PowerShell `Get-FileHash -Algorithm SHA256` result with the manifest.
If upload fails, inspect the draft for missing assets before retrying.
The workflow does not overwrite existing releases.
