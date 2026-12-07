# Releasing doc2Video

## Versioning
- Semantic Versioning with pre-release tags: `1.0.0-beta.N` → `1.0.0-rc.N` → `1.0.0`.
- The source of truth is `pyproject.toml` (PEP 440 form: `1.0.0b1`, `1.0.0rc1`, `1.0.0`). The SemVer form (`1.0.0-beta.1`) is derived
  with `python -m doc2video.version`. The Git tag is `v<SemVer>` (for example `v1.0.0-beta.1`).
- Keep the README badges, `CHANGELOG.md` headings and the installer name in step with the version.
- The README download links (`README.md` Install step 1, `README.ja.md` 「インストール版」) point to the fixed URL
  `releases/download/v<SemVer>/doc2Video-Setup-<SemVer>.exe` (and `SHA256SUMS.txt`). Change the version in these links whenever the version
  goes up; `tests/test_public_docs.py` fails if they differ from `pyproject.toml`. `releases/latest/download/...` is not used because
  it never points at a pre-release.

## Before a release
1. `.venv\Scripts\python -m pytest` and `.venv\Scripts\ruff check .` pass.
2. `powershell -ExecutionPolicy Bypass -File packaging\audit_deps.ps1` — record new findings in [dependency-audit.md](dependency-audit.md).
3. Move the `[Unreleased]` entries of `CHANGELOG.md` under the new version heading.
4. Open a pull request into `main` (direct pushes to `main` are not used) and merge it after CI passes.

## Release
1. Push the tag: `git tag v<SemVer>` → `git push origin v<SemVer>`.
2. The **Release** workflow checks that the tag matches the app version, runs the tests, builds the installer with
   `packaging\build.ps1 -FreshLlama` (llama-cpp-python is built from source; 10–20 minutes), and creates a **draft** release
   with the installer, `SHA256SUMS.txt`, the SBOM and `build-info.json`. Tags containing `-` become pre-releases.
3. The download links in the README return 404 until the release of that tag is **published** (a draft is not public). Publish the
   release first, then push the README, and click the links to check them.
4. Download the installer from the draft, scan it with several antivirus products, and record the result. Open the draft,
   paste the matching part of the changelog and the warnings about the unsigned installer (see the README), then publish.
5. A tag that has been pushed is never moved. Fix problems with the next version.

## After a release
Install on a PC that is not the development PC (a clean user), start from the desktop shortcut, walk through the setup
wizard, and make a short video.

## Not done yet
- The installer is not code-signed.
- The Release workflow has not been run on GitHub yet; the first run may need adjustments.
