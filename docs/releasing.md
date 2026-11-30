# Releasing

Maintainer runbook for cutting a release. Audience: repo owner only.

## Version contract

`VERSION` (repo root) is the single release string: `X.Y.Z` or
`X.Y.Z-suffix` (e.g. `0.1.0-alpha.1`). Package manifests carry the base
`X.Y.Z` only: `backend/pyproject.toml`, `mesh_server/pyproject.toml`,
`frontend/package.json`. `scripts/check_version.sh` verifies
tag ↔ VERSION ↔ manifests.

## Release checklist

1. `VERSION` bump + manifest versions + `CHANGELOG.md` entry +
   `docs/release-notes/<ver>.md`.
2. `scripts/check_version.sh` green.
3. Media fresh (see below), docs audit green, full test suites green.
4. Commit everything, tag `v<VERSION>` on `main`, push the tag.
5. Build the release tarball (tracked files only) and verify it:

   ```bash
   ver="$(cat VERSION)"
   git archive --format=tar.gz --prefix="kiara-${ver}/" -o "kiara-${ver}.tar.gz" "v${ver}"
   sha256sum "kiara-${ver}.tar.gz" > SHA256SUMS.txt   # shasum -a 256 on macOS
   tar tzf "kiara-${ver}.tar.gz" | grep -E '(^|/)\.env($|\.)' | grep -v '\.env\.example$' \
     && echo "FATAL: .env leaked" || echo "tarball clean"
   ```

6. Attach `kiara-<ver>.tar.gz`, `SHA256SUMS.txt` and `install.sh` to the tag
   (GitLab release on the project page, or `glab release create`).

## Screenshots / GIFs

All assets under `docs/screenshots/` are produced by
`docs/capture_screenshots.py` (Playwright + Pillow) against a running
stack on `:8080`:

```bash
.venv/bin/python -m pip install playwright pillow   # or: pipx/venv of choice
.venv/bin/playwright install chromium
python3 docs/capture_screenshots.py                # full run (png + gifs + install)
python3 docs/capture_screenshots.py guide          # only the guide captures
```

- `python3 docs/capture_screenshots.py --list` — prints projects/versions
  for the CONFIG block (DISPLAY_NAMES / P_* / V_* ids). Update CONFIG when
  the demo database changes; the script exits early on missing ids. Guide
  passes (`gpng`/`gsteps`/`gedit`, or `guide` for all three) only need
  `P_GUIDE`/`V_GUIDE`.
- Selectors key off **i18n strings** (e.g. `Continue`, tab names
  `Spec & Plan`/`Code`/`Quality`/`Files`, `Guide`, `Open editor`) — when UI
  labels change, grep the script for the old literal and update.
- The run renames projects to DISPLAY_NAMES, seeds a demo chat, cleans up
  wizard drafts, masks endpoint URLs on the settings page, and restores
  everything in `finally`. The editing GIF rewrites a placard and restores
  the original text via the REST API afterwards.
- Review every asset before committing: no keys/hosts/paths/personal data,
  current UI visible, `docs/screenshots/` ≤ ~10 MB total.

## Release gate

`.github/workflows/release.yml` documents the quality gate used so far
(backend unit tests, mesh_server tests with `MESH_FAKE=1`, frontend
lint+tsc+test+build, `check_version.sh`, shellcheck on `install.sh` +
`check_version.sh`). The canonical repository lives on the RWTH GitLab —
the workflow file is kept as the gate reference and runs when the project
is mirrored to a GitHub remote; there is no GitLab CI pipeline yet, so run
the equivalent locally before tagging.

## Protected branches

`main` is a **protected branch** on the GitLab project: no force-push, no
deletion, pushes only by maintainers. Keep it that way — release content
reaches `main` via regular commits/merges (tree-replacements included),
never via history rewriting.

## History hygiene

Commit messages never carry tool-attribution trailers — the public history
was normalized once (single identity, trailers purged, dead gif blobs
removed) and stays clean by convention, not by hook.
