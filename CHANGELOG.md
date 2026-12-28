# Changelog

Starts from this version onward — not a backfill of the project's earlier
history (see `git log`/closed issues for that). Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

## [Unreleased]

### Added

- CI (GitHub Actions, `.github/workflows/ci.yml`): build + test + clippy
  on every PR and push to `main` — Linux (default features, and a
  compile-only check with `--features gpu`) and Windows (default
  features only). (#158)
