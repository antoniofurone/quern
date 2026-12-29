# Changelog

Starts from this version onward — not a backfill of the project's earlier
history (see `git log`/closed issues for that). Format loosely follows
[Keep a Changelog](https://keepachangelog.com/).

Versioning: [SemVer](https://semver.org/) while in `0.x` — a MINOR bump
means a breaking change (CLI/HTTP API/on-disk format), PATCH means
anything else (fix or addition), no MAJOR bump until the interface is
stable enough to commit to one. Releases are a manual `git tag` on
`main` once a meaningful batch of issues has landed (not one per merged
PR, so this doesn't become a release bottleneck) — see (#158). The tag
turns that run's `## [Unreleased]` section below into the new version's
own heading.

## [0.1.1] - 2026-12-29

### Added

- `logits_match_real_transformers_reference`: one `#[ignore]`d test per
  dense family (GPT-2, Llama 3.2, Qwen2, Gemma, Qwen3) comparing quern's
  own forward-pass logits against values computed once, offline, by the
  real Hugging Face `transformers` library — issue #159's numeric-parity
  gap. `scripts/reference_logits.py` regenerates the hardcoded reference
  values if a family's prompt ever changes. (#159)
- `CompletionResult::context_truncated` / the HTTP API's own
  `context_truncated` response field: `true` once the sliding context
  window has filled up during a generation and the decode loop has had to
  drop the oldest half of it (possibly including the system prompt, which
  starts there via the chat template) to keep going — previously silent,
  with no signal to the caller that it happened. The CLI logs a stderr
  warning for the same event instead, having no response object of its
  own to attach a field to. (#150)

## [0.1.0] - 2026-12-28

First tagged release — see `git log`/closed issues for everything that
came before it; this changelog doesn't backfill that history.

### Added

- CI (GitHub Actions, `.github/workflows/ci.yml`): build + test + clippy
  on every PR and push to `main` — Linux (default features, and a
  compile-only check with `--features gpu`) and Windows (default
  features only). (#158)

### Changed

- `README.md` and `examples/agents/README.md` rewritten to describe
  current behavior rather than narrate how it was built — issue-number
  citations and step-by-step bug-hunt history removed (still in `git
  log`/closed issues), GPU-throughput figures pointed at
  `docs/benchmarks/performance-summary.md` instead of inlined (it's
  kept current in place; the README copy wasn't). A couple of
  genuinely stale claims caught along the way: "HTTP API" described as
  future work in two places where it already exists, and `--gpu`'s own
  entry still describing its pre-attention-kernel throughput numbers.
