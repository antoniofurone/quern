# Performance summary, by model

One row per model checkpoint that has been measured on real hardware,
updated in place as new runs supersede old ones — a snapshot of
"what's the current best-known number for this model," not a log of
every run (that's `raw/`) or the full story behind any one number
(that's the per-issue `.md` file each row links to).

**Hardware is part of the result, not a footnote** — RunPod doesn't
guarantee a fixed VRAM/RAM/CPU spec for a given GPU name (seen directly
in `moe-batched-native-bf16-gemm.md`: two "RTX 4090" pods came back
with ~25GB and ~50GB VRAM respectively), so two rows naming the same
GPU model are not necessarily the same hardware, and a number from one
pod should not be read as a clean multiplier against a number from
another. Only a CPU-vs-`--gpu` pair measured on the **same pod** (every
row below) is an apples-to-apples comparison.

**The Hardware column must include vCPU count and system RAM, not
just the GPU name** — this matters most for any CPU-only number (the
"CPU" side of every `CPU → --gpu` pair below): RAM decides whether the
model's weights fit without swapping, and vCPU count bounds how much a
CPU decode number can be trusted as representative. Every remote
qualification script under `cloud/runpod/remote/` should print `nproc`
and `free -h` in its banner so this is always captured; rows added
before this convention (every row currently in this file) don't have
it and are **not** being backfilled — per "How to keep this current"
below, this file reports the latest consolidated number per model, not
a history, so the fix lands the next time each row is re-measured.

**Every number below is single-request, steady-state ("cache-warm")
decode/prefill throughput** — one request at a time, with warm-up
steps already excluded where the source `.md` file says so (see e.g.
`single-request-gpu-decode-profile.md`'s own first-3-steps convention).
It is **not** comparable to the concurrent/mixed-workload throughput
numbers in `continuous-batching.md` or any future multi-request
benchmark: those measure wall-clock under contention for shared
resources (the rayon pool, a single GPU, `--max-concurrent`'s request
threads), a different bottleneck than one request's own achievable
decode speed. A slower per-request number under concurrent load is not
a regression in this table's sense and should not be read against it.

## How to keep this current

- **New model gets `--gpu` support, or gets measured for the first
  time**: add a new row.
- **An existing model gets re-measured** (a later issue changes its
  GPU path, a new optimization lands) and the new run is the better/
  current answer: update that row in place, don't append a second row
  for the same model. Keep the old number out of this table once
  superseded — the per-issue `.md` file this row links to is where the
  "what changed and why" history belongs (see e.g.
  `gpu-weight-cache.md`'s own `Qwen3-0.6B` numbers superseding
  `gpu-wired-forward-pass.md`'s).
- **A model has no GPU path at all** (by design, not yet measured):
  still list it with throughput cells empty/dashed, so the table stays
  the one place to check "does this model have `--gpu`, and is there a
  number for it" without reading every per-issue file.

## Dense models

| Model | Params | `--gpu`? | Hardware | Prefill tok/s (CPU → `--gpu`) | Decode tok/s (CPU → `--gpu`) | Decode speedup | Source |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | 0.6B | Yes (#77, cache: #84) | RTX 4090, RunPod | 10.53 → 26.16 | 13.09 → 57.85 | 4.4x | [`gpu-weight-cache.md`](gpu-weight-cache.md), 2026-12-26 |
| Qwen2.5-0.5B | 0.5B | Yes (#85, `lm_head` GPU-routed: #125/#126) | CPU: RTX 4090 (#85); `--gpu`: H100 (#125/#126), RunPod — different pods, kept until a same-pod re-measurement exists | 19.9 → 31.7 | 4.94 → 83.88 | **17.0x** | [`gpu-lm-head-qwen2-llama.md`](gpu-lm-head-qwen2-llama.md), 2026-12-27 (supersedes `gpu-wired-forward-pass-qwen2-llama.md`'s own 1.19x — `lm_head` is now GPU-routed too, see that file's own "Follow-up 4") |
| Llama-3.2-1B | 1B | Yes (#85, `lm_head` GPU-routed: #125/#126) | CPU: RTX 4090 (#85); `--gpu`: H100 (#125/#126), RunPod — different pods, kept until a same-pod re-measurement exists | 9.42 → 19.23 | 2.51 → 59.23 | **23.6x** | [`gpu-lm-head-qwen2-llama.md`](gpu-lm-head-qwen2-llama.md), 2026-12-27 (supersedes `gpu-wired-forward-pass-qwen2-llama.md`'s own 1.26x) |
| Llama-3.1-8B | 8B | Yes (#85); `lm_head` fix checked, doesn't apply (#132) | RTX 4090, RunPod | 1.68 → 5.81 | 0.81 → 1.40 | 1.73x | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27 — larger-cut addition, not issue #85's core scope, no `qualify.py` battery run against it. Unlike the row above, `Llama-3.1-8B` has `tie_word_embeddings: false` (a separate, untied `lm_head.weight`), so #125/#126's tied-embedding fix never touched it — confirmed by measurement, not assumed: base-vs-PR decode was statistically unchanged (6.96 → 6.64 tok/s, see `gpu-lm-head-qwen2-llama.md`'s "Follow-up: Llama-3.1-8B"). This row's 1.73x stands as current, not stale. |
| Gemma 1 | up to 7B | **No** — deferred to whenever Gemma 2/3/4 support lands as a new model (1st-gen only, already superseded upstream) | — | — | — | — | #85 (scope decision, no measurement) |
| GPT-2 (`model.rs`) | up to 1.5B (`gpt2-xl`) | **No** — no realistic production use at any size this family ships; kept as an educational/baseline model, not a `--gpu` target | — | — | — | — | #85 (scope decision, no measurement) |

`Qwen2.5-0.5B`'s and `Llama-3.2-1B`'s decode speedups jumped from
~1.2x to 17-24x once issue #125/PR #126 routed their tied-embedding
`lm_head` through the same GPU matmul every other weight already
used — see `gpu-lm-head-qwen2-llama.md` for the full before/after
(same pod, not mixed with the older CPU baseline the way this table's
own numbers are). `Llama-3.1-8B`'s row keeps its pre-fix number on
purpose, not because it's stale: issue #132 measured it directly and
found the fix doesn't
apply to this checkpoint at all (`tie_word_embeddings: false`, a
separate `lm_head.weight` already going through the ordinary GPU
matmul path since #85 — no hand-rolled loop for #125/#126 to replace).
`Qwen3-0.6B`'s `lm_head` was already GPU-routed from the start (#77),
so its 4.4x was never affected by this gap in the first place.

### `--gpu` + `--quantize` (int8), vs. the default BF16 cache

| Model | Hardware | Prefill tok/s (BF16 → `--quantize`) | Decode tok/s (BF16 → `--quantize`) | Slowdown | Source |
|---|---|---|---|---|---|
| Qwen3-0.6B | RTX 4090, RunPod | 64.11 → 53.92 | 84.00 → 84.52 | **none** — within noise | [`gpu-int8-widen-qwen3-diagnostic.md`](gpu-int8-widen-qwen3-diagnostic.md), 2026-12-27, post-#118 (all 3 fixes) |
| Qwen2.5-0.5B | H100, RunPod | 7.65 → 20.77 | 83.88 → 85.63 | **none** — post-#125/#126, see below | [`gpu-lm-head-qwen2-llama.md`](gpu-lm-head-qwen2-llama.md), 2026-12-27 |
| Llama-3.2-1B | H100, RunPod | 23.16 → 14.81 | 59.23 → 58.95 | **none** — post-#125/#126, see below | [`gpu-lm-head-qwen2-llama.md`](gpu-lm-head-qwen2-llama.md), 2026-12-27 |

**Closed.** `Qwen2.5-0.5B` and `Llama-3.1-8B-Instruct` used to show a
~3-4x decode slowdown here even after issue #121's SIMD `dequantize`
fix (landed, measured, didn't help — see `gpu-wired-forward-pass-
qwen2-llama.md`'s own superseded "Follow-up 3" for that now-closed
investigation). The real cause was never the per-element arithmetic
#121 targeted: `qwen2.rs`'s/`llama.rs`'s `lm_head` was a hand-rolled
CPU loop, never wired to *any* GPU path, that re-decoded the whole
embedding table from scratch every decode step regardless of
`--quantize` — an architectural gap, not an arithmetic one. Issue
#125/PR #126 fixed that directly (routed `lm_head` through
`gpu::Matmul::matmul_wt_cached_bf16_or_f32`, the same dispatcher every
other weight already used), and the `--quantize` penalty disappeared
as a direct consequence: `Qwen2.5-0.5B`'s and `Llama-3.2-1B`'s
`--quantize` decode now matches their own BF16 decode exactly, both on
the same pod. (The table's Llama row is `Llama-3.2-1B`, re-measured
directly under the fix, replacing the older `Llama-3.1-8B-Instruct`
row above, which wasn't.)

## MoE models

| Model | Params (active) | `--gpu`? | Hardware | Decode tok/s | Source |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | 30B (~3B active) | Yes (#65/#77, cache: #84/#96, native BF16: #111/#116) | RTX 4090, ~50GB VRAM, RunPod | 10.15–10.67 (steady state, post-#116) | [`moe-batched-native-bf16-gemm.md`](moe-batched-native-bf16-gemm.md), 2026-12-26 |
| Qwen3-30B-A3B | 30B (~3B active) | Yes (same code) | H100 80GB, RunPod | 8.34 (**lower** than either 4090 run above — not a controlled comparison, see that file's own caveats on token count and VRAM budget) | [`moe-batched-native-bf16-gemm.md`](moe-batched-native-bf16-gemm.md), 2026-12-26 |

No prefill/CPU-baseline column here deliberately: MoE's own
CPU-vs-`--gpu` prefill/decode comparison lives in
`qwen3-moe-qualification.md` and predates the VRAM-cache-eviction and
native-BF16 fixes that produced the decode numbers above — mixing an
old CPU baseline with a new `--gpu` number across several superseding
issues would misstate the current gap rather than report it. See that
file and `gpu-weight-cache.md` for the full chain if the CPU-side
number is needed.

### `--gpu` + `--quantize` (int8) under a constrained VRAM budget: does it reduce expert cache misses?

| Model | Hardware | `--max-vram-pct` | GPU cache hit rate (BF16 → `--quantize`) | Decode tok/s (BF16 → `--quantize`) | Source |
|---|---|---|---|---|---|
| Qwen3-30B-A3B | A100 80GB, RunPod | 50 | 94.6% → 94.8% (no real change) | 10.07 → 8.40 | [`moe-int8-vram-residency-qwen3-30b.md`](moe-int8-vram-residency-qwen3-30b.md), 2026-12-27 |

**No.** #118's own original motivation (half-size int8 weights should
let more MoE experts stay resident under VRAM pressure, cutting
eviction misses relative to BF16) does not hold on real hardware: the
miss *count* is essentially identical between BF16 and `--quantize`
(only the miss *bytes* dropped, in proportion to each tensor's smaller
size — an artifact of representation, not of better residency), and
`--quantize` ends up ~1.2x **slower**, not faster, paying the int8
widening kernel's cost on every miss without getting fewer misses in
return. See that file's own "Why" section: eviction here is driven by
genuinely first-touch expert routing each decode step (8-of-128
experts/layer, 48 layers), not by distinct experts failing to fit —
so a smaller per-entry footprint doesn't help. Don't reach for
`--quantize` as a VRAM-pressure mitigation for MoE models expecting
fewer cache misses.
