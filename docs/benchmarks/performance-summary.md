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
| Qwen2.5-0.5B | 0.5B | Yes (#85) | RTX 4090, RunPod | 19.9 → 31.7 | 4.94 → 5.87 | 1.19x | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27 |
| Llama-3.2-1B | 1B | Yes (#85) | RTX 4090, RunPod | 9.42 → 19.23 | 2.51 → 3.15 | 1.26x | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27 |
| Llama-3.1-8B | 8B | Yes (#85) | RTX 4090, RunPod | 1.68 → 5.81 | 0.81 → 1.40 | 1.73x | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27 — larger-cut addition, not this issue's core scope, no `qualify.py` battery run against it |
| Gemma 1 | up to 7B | **No** — deferred to whenever Gemma 2/3/4 support lands as a new model (1st-gen only, already superseded upstream) | — | — | — | — | #85 (scope decision, no measurement) |
| GPT-2 (`model.rs`) | up to 1.5B (`gpt2-xl`) | **No** — no realistic production use at any size this family ships; kept as an educational/baseline model, not a `--gpu` target | — | — | — | — | #85 (scope decision, no measurement) |

The decode-speedup column within the three newly-wired families
(1.19x → 1.26x → 1.73x, `Qwen2.5-0.5B` → `Llama-3.2-1B` → `Llama-3.1-8B`)
grows with parameter count on the **same pod** — see
`gpu-wired-forward-pass-qwen2-llama.md` for why (fixed per-call
dispatch cost amortizing better as each matmul does more real work).
`Qwen3-0.6B`'s own 4.4x is not part of that same trend line: different
pod, and measured after #84's weight cache rather than the first
(`#77`-era) uncached wiring the other three never went through —
compare only within a row's own CPU/`--gpu` pair, not across rows.

### `--gpu` + `--quantize` (int8), vs. the default BF16 cache

| Model | Hardware | Prefill tok/s (BF16 → `--quantize`) | Decode tok/s (BF16 → `--quantize`) | Slowdown | Source |
|---|---|---|---|---|---|
| Qwen3-0.6B | RTX 4090, RunPod | 64.11 → 53.92 | 84.00 → 84.52 | **none** — within noise | [`gpu-int8-widen-qwen3-diagnostic.md`](gpu-int8-widen-qwen3-diagnostic.md), 2026-12-27, post-#118 (all 3 fixes) |
| Qwen2.5-0.5B | RTX 4090, RunPod | 7.31 → 8.39 | 4.66 → 1.23 | ~3.8x decode (prefill noise, 11 tokens) | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27, post-#118 (all 3 fixes) + post-#121 (SIMD dequantize) |
| Llama-3.1-8B-Instruct | RTX 4090, RunPod | 1.33 → 0.99 | 1.09 → 0.32 | ~1.3x prefill, ~3.4x decode | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27, post-#118 (all 3 fixes) + post-#121 (SIMD dequantize) |

**Split result.** [Issue #118](https://github.com/antoniofurone/quern/issues/118)
landed three real fixes on real hardware: uploading the raw int8 bytes
and widening to `f32` on-device (mirroring #111's BF16 path, instead
of caching the already-dequantized full-size `f32` result); removing a
64-bit integer division per element from that widening kernel (turned
out not to matter either); and fixing two bugs a `qwen3.rs`-specific
diagnostic (`gpu-int8-widen-qwen3-diagnostic.md`) found once
instrumented: a widening-kernel launch that silently failed and fell
back to the old slow path for any weight with >65535 rows
(`lm_head`), and `ModelWeights::get_f32_row` dequantizing a quantized
tensor's *whole* table just to read one row (~437ms/token on its own
for `Qwen3-0.6B`'s embedding lookup, dwarfing everything else).

**`Qwen3-0.6B`'s gap is fully closed** — `--quantize` now matches
BF16 exactly. **`Qwen2.5-0.5B`/`Llama-3.1-8B-Instruct` still show the
old ~3x decode slowdown even after [issue #121](https://github.com/antoniofurone/quern/issues/121)'s
SIMD `dequantize` fix landed** (re-measured 2026-12-27, same pod/
methodology, rows above already reflect it) — a local, controlled
before/after comparison (same binary pair, CPU-only, no RunPod noise,
not written up as a benchmark row per this repo's own convention of
only reporting RunPod/cloud numbers) showed **zero measurable
difference** between the SIMD and scalar `dequantize` on this exact
call site, on both `Qwen2.5-0.5B` and `Qwen3-0.6B`. #121's own premise
(the per-element convert is the bottleneck) doesn't hold here: these
two families' `lm_head` (tied to the input embedding) is a hand-rolled
CPU dot-product loop, never wired to `Matmul`'s GPU cache, that calls
`get_f32_view` on the **whole** embedding table once per decode step
(no caching, by design — issue #43) -- the dominant cost is
re-decoding that whole table from scratch every single token, an
O(vocab×d)-per-token cost by construction, not the O(1)-per-element
arithmetic SIMD speeds up. A constant-factor speedup on the arithmetic
can't close a gap that's structurally "redo full work every token" vs
BF16's "do it once, then cache" -- closing it for real would mean
revisiting the "never cache under `--quantize`" design itself, which
is #43's whole point, not a narrow follow-up.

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
