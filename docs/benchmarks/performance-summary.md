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
| Qwen2.5-0.5B | RTX 4090, RunPod | 38.28 → 16.67 | 6.71 → 1.88 | ~2.3x prefill, ~3.6x decode | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27, post-#118 |
| Llama-3.1-8B-Instruct | RTX 4090, RunPod | 6.70 → 1.66 | 1.58 → 0.48 | ~4.0x prefill, ~3.3x decode | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27, post-#118 |

`--quantize` is still strictly worse than either `--gpu` alone (BF16)
or CPU `--quantize` alone here, essentially unchanged from the
pre-#118 numbers (3.3-3.7x decode slowdown on Qwen2.5-0.5B) despite
[issue #118](https://github.com/antoniofurone/quern/issues/118)
landing two real fixes on real hardware: uploading the raw int8 bytes
and widening to `f32` on-device (mirroring #111's BF16 path, instead
of caching the already-dequantized full-size `f32` result), and then
removing a 64-bit integer division per element from that widening
kernel. Neither closed the gap — the division fix in particular moved
Qwen2.5-0.5B's decode slowdown from ~3.3x to ~3.6x, i.e. no measurable
improvement, which rules out that division as the dominant cost too.
Next step, before attempting a third fix blind: `qwen3.rs` is the only
architecture that already logs `Matmul::gpu_cache_stats()`/
`gpu_timing_stats()` per call (its own "forward_batch breakdown" debug
line) — `gpu_int8_profile_qwen3_dense.sh` reuses that on a small dense
Qwen3 checkpoint to see directly whether `--quantize` is missing the
GPU cache on (near) every call, or hitting it and paying some other
per-call cost, before adding the same instrumentation to
`qwen2.rs`/`llama.rs`. [Issue #121](https://github.com/antoniofurone/quern/issues/121)
(SIMD the CPU-side decode itself, without caching it — caching would
reopen the RAM cost `--quantize` exists to avoid, same reasoning #43
already established for BF16) remains the separate CPU-only side.
Update this row once the GPU side's real bottleneck is found and
fixed.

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
