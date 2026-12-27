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
| Qwen2.5-0.5B | RTX 4090, RunPod | 47.64 → 18.47 | 8.52 → 2.37 | ~2.6x prefill, ~3.6x decode | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27, post-#118 (all 3 fixes) |
| Llama-3.1-8B-Instruct | RTX 4090, RunPod | 5.14 → 2.82 | 2.42 → 0.83 | ~1.8x prefill, ~2.9x decode | [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md), 2026-12-27, post-#118 (fixes 1-2 only; the gated download failed on the run that had fix 3 built, so this row predates it — expected to land near Qwen2.5-0.5B's own ~3.6x given the identical root cause below, not yet re-confirmed) |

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
old ~3x slowdown**, traced to a different, pre-existing cause: unlike
`qwen3.rs`, these two families' `lm_head` (output projection, tied to
the input embedding) is a hand-rolled CPU dot-product loop that was
never wired to `Matmul`'s GPU cache at all — under `--quantize` it
calls `get_f32_view` on the whole embedding table once per decode
step, paying `QuantizedTensor::dequantize`'s scalar, no-SIMD loop over
the entire table every time (no caching, by design — issue #43). That
loop is squarely [issue #121](https://github.com/antoniofurone/quern/issues/121)'s
scope (SIMD-vectorize `QuantizedTensor::dequantize`), not #118's —
update these two rows once #121 lands and gets re-measured.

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
