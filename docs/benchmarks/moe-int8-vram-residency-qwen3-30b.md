# MoE int8 VRAM-residency test: does `--quantize` reduce expert cache misses? (Qwen3-30B-A3B, 2026-12-27)

## The question

[Issue #118](https://github.com/antoniofurone/quern/issues/118)'s own
original motivation (raised while scoping it, before its real-hardware
work found two unrelated dense-model bugs instead -- see
`gpu-int8-widen-qwen3-diagnostic.md`): int8 weights are half the size
of BF16 on the GPU. For a MoE model whose experts don't all fit in
VRAM under `GpuMatmul`'s cache, does that smaller footprint let more
experts stay resident, cutting cache-eviction misses, relative to
BF16? Never measured at MoE scale until now -- this is that test.

## Method

Same pod, same model (`Qwen/Qwen3-30B-A3B`), same `--max-vram-pct 50`
budget, two back-to-back generations (BF16 default, then
`--quantize`), `RUST_LOG=debug` parsed by the shared
`analyze_breakdown.py` (the same `forward_batch breakdown`
instrumentation `qwen3_moe_profile_single_token_decode.sh` already
uses). 60 decode tokens each, deterministic (`--seed 42 --temp 0`).

**Hardware**: A100 80GB PCIe, RunPod Secure Cloud ($2.09/h) -- picked
over the RTX 4090 every other script here defaults to specifically
because RunPod doesn't guarantee that name's actual VRAM (two prior
"RTX 4090" pods came back with ~25GB and ~50GB, see
`moe-batched-native-bf16-gemm.md`), and this test's whole point
depends on a known, stable VRAM amount to size `--max-vram-pct`
against. `--max-vram-pct 50` was chosen to sit between int8's ~30GB
and BF16's ~60GB footprint for this model's weights (quantizing
actually measured 122128 MB → 30623 MB, confirming that estimate), so
BF16 is forced to evict while int8 should mostly fit, if the
hypothesis holds.

See `cloud/runpod/remote/qwen3_moe_int8_vram_residency_check.sh` and
`cloud/runpod/run_qwen3_moe_int8_vram_residency_qualification.sh` for
the exact scripts, and `raw/qwen3-moe-int8-vram-residency-runpod-
Qwen3-30B-A3B-20261227T212000Z*` for the full logs.

## Result: the hypothesis does not hold

| | BF16 | `--quantize` (int8) |
|---|---|---|
| GPU cache hit rate (59 decode steps, cumulative) | 94.6% (77771 hits / 4416 misses) | 94.8% (77885 hits / 4302 misses) |
| Miss bytes (same window) | 13891.5 MB | 6787.0 MB |
| Decode tok/s | 10.07 | 8.40 |
| Prefill tok/s | 5.31 | 3.27 |
| Steady-state miss category (all of it) | `experts`: 3639 misses | `experts`: 3525 misses |

**The miss *count* is essentially unchanged** (4416 → 4302, within
noise of a single 59-step run) despite int8's weights being half the
size. The miss *bytes* dropped roughly in proportion to the smaller
per-tensor payload (as expected -- each miss uploads a smaller
tensor), but that's an artifact of representation size, not of more
experts staying resident. **`--quantize` ended up ~1.2x slower**
(10.07 → 8.40 decode tok/s), not faster -- it pays the int8 widening
kernel's own cost (#118) on every miss without getting fewer misses in
return.

## Why: eviction here isn't capacity-bound the way the hypothesis assumed

The hypothesis implicitly assumed the cache was thrashing because too
many *distinct* experts don't fit at once -- in which case halving
each expert's size should let roughly twice as many stay resident,
cutting misses. The real driver looks different: with 8-of-128 experts
selected per layer per token across 48 layers, a sizeable fraction of
experts touched in any given decode step are **newly routed to** for
that step, regardless of how much of the *previous* step's working set
is still cached. A smaller per-entry footprint only reduces
*capacity*-driven eviction (the item that doesn't fit); it does
nothing for a miss that's a genuinely first-touch access this step,
which is what the near-identical hit rate across both tensor
sizes suggests is actually dominating here.

## What this means for int8 as a GPU VRAM-pressure strategy

It isn't one, at least not for this model/budget pairing. #118's own
three real fixes (uploading raw int8 bytes + on-device widening,
fixing a CUDA grid-dimension bug, fixing a whole-table-dequantize bug)
were worth landing regardless -- they made `--quantize` behave
*correctly* on the GPU path and, for `Qwen3-0.6B`, closed its speed
gap to BF16 entirely (see `gpu-int8-widen-qwen3-diagnostic.md`). But
"smaller cached representation reduces MoE eviction under VRAM
pressure" was always the open, untested half of that issue's
motivation, and this test closes it with a clear no: don't reach for
`--quantize` as a VRAM-pressure mitigation for MoE models expecting
fewer cache misses -- it doesn't deliver that, and costs a bit of
speed instead.
