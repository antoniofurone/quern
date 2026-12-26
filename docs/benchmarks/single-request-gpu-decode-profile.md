# Issue #103: profiling the single-request GPU decode path

Open question this answers: a lone, unbatched decode step on
`Qwen3-30B-A3B` costs ~1 second on real GPU hardware against a
theoretical compute-bound cost of ~73 *microseconds* (see
`moe-single-token-batched-gemm.md`'s own closing section) — a ~13,700x
gap that reducing matmul call count (issue #101) didn't close. Where does
that second actually go? Instrumented (not guessed at a third time,
following #90's own lesson that guessing at this kind of gap is
unreliable) and run on real GPU hardware (RunPod, RTX 4090).

An independent review of the codebase (pasted into this project mid-way
through this issue) named specific suspects before this run happened:
CPU tensor preparation happening before the GPU cache is even checked,
too many small CPU↔GPU round trips, the LRU weight cache's linear
eviction scan, and the embedding table's full-matrix read for a single
row. That review also asked for per-step (not just cumulative) numbers,
broken down by category, with decode/transfer/compute time told apart
rather than all attributed to one guessed cause. The instrumentation
below (`forward_batch breakdown` debug-log line in `src/qwen3.rs`,
`GpuMatmul`/`ModelWeights::Cached` counters in `src/gpu.rs`/
`src/safetensors.rs`) was built specifically to answer all of that in one
run instead of two.

## Result: it's the host-RAM decode cache, not the GPU

**`ram_cache_hits=0` for this entire run.** Not "low" — effectively zero,
from the first forward pass to the last (confirmed directly from the raw
log: every `forward_batch breakdown` line shows `ram_cache_hits:0`). Every
single weight tensor this model touches gets a full BF16→F32 decode, on
every single forward pass, with no reuse whatsoever.

The per-category miss counts make this exact, not approximate — each
category's miss count divided by step count lands on a round number that
matches this model's own architecture precisely:

| category | misses/step | matches |
|---|---|---|
| embedding | 1 | 1 embedding tensor |
| attention | 336 | 7 tensors (ln1, q, k, v, q_norm, k_norm, o) × 48 layers |
| mlp_norm | 1 | 1 pre-MLP/MoE normalization tensor (`ln2_w`) × 48 layers |
| router | 48 | 1 router tensor × 48 layers |
| experts | 1152 | 8 active experts × 3 weights (gate/up/down) × 48 layers |
| lm_head | 2 | final-norm weight + lm_head weight |

That's **1,587 full tensor decodes per single generated token**, zero of
which are ever reused from one token to the next.

*(Correction, caught by an independent review of this document's first
published version: that version's table omitted the `mlp_norm` row —
`ln2_w` runs once per layer, right after the attention block's own
category snapshot ends and before the router/experts category snapshots
begin, a gap the instrumentation's first draft didn't cover. The table
summed to 1,539, 48/step short of the raw log's own cumulative per-step
miss count of 1,587. Fixed in `src/qwen3.rs` by giving `ln2_w` its own
snapshotted category, and reconfirmed on real GPU hardware — see
"Verifying the fix" below — before correcting the numbers here.)*

Where the time goes (steady-state average over the last 16 of 19 decode
steps, first 3 skipped as cold-cache warm-up — see the raw per-step table
in `docs/benchmarks/raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T094456Z.txt`):

```
embed_ms=763.9  attn_ms=2346.5  moe_ms=2292.2  lm_head_ms=646.4   (sum=6049.0ms/step)
ram_decode_ns total: 83,801.9ms over 16 steps = 5,237.6ms/step  (87% of the step)
ram_lock_ns   total:    8,109.8ms over 16 steps =   506.9ms/step  ( 8% of the step)
gpu_upload_ns total:    3,490.0ms over 16 steps =   218.1ms/step  ( 4% of the step)
gpu_gemm_ns   total:      124.0ms over 16 steps =     7.8ms/step  (<1% of the step)
gpu_dtoh_ns   total:      367.6ms over 16 steps =    23.0ms/step  ( 1% of the step)
```

The host-RAM BF16→F32 decode (`decode_ns`) alone accounts for **~87% of a
single decode step's wall time** — dwarfing every GPU-side cost (upload +
GEMM dispatch + copy-back) combined, which together are under 5%. The
GPU's own cuBLAS GEMM dispatch (`gemm_ns`, ~7.8ms/step) and the cumulative
GPU cache's 62.0% hit rate (`hits=16402 misses=10065`, over the whole run)
are both beside the point: the GPU being reasonably well-cached doesn't
matter when the CPU-side decode that feeds it happens unconditionally
anyway.

## Why: the architecture pays the RAM-decode cost even on a GPU cache hit

Confirmed directly in the code, not inferred: `gpu::Matmul::matmul_wt_cached(&self, a: &[f32], key: &str, w: &[f32], ...)`
takes the already-decoded F32 weight slice `w` as a plain argument. The
caller (`Qwen3Model::forward_batch`, e.g. `let q_w = self.tensor(&layer.q_w);`)
must produce that slice — meaning run the full RAM-side decode-or-cache-hit
lookup — *before* this function ever gets a chance to check whether the
GPU already has this exact tensor cached on-device. A GPU cache hit at
that point only skips the *upload*; the RAM-side decode has already run
and its result is simply thrown away. This is exactly the first suspect
the independent review above named (`qwen3.rs`'s tensor fetch happening
before `gpu.rs`'s cache check), confirmed by direct measurement rather
than by reading the code alone.

## Why zero hits specifically on this run — and the honest caveat

`--max-ram-pct 20` (the setting #101's own investigation established as
necessary to avoid an OOM on this checkpoint, see
`moe-single-token-batched-gemm.md`) reserves 20% of *free* RAM for the
decoded-F32 cache. This run's pod happened to have only **62GB of nominal
host RAM** (from RunPod's own provisioning output), a much smaller
allocation than the ~500GB nominal (82–100GB real cgroup limit) pods used
in earlier `Qwen3-30B-A3B` qualification runs (`qwen3-moe-qualification.md`).
20% of a ~55GB free budget is roughly 11GB — nowhere near enough to hold
even one layer's active working set (8 experts × 3 weights × ~hidden_size²
in F32 is already several GB per layer, before 48 layers' worth of
attention/router tensors compete for the same budget), so *every* tensor
is evicted before it can ever be reused.

This means the **0% hit rate is specific to this run's unusually tight
RAM budget, not a universal property of the cache**: the `BoundedCache`
LRU behavior (#96/#97/#98) is working exactly as designed, it's simply
being asked to hold far more than it was given room for. A pod with more
real RAM (or a smaller effective model/budget mismatch) would show a
different, better hit rate. What *is* general, independent of pod RAM
size: the architectural fact above (RAM decode runs unconditionally,
before the GPU cache is even consulted) means even a *perfect* RAM hit
rate wouldn't eliminate GPU-side redundant work if the RAM and GPU caches
ever disagree on what's resident — the two caches act independently today,
each unaware of the other's contents.

## What this changes about the ~13,700x gap

It's resolved, for this specific pod/config: the gap isn't GPU launch
overhead, kernel dispatch, or device copy cost (all three are small
single-digit-ms contributors) — it's ~1,587 single-threaded BF16→F32
tensor decodes per token on the host CPU, repeated in full every single
token because the cache holding them has nowhere near enough room. The
earlier #101 write-up's own guess list ("weight-cache lock/miss behavior,
per-call host↔device bookkeeping... or something not yet profiled") named
the right category (cache miss behavior) without the data to confirm it;
this run supplies that data.

## Verifying the fix

Issue #109 (the per-category accounting gap above) was fixed and
reconfirmed on real GPU hardware — a second RunPod run, same checkpoint
and flags, different pod (a known source of run-to-run variance here, see
"Why zero hits" above — this pod's own absolute numbers, e.g.
`decode_tokens_per_sec=0.25` vs. the original run's `0.17`, differ from the
first run for that reason, not because of this fix, which only adds
bookkeeping and changes no numeric computation):

```
category    gpu_miss      gpu_MB    ram_miss      ram_MB
   embed           0         0.0          16     19914.6
    attn           0         0.0        5376     57989.1
mlp_norm           0         0.0         768         6.3
  router           0         0.0         768       805.3
 experts        7646     48104.5       18432    115964.1
 lm_head           0         0.0          32     19914.7
```

`(16 + 5376 + 768 + 768 + 18432 + 32) / 16 steps = 1,587` — matches the
raw log's own per-step cumulative RAM-miss delta exactly, on this run and
(by the same architecture-derived arithmetic) on the original run too.
Full data: `docs/benchmarks/raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T100445Z.txt`.

## Open follow-up

Two independent, differently-scoped improvements, not one:

1. **Skip the RAM decode entirely on a GPU cache hit.** Restructure the
   hot path so the F32 weight slice is only materialized lazily — e.g.
   `gpu.rs`'s cached-matmul functions take a closure that produces `w`,
   called only if the GPU cache actually misses — instead of being
   computed unconditionally by the caller every time. Directly answers
   the independent review's first-named suspect. Expected payoff scales
   with the GPU cache's own hit rate (62% in this run), not with the RAM
   cache's.
2. **Size `--max-ram-pct`'s effective budget against the model's real
   working set, not just a flat percentage of free RAM**, or accept a
   known-good minimum pod RAM size for a given checkpoint in the
   qualification scripts themselves — this run's 62GB pod was within
   spec for disk space but never checked against this model's actual
   decode-cache needs before starting.

Neither is implemented here — this issue's own scope was measurement, not
a fix.
