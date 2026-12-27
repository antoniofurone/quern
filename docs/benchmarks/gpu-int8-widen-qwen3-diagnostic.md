# Issue #118's real-hardware diagnostic: why `--quantize` stayed slow, three times over

## Question being answered

Issue #118 implemented a real fix (upload the raw int8 bytes, widen to
`f32` on-device, mirroring #111's BF16 path) for the `--quantize`
slowdown `gpu-wired-forward-pass-qwen2-llama.md` measured (~3.3-3.7x
decode on `--gpu --quantize` vs plain `--gpu`). The first real-hardware
re-measurement (RunPod) showed **no improvement at all** — a second
fix (removing a per-element integer division from the widening kernel)
also showed none. Rather than guess at a fourth blind fix, this used
`qwen3.rs`'s existing per-call instrumentation
(`Matmul::gpu_cache_stats()`/`gpu_timing_stats()`, logged in its
"forward_batch breakdown" debug line) against a small dense Qwen3
checkpoint to see directly where the time was actually going.

## How to run this

`cloud/runpod/run_qwen3_dense_int8_profile_qualification.sh
[branch] [hf-repo] [max-tokens]` — defaults to the current branch,
`Qwen/Qwen3-0.6B`, 20 tokens. Runs two full generations (BF16 default,
then `--quantize`) with `RUST_LOG=debug`, parsing both logs with
`cloud/runpod/remote/analyze_breakdown.py` (shared with the
Qwen3-30B-A3B MoE profiler, `qwen3_moe_profile_single_token_decode.sh`).

## Result

### Bug 1: the widening kernel's launch failed outright on real hardware

The first profiling run's log contained:

```
WARN GPU int8 matmul failed for this call; falling back to the GPU f32 path
     error: INT8->F32 conversion kernel launch failed: DriverError(CUDA_ERROR_INVALID_VALUE, "invalid argument")
```

The kernel's 2D launch grid put the row index on `blockIdx.y` (chosen
specifically to avoid a per-element division — see below). CUDA caps
`gridDim.y`/`.z` at 65535 on every compute capability this project
targets; `gridDim.x` goes up to 2^31-1. Any weight with more than
65535 rows — `lm_head`, one row per vocabulary entry, easily
>100,000 — made the launch invalid, silently falling back to the
plain `f32` path (the exact pre-#118 behavior). Fixed by swapping the
axes: rows on `blockIdx.x`, columns on `blockIdx.y`/`threadIdx.x` —
still no per-element division, now with headroom for any realistic
vocabulary size.

### Bug 2: the real dominant cost had nothing to do with the GPU

Even with bug 1 fixed, the per-step breakdown showed:

| | BF16 | `--quantize` |
|---|---|---|
| `embed_ms` (steady-state avg) | 0.002 | **437.130** |

`ModelWeights::get_f32_row`'s `Quantized` branch dequantized the
*whole* tensor (`QuantizedTensor::dequantize`, a scalar, no-SIMD loop)
just to slice one row out of it — an accepted cost when #112 wrote
that branch (there was no narrower path to take at the time). Issue
#118's own `get_int8_quantized` accessor (zero-copy, no decode) made a
narrower path possible: index straight into the raw int8 bytes and the
requested row's own scale, dequantizing only `row_len` elements.
Fixed in `ModelWeights::get_f32_row` directly.

This fix alone doesn't help every architecture, though:
`qwen3.rs`'s embedding lookup already called `tensor_row` (→
`get_f32_row`), which is exactly why fixing `get_f32_row` helped it.
`qwen2.rs`/`llama.rs` never had a `tensor_row` method at all — their
embedding lookup always went through the whole-tensor
`tensor()`/`get_f32_view` path. Added the same `tensor_row` method to
both and routed the per-token embedding lookup through it, same as
`qwen3.rs`.

### Final confirmation: Qwen3-0.6B, all three fixes applied

| Config | prefill tok/s | decode tok/s |
|---|---|---|
| `--gpu` (BF16, default) | 64.11 | 84.00 |
| `--gpu --quantize` | 53.92 | 84.52 |

**No measurable slowdown at all** — `--quantize` decode is, within
noise, identical to BF16 (even very slightly ahead on this run).
`embed_ms` dropped to 0.001ms, matching BF16. GPU weight cache: 3743
hits, 0 misses, 100% hit rate, both configs — confirms the int8 path
is actually running (not silently falling back) and hitting cache on
every call after the cold-start first step.

### Qwen2.5-0.5B / Llama-3.1-8B-Instruct: still slow, different cause

The same three fixes, re-measured on these two families, did **not**
close their gap (still ~3.3-3.6x slower on decode) — because the fix
that mattered most for Qwen3 (routing the embedding lookup through
the narrow row path) only addresses the *input* embedding. These two
families' output head (`lm_head`), unlike `qwen3.rs`'s, is a
hand-rolled CPU dot-product loop over *tied* embeddings
(`qwen2.rs`/`llama.rs`'s `forward`, the final
`(0..vocab).map(|tok| ... last[e] * embed[tok*d+e] ...)` line) rather
than a call through `Matmul::matmul_wt_cached_bf16_or_f32` — it was
never wired to the GPU cache at all, tied or not, BF16 or int8. Under
`--quantize` this calls `get_f32_view` on the whole embedding table,
once per decode step, paying `QuantizedTensor::dequantize`'s scalar
loop over the entire table every time (no caching, by design — see
issue #43) — the dominant cost, and squarely
[issue #121](https://github.com/antoniofurone/quern/issues/121)'s
scope (SIMD-vectorize that loop), not #118's. `qwen3.rs` never has
this problem because its own `lm_head`/tied-embedding projection
already goes through the real GPU matmul path (and is a checkpoint
with its own separate `lm_head.weight` as often as not, see that
file's own module doc comment on when tying does and doesn't apply).

## Bugs found and fixed during this qualification, not just the measurement

- **Pod provisioning failed twice in a row** (`runpodctl pod create
  --wait --wait-for ssh` returning non-zero before `provision.sh`'s own
  `set -e` could print why) — transient RunPod-side flakiness, not a
  script bug: a third, manual attempt (running `provision.sh` directly
  rather than through an orchestrator) succeeded in 7 seconds. No
  orphaned pod was left billing either time (confirmed via `runpodctl
  pod list` before retrying).
- **A manually-reused pod's second script run failed** (`git clone`
  into `/root/quern`, which the first script run on that same pod had
  already created) — not a real bug, just a consequence of driving two
  scripts by hand against one pod instead of letting an orchestrator
  provision a fresh one per script; the pod was torn down immediately
  after regardless.
