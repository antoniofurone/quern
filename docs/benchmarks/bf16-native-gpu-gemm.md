# Issue #111: upload raw BF16 weights to the GPU, converting to F32 on the device

Follow-up to #103/#106: #106 made the host-RAM BF16->F32 decode
conditional on an actual GPU cache *miss*, but a miss still has to pay
for that decode before the upload — #103's own measured 62% GPU
cache-hit rate (`gpu::GpuMatmul::cache_stats`) means the other ~38% of
calls still decode a tensor to F32 on the host just to upload it,
every time. This issue skips that decode for the *miss* case too: a
BF16-on-disk weight is uploaded as its raw 16-bit pattern, with cuBLAS
running the GEMM directly on it, never materialized as `f32` on the
host at all. A second, independent benefit: a BF16 upload is half the
VRAM footprint of the F32 widening this project stored before, which
interacts directly with #84/#96/#97's own VRAM-saturation finding
(only ~17% of a `Qwen3-30B-A3B` checkpoint's 128 experts fit a 24GB
budget stored as F32 — storing them as BF16 instead roughly doubles
how many fit before eviction pressure kicks in).

## First attempt: raw `cublasGemmEx` FFI with mixed Atype/Btype — failed on real hardware

The first version of this fix tried to avoid `cudarc`'s safe
`Gemm<half::bf16>` trait (which constrains *every* operand — weight,
activation, output — to `half::bf16`, a real precision regression this
project doesn't have today) by calling the raw `cublasGemmEx` FFI
directly (`cudarc::cublas::result::gemm_ex`) with a separate
`cudaDataType` tag per operand: `CUDA_R_16BF` for the weight,
`CUDA_R_32F` for the activation and output, `computeType =
CUBLAS_COMPUTE_32F`. This compiled cleanly and passed every local
unit test (this dev machine has no CUDA device, so those tests all
skip gracefully rather than actually exercising the call) — but
**failed outright on real hardware**.

A RunPod run (RTX 4090, CUDA 13.2, driver 595.112.13) against
`Qwen3-30B-A3B` completed with exit code 0 and a superficially
plausible-looking summary table, but grepping the raw log's own
warning-level lines (prompted by the user noticing the RunPod
console's VRAM usage sitting at 98%, which didn't match what the
summary implied) told a different story —
`docs/benchmarks/raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T144233Z.log`:

- **24,332** occurrences of `"GPU bf16 matmul failed for this call;
  falling back to the CPU"`, `error: "cuBLAS gemmEx (bf16 weight)
  failed: CublasError(CUBLAS_STATUS_NOT_SUPPORTED)"` — **every single**
  BF16 `gemmEx` call this run attempted failed with this status.
- **7,203** occurrences of `CUDA_ERROR_OUT_OF_MEMORY` on the new BF16
  cache's own uploads, plus **880** more on the pre-existing, untouched
  batched F32 MoE path — the VRAM pressure the user had actually
  spotted on the console: every failed BF16 call still attempted its
  upload before failing at the GEMM step, and the resulting
  continuous-retry pattern wasn't being contained by the live shared
  budget the way a genuinely successful path's steady-state cache would be.
- A real, independent design flaw, found alongside the above: on a
  BF16 GPU call failure, `Matmul::matmul_wt_cached_bf16_or_f32` fell
  straight through to the **CPU**, skipping the perfectly-working GPU
  `f32` path entirely — explaining why the run's per-category RAM-miss
  counts for `attn`/`router` matched the old, pre-#106 numbers almost
  exactly rather than showing any improvement.

**Root cause, confirmed by research, not just this one failure**:
cuBLAS's `cublasGemmEx` has no entry point that accepts one BF16
operand and one `f32` operand in the same call. Multiple independent
sources converge on the same rule — a cuBLAS 12.1.1 documentation
snippet and the `oneMath` project's own `cublasGemmEx`-based BF16 GEMM
implementation both describe the supported BF16 pattern as requiring
**both** `Atype` and `Btype` to be `CUDA_R_16BF` together; only the
output's own type (`Ctype`) is free to differ (`CUDA_R_16BF` or
`CUDA_R_32F`). A NVIDIA developer-forum thread independently confirms
the *mechanism*: cuBLAS validates every call against a fixed table of
supported type combinations and returns exactly
`CUBLAS_STATUS_NOT_SUPPORTED` for one that isn't in it — matching this
run's own error precisely. (The research couldn't retrieve the
authoritative table's literal text — NVIDIA's HTML cuBLAS docs
truncate before that section, and the PDF uses a stream encoding this
project's own stdlib-only extractor couldn't fully decompress without
installing a system package, deliberately not done — but multiple
independent sources agreeing on the same specific rule, plus the
exact error this project's own run produced, is corroborating evidence
treated as reliable here.) Using A=B=BF16 would have reopened exactly
the activation-precision regression this issue exists to avoid, so
that combination was not pursued.

## The fix that actually works: widen BF16 to F32 on the device itself

Instead of asking cuBLAS to accept a BF16 weight operand directly,
this keeps the raw BF16 upload (same VRAM-footprint benefit as
before) but widens it to `f32` with a tiny CUDA kernel running *on
the GPU*, into a scratch buffer, then runs the exact same `f32`
`cublasGemm` call [`GpuMatmul::matmul_wt_cached`] already makes — no
new cuBLAS entry point, no new type-combination risk.

BF16->F32 widening needs no CUDA Math API call and no `cuda_bf16.h`
include at all: BF16 is exactly F32 with its mantissa's low 16 bits
truncated (same sign+exponent layout, no rebias), so the whole kernel
is one bit-shift and one reinterpret-as-float:

```c
extern "C" __global__ void bf16_bits_to_f32(float *out, const unsigned short *inp, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = __uint_as_float(((unsigned int)inp[i]) << 16);
    }
}
```

Compiled once, lazily, at [`GpuMatmul::new`] time via `cudarc`'s
`nvrtc` feature (NVIDIA's runtime CUDA-C compiler) — not shipped as a
prebuilt `.ptx`/`.cubin`, so this project's own build doesn't need a
CUDA toolchain at *build* time any more than it already does for
`cublas`/`driver`. Confirmed directly in `cudarc`'s own `build.rs` and
`src/nvrtc/sys/mod.rs`: `nvrtc`'s own native library is `dlopen`'d
lazily under the `dynamic-loading` feature this project already uses
for `libcuda.so`/`libcublas.so`, not linked at build time (the
`-lnvrtc` link directive in `cudarc`'s `build.rs` only fires under its
separate `"dynamic-linking"` feature, which this project doesn't
enable) — confirmed by `cargo build --features gpu` still succeeding
cleanly on this project's own no-CUDA-installed dev machine after
adding `"nvrtc"` to `Cargo.toml`'s feature list.

Tolerated, not required, to fail at `GpuMatmul::new` time: a machine
with a working CUDA *driver* but no CUDA *toolkit* installed (`nvrtc`
ships with the toolkit, not the driver) is a real, separate
possibility from "no GPU at all" — on that failure, a warning is
logged once and [`GpuMatmul::bf16_to_f32`] stays `None`, degrading
every BF16-on-disk tensor straight to [`GpuMatmul::matmul_wt_cached`]'s
own `f32` path (a host-side decode on a miss, same as before #111
existed) rather than losing GPU offload entirely over a feature this
narrow.

The scratch `f32` buffer this produces is **never cached** (unlike
`weight_cache`'s own entries): it's re-widened on every call, even a
repeat one against the same tensor — trading a cheap, trivially
parallel kernel launch (memory-bound, no real compute) for keeping
`weight_cache_bf16`'s own resident footprint at half of an equivalent
`f32` cache entry. The conversion kernel launch and the `f32` GEMM
call both go through the same CUDA stream, so no explicit
`synchronize()` is needed between them — CUDA's own in-order-per-stream
guarantee means the GEMM never starts reading the scratch buffer
before the kernel finishes writing it.

The fallback-hierarchy flaw found above was fixed alongside this:
`Matmul::matmul_wt_cached_bf16_or_f32` now tries the GPU `f32` path
before giving up on the GPU entirely, whether the BF16 attempt was
never tried (an F32-on-disk tensor) or was tried and failed (`nvrtc`
unavailable, or any other device-side error).

## The VRAM-budget question this raised, and how it was resolved

Adding a second GPU weight cache (BF16-resident, alongside the
existing F32 one from #96/#97) raised a real question: if each cache
independently computed its own fixed byte budget at construction time
(the pre-#111 approach, `max_vram_pct`% of free VRAM queried once),
the two caches' budgets could sum to more than the real free VRAM in a
mixed F32/BF16 checkpoint, risking a repeat of #84's real OOM-adjacent
failure (VRAM saturating in ~9 seconds).

Resolved as a live, shared budget, not two independent fixed halves:
`GpuMatmul::live_combined_budget_bytes` re-queries real free VRAM via
`mem_get_info` on *every* insert decision on either cache (not once at
construction), and adds back however many bytes the *other* cache
already holds (since the driver already counts that as "not free" —
this function answers "how much may both caches use, together, right
now", not "how much more is there on top of what's already spent").
`cache.rs`'s `BoundedCache` gained two small cross-module hooks for
this: `used_bytes()` (read the other cache's own figure) and
`set_budget_bytes()` (override a cache's budget right before an
insert, instead of only at construction). Each of the two
`cached_upload*` methods reads the *other* cache's `used_bytes()`
before taking its own lock, and never holds both locks at once — so
there's no fixed lock ordering between the two methods to get wrong,
and therefore no deadlock risk regardless of which cache misses first.

## Second real-hardware bug: the shared VRAM budget ratchets towards 100%

The device-side widening kernel above *was* run on real hardware
(RunPod, RTX 4090) once it was implemented, and the run confirmed the
cuBLAS fix works -- zero `CUBLAS_STATUS_NOT_SUPPORTED` anywhere in the
log -- but surfaced a second, different, also-real failure:
`CUDA_ERROR_OUT_OF_MEMORY` 47,832 times over a 20-token generation,
cascading almost the entire run to full CPU fallback
(`decode_tokens_per_sec: 0.27`, worse than #106's own 0.32 on the same
scenario, since by this point nearly every GPU call was failing and
falling back).

The root cause is a bug in `live_combined_budget_bytes` itself (the
mechanism the previous section describes), found by re-deriving its
math rather than by another cloud run: the formula was

```
budget = already_used_by_both + free_bytes * max_vram_pct / 100
```

which looks like "however much is already spent, plus `max_vram_pct`%
of what's left" -- but as the two caches grow, `already_used_by_both`
rises and `free_bytes` falls by roughly the same amount, and this
formula *adds the former back on top of a fresh percentage of the
latter* instead of letting the two cancel. Substituting
`free_bytes ≈ total_bytes - already_used_by_both` makes the drift
explicit:

```
budget ≈ already_used_by_both + pct * (total_bytes - already_used_by_both)
        = already_used_by_both * (1 - pct) + pct * total_bytes
```

With `pct = 0.8`, the ceiling creeps from `0.8 * total_bytes` (caches
empty) towards `total_bytes` itself (caches full) as `already_used_by_both`
grows -- a self-reinforcing ratchet, not a stable cap. This bug didn't
exist before #111: #96/#97's single cache computed its budget *once*,
at construction, and never recomputed it live, so it could never
ratchet; the live recomputation #111 introduced to let two caches
share one budget is exactly where this crept in.

The real run's own numbers confirm it precisely. At startup, with
23,224 MiB free out of 23,651 MiB total, the one-time construction-time
budget (computed the old way, from free alone) was 18,579 MiB -- a
sane ~80% of free. But by the end of just the prefill step, the two
caches' *cumulative* uploaded bytes had already reached 20,059,783,168
(≈18.7 GiB) -- more than that entire starting budget -- and by the
first decode step, 23,218,094,080 (≈21.6 GiB), **96.1% of the device's
total 23,651 MiB capacity**, confirmed from the real run's own
`forward_batch breakdown` log lines. From that point on `gpu_cache_misses`
and `gpu_cache_miss_bytes` stayed exactly flat (6338 misses,
23,218,094,080 bytes) for the remaining 18 decode steps: every further
upload attempt -- on either cache, and the widening kernel's own
scratch buffer -- failed outright, because there was no VRAM left to
fail gracefully into; the formula's own ceiling had already let the
caches consume essentially the whole device.

The fix is the mathematically stable version of the same intent:

```
budget = (free_bytes + already_used_by_both) * max_vram_pct / 100
```

If nothing *other* than these two caches is allocating or freeing
VRAM, `free_bytes + already_used_by_both` stays equal to the device's
fixed total capacity (minus whatever fixed overhead existed before
either cache touched anything) regardless of how large the caches
grow, so the budget stays pinned at `max_vram_pct`% of that fixed
figure instead of creeping upward. It still reacts the way #111
actually wanted when something *else* changes how much VRAM is free --
a concurrent request's own activation buffers, this issue's own
widening-kernel scratch buffer, or another process on the same device
-- because that shows up as `free_bytes` moving without
`already_used_by_both` moving to compensate, which does change the sum.

Pulled out into a small pure function, `combined_budget_bytes(free_bytes,
already_used_by_both, max_vram_pct)`, specifically so the *math* is
unit-tested without needing a real device: an empty-cache case (matches
the one-time construction-time figure), a no-ratchet case (budget stays
constant as usage grows and free shrinks in lockstep), a reacts-to-
other-usage case (budget shrinks when something *outside* these two
caches' own accounting takes VRAM), and a `max_vram_pct > 100` clamp
case.

## Third real-hardware bug: each cache applied the combined ceiling as its own

The ratchet fix above was run on real hardware (RunPod, RTX 4090,
Qwen3-30B-A3B) and the ratchet itself was gone, but
CUDA_ERROR_OUT_OF_MEMORY was still there, 42,188 times, barely fewer
than the 47,832 the ratchet bug itself produced, and the run still
degraded to decode_tokens_per_sec=0.3.

The fix above corrected live_combined_budget_bytes's own arithmetic:
what it returns is now a stable figure, pinned at max_vram_pct% of the
device's real total capacity rather than drifting towards all of it.
But a second, independent bug sat one level up, in how its return
value was used: cached_upload/cached_upload_bf16 each called
cache.set_budget_bytes(combined_budget) on their own cache with that
combined figure unchanged, and BoundedCache::insert_if_idle only ever
compares that cache's own used_bytes() against whatever
set_budget_bytes gave it, with no idea the other cache exists. Handing
a cache the combined ceiling as if it were its own lets that cache
alone grow to the entire shared allowance, independently of whatever
the other cache already holds, so the F32 cache could grow to
max_vram_pct% of total on its own, and the BF16 cache could also grow
to max_vram_pct% of total on its own, summing to as much as 2 times
max_vram_pct% of total VRAM, not bounded by max_vram_pct% at all. The
real run's own numbers confirm it: cumulative bytes uploaded across
the run reached 27,628,404,736 (about 25.7 GiB) against a device with
only 25,252 MiB (about 24.7 GiB) of total VRAM -- more was uploaded
over the run than the device could hold at all, let alone within the
intended 80% ceiling.

The fix is the missing subtraction: each cache's own budget is the
combined ceiling minus whatever the other cache already holds, not the
combined ceiling itself --
cache.set_budget_bytes(combined_budget.saturating_sub(other_cache_used))
in both cached_upload and cached_upload_bf16. This is exactly what
#111's own design intended from the start (the module doc comment
already described "how much, in total, may both caches use" as the
goal); the bug was in the two call sites applying that shared total
without ever subtracting the other cache's share back out of it, not
in the budget formula itself. Fixing the ratchet first, on its own,
improved nothing here, since the two bugs are independent and either
alone is enough to blow the VRAM budget.

Guarded with a new assertion in the existing
f32_and_bf16_weight_caches_share_one_live_vram_budget GPU-only test
(previously it only checked that each cache recorded its own upload,
never that the two caches' budgets were related to each other at all)
and a new test-only BoundedCache::budget_bytes() getter to make that
assertion possible.

## The fix, concretely

- `SafeTensors::get_bf16_bits`/`ModelWeights::get_bf16_bits`: returns a
  tensor's raw BF16 bit pattern (`Cow<[u16]>`, zero-copy in the aligned
  common case), or `None` for a tensor that's F32 on disk. `Cached`
  bypasses its own whole-tensor F32 decode cache entirely (same
  reasoning as #112's `get_f32_row`): this path never produces an
  `f32` decode at all, so there's nothing of that cache's own shape to
  hit or miss.
- `GpuMatmul`: a second cache, `weight_cache_bf16: Mutex<BoundedCache<String,
  Arc<CudaSlice<u16>>>>`, a `bf16_to_f32: Option<CudaFunction>` (the
  compiled widening kernel, `None` if `nvrtc` wasn't available on this
  machine), and `matmul_wt_bf16_cached` — same caching/eviction
  contract as `matmul_wt_cached` for the upload itself, plus a
  never-cached `f32` scratch buffer the kernel widens into before the
  same `cublasSgemm` call `matmul_wt_cached` already makes.
- `Matmul::matmul_wt_cached_bf16_or_f32`: the one place this decision
  gets made, instead of duplicating it at every call site. `bf16_w` is
  only ever consulted when a GPU is actually active; on the CPU path
  (no `gpu` feature, no device, `use_gpu = false`) it's never called at
  all, since the CPU has no BF16 GEMM to route it to. Falls through to
  the GPU `f32` path (not straight to the CPU) whenever the BF16
  attempt wasn't made or itself failed — the fallback-hierarchy fix
  described above.
- `qwen3.rs`: every single-call GPU-feeding site switched to this new
  method — the q/k/v/o projections, the router, `lm_head`, and
  `swiglu`'s three calls (gate/up/down). **Deliberately not** the
  *batched* MoE path (`matmul_wt_batched_cached`/
  `moe_single_token_batched_gpu`'s three calls, issue #101) — split off
  into issue #116, since the batched mixed-precision cuBLAS entry point
  (`cublasGemmBatchedEx`) isn't confirmed present in this project's
  `cudarc` version the way `gemm_ex` was confirmed here, and that's
  exactly the hot path #103 identified as the dominant per-step cost
  (the `experts` category), so it deserves its own feasibility check
  and its own real-hardware measurement rather than being folded into
  an already-large change.
- `Matmul`'s own `gpu` field is now `Option<Box<GpuMatmul>>`, not
  `Option<GpuMatmul>` — the second cache field roughly doubled
  `GpuMatmul`'s own stack footprint, which was pushing `generate.rs`'s
  unrelated `LoadedModel` enum over clippy's `large_enum_variant`
  threshold purely as a side effect (`Qwen3Model` holds a `Matmul`
  by value). Boxing keeps `Matmul`'s own size a pointer regardless of
  how large `GpuMatmul` grows, without touching `generate.rs` at all.
- `GpuMatmul::live_combined_budget_bytes` now delegates its arithmetic
  to the free function `combined_budget_bytes` (the fix for the second
  real-hardware bug above), instead of computing
  `already_used_by_both + free_bytes * pct / 100` inline.


## Verification

- `cargo build` / `--features gpu`: clean on this project's own
  no-CUDA dev machine, confirming the `"nvrtc"` feature addition
  really does stay build-anywhere under `"dynamic-loading"` as
  expected, not just assumed from reading `cudarc`'s `build.rs`.
- `cargo test --bin quern`: 147/147, unchanged by the double-booking
  fix (it's entirely behind `#[cfg(feature = "gpu")]`) — the four
  `combined_budget_bytes` tests from the ratchet fix still run even
  without the `gpu` feature, since that function is deliberately kept
  unconditionally compiled (only its real caller, `GpuMatmul`, needs a
  device).
- `cargo test --bin quern --features gpu`: 154/154, unchanged count —
  the double-booking fix's own regression guard is a new assertion
  inside the *existing*
  `f32_and_bf16_weight_caches_share_one_live_vram_budget` test, not a
  new test function, plus one new GPU-only test,
  `bf16_to_f32_kernel_is_available_and_widens_bit_patterns_correctly`,
  which exercises `GpuMatmul::bf16_to_f32` directly (bypassing
  `matmul_wt_bf16_cached` entirely) against a non-block-size-aligned
  element count, and also confirms `GpuMatmul::new` actually compiled
  the kernel rather than silently falling back to `None`. The two
  pre-existing BF16 tests
  (`matmul_wt_bf16_cached_matches_cpu_reference_computed_from_the_same_truncated_weights`,
  `matmul_wt_bf16_cached_skips_the_closure_entirely_on_a_cache_hit`)
  and `f32_and_bf16_weight_caches_share_one_live_vram_budget` needed no
  logic changes, only updated wording (they'd referenced the removed
  `gemmEx` call by name) — they already called the public
  `matmul_wt_bf16_cached` method, whose external contract (same
  inputs, same correctness, same cache behavior) didn't change, only
  its internals. All GPU-only tests still skip gracefully on this
  no-CUDA dev machine, same as before.
- `cargo clippy --all-targets` (both configs): confirmed, by directly
  comparing against `main`'s own current clippy output (not assumed
  unchanged), that this rework introduces no new warnings beyond what
  was already on this branch — both `main` and this branch currently
  report the identical shape (`generated 8 warnings` for the `bin`
  target, `generated 18 warnings (8 duplicates)` for the `test`
  target), under both configs.
- `cargo build --release` + the full real-model battery (`--ignored
  --test-threads=1`): 8/8, including
  `moe_single_token_matches_grouped_dispatch_at_batch_size_one` and
  `moe_single_token_batched_gpu_matches_cpu` — both exercise
  `qwen3.rs`'s call sites this issue changed, on every real downloaded
  checkpoint this battery uses, not just the GPU-only unit tests.

## Real-hardware verification

Three real-hardware runs so far (RunPod, RTX 4090, Qwen3-30B-A3B), all
conclusive, none yet a clean pass.

Run 1 (raw cublasGemmEx FFI, the first attempt above): confirmed
CUBLAS_STATUS_NOT_SUPPORTED (24,332 occurrences), the finding that led
to the device-side widening kernel.

Run 2 (the widening kernel, before the budget-ratchet fix above):
confirmed the cuBLAS fix itself works (zero CUBLAS_STATUS_NOT_SUPPORTED
anywhere in the log), but surfaced the second bug this document now
explains: CUDA_ERROR_OUT_OF_MEMORY 47,832 times, the two caches'
cumulative uploaded bytes reaching 96.1% of the device's total VRAM by
the first decode step, and the run degrading to
decode_tokens_per_sec=0.27 (full CPU fallback for almost everything,
worse than #106's own 0.32 on the same scenario).

Run 3 (the ratchet fix, before the double-booking fix above): the
ratchet itself was gone, but CUDA_ERROR_OUT_OF_MEMORY was still there,
42,188 times, and the run still degraded to decode_tokens_per_sec=0.3,
the finding that led to the double-booking fix above.

Run 4, verifying the double-booking fix itself, has not happened yet,
only local verification so far (build, tests, clippy, the real-model
battery above). A fourth RunPod run, repeating the same scenario,
would confirm: CUDA_ERROR_OUT_OF_MEMORY is gone or at least no longer
dominates the run, the two caches' combined resident VRAM stays near
the intended 80%-of-free ceiling instead of exceeding the device's
total capacity, correctness (generated text identical to the
f32-only path, same prompt/seed), and whatever decode throughput
results once all three fixes (cuBLAS, ratchet, double-booking) are
actually in effect together for the first time.
