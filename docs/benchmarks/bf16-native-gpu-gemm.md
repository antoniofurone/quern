# Issue #111: upload raw BF16 weights to the GPU and run cuBLAS's native BF16 GEMM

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

## Why `cudarc`'s safe `Gemm<half::bf16>` trait couldn't be reused

Direct inspection of `cudarc` 0.19.10's own source
(`cublas/safe/gemm.rs`), not assumed: `impl Gemm<half::bf16> for
CudaBlas`'s `gemm`/`gemm_strided_batched` constrain *every* operand —
weight, activation, and output — to the same type, `half::bf16`. Using
it as-is would force this project's activations and outputs to lose
precision too, not just the weight's own storage — a real regression
beyond today's behavior, where every actual computation stays `f32`
throughout and only the weight's on-disk encoding is lossy.

The raw `cublasGemmEx` FFI (`cudarc::cublas::result::gemm_ex`, same
"bypass the safe wrapper's type constraints via raw FFI" move this
project's own `matmul_wt_batched_cached` already makes for
`cublasSgemmBatched`, issue #101) takes a separate `cudaDataType` tag
per operand instead — confirmed directly in `cublas/result.rs`'s own
signature. Only the weight's own tag (`CUDA_R_16BF`) changes;
activation and output stay `CUDA_R_32F`, and `computeType =
CUBLAS_COMPUTE_32F` keeps accumulation in `f32` regardless — also
confirmed directly in `cudarc`'s source, not assumed: every one of its
`half::f16`/`half::bf16` `Gemm` impls passes that same compute type
through to cuBLAS internally, so this project's new raw-FFI call isn't
asking cuBLAS to do anything the safe wrapper doesn't already trust it
to do correctly, just with a different mix of input/output types than
that wrapper's own type signature allows expressing.

This also avoids needing `cudarc`'s `"f16"` Cargo feature (which gates
`half::bf16`'s own `DeviceRepr` impl, and isn't enabled in this
project's `Cargo.toml`) at all: cuBLAS only cares about the raw device
address and the `cudaDataType` enum tag at this FFI level, not Rust's
own type system, so a plain `u16` buffer (always `DeviceRepr`-eligible,
no feature gate, no new dependency) carries BF16's bit pattern exactly
as well as a `half::bf16` buffer would.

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

## The fix, concretely

- `SafeTensors::get_bf16_bits`/`ModelWeights::get_bf16_bits`: returns a
  tensor's raw BF16 bit pattern (`Cow<[u16]>`, zero-copy in the aligned
  common case), or `None` for a tensor that's F32 on disk. `Cached`
  bypasses its own whole-tensor F32 decode cache entirely (same
  reasoning as #112's `get_f32_row`): this path never produces an
  `f32` decode at all, so there's nothing of that cache's own shape to
  hit or miss.
- `GpuMatmul`: a second cache, `weight_cache_bf16: Mutex<BoundedCache<String,
  Arc<CudaSlice<u16>>>>`, and `matmul_wt_bf16_cached` — same
  caching/eviction contract as `matmul_wt_cached`, just for raw BF16
  uploads and a `cublasGemmEx`-based GEMM instead of `matmul_wt_cached`'s
  `cublasSgemm`.
- `Matmul::matmul_wt_cached_bf16_or_f32`: the one place this decision
  gets made, instead of duplicating it at every call site. `bf16_w` is
  only ever consulted when a GPU is actually active; on the CPU path
  (no `gpu` feature, no device, `use_gpu = false`) it's never called at
  all, since the CPU has no BF16 GEMM to route it to.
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

## Verification

- `cargo build` / `--features gpu`: clean.
- `cargo test --bin quern`: 143/143 (up from 138) — two new
  `cache.rs` tests (`used_bytes_tracks_insertions_and_evictions`,
  `set_budget_bytes_only_takes_effect_on_the_next_insert`) and three
  new `safetensors.rs` tests (`get_bf16_bits_returns_the_raw_bit_pattern_undecoded`,
  `get_bf16_bits_returns_none_for_an_f32_tensor`,
  `model_weights_get_bf16_bits_bypasses_the_ram_cache_entirely`).
- `cargo test --bin quern --features gpu`: 149/149 (up from 141) — the
  five tests above, plus three GPU-only tests (skip gracefully, this
  dev machine has no CUDA device):
  `matmul_wt_bf16_cached_matches_cpu_reference_computed_from_the_same_truncated_weights`
  (the CPU reference here deliberately uses the *already-BF16-truncated*
  weight values widened back to `f32`, not the original full-precision
  ones — this checks that the mixed-precision `gemmEx` call itself is
  correct, not that BF16 storage loses no information, which it does,
  by design, same as every other BF16 tensor this project loads),
  `matmul_wt_bf16_cached_skips_the_closure_entirely_on_a_cache_hit`
  (mirrors #106's own test, for the new path), and
  `f32_and_bf16_weight_caches_share_one_live_vram_budget` (confirms
  the wiring itself — an upload on either cache is visible to the
  other's own budget computation via real `used_bytes()`, not two
  caches that only ever look at their own; real eviction-under-pressure
  needs a model large enough to actually saturate a real device, so
  that's left to a real-hardware run, same as #96/#97's own original
  validation).
- `cargo clippy --all-targets` (both configs): new code introduced two
  warnings not in the established 18-warning baseline (a `chunks_exact`
  lint in the new `get_bf16_bits`, and a `too_many_arguments` lint on
  the new 8-parameter `matmul_wt_cached_bf16_or_f32`) — the first fixed
  directly (`as_chunks::<2>()`, same mechanical rewrite #112 already
  applied to the pre-existing occurrences in `decode_bytes`), the
  second suppressed with `#[allow(clippy::too_many_arguments)]` and an
  explanatory comment (each parameter is its own distinct, meaningful
  piece of this call, not a bag of loosely related values a struct
  would make clearer). Also caught and fixed, mid-implementation, the
  `large_enum_variant` regression on `generate.rs`'s `LoadedModel`
  described above. Baseline restored to the same **18 warnings**,
  confirmed under both configs, not just assumed unchanged.
- `cargo build --release` + the full real-model battery (`--ignored
  --test-threads=1`): 7/7, including
  `moe_single_token_matches_grouped_dispatch_at_batch_size_one` — this
  issue's call-site changes run on every real downloaded checkpoint
  this battery exercises, not just the new GPU-only unit tests.

## Real-hardware verification

Pending — the issue's own text explicitly calls for this (precision,
transfer time, VRAM occupancy at real checkpoint scale), and this kind
of change (a new raw-FFI cuBLAS call path, a new cache, a live shared
budget) is exactly the category this project has consistently verified
on real GPU hardware before closing, not just locally. A RunPod run
against `Qwen3-30B-A3B` would confirm: correctness (generated text
identical to the F32-only path, same prompt/seed), the actual
cache-miss rate this path now avoids decoding for (expected close to
#103's own measured 38%, the complement of its 62% GPU-hit rate), and
whether the per-tensor VRAM reduction measurably changes eviction
pressure against the same scenario #84 first found saturating.
