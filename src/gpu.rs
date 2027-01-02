//! Real GPU offload for the matmul hot path (issue #61), behind the
//! optional `gpu` Cargo feature (`cudarc`, CUDA/cuBLAS only -- no AMD/Apple
//! support, see the issue's own scope discussion for why cuBLAS was picked
//! over a from-scratch kernel or a tensor-abstraction crate like candle).
//! `cudarc`'s `dynamic-loading` feature means `libcuda.so`/`libcublas.so`
//! are loaded via `dlopen` at *runtime*, not linked at *build* time -- no
//! CUDA toolkit or NVIDIA driver needs to be installed just to build this.
//! `cudarc`'s own build script still needs to know, at *build* time, which
//! CUDA major.minor symbol set to target (see `Cargo.toml`'s `cuda-12000`
//! feature and its comment -- this was discovered the hard way: an earlier
//! version of this feature list, with no version feature at all, failed
//! to build at all, even on this no-CUDA machine, with a clear panic from
//! `cudarc`'s build.rs naming the missing feature). With that fixed, the
//! `gpu` feature does compile cleanly here, confirmed by `cargo build
//! --features gpu` on exactly this no-CUDA-installed machine. What was
//! **not** possible to verify here, for the same reason: that
//! [`GpuMatmul::matmul_wt`] actually produces
//! correct numbers, or that it's faster than `ops::matmul_wt` once the
//! per-call host<->device transfer cost is included -- both need a real
//! GPU to find out. [`matmul_wt_matches_cpu_on_random_input`] exists for
//! exactly that: it's compiled in by `cargo test --features gpu` but will
//! only ever *run* -- and so only ever actually confirm correctness -- on
//! a machine where [`available`] returns `true`.
//!
//! [`Matmul`] (issue #77) is the actual wiring: a per-model dispatcher that
//! calls [`GpuMatmul::matmul_wt`] when `--gpu` was requested and a device
//! is actually usable, falling back to `ops::matmul_wt` otherwise --
//! `qwen3.rs` is the only family that holds one so far (both its dense
//! and MoE paths), `gemma.rs`/`qwen2.rs`/`llama.rs`/`model.rs` still call
//! `ops::matmul`/`matmul_wt` directly. Opt-in (`--gpu`, default off), not
//! automatic just because `available()` is true: the per-call
//! host<->device transfer cost is a real tradeoff, not a strict win, and
//! this project's own no-GPU dev machine can't measure which way it goes
//! for any given model/sequence length -- see
//! `docs/benchmarks/gpu-wired-forward-pass.md` for where that measurement
//! is tracked once rented hardware is used for it.
//!
//! [`GpuMatmul::matmul_wt_cached`] (issue #84) is a second entry point for
//! callers that can name their weight tensor: unlike `matmul_wt`, which
//! re-uploads `w` to the device on *every* call even though a model's
//! weights never change between calls, this one uploads a given tensor
//! once per [`GpuMatmul`] (keyed by the caller-supplied name, not by `w`'s
//! host pointer -- `qwen3.rs`'s own `tensor()` can return a freshly
//! allocated `Vec<f32>` with a different address each call when the RAM
//! budget forces decode-on-demand, even though the bytes are identical
//! every time) and keeps it resident on the device for every later call
//! with that same name. This helps the MoE path most (the same expert's
//! weights are routinely re-selected across consecutive decode steps) but
//! is not MoE-specific -- any repeated call with the same name benefits,
//! which is why the dense path's own projections are switched to it too.
//!
//! Issue #84's first version of this cache was unconditional: nothing
//! ever evicted an entry, so a long-running server would eventually have
//! every distinct tensor name it's been asked for resident on the device
//! at once. Confirmed on real hardware (`docs/benchmarks/gpu-weight-cache.md`)
//! to be a real, not just hypothetical, problem: `Qwen3-30B-A3B`'s ~57GB
//! of bf16 weights against an RTX 4090's 24GB saturated the device's
//! VRAM in roughly 9 seconds (a handful of MoE prefill tokens' routing
//! decisions already touch most of the model's 6,144 distinct per-layer
//! experts), after which every further upload failed with
//! `CUDA_ERROR_OUT_OF_MEMORY` -- handled gracefully by the existing
//! per-call fallback to the CPU, but at a real throughput cost from then
//! on. [`GpuMatmul::weight_cache`] (issue #96) is the fix: a
//! [`crate::weights::cache::BoundedCache`] sized to a fraction of the device's
//! *free* VRAM at construction time (via `cudarc`'s `mem_get_info`, see
//! [`GpuMatmul::new`]), evicting the least-recently-used tensor first
//! once a new upload would exceed that budget -- dropping the evicted
//! entry's `Arc<CudaSlice<f32>>` frees the real device memory, with no
//! extra code needed for that part, since it falls out of `CudaSlice`'s
//! own `Drop` impl.
//!
//! [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] (issue #101,
//! originally `f32`-only, extended by #116 to also pick #111's own BF16
//! path per batch index) targets a different cost than any of the
//! above: #99 groups tokens that share a
//! selected MoE expert *within one `forward_batch` call*, but a single
//! request's own decode step (`total_tn == 1`, nothing else to group
//! against) still has to run its own `num_experts_per_tok` selected
//! experts' SwiGLU as separate sequential matmul calls, each paying its
//! own cuBLAS kernel-launch/dispatch overhead for a small amount of real
//! compute. This batches those into one cuBLAS call per projection via
//! `cublasSgemmBatched` -- the *pointer-array* batched GEMM, not
//! `cublasSgemmStridedBatched` (already safely wrapped by `cudarc` as
//! [`Gemm::gemm_strided_batched`]): the strided variant needs every
//! batch index's operand at a fixed byte stride inside *one* contiguous
//! device buffer, which [`GpuMatmul::weight_cache`]'s entries don't
//! have (each expert's weight is its own independent upload, with no
//! guaranteed adjacency to its neighbors) -- recreating that contiguity
//! would mean either re-uploading experts every call (defeating #96/#97's
//! whole point) or a separate device-side gather step before every
//! batched call. `cublasSgemmBatched` takes an array of independent
//! device *pointers* instead (one per batch index, each free to live
//! anywhere), which is exactly the shape the existing weight cache
//! already produces -- no restructuring needed. Not wrapped by `cudarc`
//! at all (only the strided variant is) -- called via its raw
//! `cudarc::cublas::sys::cublasSgemmBatched` binding instead, same
//! `unsafe`-with-a-safety-comment posture `matmul_wt`/`matmul_wt_cached`
//! already use for their own single-call `gemm`.
//!
//! [`GpuMatmul::matmul_wt_int8_cached`]/[`GpuMatmul::upload_and_widen_int8`]
//! (issue #118) apply #111/#116's exact same pattern to the *other*
//! smaller-than-`f32` representation this project already has on disk:
//! `ModelWeights::quantize`'s per-row int8 (`--quantize`). Before this,
//! a quantized tensor's only GPU path was [`GpuMatmul::cached_upload`]'s
//! plain `f32` cache -- caching the *already host-dequantized* result,
//! exactly as large as caching the unquantized weight would be, fed by
//! a full `QuantizedTensor::dequantize` scalar loop this project's own
//! real-hardware measurement found running on every single call, not
//! just a cache miss (`docs/benchmarks/gpu-wired-forward-pass-qwen2-llama.md`'s
//! "Quantize vs BF16" finding: `--gpu --quantize` 3.3-3.7x **slower**
//! than `--gpu`'s default BF16 cache, worse than either representation's
//! own path alone). The fix mirrors BF16's exactly: cache the raw int8
//! bytes and per-row scales as-is (a quarter of `f32`'s bytes, half of
//! BF16's), widen with a tiny device-side kernel (`f32 = i8_value *
//! row_scale`, not a bit-shift), then run the same already-working `f32`
//! `cublasGemm`/`cublasSgemmBatched`.
//!
//! [`GpuMatmul::matmul_wt_bf16_cached`] (issue #111) targets a different
//! cost than any of the above: on a *miss* against [`GpuMatmul::weight_cache`]
//! (not #106's own target, a *hit*), the pre-#111 path still had to widen
//! a BF16-on-disk tensor to `f32` on the host (`SafeTensors::get_f32_view`)
//! before uploading it -- real CPU decode time, confirmed in
//! `docs/benchmarks/single-request-gpu-decode-profile.md`. The first
//! version of this fix tried to avoid that decode by uploading the raw
//! BF16 bit pattern as-is and asking cuBLAS's raw `cublasGemmEx` FFI to
//! run the GEMM directly against a BF16 weight operand alongside `f32`
//! activation/output operands (an asymmetric `Atype`/`Btype` combination).
//! **That failed on real hardware** (`docs/benchmarks/raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T144233Z.log`,
//! 24,332 occurrences of `CUBLAS_STATUS_NOT_SUPPORTED`) -- confirmed
//! afterwards, from NVIDIA's own cuBLAS documentation and a real-world
//! `cublasGemmEx` implementation (the `oneMath` project's own BF16 GEMM
//! support), that cuBLAS's supported BF16 combinations always require
//! **both** `Atype` and `Btype` to be `CUDA_R_16BF` together; only the
//! output's own type is free to differ. There is no cuBLAS entry point
//! this project found that accepts one BF16 operand and one `f32`
//! operand in the same GEMM call.
//!
//! The fix that actually works: still upload the raw BF16 bits as-is
//! (keeping the VRAM-footprint benefit -- half the bytes of the
//! equivalent `f32` upload, directly easing the eviction pressure
//! [`GpuMatmul::weight_cache`]'s own doc comment above describes), but
//! widen them to `f32` with a tiny CUDA kernel running *on the device*
//! instead of on the host, then run the ordinary, already-working `f32`
//! `cublasGemm` against that widened buffer -- the exact same GEMM call
//! [`GpuMatmul::matmul_wt_cached`] already makes, just fed a
//! device-side-converted weight instead of a cache-resident one.
//! BF16->F32 widening is a pure bit-shift (`f32_bits = u32(bf16_bits) <<
//! 16`, since BF16 is exactly F32's sign+exponent with a truncated
//! mantissa -- no exponent rebias, no special-case handling, unlike
//! FP16<->F32 conversion), so the kernel needs no `cuda_bf16.h` include
//! and no CUDA Math API call, just one shift and one reinterpret-as-float
//! (`__uint_as_float`, a CUDA built-in, not a library call) per element.
//! Compiled once, at [`GpuMatmul::new`] time, via `cudarc`'s `nvrtc`
//! feature (NVIDIA's runtime CUDA-C compiler) rather than shipped as a
//! prebuilt `.ptx`/`.cubin` file, so this project doesn't need a CUDA
//! toolchain at *this* project's own build time, only (like every other
//! GPU feature here) at whatever machine actually runs it with a real
//! device -- confirmed directly in `cudarc`'s own `build.rs` and
//! `src/nvrtc/sys/mod.rs` that `nvrtc`'s own native library is `dlopen`'d
//! lazily under the `dynamic-loading` feature this project already uses
//! for `libcuda.so`/`libcublas.so`, not linked at build time, so adding
//! it doesn't reopen the no-CUDA-build-machine property described above.
//! `nvrtc`'s own compile/load/lookup is tolerated, not required, to fail
//! at startup: a machine with a working CUDA *driver* but no CUDA
//! *toolkit* installed (nvrtc ships with the toolkit, not the driver) is
//! a real, separate possibility from "no GPU at all" -- on that failure,
//! [`GpuMatmul::new`] logs a warning and leaves
//! [`GpuMatmul::bf16_to_f32`] `None`, which degrades a BF16-on-disk
//! tensor straight to [`GpuMatmul::matmul_wt_cached`]'s own `f32` path
//! (a host-side decode on a miss, same as before #111 existed) rather
//! than losing GPU offload entirely over a feature this narrow.
//!
//! Issue #116 extends #111's BF16 path to the *batched* MoE expert
//! matmul (`matmul_wt_batched_cached_bf16_or_f32`), the hot path
//! issue #103 measured as the dominant per-step cost. A naive extension
//! would reach for `cublasGemmBatchedEx` (confirmed present, by reading
//! `cudarc`'s own bindings, in the exact version this project pins --
//! unlike #111's single-call `cublasGemmEx`, never actually tried
//! against real BF16/f32 mixed operands here, since the simpler option
//! below avoids needing to find out whether it has the same
//! both-operands-must-match restriction): instead,
//! [`GpuMatmul::upload_and_widen_bf16`] reuses #111's own device-side
//! widening kernel per batch index that's BF16 on disk, producing an
//! ordinary `f32` scratch buffer, then hands every index's resulting
//! buffer -- cached-`f32`, cached-then-widened-BF16, both end up as the
//! same `Arc<CudaSlice<f32>>` shape -- to the *same*
//! `cublasSgemmBatched` call #101 already made and #116 doesn't touch.
//! No new cuBLAS entry point, no new FFI surface to get wrong a fourth
//! time the way #111's own fix chain found three real bugs in a row --
//! every risk this adds is confined to the widening kernel launch
//! itself, already hardware-verified by #111's own single-call path.
//!
//! Issue #153 (part 1 of N -- RoPE and RMSNorm are left on the CPU for
//! now, each its own separately verifiable follow-up) ports
//! [`ops::causal_gqa_attention`](crate::ops::causal_gqa_attention) itself
//! to the GPU. Unlike every GEMM above, attention isn't one cuBLAS call
//! (causal masking and softmax sit between two matmul-shaped ops), so
//! this needs a genuine custom kernel -- [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`]
//! below, `nvrtc`-compiled once in [`GpuMatmul::new`] exactly like
//! [`BF16_BITS_TO_F32_KERNEL_SRC`]/[`INT8_BITS_TO_F32_KERNEL_SRC`] above
//! (same tolerate-`nvrtc`-failure, degrade-to-CPU posture). One thread
//! block per `(query head, query row)`, one thread per `head_dim`
//! element, using the standard single-pass "online softmax" rescaling
//! trick (running max/sum, rescaled on every update) instead of
//! materializing a score row in shared memory -- a context-length-sized
//! buffer wouldn't fit once the context gets long. Deliberately the
//! simple, unfused version, not tiled/warp-optimized for throughput: every
//! GEMM path above started this way too (#61's first cuBLAS call) and was
//! optimized in later, separate issues (#101, #111, #116, #124) once a
//! correct version existed to measure against.
//!
//! The other half of #153's scope -- "keep the KV cache on-device instead
//! of round-tripping it every step" -- is [`GpuKvCache`]: a per-sequence
//! (not per-model, unlike the weight caches above) device-resident mirror
//! of a `LayerCache`'s `k`/`v`. The host `Vec<f32>` stays the source of
//! truth and the CPU fallback's input, completely unchanged, at its
//! existing negligible `extend_from_slice` cost; the device mirror is
//! reconciled against it on every call by [`GpuMatmul::sync_kv_cache`]:
//! the common case only uploads the *new* tokens into existing spare
//! capacity (`CudaSlice::slice_mut`/`memcpy_htod`, no reallocation -- this
//! is what avoids the O(context length) per-step transfer #153 flags as
//! the real cost of a naive port); capacity doubles (full fresh upload
//! from the host, amortized O(1) per token overall, same as `Vec`'s own
//! growth) only on the first call for a sequence or when it's exceeded.
//! No device-to-device copy anywhere -- deliberately, to avoid needing an
//! API this codebase had never exercised before. `gpu_cache` is reset to
//! `None` (triggering a fresh resync next time) on any GPU error for that
//! call, and whenever a `LayerCache` is `Clone`d (the server's prefix
//! cache, issue #21): both are "the device and host might disagree now"
//! situations the resync path already handles correctly with no extra
//! code.
//!
//! Issue #163 (part 2 of N) ports the two units of work #153 itself left
//! on the CPU -- RoPE ([`ops::apply_rope`](crate::ops::apply_rope)) and
//! normalization ([`ops::rmsnorm`](crate::ops::rmsnorm)) -- to their own
//! `nvrtc`-compiled kernels, same tolerate-`nvrtc`-failure posture as
//! every kernel above. [`RMSNORM_KERNEL_SRC`] is one thread block per
//! row, with a block-wide tree-reduction sum-of-squares (same pattern as
//! [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`]'s own dot-product reduction) and
//! a grid-stride column loop so a `d` larger than the block's own thread
//! count (capped at [`RMSNORM_BLOCK_DIM_MAX`]) still gets every column
//! covered. [`APPLY_ROPE_KERNEL_SRC`] is pure elementwise work -- no
//! reduction, no shared memory -- deliberately *not* given RoPE's own
//! "llama3" frequency-rescaling formula (`ops::RopeScaling`'s private
//! `adjust` method) to re-derive in CUDA: `ops::rope_freqs` (extracted
//! from `apply_rope`'s own CPU
//! loop, which previously recomputed it redundantly per position/head)
//! computes the small `head_dim/2`-sized frequency table once on the
//! host and uploads it, so the smoothing formula exists in exactly one
//! place regardless of which path runs, and the kernel itself carries no
//! risk of a second, subtly different translation of it. Both are
//! wired into `llama.rs`/`qwen2.rs`/`qwen3.rs` only -- same exclusion as
//! #153's own `causal_gqa_attention`: Gemma and GPT-2 hold no
//! `gpu::Matmul` at all, so there's no `CudaContext` for either kernel
//! to reuse there. Neither kernel is fused with #153's own attention
//! kernel or with each other -- each still round-trips host<->device on
//! every call, same "correctness first" posture #153's own attention
//! kernel started with before any later fusion/tiling optimization.

#[cfg(feature = "gpu")]
use cudarc::cublas::sys::{cublasComputeType_t, cublasGemmAlgo_t, cublasGemmBatchedEx, cublasOperation_t, cublasSgemmBatched, cudaDataType_t};
#[cfg(feature = "gpu")]
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
#[cfg(feature = "gpu")]
use cudarc::driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
#[cfg(feature = "gpu")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "gpu")]
use crate::weights::cache::BoundedCache;

/// Default for `--max-vram-pct` when the flag isn't passed: higher than
/// `--max-ram-pct`'s own default of 50, because a GPU's VRAM -- unlike
/// host RAM -- isn't normally shared with an entire operating system or
/// other processes; the remaining headroom below 100 is for per-call
/// activation buffers (`a_dev`/`y_dev` in `GpuMatmul::matmul_wt`/
/// `matmul_wt_cached`), which are never cached and are allocated fresh on
/// every call, plus margin for concurrent requests under
/// `--continuous-batching`.
pub const DEFAULT_MAX_VRAM_PCT: u8 = 80;

/// Source for the BF16->F32 device-side widening kernel compiled in
/// [`GpuMatmul::new`] (issue #111, see this module's own doc comment for
/// why this exists and why it's a kernel instead of a `cublasGemmEx`
/// type-tag change). No `#include` of any kind: BF16->F32 widening is
/// exactly `f32_bits = u32(bf16_bits) << 16` (BF16 and F32 share the same
/// sign+exponent layout; BF16 is simply F32 with its mantissa's low 16
/// bits truncated), and `__uint_as_float` is a CUDA built-in, not a
/// library function -- so this needs neither `cuda_bf16.h` nor any CUDA
/// Math API call, which keeps `nvrtc`'s own compile step fast and
/// dependency-free.
#[cfg(feature = "gpu")]
const BF16_BITS_TO_F32_KERNEL_SRC: &str = r#"
extern "C" __global__ void bf16_bits_to_f32(float *out, const unsigned short *inp, size_t numel) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < numel) {
        out[i] = __uint_as_float(((unsigned int)inp[i]) << 16);
    }
}
"#;

/// Source for the INT8->F32 device-side widening kernel compiled in
/// [`GpuMatmul::new`] (issue #118, the int8 mirror of
/// [`BF16_BITS_TO_F32_KERNEL_SRC`] above). Unlike BF16's pure bit-shift,
/// int8 widening is `f32 = i8_value * row_scale` (symmetric per-row
/// quantization, see `safetensors.rs`'s own `QuantizedTensor` doc
/// comment) -- `row_width` elements per row. Launched on a **2D** grid
/// (see [`int8_widen_launch_config`]) with `blockIdx.x` carrying the row
/// index directly and `blockIdx.y`/`threadIdx.x` the column within it,
/// so every thread gets its row for free from the launch geometry
/// instead of computing `i / row_width` itself -- found on real hardware
/// (RunPod, 2026-12-27, after this issue's first cache-sharing fix
/// landed) to be a real reason `--quantize` stayed as slow on GPU as
/// before that fix: a 64-bit integer division per element, once per
/// matmul call (every cache hit still re-widens), versus BF16's own
/// widening kernel paying only a bit-shift.
///
/// Row on `blockIdx.x`, not `.y` or `.z`: CUDA caps `gridDim.y`/`.z` at
/// 65535 on every compute capability this project targets, but
/// `gridDim.x` goes up to 2^31-1 -- found on real hardware (same
/// RunPod run) the first version of this kernel (row on `blockIdx.y`)
/// launch-failed with `CUDA_ERROR_INVALID_VALUE` on any weight with
/// more than 65535 rows (e.g. `lm_head`, one row per vocabulary entry,
/// easily >100,000), silently falling back to the plain `f32` path --
/// the *other* reason `--quantize` stayed slow even after this fix: the
/// int8 GPU path was never actually running for that tensor.
///
/// `inp` is passed as `unsigned char` rather than `signed char` only
/// because `cudarc`'s own `DeviceRepr` support is exercised elsewhere
/// in this module for `u16` (see `bf16_bits_to_f32` above), not `i8` --
/// the Rust side uploads each `i8` byte's own bit pattern as a `u8`
/// (`v as u8`, a lossless reinterpretation, not a value conversion),
/// and this kernel casts it straight back to `signed char` before the
/// multiply, so the round trip is exact.
#[cfg(feature = "gpu")]
const INT8_BITS_TO_F32_KERNEL_SRC: &str = r#"
extern "C" __global__ void int8_bits_to_f32(float *out, const unsigned char *inp, const float *scales, size_t row_width, size_t numel) {
    size_t row = blockIdx.x;
    size_t col = blockIdx.y * blockDim.x + threadIdx.x;
    if (col < row_width) {
        size_t i = row * row_width + col;
        if (i < numel) {
            signed char v = (signed char)inp[i];
            out[i] = ((float)v) * scales[row];
        }
    }
}
"#;

/// Thread-block width for [`INT8_BITS_TO_F32_KERNEL_SRC`]'s column
/// dimension -- arbitrary beyond "a multiple of the warp size", chosen to
/// match [`cudarc::driver::LaunchConfig::for_num_elems`]'s own default so
/// this kernel's per-thread occupancy is the same ballpark as every other
/// kernel in this module.
#[cfg(feature = "gpu")]
const INT8_WIDEN_BLOCK_DIM_X: u32 = 1024;

/// Source for the MXFP4->BF16-bits device-side widening kernel compiled
/// in [`GpuMatmul::new`] (issue #134 point 3 step 2: the real GPU
/// kernel `weights/mxfp4.rs`'s own module doc comment describes as
/// "not started" at the end of step 1). Unlike every other widening
/// kernel in this module, this one's *cache* (see
/// [`GpuMatmul::cached_upload_mxfp4`]) holds only the packed MXFP4
/// bytes themselves (blocks + scales, ~4.25 bits/element) -- this
/// kernel re-widens them on every call, into an uncached scratch
/// buffer, exactly the way [`BF16_BITS_TO_F32_KERNEL_SRC`] re-widens
/// its own (already 2x-smaller) cached BF16 bits on every call. This
/// is the actual point of step 2: what stays VRAM-resident between
/// calls is the packed representation, not an expanded one.
///
/// Widens straight to BF16 *bits* (`unsigned short`), not `f32` --
/// chosen specifically so its output feeds directly into the
/// already-built, already-hardware-verified
/// [`GpuMatmul::run_batched_gemm_bf16_native`] unchanged (that
/// function only ever cared that `w_dev` holds raw BF16 bits on
/// device, never how they got there), instead of duplicating a whole
/// second `f32`-GEMM dispatcher. `FP4_TABLE` mirrors
/// `weights::mxfp4::FP4_VALUES` exactly (verified against real
/// checkpoint data there -- this kernel reimplements the same already-
/// verified formula, not a new one of its own).
///
/// Raw on-disk layout is `[out_features, groups, 16]` for `blocks` /
/// `[out_features, groups]` for `scales` (out-features-major, see
/// `weights::mxfp4`'s own module doc comment) -- but this kernel's
/// *output*, like `weights::mxfp4::dequantize_expert`'s own CPU
/// reference, is `[in_features, out_features]` row-major (the
/// project's "un-transposed" gpt-oss layout, what `native_layout=true`
/// expects `w_dev` to already be in). `in_idx` on `blockIdx.x`, not
/// `out_idx`: this keeps consecutive threads (`out_idx` via
/// `threadIdx.x`) writing to consecutive `out` addresses (coalesced),
/// at the cost of a strided, uncoalesced read of `blocks`/`scales` --
/// the same read pattern the CPU reference already has, and the right
/// trade-off for a correctness-first kernel: this step's own agreed
/// order is a numeric comparison against the fallback *before* any
/// speed claim, not a performance-tuned kernel from the start.
///
/// Rounds to BF16 with the same round-to-nearest-even rule as
/// [`crate::ops::f32_to_bf16_round`] (not simple truncation), for
/// consistency with that function even though, for every value this
/// format can actually produce, the two are provably identical: each
/// of `FP4_TABLE`'s 16 entries needs at most 3 significand bits, and
/// scaling by a power of two shifts the exponent without touching the
/// mantissa at all, so a legally-quantized MXFP4 value's low 16
/// mantissa bits (BF16 truncates) are already all zero -- except the
/// deliberate `scale_byte == 255` (OCP's spec-reserved "whole block is
/// NaN") case, handled explicitly so the same NaN-mantissa-corruption
/// concern `f32_to_bf16_round`'s own doc comment raises for a NaN
/// *input* doesn't apply to a NaN this kernel itself constructs.
#[cfg(feature = "gpu")]
const MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC: &str = r#"
__device__ static const float MXFP4_FP4_TABLE[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

extern "C" __global__ void mxfp4_blocks_to_bf16_bits(
    unsigned short *out,
    const unsigned char *blocks,
    const unsigned char *scales,
    size_t out_features,
    size_t in_features,
    size_t groups) {
    size_t in_idx = blockIdx.x;
    size_t out_idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (in_idx < in_features && out_idx < out_features) {
        size_t g = in_idx / 32;
        size_t local = in_idx % 32;
        size_t byte_idx = out_idx * groups * 16 + g * 16 + local / 2;
        unsigned char raw_byte = blocks[byte_idx];
        unsigned char nibble = (local % 2 == 0) ? (raw_byte & 0x0F) : (raw_byte >> 4);
        unsigned char scale_byte = scales[out_idx * groups + g];
        float value;
        if (scale_byte == 255) {
            value = nanf("");
        } else {
            value = MXFP4_FP4_TABLE[nibble] * exp2f((float)((int)scale_byte) - 127.0f);
        }
        unsigned int bits = __float_as_uint(value);
        unsigned short bf16_bits;
        if (isnan(value)) {
            bf16_bits = (unsigned short)((bits >> 16) | 0x0040u);
        } else {
            unsigned int rounding_bias = 0x00007fffu + ((bits >> 16) & 1u);
            bf16_bits = (unsigned short)((bits + rounding_bias) >> 16);
        }
        out[in_idx * out_features + out_idx] = bf16_bits;
    }
}
"#;

/// Thread-block width for [`MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC`]'s
/// `out_idx` (column) dimension -- same value and same reasoning as
/// [`INT8_WIDEN_BLOCK_DIM_X`].
#[cfg(feature = "gpu")]
const MXFP4_WIDEN_BLOCK_DIM_X: u32 = 1024;

/// Builds the 2D [`LaunchConfig`] [`MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC`]
/// needs -- same shape as [`int8_widen_launch_config`], with `in_idx`
/// on `grid_dim.x` instead of the row being widened (see that kernel's
/// own doc comment for why `out_idx`, not `in_idx`, has to be the fast
/// dimension here).
#[cfg(feature = "gpu")]
fn mxfp4_widen_launch_config(out_features: usize, in_features: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (in_features as u32, (out_features as u32).div_ceil(MXFP4_WIDEN_BLOCK_DIM_X), 1),
        block_dim: (MXFP4_WIDEN_BLOCK_DIM_X, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Builds the 2D [`LaunchConfig`] [`INT8_BITS_TO_F32_KERNEL_SRC`] needs:
/// `grid_dim.x == rows` puts each row in its own block column (see the
/// kernel's own doc comment for why rows go on `.x`, not `.y`/`.z`), so
/// the kernel reads it straight from `blockIdx.x` -- never a per-element
/// division. Shared by every call site (the single-call path, the
/// batched path, and the unit test below) so this geometry is computed
/// in exactly one place.
#[cfg(feature = "gpu")]
fn int8_widen_launch_config(row_width: usize, rows: usize) -> LaunchConfig {
    LaunchConfig {
        grid_dim: (rows as u32, (row_width as u32).div_ceil(INT8_WIDEN_BLOCK_DIM_X), 1),
        block_dim: (INT8_WIDEN_BLOCK_DIM_X, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// Source for the causal GQA/MQA attention kernel compiled in
/// [`GpuMatmul::new`] (issue #153, see this module's own doc comment for
/// the algorithm and why it's a custom kernel rather than cuBLAS). One
/// block per `(query head, query row)` -- `blockIdx.x`/`blockIdx.y` --
/// one thread per `head_dim` element (`threadIdx.x`, padded up to the
/// block's own size when `head_dim` isn't a power of two: those extra
/// threads contribute `0` to the reduction and never write `out`).
/// `q`/`k`/`v`/`out` are laid out exactly as
/// [`ops::causal_gqa_attention`](crate::ops::causal_gqa_attention)'s own
/// doc comment specifies (`q`/`out`: `t x heads*head_dim`; `k`/`v`:
/// `position x kv_heads*head_dim`) -- same GQA head grouping
/// (`kvh = qh / (heads/kv_heads)`), same causal bound
/// (`j` from `0` to `start_pos+i` inclusive), same `1/sqrt(head_dim)`
/// scale, so the two are numerically comparable modulo float
/// accumulation-order ULPs (verified against it directly in
/// `causal_gqa_attention_matches_cpu_on_random_input` below).
///
/// Dynamic shared memory holds two arrays back to back: `head_dim`
/// floats for this block's own query vector (loaded once, reused across
/// every `j`), then `blockDim.x` floats as tree-reduction scratch for the
/// dot product -- see [`causal_gqa_attention_launch_config`] for how
/// their combined byte size is computed for the launch. The dot product
/// is recomputed once per block (not once per thread) and broadcast via
/// that same shared scratch (`red[0]` after the reduction) rather than
/// redundantly recomputed per output element, the way a naive
/// per-thread-independent-dot-product version would.
///
/// Softmax itself uses the standard single-pass "online"/"streaming"
/// rescaling trick (running max/sum, rescaled on every update -- see this
/// module's own doc comment) instead of the two-pass max-then-exp-sum
/// `ops::softmax` uses on a materialized score row: there is no
/// `O(context length)` buffer here to materialize one into in the first
/// place, by design.
#[cfg(feature = "gpu")]
const CAUSAL_GQA_ATTENTION_KERNEL_SRC: &str = r#"
extern "C" __global__ void causal_gqa_attention(
    const float* q, const float* k, const float* v, float* out,
    int t, int heads, int kv_heads, int head_dim, int start_pos, float scale,
    int window, const float* sinks)
{
    int qh = blockIdx.x;
    int i  = blockIdx.y;
    int e  = threadIdx.x;
    int queries_per_kv = heads / kv_heads;
    int kvh = qh / queries_per_kv;
    int q_dim = heads * head_dim;
    int kv_dim = kv_heads * head_dim;
    int pos_i = start_pos + i;
    // `window < 0` means "full causal history" (`ops::causal_gqa_attention`'s
    // own `window: None`); otherwise cap the lookback to the last
    // `window` positions, same semantics as that function's `j_start`.
    int j_start = (window >= 0) ? max(0, pos_i - window + 1) : 0;

    extern __shared__ float shmem[];
    float* q_sh = shmem;
    float* red = shmem + head_dim;

    float qv = 0.0f;
    if (e < head_dim) {
        qv = q[i * q_dim + qh * head_dim + e];
        q_sh[e] = qv;
    }
    __syncthreads();

    // -FLT_MAX, not -INFINITY: `nvrtc`'s default (headerless) compile has
    // no `<cfloat>`/`<math_constants.h>` include path, so the `INFINITY`
    // macro is undefined (confirmed on real hardware, RunPod, 2026-12-28
    // -- NVRTC_ERROR_COMPILATION, "identifier \"INFINITY\" is
    // undefined"). Every real score below is a finite dot product times
    // `scale`, always `> -FLT_MAX`, so this sentinel is exactly
    // equivalent to `-INFINITY` for this loop's first iteration.
    float m = -3.402823466e38f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int j = j_start; j <= pos_i; ++j) {
        red[e] = (e < head_dim) ? q_sh[e] * k[j * kv_dim + kvh * head_dim + e] : 0.0f;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (e < s) {
                red[e] += red[e + s];
            }
            __syncthreads();
        }
        float score = red[0] * scale;
        __syncthreads();

        float new_m = fmaxf(m, score);
        float corr = expf(m - new_m);
        float p = expf(score - new_m);
        l = l * corr + p;
        float vv = (e < head_dim) ? v[j * kv_dim + kvh * head_dim + e] : 0.0f;
        acc = acc * corr + p * vv;
        m = new_m;
    }

    // Always runs, even with no real sinks: the host side uploads a
    // `-FLT_MAX`-sentinel per head in that case (see
    // `GpuMatmul::causal_gqa_attention`'s own comment), whose `expf(score
    // - m)` term underflows to exactly `0.0f` here since `m` is always a
    // real, finite score by this point (the `j` loop above always runs
    // at least once, for `j == pos_i`) -- a true no-op, not an
    // approximation, so this doesn't need its own `nullptr` branch.
    {
        float score = sinks[qh];
        float new_m = fmaxf(m, score);
        float corr = expf(m - new_m);
        float p = expf(score - new_m);
        l = l * corr + p;
        acc = acc * corr;
        m = new_m;
    }

    if (e < head_dim) {
        out[i * q_dim + qh * head_dim + e] = acc / l;
    }
}
"#;

/// Thread-block width for [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`]: the
/// smallest power of two at least `head_dim` (the reduction loop in the
/// kernel assumes a power-of-two block size) and at least one warp (32),
/// so a tiny `head_dim` still fills a whole warp instead of launching a
/// pathologically small block.
#[cfg(feature = "gpu")]
fn causal_gqa_attention_block_dim(head_dim: usize) -> u32 {
    (head_dim.max(1).next_power_of_two()).max(32) as u32
}

/// Builds the [`LaunchConfig`] [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`] needs:
/// one block per `(query head, query row)`, and dynamic shared memory
/// sized for the kernel's own two back-to-back arrays (see its doc
/// comment): `head_dim` floats for the query vector plus `block_dim`
/// floats of reduction scratch.
#[cfg(feature = "gpu")]
fn causal_gqa_attention_launch_config(heads: usize, t: usize, head_dim: usize) -> LaunchConfig {
    let block_dim = causal_gqa_attention_block_dim(head_dim);
    LaunchConfig {
        grid_dim: (heads as u32, t as u32, 1),
        block_dim: (block_dim, 1, 1),
        shared_mem_bytes: (head_dim as u32 + block_dim) * std::mem::size_of::<f32>() as u32,
    }
}

/// Source for the RMSNorm device kernel compiled in [`GpuMatmul::new`]
/// (issue #163, see this module's own doc comment). One thread block per
/// row (`blockIdx.x`), `blockDim.x` threads each striding over `d`
/// columns (`for (k = tid; k < d; k += blockDim.x)`) so a `d` larger than
/// the block's own thread count (e.g. Llama-3.1-8B's `d=4096`, capped at
/// [`RMSNORM_BLOCK_DIM_MAX`]) still gets every column covered, not just
/// the first `blockDim.x` of them. Sum-of-squares is a block-wide tree
/// reduction into shared memory (`red[tid]`), same pattern as
/// [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`]'s own dot-product reduction --
/// every thread needs the same `mean_sq` before it can compute its own
/// output columns, so the reduction has to finish (and broadcast via
/// `red[0]`) before the second loop starts. `unit_offset` mirrors
/// `ops::rmsnorm`'s own flag (Gemma's `1.0 + weight[k]` convention vs.
/// every other family's plain `weight[k]`) -- passed through even though
/// no GPU-wired family uses `unit_offset = true` today (Gemma has no
/// `gpu::Matmul` at all, same exclusion #153 already made), since this
/// is a faithful dispatcher for `ops::rmsnorm`'s exact contract, not a
/// family-specific shortcut.
#[cfg(feature = "gpu")]
const RMSNORM_KERNEL_SRC: &str = r#"
extern "C" __global__ void rmsnorm(
    const float* x, float* out, const float* weight,
    int d, float eps, int unit_offset)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    extern __shared__ float red[];

    const float* xr = x + (long)row * d;
    float* outr = out + (long)row * d;

    float local = 0.0f;
    for (int k = tid; k < d; k += blockDim.x) {
        float v = xr[k];
        local += v * v;
    }
    red[tid] = local;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / (float)d + eps);
    for (int k = tid; k < d; k += blockDim.x) {
        float w = unit_offset ? (1.0f + weight[k]) : weight[k];
        outr[k] = xr[k] * inv * w;
    }
}
"#;

/// Cap on [`RMSNORM_KERNEL_SRC`]'s own block size -- CUDA's own hard
/// limit on threads per block on every compute capability this project
/// targets, so [`rmsnorm_block_dim`] never asks for more than a device
/// can actually launch regardless of how large `d` is.
#[cfg(feature = "gpu")]
const RMSNORM_BLOCK_DIM_MAX: u32 = 1024;

/// Thread-block width for [`RMSNORM_KERNEL_SRC`]: the smallest power of
/// two at least `d` (the reduction loop assumes a power-of-two block
/// size, same as [`causal_gqa_attention_block_dim`]) and at least one
/// warp (32), capped at [`RMSNORM_BLOCK_DIM_MAX`] -- past that cap the
/// kernel's own grid-stride column loop covers the rest of `d`, so
/// correctness never depends on the block fitting all of `d` at once.
#[cfg(feature = "gpu")]
fn rmsnorm_block_dim(d: usize) -> u32 {
    (d.max(1).next_power_of_two() as u32).clamp(32, RMSNORM_BLOCK_DIM_MAX)
}

/// Builds the [`LaunchConfig`] [`RMSNORM_KERNEL_SRC`] needs: one block
/// per row, dynamic shared memory sized for the block's own reduction
/// scratch (`blockDim.x` floats).
#[cfg(feature = "gpu")]
fn rmsnorm_launch_config(t: usize, d: usize) -> LaunchConfig {
    let block_dim = rmsnorm_block_dim(d);
    LaunchConfig {
        grid_dim: (t as u32, 1, 1),
        block_dim: (block_dim, 1, 1),
        shared_mem_bytes: block_dim * std::mem::size_of::<f32>() as u32,
    }
}

/// Source for the RoPE device kernel compiled in [`GpuMatmul::new`]
/// (issue #163, see this module's own doc comment). Deliberately *not*
/// given `ops::RopeScaling`'s "llama3" smoothing formula to re-derive in
/// CUDA: `freqs` arrives already computed (`ops::rope_freqs`, shared with
/// the CPU path) and uploaded once per call, so this kernel is pure
/// elementwise work -- one thread per `(position, head, dimension-pair)`
/// triple, decoded from a flat index the same way
/// [`INT8_BITS_TO_F32_KERNEL_SRC`]'s doc comment explains for its own
/// row/column split, just one more level flat here instead of 2D grid
/// axes (there's no 65535-sized-grid-axis risk to avoid this time: `t *
/// n_heads * half` for any realistic head count/context length fits
/// comfortably in `gridDim.x`'s much larger limit, unlike that kernel's
/// own row count). Mutates `x` in place, exactly like
/// `ops::apply_rope`'s own contract.
#[cfg(feature = "gpu")]
const APPLY_ROPE_KERNEL_SRC: &str = r#"
extern "C" __global__ void apply_rope(
    float* x, const float* freqs,
    int n_heads, int head_dim, int half, int start_pos, long total, float attention_factor)
{
    long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int k = (int)(idx % half);
    long tmp = idx / half;
    int h = (int)(tmp % n_heads);
    int i = (int)(tmp / n_heads);

    float pos = (float)(start_pos + i);
    float ang = pos * freqs[k];
    float s, c;
    sincosf(ang, &s, &c);
    s *= attention_factor;
    c *= attention_factor;
    long base = ((long)i * n_heads + h) * head_dim;
    float x1 = x[base + k];
    float x2 = x[base + k + half];
    x[base + k] = x1 * c - x2 * s;
    x[base + k + half] = x2 * c + x1 * s;
}
"#;

/// Minimum device-resident KV cache capacity, in positions, a
/// [`GpuKvCache`] ever allocates (issue #153) -- avoids a pathologically
/// small first allocation (and the immediate doubling-reallocation that
/// would follow) for a sequence that starts with just one or two tokens.
/// Arbitrary beyond "large enough that most short requests never need to
/// grow it at all"; unlike the weight caches above, there's no VRAM
/// budget concern here worth tuning against -- one sequence's KV cache at
/// this size is a few hundred KB at most, negligible next to a model's
/// own weights.
#[cfg(feature = "gpu")]
const MIN_GPU_KV_CACHE_CAPACITY: usize = 128;

/// A device-resident mirror of one `LayerCache`'s `k`/`v` (issue #153,
/// see this module's own doc comment) -- one per layer, per sequence
/// (owned by each arch module's own `LayerCache`, *not* shared the way
/// `GpuMatmul`'s weight caches are shared across every sequence a model
/// serves). `len` is how many positions are actually valid right now;
/// `cap` is how many the current allocation holds (`cap >= len` always).
/// Reconciled against the host `k`/`v` `Vec<f32>` truth by
/// [`GpuMatmul::sync_kv_cache`] on every call, never mutated any other
/// way. The `cfg(not(feature = "gpu"))` variant is never constructed --
/// it exists purely so every arch module's `LayerCache` can hold an
/// `Option<GpuKvCache>` field unconditionally, with no
/// `cfg(feature = "gpu")` needed at that call site at all.
#[cfg(feature = "gpu")]
pub struct GpuKvCache {
    k: CudaSlice<f32>,
    v: CudaSlice<f32>,
    len: usize,
    cap: usize,
}
#[cfg(not(feature = "gpu"))]
pub struct GpuKvCache;

/// Whether a CUDA device is actually available and could be initialized --
/// not just "some NVIDIA driver file exists" the way `hw::gpu_summary`'s
/// own detection does (a cheap startup-log check, issue #11). Always
/// `false` when the `gpu` feature isn't compiled in, so a caller never
/// needs a second `cfg(feature = "gpu")` just to ask the question.
///
/// Found by actually running this on a machine with no NVIDIA driver at
/// all: `CudaContext::new` doesn't return `Err` when it can't find
/// `libcuda.so` to `dlopen` in the first place -- it panics, a different
/// failure mode than "library found, but no device"'s ordinary `Result`.
/// `catch_unwind` turns that into `false` like any other "not available"
/// outcome instead of letting it take down the whole process; the panic
/// hook is swapped out only for the probe itself so this stays silent on
/// an expected "no GPU here" machine instead of still printing a scary
/// backtrace for a case this function's entire job is to handle quietly.
pub fn available() -> bool {
    #[cfg(feature = "gpu")]
    {
        let prev_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = std::panic::catch_unwind(|| CudaContext::new(0).is_ok());
        std::panic::set_hook(prev_hook);
        result.unwrap_or(false)
    }
    #[cfg(not(feature = "gpu"))]
    {
        false
    }
}

/// Guard returned by [`nvtx_range`]; ends the NVTX range when dropped.
/// Holds nothing (`None`/no fields) when NVTX is off -- either
/// `QUERN_NVTX` is unset or the `gpu` feature isn't compiled in -- so a
/// caller can wrap a range around arbitrary code unconditionally, with
/// no `cfg(feature = "gpu")` of its own, the same "always constructible,
/// `gpu`-gated underneath" posture as [`GpuKvCache`]'s
/// `not(feature = "gpu")` stub.
#[cfg(feature = "gpu")]
pub struct NvtxRangeGuard(#[allow(dead_code)] Option<cudarc::nvtx::Range>);
#[cfg(not(feature = "gpu"))]
pub struct NvtxRangeGuard;

/// Starts an NVTX range named `name`, for `nsys`/Nsight Systems to show
/// in its timeline and to group kernels/memcpys by in reports like
/// `nvtx_sum`/`nvtx_gpu_proj_trace` -- issue #134's own request to
/// delimit a trace's prefill/decode phases with NVTX ranges instead of a
/// fixed `nsys profile --delay`, which only approximates where decode
/// actually starts and can't adapt to a different prompt length or
/// token count without re-measuring it by hand each time.
///
/// Gated behind `QUERN_NVTX` (unset by default), not a per-family env
/// var like `QUERN_GPT_OSS_MOE_KEY_DIAG`: nothing about this is
/// gpt-oss-specific, so any future profiling run on any family can opt
/// in the same way. Checked fresh on every call rather than cached in a
/// struct field the way `moe_key_diag`/`bf16_native_gemm` are, because
/// the cost of one extra env var read is negligible next to the forward
/// pass it wraps, and caching it would need a place to store it that
/// every arch module's forward pass doesn't already have.
///
/// `cudarc`'s own NVTX bindings `dlopen` `libnvToolsExt.so` lazily, on
/// the first real call, and panic if it can't be found -- so this
/// function only ever attempts that when `QUERN_NVTX` is actually set,
/// never by default, and a profiling run on a pod missing the library
/// is meant to fail loudly rather than silently produce a trace with no
/// ranges in it.
pub fn nvtx_range(name: &str) -> NvtxRangeGuard {
    #[cfg(feature = "gpu")]
    {
        if std::env::var_os("QUERN_NVTX").is_some() {
            NvtxRangeGuard(Some(cudarc::nvtx::scoped_range(name)))
        } else {
            NvtxRangeGuard(None)
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = name;
        NvtxRangeGuard
    }
}

/// The pure arithmetic behind [`GpuMatmul::live_combined_budget_bytes`],
/// pulled out so it's testable without a real device -- see that
/// method's own doc comment for why this exact formula (and not the
/// simpler-looking `already_used_by_both + free_bytes * pct / 100`) is
/// the one that doesn't ratchet towards 100% of VRAM as the caches grow.
/// `GpuMatmul` (its only real caller) only exists under the `gpu`
/// feature, but this stays unconditionally compiled so the tests below
/// exercise the actual formula even in a no-GPU `cargo test`.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn combined_budget_bytes(free_bytes: u64, already_used_by_both: u64, max_vram_pct: u8) -> u64 {
    (free_bytes + already_used_by_both) * max_vram_pct.min(100) as u64 / 100
}

/// Per-model GPU/CPU matmul dispatcher (issue #77) -- the one thing a
/// model's forward pass needs to hold and call instead of
/// `ops::matmul_wt` directly to pick up GPU offload, without a
/// `cfg(feature = "gpu")` at every call site: that cfg-gating lives here
/// instead, once.
pub struct Matmul {
    // Boxed (issue #111, adding `weight_cache_bf16` alongside the
    // pre-existing `weight_cache` roughly doubled `GpuMatmul`'s own
    // stack footprint) so `Matmul`'s own size, and therefore
    // `Qwen3Model`'s and `generate.rs`'s `LoadedModel` enum's, stays a
    // pointer-sized `Option` regardless of how large `GpuMatmul` itself
    // grows -- not a correctness fix, just keeping this field's own
    // size growth from rippling out into an unrelated enum this issue
    // has no reason to be touching at all.
    #[cfg(feature = "gpu")]
    gpu: Option<Box<GpuMatmul>>,
}

impl Matmul {
    /// `use_gpu = false` (the CLI's `--gpu` flag defaults to this) always
    /// takes the CPU path, regardless of what hardware is present: GPU
    /// offload is opt-in, not automatic just because [`available`] is
    /// true (see this module's own doc comment for why). `use_gpu =
    /// true` on a machine where the `gpu` feature isn't compiled in, or
    /// where no device actually initializes, falls back to the CPU path
    /// too, logging why once here rather than failing outright -- same
    /// "degrade, don't crash" posture as every other hardware-detection
    /// path in this project (see `hw.rs`). `max_vram_pct` (issue #96) is
    /// passed through to [`GpuMatmul::new`] to size the weight-upload
    /// cache's budget; ignored (along with `use_gpu`) on the CPU path.
    pub fn new(use_gpu: bool, max_vram_pct: u8) -> Self {
        #[cfg(feature = "gpu")]
        {
            if !use_gpu {
                return Self { gpu: None };
            }
            if !available() {
                tracing::warn!("--gpu requested but no CUDA device is available; using the CPU");
                return Self { gpu: None };
            }
            match GpuMatmul::new(max_vram_pct) {
                Ok(g) => {
                    tracing::info!("GPU active for matmul (cuBLAS)");
                    Self { gpu: Some(Box::new(g)) }
                }
                Err(e) => {
                    tracing::warn!(error = %e, "GPU initialization failed; using the CPU");
                    Self { gpu: None }
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = max_vram_pct;
            if use_gpu {
                tracing::warn!("--gpu requested but this binary wasn't built with the 'gpu' feature; using the CPU");
            }
            Self {}
        }
    }

    /// True when this dispatcher actually has a GPU to offload to
    /// (`use_gpu = true` *and* a device initialized at construction) --
    /// lets a caller pick a genuinely different CPU-only strategy (not
    /// just "call this and let it fall back"), such as gpt-oss's own
    /// `expert_mlp` (issue #134) skipping its CPU-only weight transpose
    /// entirely when there's no GPU-side cache for that transpose's
    /// result to ever pay for itself against.
    pub fn is_gpu_active(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.is_some()
        }
        #[cfg(not(feature = "gpu"))]
        {
            false
        }
    }

    /// Same contract as `ops::matmul_wt`, dispatched to the GPU when one
    /// was initialized at construction, else to the CPU. A GPU call that
    /// fails at runtime (e.g. a transient device error) logs a warning
    /// and falls back to the CPU for that one call, rather than
    /// poisoning every subsequent call in this model's generation --
    /// not expected to actually happen in practice, but a wrong answer
    /// from a hard crash here would be worse than one slow call.
    ///
    /// Not currently called by any model's forward pass -- `qwen3.rs`
    /// (the only family holding a `Matmul` so far) always has a stable
    /// tensor name available and uses [`Matmul::matmul_wt_cached`]
    /// instead (issue #84). Kept, with `allow(dead_code)`, as the one a
    /// future caller with no stable name to key on (not true of any
    /// tensor in this codebase today) would use instead of caching
    /// nothing under a made-up key; `matmul_dispatches_correctly_regardless_of_use_gpu`
    /// below keeps exercising it directly either way.
    #[allow(dead_code)]
    pub fn matmul_wt(&self, a: &[f32], w: &[f32], t: usize, n: usize, m: usize) -> Vec<f32> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.matmul_wt(a, w, t, n, m) {
                Ok(y) => return y,
                Err(e) => tracing::warn!(error = %e, "GPU matmul failed for this call; falling back to the CPU"),
            }
        }
        crate::ops::matmul_wt(a, w, t, n, m)
    }

    /// Same contract as [`Matmul::matmul_wt`], but for a caller that can
    /// name its weight tensor so the GPU path (issue #84) can cache the
    /// upload instead of repeating it every call, and that can also
    /// supply the weight's raw BF16 bit pattern, via `bf16_w`, when it
    /// has one (issue #111). `key` is ignored on the CPU path -- there's
    /// no device upload to cache there in the first place -- so a caller
    /// can always pass it, including on a machine with no GPU at all.
    ///
    /// `f32_w` is a closure, not an already-materialized slice (issue
    /// #106): on a GPU cache *hit*, it is never called at all, so a
    /// caller whose `f32_w()` does real work (`qwen3.rs`'s `tensor()`, a
    /// host-RAM decode on a miss there too) only pays that cost when the
    /// GPU cache didn't already have this tensor resident. See
    /// `docs/benchmarks/single-request-gpu-decode-profile.md` for the
    /// real-hardware measurement that found the RAM-side decode running
    /// unconditionally, before that fix, even on a GPU hit.
    ///
    /// `bf16_w` is only ever called when a GPU is actually active: on
    /// the CPU path (no `gpu` feature, no device, or `use_gpu = false`),
    /// it's never consulted at all, since the CPU has no BF16 GEMM to
    /// route it to -- `f32_w` runs exactly as this method's pre-#111
    /// `f32`-only shape already did, same result either way. On the GPU
    /// path, `bf16_w()` returning `Some` tries
    /// [`GpuMatmul::matmul_wt_bf16_cached`]'s native BF16 upload/device-side
    /// widening first, skipping any F32 widening of this weight on the
    /// *host* entirely; `None` (this tensor is F32 on disk to begin
    /// with -- see `SafeTensors::get_bf16_bits`'s own doc comment), or a
    /// `Some` whose GPU call itself errors (e.g. `nvrtc` unavailable on
    /// this machine, see this module's own doc comment), both fall
    /// through to the ordinary `f32_w`-based GPU path next -- not
    /// straight to the CPU the way an earlier version of this method
    /// did on a BF16 failure, which needlessly gave up a GPU that was
    /// otherwise working fine, paying for a host-side BF16->F32 decode
    /// instead (the same cost #106/#111 exist to avoid on the *common*
    /// path, acceptable here only as this degraded path's own fallback).
    ///
    /// Calling `bf16_w()` eagerly here, before knowing whether `key`
    /// will turn out to be a cache hit or a miss, doesn't reopen #106's
    /// own concern about paying for a real decode on every call, hit or
    /// not: unlike the F32 path's `w()` (a real BF16->F32 decode loop on
    /// a miss), `bf16_w()` here is expected to be cheap regardless --
    /// `ModelWeights::get_bf16_bits` never decodes to `f32` at all, just
    /// a dtype check and (in the common, aligned case) a zero-copy
    /// `Cow::Borrowed` slice.
    ///
    /// `int8_w` (issue #118) is tried *first*, same "cheap regardless of
    /// hit/miss" reasoning as `bf16_w` -- `ModelWeights::get_int8_quantized`
    /// is a `HashMap` lookup into already-quantized data, never a decode.
    /// A whole model is either quantized (`--quantize`, every rank->=2
    /// tensor replaced by a `QuantizedTensor`) or not, so in practice at
    /// most one of `int8_w()`/`bf16_w()` ever returns `Some` for a given
    /// `key` -- this method doesn't rely on that, it just tries both in
    /// a fixed order, same posture as `bf16_w`'s own fallthrough on
    /// `None` or a GPU-side failure.
    // 9 parameters, two over clippy's default threshold -- each one is
    // its own distinct, meaningful piece of this call (three different
    // weight representations plus the 3 shape dimensions this module's
    // every other matmul wrapper already takes), not a bag of loosely
    // related values a struct would make clearer.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_wt_cached_bf16_or_f32<Wf, Wb, Wi, Ws>(&self, a: &[f32], key: &str, int8_w: &dyn Fn() -> Option<(Wi, Ws)>, bf16_w: &dyn Fn() -> Option<Wb>, f32_w: &dyn Fn() -> Wf, t: usize, n: usize, m: usize) -> Vec<f32>
    where
        Wf: std::ops::Deref<Target = [f32]>,
        Wb: std::ops::Deref<Target = [u16]>,
        Wi: std::ops::Deref<Target = [i8]>,
        Ws: std::ops::Deref<Target = [f32]>,
    {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            let prep_start = std::time::Instant::now();
            let int8_result = int8_w();
            gpu.prep_ns.fetch_add(prep_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            if let Some((data, scales)) = int8_result {
                match gpu.matmul_wt_int8_cached(a, key, &data, &scales, t, n, m) {
                    Ok(y) => return y,
                    Err(e) => tracing::warn!(error = %e, "GPU int8 matmul failed for this call; falling back to the GPU f32 path"),
                }
            }
            if let Some(result) = gpu.matmul_wt_bf16_cached_if_resident(a, key, t, n, m) {
                match result {
                    Ok(y) => return y,
                    Err(e) => tracing::warn!(error = %e, "GPU bf16 matmul failed for this call; falling back to the GPU f32 path"),
                }
            } else {
                let prep_start = std::time::Instant::now();
                let bf16_result = bf16_w();
                gpu.prep_ns.fetch_add(prep_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                if let Some(bits) = bf16_result {
                    match gpu.matmul_wt_bf16_cached(a, key, &|| &*bits, t, n, m) {
                        Ok(y) => return y,
                        Err(e) => tracing::warn!(error = %e, "GPU bf16 matmul failed for this call; falling back to the GPU f32 path"),
                    }
                }
            }
            match gpu.matmul_wt_cached(a, key, f32_w, t, n, m) {
                Ok(y) => return y,
                Err(e) => tracing::warn!(error = %e, "GPU matmul failed for this call; falling back to the CPU"),
            }
        }
        #[cfg(not(feature = "gpu"))]
        let _ = (key, int8_w, bf16_w);
        let w_val = f32_w();
        crate::ops::matmul_wt(a, &w_val, t, n, m)
    }

    /// GPU-only batched variant (issue #101, extended by #116 to pick
    /// BF16 or `f32` per batch index the same way
    /// [`Matmul::matmul_wt_cached_bf16_or_f32`] does for a single call)
    /// of [`Matmul::matmul_wt_cached`]: runs `a_batch.len()` independent
    /// matmuls in one cuBLAS call via
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] when a GPU is
    /// active, or returns `None` otherwise -- no GPU, and no CPU
    /// equivalent either: batching only helps amortize a *kernel-launch*
    /// cost that doesn't exist on the CPU path in the first place, so
    /// there's nothing for this to do there. `None` also on a GPU call
    /// that itself failed (logged here, same "degrade, don't crash"
    /// posture as every other GPU call in this module) -- either way,
    /// the caller's job is to fall back to its own per-item sequential
    /// path on `None`, the same result it would have produced before
    /// this method existed. `bf16_w_batch[i]` and `f32_w_batch[i]`
    /// together give [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`]
    /// the same per-index choice [`Matmul::matmul_wt_cached_bf16_or_f32`]'s
    /// own `bf16_w`/`f32_w` pair gives a single call, just one pair of
    /// closures per batch index instead of one pair total. Each is a
    /// closure, not an already-materialized slice (issue #106, same
    /// reasoning as [`Matmul::matmul_wt_cached`]'s own doc comment) --
    /// boxed (`Box<dyn Fn() -> _>`), since each batch index's closure
    /// closes over a *different* expert's tensor name and so has its
    /// own distinct, unnameable type; a plain `&[impl Fn() -> _]` can't
    /// hold a mix of those. `f32_w_batch[i]` is only ever called when
    /// `keys[i]` misses the GPU weight cache *and* either this tensor is
    /// `f32` on disk or its BF16 widen itself failed. `int8_w_batch[i]`
    /// (issue #118) is tried first per index, same order and reasoning
    /// as `Matmul::matmul_wt_cached_bf16_or_f32`'s own single-call `int8_w`.
    // 9 parameters, same clippy allowance and the same reasoning as
    // `matmul_wt_cached_bf16_or_f32`'s own: every parameter here is its
    // own distinct, meaningful piece of the call. `int8_w_batch`'s own
    // `Box<dyn Fn() -> Option<(Wi, Ws)> + '_>` type also trips clippy's
    // complexity lint -- same shape as `bf16_w_batch`'s own `Option<Wb>`
    // closure, just a pair instead of a single value (int8 needs both
    // the data and its per-row scales), not a sign this needs factoring
    // into a named type for two call sites.
    //
    // `native_layout`: see `GpuMatmul::run_batched_sgemm`'s own doc
    // comment. Every pre-#134 caller passes `false` (no behavior
    // change); gpt-oss's `moe_single_token_batched_gpu` is the one
    // `true` caller, and must use a cache key distinct from any other
    // call site that might cache the *same* underlying tensor under
    // `false` (e.g. its own `expert_mlp`'s single-call path, for
    // `total_tn > 1`) -- the two layouts are not interchangeable bytes,
    // and this dispatcher's cache doesn't know which layout a given key
    // was last populated under.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn try_matmul_wt_batched_cached_bf16_or_f32<Wf, Wb, Wi, Ws>(
        &self,
        a_batch: &[&[f32]],
        keys: &[&str],
        int8_w_batch: &[Box<dyn Fn() -> Option<(Wi, Ws)> + '_>],
        bf16_w_batch: &[Box<dyn Fn() -> Option<Wb> + '_>],
        f32_w_batch: &[Box<dyn Fn() -> Wf + '_>],
        t: usize,
        n: usize,
        m: usize,
        native_layout: bool,
    ) -> Option<Vec<Vec<f32>>>
    where
        Wf: std::ops::Deref<Target = [f32]>,
        Wb: std::ops::Deref<Target = [u16]>,
        Wi: std::ops::Deref<Target = [i8]>,
        Ws: std::ops::Deref<Target = [f32]>,
    {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.matmul_wt_batched_cached_bf16_or_f32(a_batch, keys, int8_w_batch, bf16_w_batch, f32_w_batch, t, n, m, native_layout) {
                Ok(y) => return Some(y),
                Err(e) => tracing::warn!(error = %e, "GPU batched int8/bf16/f32 matmul failed for this call; falling back to the CPU per-item path"),
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (a_batch, keys, int8_w_batch, bf16_w_batch, f32_w_batch, t, n, m, native_layout);
        }
        None
    }

    /// Direct-BF16 sibling of
    /// [`Matmul::try_matmul_wt_batched_cached_bf16_or_f32`] -- issue
    /// #134's experimental "step 2" follow-up, see
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_native`]'s own doc
    /// comment for the full rationale (an `nsys` trace found the BF16
    /// weight-widen kernel consuming more real GPU time than every
    /// cuBLAS call combined) and why this is a narrower, BF16-only
    /// dispatcher rather than a new branch inside the existing
    /// int8/bf16/f32 one. `None` whenever there's no GPU active, any
    /// batch index isn't BF16 on disk, or the call itself fails --
    /// every case the caller already has its own unmodified fallback
    /// for (that same pre-existing `try_matmul_wt_batched_cached_bf16_or_f32`),
    /// kept side by side specifically so the two can be A/B compared.
    /// Not wired into any call site by default; `gpt_oss.rs` is the
    /// only intended caller, gated behind its own opt-in env var.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn try_matmul_wt_batched_cached_bf16_native<Wb>(&self, a_batch: &[&[f32]], keys: &[&str], bf16_w_batch: &[Box<dyn Fn() -> Option<Wb> + '_>], t: usize, n: usize, m: usize, native_layout: bool) -> Option<Vec<Vec<f32>>>
    where
        Wb: std::ops::Deref<Target = [u16]>,
    {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.matmul_wt_batched_cached_bf16_native(a_batch, keys, bf16_w_batch, t, n, m, native_layout) {
                Some(Ok(y)) => return Some(y),
                Some(Err(e)) => tracing::warn!(error = %e, "GPU direct-BF16 batched matmul failed for this call; falling back to the widen-then-f32 path"),
                None => {}
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (a_batch, keys, bf16_w_batch, t, n, m, native_layout);
        }
        None
    }

    /// MXFP4-native sibling of
    /// [`Matmul::try_matmul_wt_batched_cached_bf16_native`] -- issue
    /// #134 point 3 step 2, see
    /// [`GpuMatmul::matmul_wt_batched_cached_mxfp4_native`]'s own doc
    /// comment for the full rationale (the real GPU kernel step the
    /// already-validated loader/decode-math step, #134 point 3 step 1,
    /// was waiting on). `None` whenever there's no GPU active, the
    /// MXFP4->BF16 kernel didn't compile on this machine, any batch
    /// index isn't MXFP4-backed, or the call itself fails -- every
    /// case the caller already has its own unmodified fallback for
    /// (the existing int8/bf16/f32 chain, already hardware-verified
    /// end to end against this exact checkpoint). Not wired into any
    /// call site by default; `gpt_oss.rs` is the only intended caller,
    /// gated behind its own opt-in env var, kept side by side with
    /// the existing fallback specifically so the two can be A/B
    /// compared.
    ///
    /// Numerically **not** expected to match the existing F32-cache
    /// fallback bit-for-bit, for the same reason
    /// `try_matmul_wt_batched_cached_bf16_native`'s own doc comment
    /// gives: this path narrows the *activation* to BF16 too (cuBLAS
    /// requires matching A/B dtypes), a strictly lower-precision
    /// computation than the fallback's `f32`-throughout one. A caller
    /// verifying this path's output against that fallback needs a
    /// BF16-precision tolerance, not exact equality.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn try_matmul_wt_batched_cached_mxfp4_native<Wbytes>(&self, a_batch: &[&[f32]], keys: &[&str], mxfp4_w_batch: &[Box<dyn Fn() -> Option<(Wbytes, Wbytes)> + '_>], t: usize, n: usize, m: usize, native_layout: bool) -> Option<Vec<Vec<f32>>>
    where
        Wbytes: std::ops::Deref<Target = [u8]>,
    {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.matmul_wt_batched_cached_mxfp4_native(a_batch, keys, mxfp4_w_batch, t, n, m, native_layout) {
                Some(Ok(y)) => return Some(y),
                Some(Err(e)) => tracing::warn!(error = %e, "GPU MXFP4-native batched matmul failed for this call; falling back to the existing int8/bf16/f32 path"),
                None => {}
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (a_batch, keys, mxfp4_w_batch, t, n, m, native_layout);
        }
        None
    }

    /// Diagnostic-only, read-only peek at whether `key` is currently
    /// resident in the GPU BF16 weight cache -- issue #134's own
    /// `MoeKeyDiag` (`gpt_oss.rs`), gated behind an explicit opt-in env
    /// var precisely because this is an *extra* lock acquisition on
    /// top of whatever the real dispatch call for this same key is
    /// about to take, not something to pay by default. Never counts as
    /// a hit and never touches recency -- see
    /// [`GpuMatmul::contains_bf16`]'s own doc comment.
    pub fn gpu_cache_contains_bf16(&self, key: &str) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().is_some_and(|g| g.contains_bf16(key))
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = key;
            false
        }
    }

    /// Cumulative `(hits, misses, miss_bytes)` on the GPU weight cache
    /// since this `Matmul` was constructed, or `None` on the CPU path
    /// (no GPU feature, no device, or `use_gpu = false`) -- issue #103's
    /// own instrumentation, exposed here so a caller (`qwen3.rs`'s
    /// `forward_batch`) can log it without needing `#[cfg(feature =
    /// "gpu")]` itself.
    pub fn gpu_cache_stats(&self) -> Option<(u64, u64, u64)> {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().map(GpuMatmul::cache_stats)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Cumulative `(upload_ns, gemm_ns, dtoh_ns, convert_ns, prep_ns)` on
    /// the GPU path, or `None` on the CPU path (issue #103, `convert_ns`
    /// added by #111, `prep_ns` by #134) -- see `GpuMatmul::timing_stats`'s
    /// own doc comment for what each phase covers and why it isn't a
    /// clean split of "real" compute time.
    pub fn gpu_timing_stats(&self) -> Option<(u64, u64, u64, u64, u64)> {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().map(GpuMatmul::timing_stats)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// `GpuMatmul::bf16_native_narrow_ns`'s own passthrough, `None` on
    /// the CPU path -- see that method's doc comment for why this is a
    /// separate accessor instead of a sixth element of
    /// [`Matmul::gpu_timing_stats`]'s own tuple.
    pub fn gpu_bf16_native_narrow_ns(&self) -> Option<u64> {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().map(GpuMatmul::bf16_native_narrow_ns)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// `GpuMatmul::mxfp4_native_kernel_calls`'s own passthrough, `None`
    /// on the CPU path -- see that method's doc comment for why this
    /// positive counter, not a fallback warning's absence, is the real
    /// evidence the MXFP4-native kernel path ran.
    pub fn gpu_mxfp4_native_kernel_calls(&self) -> Option<u64> {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().map(GpuMatmul::mxfp4_native_kernel_calls)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Diagnostic-only, read-only peek at whether `key` is currently
    /// resident in the GPU MXFP4 weight cache -- same rationale as
    /// [`Matmul::gpu_cache_contains_bf16`]'s own doc comment, just for
    /// [`GpuMatmul::weight_cache_mxfp4`] instead of the BF16 cache:
    /// `MoeKeyDiag`'s existing BF16-cache check is meaningless for an
    /// MXFP4-backed expert on the MXFP4-native kernel path, which
    /// never touches the BF16 cache at all.
    pub fn gpu_cache_contains_mxfp4(&self, key: &str) -> bool {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().is_some_and(|g| g.contains_mxfp4(key))
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = key;
            false
        }
    }

    /// The BF16 weight cache's own currently-configured byte budget, or
    /// `None` on the CPU path -- see `GpuMatmul::weight_cache_bf16_budget_bytes`'s
    /// own doc comment.
    pub fn gpu_cache_bf16_budget_bytes(&self) -> Option<u64> {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_deref().map(GpuMatmul::weight_cache_bf16_budget_bytes)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// GPU/CPU dispatcher for `ops::causal_gqa_attention` (issue #153,
    /// see this module's own doc comment) -- every arch module's
    /// `forward`/`forward_batch` calls this instead of
    /// `ops::causal_gqa_attention` directly, the same way they already
    /// call this struct's other methods instead of `ops::matmul_wt`
    /// directly. `k_all`/`v_all` are the caller's *already-appended*
    /// host `Vec<f32>` KV cache (same contract as
    /// `ops::causal_gqa_attention` itself); `gpu_cache` is that same
    /// caller's own `LayerCache`'s device-mirror field, reconciled
    /// against `k_all`/`v_all` on the GPU path and left untouched
    /// (always `None`) on the CPU path. A GPU call that fails resets
    /// `gpu_cache` to `None` (so the next call resyncs cleanly, exactly
    /// the same "device and host might disagree now" case a `LayerCache`
    /// `Clone` already has to handle) and falls back to the CPU for that
    /// one call -- same "degrade, don't crash" posture as every other GPU
    /// call in this file.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attention(&self, q: &[f32], k_all: &[f32], v_all: &[f32], gpu_cache: &mut Option<GpuKvCache>, tn: usize, heads: usize, kv_heads: usize, head_dim: usize, start_pos: usize, window: Option<usize>, sinks: Option<&[f32]>) -> Vec<f32> {
        #[cfg(feature = "gpu")]
        {
            if let Some(gpu) = &self.gpu {
                match gpu.causal_gqa_attention(q, k_all, v_all, gpu_cache, tn, heads, kv_heads, head_dim, start_pos, window, sinks) {
                    Ok(att) => return att,
                    Err(e) => {
                        tracing::warn!(error = %e, "GPU causal attention failed for this call; falling back to the CPU");
                        *gpu_cache = None;
                    }
                }
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = gpu_cache;
        }
        crate::ops::causal_gqa_attention(q, k_all, v_all, tn, heads, kv_heads, head_dim, start_pos, window, sinks)
    }

    /// GPU/CPU dispatcher for `ops::rmsnorm` (issue #163, see this
    /// module's own doc comment) -- same "every arch module calls this
    /// instead of `ops::rmsnorm` directly" shape as
    /// [`Matmul::causal_gqa_attention`] above. A GPU call that fails
    /// logs a warning and falls back to the CPU for that one call, same
    /// "degrade, don't crash" posture as every other GPU call in this
    /// file.
    pub fn rmsnorm(&self, x: &[f32], t: usize, d: usize, weight: &[f32], eps: f32, unit_offset: bool) -> Vec<f32> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.rmsnorm(x, t, d, weight, eps, unit_offset) {
                Ok(y) => return y,
                Err(e) => tracing::warn!(error = %e, "GPU RMSNorm failed for this call; falling back to the CPU"),
            }
        }
        crate::ops::rmsnorm(x, t, d, weight, eps, unit_offset)
    }

    /// GPU/CPU dispatcher for `ops::apply_rope` (issue #163, see this
    /// module's own doc comment) -- same shape and fallback posture as
    /// [`Matmul::rmsnorm`] above. In-place, exactly like
    /// `ops::apply_rope`'s own contract: on a GPU failure, `x` is left
    /// untouched (the GPU path never partially mutates it -- see
    /// [`GpuMatmul::apply_rope`]'s own doc comment) and the CPU path
    /// then rotates it instead, so this never leaves `x` in a mixed
    /// half-rotated state either way.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope(&self, x: &mut [f32], t: usize, n_heads: usize, head_dim: usize, start_pos: usize, theta: f32, scaling: Option<&crate::ops::RopeScaling>) {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.apply_rope(x, t, n_heads, head_dim, start_pos, theta, scaling) {
                Ok(()) => return,
                Err(e) => tracing::warn!(error = %e, "GPU RoPE failed for this call; falling back to the CPU"),
            }
        }
        crate::ops::apply_rope(x, t, n_heads, head_dim, start_pos, theta, scaling)
    }
}

#[cfg(feature = "gpu")]
pub struct GpuMatmul {
    ctx: Arc<CudaContext>,
    blas: CudaBlas,
    /// Stashed from the constructor's own argument (issue #111) so a
    /// live budget can be recomputed on demand, later, against whatever
    /// free VRAM genuinely exists *then* -- not just once, up front, the
    /// way the single pre-#111 cache's fixed `budget_bytes` was. See
    /// [`GpuMatmul::live_combined_budget_bytes`].
    max_vram_pct: u8,
    /// Device-resident weight uploads, keyed by the caller-supplied tensor
    /// name (see this module's doc comment for why a name and not `w`'s
    /// host pointer). `Arc` because `CudaSlice` itself isn't `Clone` --
    /// a lookup hit clones the `Arc` (a refcount bump) rather than the
    /// underlying device buffer. Bounded and LRU-evicting (issue #96,
    /// see `cache.rs`'s own doc comment). Holds weights that are F32 on
    /// disk, or that were BF16 and widened to F32 before #111 existed;
    /// since #111, a BF16-on-disk weight instead goes to
    /// `weight_cache_bf16` below, uploaded at its native, half-sized
    /// precision.
    weight_cache: Mutex<BoundedCache<String, Arc<CudaSlice<f32>>>>,
    /// Device-resident *raw BF16 bit pattern* uploads (issue #111) --
    /// one `u16` per element, never widened to `f32` on the host at all.
    /// Kept as a genuinely separate cache from `weight_cache` above
    /// rather than one cache mixing both element types, because a
    /// `BoundedCache<K, V>` is monomorphic in `V` (`Arc<CudaSlice<f32>>`
    /// vs. `Arc<CudaSlice<u16>>` are different, unrelated types) -- see
    /// [`GpuMatmul::live_combined_budget_bytes`] for how these two
    /// caches share one real VRAM budget despite being separate
    /// instances.
    weight_cache_bf16: Mutex<BoundedCache<String, Arc<CudaSlice<u16>>>>,
    /// Device-resident *raw int8 bit pattern plus per-row scale* uploads
    /// (issue #118) -- the int8 mirror of `weight_cache_bf16` above, for
    /// a weight that was quantized by `ModelWeights::quantize`
    /// (`--quantize`) rather than BF16 on disk. A quarter of
    /// `weight_cache`'s own per-element cost, half of
    /// `weight_cache_bf16`'s. See [`GpuMatmul::live_combined_budget_bytes`]
    /// for how all three caches share one real VRAM budget.
    weight_cache_int8: Mutex<BoundedCache<String, Arc<Int8Upload>>>,
    /// Device-resident *raw packed MXFP4 nibbles plus per-block scale
    /// bytes* uploads (issue #134 point 3 step 2) -- roughly a quarter
    /// of `weight_cache_bf16`'s own per-element cost (4.25 bits vs 16),
    /// an eighth of `weight_cache`'s (vs 32). See
    /// [`GpuMatmul::live_combined_budget_bytes`] for how all four
    /// caches share one real VRAM budget.
    weight_cache_mxfp4: Mutex<BoundedCache<String, Arc<Mxfp4Upload>>>,
    /// Cumulative `cached_upload` hit/miss counts and miss bytes (issue
    /// #103 -- profiling the single-request GPU decode path instead of
    /// guessing at it a second time, same posture as #90). Relaxed
    /// atomics: these are read-mostly diagnostics, not synchronization
    /// points, and callers only care about approximate cumulative totals
    /// logged once per forward pass, not an exact happens-before order
    /// with the uploads themselves.
    cache_hits: std::sync::atomic::AtomicU64,
    cache_misses: std::sync::atomic::AtomicU64,
    cache_miss_bytes: std::sync::atomic::AtomicU64,
    /// Cumulative nanoseconds spent in each phase of every GPU matmul
    /// call, across both `matmul_wt_cached` and `matmul_wt_batched_cached`
    /// (issue #103, directly answering an independent review's request
    /// not to attribute a whole call's time to one guessed cause):
    /// `upload_ns` is host->device copy time for a cache *miss* only (a
    /// hit skips the upload entirely, see `cached_upload`); `gemm_ns`
    /// wraps the cuBLAS call itself; `dtoh_ns` wraps copying results back
    /// to the host. **Not a clean 3-way split of "real" compute time**:
    /// cuBLAS dispatches a kernel to the stream asynchronously, so
    /// `gemm_ns` mostly measures *launch* overhead, not how long the
    /// device actually spends computing -- `clone_dtoh` has to wait for
    /// that kernel to finish before it can read the result, so the
    /// actual device compute time is folded into `dtoh_ns`, not
    /// `gemm_ns`, however misleading that split sounds from the names
    /// alone. Reported as measured, not relabeled to look cleaner than
    /// it is. A call's own total minus these three (four, counting
    /// `convert_ns` below) is whatever's left over -- cache
    /// lookup/bookkeeping, pointer-array construction for the batched
    /// path, host-side `a`/`w` slice setup -- not timed individually,
    /// since none of those involve the device at all.
    upload_ns: std::sync::atomic::AtomicU64,
    gemm_ns: std::sync::atomic::AtomicU64,
    dtoh_ns: std::sync::atomic::AtomicU64,
    /// Cumulative nanoseconds spent launching [`GpuMatmul::bf16_to_f32`]
    /// (issue #111) -- `matmul_wt_bf16_cached`'s own extra phase beyond
    /// `matmul_wt_cached`'s three above, zero on every call that never
    /// touches a BF16-on-disk tensor. Same "launch overhead, not real
    /// device time" caveat as `gemm_ns`'s own doc comment: the actual
    /// widening happens asynchronously on the stream, folded into
    /// `gemm_ns`'s own wait (the very next op on the same stream) rather
    /// than counted here.
    convert_ns: std::sync::atomic::AtomicU64,
    /// Cumulative nanoseconds spent calling a caller's own `bf16_w`/
    /// `int8_w` closure on a genuine cache miss (issue #134's RunPod
    /// profiling session, 2026-12-29) -- for most families that closure
    /// is a cheap zero-copy view (near-zero here), but for one whose
    /// closure does real CPU work instead (gpt-oss's fused per-expert
    /// tensors: fetch the raw BF16 bits, then transpose them, up to
    /// ~47.5MiB per miss), this was previously part of the unaccounted
    /// "whatever's left over" `upload_ns`/`gemm_ns`/`dtoh_ns`/
    /// `convert_ns`'s own doc comment already warned about, not
    /// measured at all -- found by profiling gpt-oss's single-token GPU
    /// decode and seeing `experts_ms` far exceed the sum of those four
    /// counters (on an RTX 4090 pod: ~2187ms/step measured `experts_ms`
    /// against only ~455ms/step across all four, leaving ~79% of that
    /// category's own time completely unaccounted until this field was
    /// added). Only wraps the two call sites a real miss can reach
    /// (`matmul_wt_cached_bf16_or_f32`'s single-call `bf16_w()`/
    /// `matmul_wt_batched_cached_bf16_or_f32`'s per-index
    /// `bf16_w_batch[i]()`/`int8_w_batch[i]()`) -- a cache *hit* never
    /// calls the closure at all (see `peek_bf16`'s own doc comment), so
    /// this is genuinely miss-only work, same contract as `upload_ns`.
    prep_ns: std::sync::atomic::AtomicU64,
    /// Host-side time spent narrowing an activation row from `f32` to
    /// raw BF16 bits ([`crate::ops::f32_slice_to_bf16_bits`]), inside
    /// [`GpuMatmul::run_batched_gemm_bf16_native`] -- issue #134's
    /// direct-BF16 GEMM path (see
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_native`]'s own doc
    /// comment). Deliberately *not* folded into the shared
    /// `upload_ns`/`gemm_ns`/`dtoh_ns`/`convert_ns`/`prep_ns` tuple
    /// [`GpuMatmul::timing_stats`] already exposes to every GPU-capable
    /// family: that tuple's shape is relied on by more than one family
    /// (`qwen3.rs` and `gpt_oss.rs` both destructure it positionally),
    /// and this counter only ever moves on gpt-oss's own opt-in
    /// experimental path -- exposed instead through its own narrowly-
    /// scoped accessor, read only by `gpt_oss.rs`, so adding it touches
    /// no other family's code at all. Stays `0` for the lifetime of any
    /// call that doesn't go through that path, same "only real work
    /// counts" contract as every other counter here.
    bf16_native_narrow_ns: std::sync::atomic::AtomicU64,
    /// Issue #134 review fix (2027-01-02): a user review pointed out
    /// that the fallback warning's *absence* in a run's log doesn't by
    /// itself prove the MXFP4-native kernel path actually ran --
    /// `matmul_wt_batched_cached_mxfp4_native` bowing out to `None`
    /// (not all indices MXFP4-backed, or the widen kernel never
    /// compiled) produces no warning either, since that's a normal,
    /// silent "this call doesn't apply here" path, not a failure. This
    /// counter is the positive signal instead: incremented only on
    /// [`GpuMatmul::matmul_wt_batched_cached_mxfp4_native`]'s own
    /// `Ok(..)` return, i.e. only when the kernel actually launched and
    /// the GEMM actually ran through it -- a run where this stays `0`
    /// took the kernel path zero times, regardless of what the log
    /// does or doesn't say about fallbacks.
    mxfp4_native_kernel_calls: std::sync::atomic::AtomicU64,
    /// Compiled once, lazily tolerant of failure, at construction time
    /// (issue #111, see this module's own doc comment) -- `None` when
    /// `nvrtc` itself, or compiling/loading/looking up this specific
    /// kernel, didn't work on this machine (logged once, in
    /// [`GpuMatmul::new`], not repeated per call): every BF16-on-disk
    /// tensor then degrades to [`GpuMatmul::matmul_wt_cached`]'s own
    /// `f32` path instead, a real GPU still being used, just without
    /// this specific optimization.
    bf16_to_f32: Option<CudaFunction>,
    /// Same contract as `bf16_to_f32` above, for
    /// [`INT8_BITS_TO_F32_KERNEL_SRC`] (issue #118): `None` on the same
    /// `nvrtc`-unavailable failure, in which case a quantized weight
    /// degrades to [`GpuMatmul::matmul_wt_cached`]'s own `f32` path
    /// (today's behavior) instead of this one.
    int8_to_f32: Option<CudaFunction>,
    /// Same tolerate-`nvrtc`-failure contract as `bf16_to_f32`/
    /// `int8_to_f32` above, for [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`]
    /// (issue #153): `None` on the same `nvrtc`-unavailable failure, in
    /// which case [`Matmul::causal_gqa_attention`] falls back to
    /// [`ops::causal_gqa_attention`](crate::ops::causal_gqa_attention) on
    /// the CPU for every call, same as a real launch/runtime error would.
    causal_gqa_attention: Option<CudaFunction>,
    /// Same tolerate-`nvrtc`-failure contract as `causal_gqa_attention`
    /// above, for [`RMSNORM_KERNEL_SRC`] (issue #163): `None` on the same
    /// `nvrtc`-unavailable failure, in which case
    /// [`Matmul::rmsnorm`] falls back to
    /// [`ops::rmsnorm`](crate::ops::rmsnorm) on the CPU for every call.
    rmsnorm: Option<CudaFunction>,
    /// Same tolerate-`nvrtc`-failure contract as `rmsnorm` above, for
    /// [`APPLY_ROPE_KERNEL_SRC`] (issue #163): `None` on the same
    /// `nvrtc`-unavailable failure, in which case
    /// [`Matmul::apply_rope`] falls back to
    /// [`ops::apply_rope`](crate::ops::apply_rope) on the CPU for every
    /// call.
    apply_rope: Option<CudaFunction>,
    /// Same tolerate-`nvrtc`-failure contract as the others above, for
    /// [`MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC`] (issue #134 point 3
    /// step 2): `None` on the same `nvrtc`-unavailable failure, in
    /// which case [`Matmul::try_matmul_wt_batched_cached_mxfp4_native`]
    /// returns `None` for every call, same as a real launch/runtime
    /// error would -- the caller's own existing fallback chain (the
    /// F32-cache path already validated end to end) still works either
    /// way.
    mxfp4_to_bf16_bits: Option<CudaFunction>,
}

/// A quantized weight's device-resident upload (issue #118): the raw
/// int8 byte pattern (uploaded as `u8` -- see
/// [`INT8_BITS_TO_F32_KERNEL_SRC`]'s own doc comment for why a bit
/// pattern, not a value, conversion) plus its per-row `f32` scale,
/// mirroring `QuantizedTensor`'s own two-part shape on the host
/// (`safetensors.rs`). Kept as one struct, not two independent caches
/// the way `weight_cache`/`weight_cache_bf16` are two different element
/// types, because these two buffers are only ever useful *together*
/// (the widening kernel needs both) and must be evicted *together* --
/// a `BoundedCache` already evicts a whole entry atomically, which a
/// pair of separately-keyed caches would not guarantee.
#[cfg(feature = "gpu")]
struct Int8Upload {
    data: CudaSlice<u8>,
    scales: CudaSlice<f32>,
}

/// An MXFP4-packed expert's device-resident upload (issue #134 point 3
/// step 2): the raw packed nibbles (`blocks`) and per-block scale bytes
/// (`scales`), both uploaded and cached completely as-is -- no
/// host-side or device-side decode of any kind happens for either
/// buffer at upload time, same "no decode on a hit or a miss" posture
/// as [`Int8Upload`]'s own doc comment. Kept as one struct for the
/// same reason `Int8Upload` is: these two buffers are only ever useful
/// together (the widening kernel needs both) and must be evicted
/// together.
#[cfg(feature = "gpu")]
struct Mxfp4Upload {
    blocks: CudaSlice<u8>,
    scales: CudaSlice<u8>,
}

#[cfg(feature = "gpu")]
impl GpuMatmul {
    /// Fails if device 0 can't be initialized (no GPU, or a busy/unsupported
    /// device) -- a caller falls back to `ops::matmul_wt` on `Err`, same as
    /// any other "GPU not actually usable" outcome. Callers must check
    /// [`available`] first, not just handle `Err` here: unlike this
    /// function, `CudaContext::new` itself *panics*, rather than returning
    /// `Err`, when `libcuda.so` can't even be found to load (see
    /// `available`'s own doc comment) -- `available` is the one safe probe
    /// for that case, this constructor is not.
    ///
    /// `max_vram_pct` sizes the weight cache's budget as that percentage
    /// of the device's *free* VRAM right now, via `mem_get_info` -- not
    /// 100%, deliberately: the per-call activation buffers
    /// (`a_dev`/`y_dev` in `matmul_wt`/`matmul_wt_cached`) are never
    /// cached and are allocated fresh on every single call, so headroom
    /// below the cache's own budget has to be left for those (and for any
    /// concurrent call's own activations under `--continuous-batching`/
    /// `--max-concurrent`) or caching weights "successfully" up to 100%
    /// would just move the `CUDA_ERROR_OUT_OF_MEMORY` failure from the
    /// weight upload to the very next activation allocation instead.
    pub fn new(max_vram_pct: u8) -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA device init failed: {e:?}"))?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream).map_err(|e| format!("cuBLAS init failed: {e:?}"))?;
        let (free_bytes, total_bytes) = ctx.mem_get_info().map_err(|e| format!("VRAM query failed: {e:?}"))?;
        let budget_bytes = free_bytes as u64 * max_vram_pct.min(100) as u64 / 100;
        tracing::info!(
            free_mb = free_bytes / 1_000_000,
            total_mb = total_bytes / 1_000_000,
            budget_mb = budget_bytes / 1_000_000,
            "GPU weight cache budget"
        );
        // Tolerated, not propagated as this constructor's own `Err`
        // (issue #111, see this module's own doc comment): a working
        // CUDA driver (already confirmed above, or this function would
        // already have returned) doesn't guarantee the CUDA *toolkit*
        // nvrtc ships with is also installed -- degrading just this one
        // optimization, rather than GPU offload entirely, over that gap.
        let bf16_to_f32 = match cudarc::nvrtc::compile_ptx_with_opts(BF16_BITS_TO_F32_KERNEL_SRC, Default::default())
            .map_err(|e| format!("nvrtc compile failed: {e:?}"))
            .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("module load failed: {e:?}")))
            .and_then(|module| module.load_function("bf16_bits_to_f32").map_err(|e| format!("function lookup failed: {e:?}")))
        {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(error = %e, "BF16->F32 GPU conversion kernel unavailable; BF16-on-disk weights will fall back to the host-decode GPU f32 path");
                None
            }
        };
        // Same tolerate-and-degrade posture as `bf16_to_f32` above
        // (issue #118's own mirror of #111).
        let int8_to_f32 = match cudarc::nvrtc::compile_ptx_with_opts(INT8_BITS_TO_F32_KERNEL_SRC, Default::default())
            .map_err(|e| format!("nvrtc compile failed: {e:?}"))
            .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("module load failed: {e:?}")))
            .and_then(|module| module.load_function("int8_bits_to_f32").map_err(|e| format!("function lookup failed: {e:?}")))
        {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(error = %e, "INT8->F32 GPU conversion kernel unavailable; quantized weights will fall back to the host-decode GPU f32 path");
                None
            }
        };
        // Same tolerate-and-degrade posture as `bf16_to_f32`/`int8_to_f32`
        // above (issue #153): a working CUDA driver with no `nvrtc`
        // toolkit degrades attention straight to `ops::causal_gqa_attention`
        // on the CPU instead of losing GPU offload entirely over this one
        // kernel.
        let causal_gqa_attention = match cudarc::nvrtc::compile_ptx_with_opts(CAUSAL_GQA_ATTENTION_KERNEL_SRC, Default::default())
            .map_err(|e| format!("nvrtc compile failed: {e:?}"))
            .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("module load failed: {e:?}")))
            .and_then(|module| module.load_function("causal_gqa_attention").map_err(|e| format!("function lookup failed: {e:?}")))
        {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(error = %e, "causal GQA attention GPU kernel unavailable; attention will fall back to the CPU");
                None
            }
        };
        // Same tolerate-and-degrade posture as `causal_gqa_attention`
        // above (issue #163's own two kernels).
        let rmsnorm = match cudarc::nvrtc::compile_ptx_with_opts(RMSNORM_KERNEL_SRC, Default::default())
            .map_err(|e| format!("nvrtc compile failed: {e:?}"))
            .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("module load failed: {e:?}")))
            .and_then(|module| module.load_function("rmsnorm").map_err(|e| format!("function lookup failed: {e:?}")))
        {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(error = %e, "RMSNorm GPU kernel unavailable; normalization will fall back to the CPU");
                None
            }
        };
        let apply_rope = match cudarc::nvrtc::compile_ptx_with_opts(APPLY_ROPE_KERNEL_SRC, Default::default())
            .map_err(|e| format!("nvrtc compile failed: {e:?}"))
            .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("module load failed: {e:?}")))
            .and_then(|module| module.load_function("apply_rope").map_err(|e| format!("function lookup failed: {e:?}")))
        {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(error = %e, "RoPE GPU kernel unavailable; RoPE will fall back to the CPU");
                None
            }
        };
        // Same tolerate-and-degrade posture as every kernel above
        // (issue #134 point 3 step 2).
        let mxfp4_to_bf16_bits = match cudarc::nvrtc::compile_ptx_with_opts(MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC, Default::default())
            .map_err(|e| format!("nvrtc compile failed: {e:?}"))
            .and_then(|ptx| ctx.load_module(ptx).map_err(|e| format!("module load failed: {e:?}")))
            .and_then(|module| module.load_function("mxfp4_blocks_to_bf16_bits").map_err(|e| format!("function lookup failed: {e:?}")))
        {
            Ok(f) => Some(f),
            Err(e) => {
                tracing::warn!(error = %e, "MXFP4->BF16 GPU conversion kernel unavailable; MXFP4 weights will fall back to the host-decode GPU f32 path");
                None
            }
        };
        Ok(Self {
            ctx,
            blas,
            max_vram_pct,
            // All four start at this same construction-time figure;
            // it's only ever a starting point now, not the real ceiling
            // any of them enforces -- the first `cached_upload`/
            // `cached_upload_bf16`/`cached_upload_int8`/
            // `cached_upload_mxfp4` call on any one of them immediately
            // overwrites it with [`GpuMatmul::live_combined_budget_bytes`]'s
            // own, freshly-queried figure before actually inserting.
            weight_cache: Mutex::new(BoundedCache::new(budget_bytes)),
            weight_cache_bf16: Mutex::new(BoundedCache::new(budget_bytes)),
            weight_cache_int8: Mutex::new(BoundedCache::new(budget_bytes)),
            weight_cache_mxfp4: Mutex::new(BoundedCache::new(budget_bytes)),
            cache_hits: std::sync::atomic::AtomicU64::new(0),
            cache_misses: std::sync::atomic::AtomicU64::new(0),
            cache_miss_bytes: std::sync::atomic::AtomicU64::new(0),
            upload_ns: std::sync::atomic::AtomicU64::new(0),
            gemm_ns: std::sync::atomic::AtomicU64::new(0),
            dtoh_ns: std::sync::atomic::AtomicU64::new(0),
            convert_ns: std::sync::atomic::AtomicU64::new(0),
            prep_ns: std::sync::atomic::AtomicU64::new(0),
            bf16_native_narrow_ns: std::sync::atomic::AtomicU64::new(0),
            mxfp4_native_kernel_calls: std::sync::atomic::AtomicU64::new(0),
            bf16_to_f32,
            int8_to_f32,
            causal_gqa_attention,
            rmsnorm,
            apply_rope,
            mxfp4_to_bf16_bits,
        })
    }

    /// Cumulative `(hits, misses, miss_bytes)` since this `GpuMatmul` was
    /// constructed (issue #103). `miss_bytes` is the total size, in
    /// bytes, of every tensor a cache miss had to decode-and-upload --
    /// a proxy for how much BF16->F32 host decode + host->device copy
    /// work the cache's misses cost, not just how many there were.
    pub fn cache_stats(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.cache_hits.load(Relaxed), self.cache_misses.load(Relaxed), self.cache_miss_bytes.load(Relaxed))
    }

    /// Cumulative `(upload_ns, gemm_ns, dtoh_ns, convert_ns, prep_ns)`
    /// since this `GpuMatmul` was constructed (issue #103, `convert_ns`
    /// added by #111, `prep_ns` added by #134's RunPod profiling
    /// session) -- see the fields' own doc comment for what each covers.
    pub fn timing_stats(&self) -> (u64, u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.upload_ns.load(Relaxed), self.gemm_ns.load(Relaxed), self.dtoh_ns.load(Relaxed), self.convert_ns.load(Relaxed), self.prep_ns.load(Relaxed))
    }

    /// Cumulative nanoseconds since construction spent narrowing
    /// activations to BF16 for the direct-BF16 GEMM path -- see
    /// `bf16_native_narrow_ns`'s own doc comment on why this is a
    /// separate accessor rather than a sixth element of
    /// [`GpuMatmul::timing_stats`]'s own tuple.
    pub fn bf16_native_narrow_ns(&self) -> u64 {
        self.bf16_native_narrow_ns.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Cumulative count of successful
    /// [`GpuMatmul::matmul_wt_batched_cached_mxfp4_native`] calls since
    /// construction -- see `mxfp4_native_kernel_calls`'s own doc
    /// comment for why this, not the absence of a fallback warning, is
    /// the real evidence that the MXFP4-native kernel path ran.
    pub fn mxfp4_native_kernel_calls(&self) -> u64 {
        self.mxfp4_native_kernel_calls.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// `weight_cache_bf16`'s own currently-configured byte budget
    /// (issue #134's locality-diagnostic follow-up: a trace-based
    /// policy simulation needs the *same* budget the real cache
    /// enforced to be a fair comparison). Not `weight_cache`'s or
    /// `weight_cache_int8`'s own budget -- gpt-oss's MoE experts live
    /// exclusively in the BF16 cache, never the F32 or INT8 ones (see
    /// `expert_mlp`/`moe_single_token_batched_gpu`'s own calls, which
    /// only ever pass a BF16 closure for the weight that matters here).
    /// This is the budget as last set by `set_budget_bytes` on an
    /// insert, not necessarily identical to what
    /// `live_combined_budget_bytes` would compute for this exact
    /// instant -- close enough for a diagnostic snapshot, not meant to
    /// be read on every call the way the cache's own live recompute is.
    pub fn weight_cache_bf16_budget_bytes(&self) -> u64 {
        self.weight_cache_bf16.lock().unwrap().budget_bytes()
    }

    /// The byte budget `weight_cache`, `weight_cache_bf16` and (issue
    /// #118) `weight_cache_int8` should *together* respect right now
    /// (issue #111) -- re-queried fresh via `mem_get_info` on every
    /// single call, not a figure fixed once at construction time the
    /// way the original single-cache budget was. Three independent
    /// `BoundedCache` instances drawing on one real GPU's VRAM need a
    /// shared notion of "how much is really free right now" that reacts
    /// to pressure none of the three caches' own `used_bytes`
    /// bookkeeping can see by itself: the other two caches' own growth,
    /// a concurrent request's activation buffers under
    /// `--continuous-batching`/`--max-concurrent`, or another process
    /// entirely on the same device -- a fixed, startup-time split (e.g.
    /// a third of the budget to each) could neither grow past its own
    /// share when the other two stay nearly empty, nor shrink in
    /// response to real pressure that only shows up later. (#118 only
    /// extends this from two callers to three; the formula itself
    /// doesn't care how many caches share it -- see `cached_upload_int8`'s
    /// own doc comment.)
    ///
    /// `already_used_by_both` is however many bytes the caller's own
    /// `used_bytes()` plus the *other two* caches' `used_bytes()`
    /// already account for (the name predates the third cache -- see
    /// above).
    ///
    /// The budget is `max_vram_pct` of "however much VRAM this process
    /// could have in total if neither cache had grown" --
    /// `free_bytes + already_used_by_both` -- not `already_used_by_both
    /// + max_vram_pct% of free_bytes` (an earlier, buggy version of this
    /// function). That earlier formula ratchets: as the caches grow,
    /// `already_used_by_both` rises and `free_bytes` falls by roughly the
    /// same amount, but the formula *adds* the former to a fresh
    /// `max_vram_pct%` of the latter instead of letting the two cancel,
    /// so the effective ceiling drifts from `max_vram_pct%` of total VRAM
    /// (when the caches are empty) towards *all* of it (as they grow) --
    /// confirmed on real hardware in issue #111's second qualification
    /// run, where the two caches' combined resident bytes climbed to
    /// ~96% of the device's total VRAM before every further upload
    /// started failing with `CUDA_ERROR_OUT_OF_MEMORY`.
    ///
    /// This version is stable under the caches' own growth: if nothing
    /// *else* on the device is allocating or freeing memory,
    /// `free_bytes + already_used_by_both` stays equal to the device's
    /// total capacity (minus whatever fixed overhead existed before
    /// either cache touched anything) regardless of how large the caches
    /// grow, so the budget stays pinned at `max_vram_pct%` of that fixed
    /// figure rather than creeping upward. It still reacts the way #111
    /// wanted it to when something *other* than these two caches changes
    /// how much VRAM is free -- a concurrent request's activation
    /// buffers, this call's own scratch buffer (issue #111's BF16->F32
    /// widening kernel), or another process on the same device -- because
    /// that shows up as `free_bytes` moving without `already_used_by_both`
    /// moving to compensate, which does change the sum.
    ///
    /// On a `mem_get_info` query failure, falls back to
    /// `already_used_by_both` alone -- refusing any *further* growth
    /// rather than failing (or panicking) an otherwise-working forward
    /// pass over a diagnostic-only VRAM query.
    fn live_combined_budget_bytes(&self, already_used_by_both: u64) -> u64 {
        match self.ctx.mem_get_info() {
            Ok((free_bytes, _total_bytes)) => combined_budget_bytes(free_bytes as u64, already_used_by_both, self.max_vram_pct),
            Err(_) => already_used_by_both,
        }
    }

    /// Same contract as `ops::matmul_wt`: y(t,m) = a(t,n) @ w(m,n)^T, `w`
    /// stored out-features-major (row j is output feature j's own
    /// n-length weight vector, the plain `nn.Linear` layout).
    ///
    /// cuBLAS is column-major; `a`/`w`/the output are all row-major
    /// buffers here, so this leans on the standard identity that a
    /// row-major (R,C) buffer, read as column-major, *is* that matrix's
    /// transpose with shape (C,R) and leading dimension C -- no data
    /// actually moves, only how the same bytes are described to cuBLAS.
    /// Concretely: `a` read this way is already `a^T` (n,t); `w` read
    /// this way is already `w^T` (n,m), which is exactly the `n x m`
    /// matrix `matmul_wt` multiplies `a` by -- so the only transpose flag
    /// actually needed is on `w`'s operand, to turn that `w^T` back into
    /// `w` (m,n) for the product `w @ a^T = y^T`, whose column-major (m,t)
    /// layout is, by the same identity, exactly `y` read back as a
    /// row-major (t,m) buffer -- no transpose needed on the output either.
    pub fn matmul_wt(&self, a: &[f32], w: &[f32], t: usize, n: usize, m: usize) -> Result<Vec<f32>, String> {
        let stream = self.ctx.default_stream();
        let a_dev = stream.clone_htod(a).map_err(|e| format!("host->device copy (a) failed: {e:?}"))?;
        let w_dev = stream.clone_htod(w).map_err(|e| format!("host->device copy (w) failed: {e:?}"))?;
        let mut y_dev = stream.alloc_zeros::<f32>(t * m).map_err(|e| format!("device alloc failed: {e:?}"))?;
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: t as i32,
            k: n as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: n as i32,
            beta: 0.0,
            ldc: m as i32,
        };
        // Safety: `gemm` is `unsafe` because cuBLAS trusts the caller's
        // claimed dimensions/strides match the buffers' real sizes -- `cfg`
        // above is derived entirely from `a`/`w`/`t`/`n`/`m` themselves
        // (not from untrusted input), and `w_dev`/`a_dev`/`y_dev` were
        // just allocated/copied to exactly those sizes above.
        unsafe { self.blas.gemm(cfg, &w_dev, &a_dev, &mut y_dev) }.map_err(|e| format!("cuBLAS gemm failed: {e:?}"))?;
        stream.clone_dtoh(&y_dev).map_err(|e| format!("device->host copy failed: {e:?}"))
    }

    /// Same math as [`GpuMatmul::matmul_wt`], but `w`'s upload is cached
    /// on the device under `key` across calls (issue #84) instead of
    /// being re-uploaded every time -- see this module's doc comment for
    /// the caching contract and its known limits. `w` is a closure, not
    /// an already-materialized slice (issue #106): it's only called on
    /// an actual cache miss, so a GPU cache hit skips the host-side
    /// decode (e.g. BF16->F32) that producing `w`'s value would
    /// otherwise require every single call, hit or not.
    pub fn matmul_wt_cached<W: std::ops::Deref<Target = [f32]>>(&self, a: &[f32], key: &str, w: &dyn Fn() -> W, t: usize, n: usize, m: usize) -> Result<Vec<f32>, String> {
        let stream = self.ctx.default_stream();
        let w_dev = self.cached_upload(&stream, key, w)?;
        let a_dev = stream.clone_htod(a).map_err(|e| format!("host->device copy (a) failed: {e:?}"))?;
        let mut y_dev = stream.alloc_zeros::<f32>(t * m).map_err(|e| format!("device alloc failed: {e:?}"))?;
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: t as i32,
            k: n as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: n as i32,
            beta: 0.0,
            ldc: m as i32,
        };
        // Safety: same justification as `matmul_wt` above -- `cfg` is
        // derived entirely from `t`/`n`/`m`, and `w_dev`/`a_dev`/`y_dev`
        // were allocated/copied to exactly those sizes (a cache hit's
        // `w_dev` was itself uploaded with this same `n`/`m` the first
        // time this `key` was seen, since a tensor's shape never changes
        // between calls).
        let gemm_start = std::time::Instant::now();
        unsafe { self.blas.gemm(cfg, &*w_dev, &a_dev, &mut y_dev) }.map_err(|e| format!("cuBLAS gemm failed: {e:?}"))?;
        self.gemm_ns.fetch_add(gemm_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let dtoh_start = std::time::Instant::now();
        let y = stream.clone_dtoh(&y_dev).map_err(|e| format!("device->host copy failed: {e:?}"))?;
        self.dtoh_ns.fetch_add(dtoh_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(y)
    }

    /// Returns `key`'s cached device upload, uploading `w` and inserting
    /// it first if this is the first call with this `key` (or if it was
    /// evicted since). The lock is held only for each `BoundedCache`
    /// lookup/insert, never across the actual device upload, so two
    /// threads racing to upload the same new `key` is possible -- both
    /// would upload byte-identical data (the same host tensor), and the
    /// re-check between the upload and the insert below keeps whichever
    /// one lands first, discarding the other's upload (one wasted upload
    /// in that narrow race, not a correctness problem: both are the same
    /// bytes under the same key).
    ///
    /// Eviction, when the cache's budget is full, prefers an entry no
    /// other thread currently holds a clone of (`Arc::strong_count(v) <=
    /// 1`, i.e. only this cache itself references it) over one some other
    /// thread is still mid-call on under `--continuous-batching`/
    /// `--max-concurrent` -- see `cache.rs`'s own doc comment and
    /// [`crate::weights::cache::BoundedCache::insert_if_idle`] for why this
    /// narrows, rather than eliminates, the gap between this cache's own
    /// `used_bytes` bookkeeping and the real VRAM genuinely resident at
    /// any instant.
    fn cached_upload<W: std::ops::Deref<Target = [f32]>>(&self, stream: &Arc<CudaStream>, key: &str, w: &dyn Fn() -> W) -> Result<Arc<CudaSlice<f32>>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(cached) = self.weight_cache.lock().unwrap().get(key) {
            self.cache_hits.fetch_add(1, Relaxed);
            return Ok(cached);
        }
        // Only reached on a genuine miss -- `w()` is where the caller's
        // own host-side decode (if any) actually happens, deferred until
        // here so a cache hit above never pays for it (issue #106).
        let w_val = w();
        let w: &[f32] = &w_val;
        let bytes = std::mem::size_of_val(w) as u64;
        let upload_start = std::time::Instant::now();
        let uploaded = Arc::new(stream.clone_htod(w).map_err(|e| format!("host->device copy (w) failed: {e:?}"))?);
        self.upload_ns.fetch_add(upload_start.elapsed().as_nanos() as u64, Relaxed);
        self.cache_misses.fetch_add(1, Relaxed);
        self.cache_miss_bytes.fetch_add(bytes, Relaxed);
        // Read the *other two* caches' own `used_bytes()` before taking
        // this one's lock (issue #111, extended to a third cache by
        // #118) -- never held at the same time as `weight_cache`'s own
        // lock below, nor each other's, so there's no fixed
        // lock-ordering to get wrong between this method and
        // `cached_upload_bf16`/`cached_upload_int8`'s own mirror-image
        // reads of *this* cache: at most one of the three caches' locks
        // is ever held at once.
        let bf16_used = self.weight_cache_bf16.lock().unwrap().used_bytes();
        let int8_used = self.weight_cache_int8.lock().unwrap().used_bytes();
        let mxfp4_used = self.weight_cache_mxfp4.lock().unwrap().used_bytes();
        let mut cache = self.weight_cache.lock().unwrap();
        if let Some(cached) = cache.get(key) {
            // Another thread inserted this same key between our own miss
            // above and taking this second lock (see this method's own
            // doc comment) -- still a genuine miss from this call's own
            // perspective (it *did* decode/upload `w`), already counted.
            return Ok(cached);
        }
        let combined_budget = self.live_combined_budget_bytes(cache.used_bytes() + bf16_used + int8_used + mxfp4_used);
        // `combined_budget` is how much *all three* caches together may
        // hold, not this cache's own ceiling. `insert_if_idle` below
        // only ever looks at *this* cache's own `used_bytes()` against
        // whatever `set_budget_bytes` gives it, so handing it
        // `combined_budget` directly would let this cache alone grow to
        // the *entire* shared allowance regardless of how much the
        // other two already hold, summing to as much as three times the
        // intended ceiling. Subtracting what the other two already hold
        // turns that shared ceiling into this cache's own.
        cache.set_budget_bytes(combined_budget.saturating_sub(bf16_used + int8_used + mxfp4_used));
        cache.insert_if_idle(key.to_string(), Arc::clone(&uploaded), bytes, |v| Arc::strong_count(v) <= 1);
        Ok(uploaded)
    }

    /// Returns `key`'s cached device upload of a tensor's *raw BF16 bit
    /// pattern* (issue #111) -- same caching/eviction contract and the
    /// same narrow concurrency hazard as [`GpuMatmul::cached_upload`]'s
    /// own doc comment describes, just for `weight_cache_bf16` instead
    /// of `weight_cache`, and with no host-side decode of any kind on
    /// either a hit or a miss (not even to `f32`): `w()`'s result here
    /// is already the exact bytes this uploads, raw.
    /// Returns `key`'s already-resident BF16 device upload, if any,
    /// *without* invoking any weight-materializing closure -- the hit
    /// path [`GpuMatmul::cached_upload_bf16`] itself uses, and also
    /// exposed here for [`GpuMatmul::matmul_wt_bf16_cached_if_resident`]
    /// and the batched per-index loop in
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] to call
    /// *before* their own caller's `bf16_w` closure, not after.
    ///
    /// Those two exist because [`Matmul::matmul_wt_cached_bf16_or_f32`]'s
    /// own dispatch (and the batched sibling's per-index loop) used to
    /// call `bf16_w()` unconditionally, on every call, to learn whether
    /// this tensor has a BF16 representation at all -- a question with a
    /// definite, already-known answer once `key` is resident in this
    /// cache. For every family before gpt-oss (issue #134), that `()`
    /// call was always cheap regardless of hit or miss (a zero-copy
    /// slice view into an already-loaded tensor -- see
    /// `GpuMatmul::matmul_wt_int8_cached`'s own doc comment on why
    /// `cached_upload_int8`'s `data`/`scales` never needed this same
    /// treatment), so nobody noticed the dispatcher was re-deriving an
    /// answer its own cache already had. gpt-oss's fused per-expert
    /// tensor layout breaks that assumption: its `bf16_w` closure does a
    /// real CPU-side transpose (~47.5MiB per expert per layer, measured
    /// against this model's real `hidden_size`/`intermediate_size`), so
    /// calling it on every decode step even when the GPU cache was
    /// already warm cost ~4.45GiB of needless CPU work per token.
    fn peek_bf16(&self, key: &str) -> Option<Arc<CudaSlice<u16>>> {
        use std::sync::atomic::Ordering::Relaxed;
        let cached = self.weight_cache_bf16.lock().unwrap().get(key)?;
        self.cache_hits.fetch_add(1, Relaxed);
        Some(cached)
    }

    /// Diagnostic-only sibling of [`GpuMatmul::peek_bf16`]: unlike that
    /// method, does *not* count as a cache hit and does not touch LRU
    /// recency -- a pure "is `key` resident right now" read, for issue
    /// #134's own `MoeKeyDiag` (`gpt_oss.rs`) to classify a miss it's
    /// about to see without first corrupting the real
    /// [`GpuMatmul::cache_stats`] hit/miss counters every other part of
    /// this project's profiling already relies on.
    fn contains_bf16(&self, key: &str) -> bool {
        self.weight_cache_bf16.lock().unwrap().contains_key(key)
    }

    /// [`GpuMatmul::contains_bf16`]'s sibling for
    /// [`GpuMatmul::weight_cache_mxfp4`] -- see
    /// [`Matmul::gpu_cache_contains_mxfp4`]'s own doc comment.
    fn contains_mxfp4(&self, key: &str) -> bool {
        self.weight_cache_mxfp4.lock().unwrap().contains_key(key)
    }

    fn cached_upload_bf16<W: std::ops::Deref<Target = [u16]>>(&self, stream: &Arc<CudaStream>, key: &str, w: &dyn Fn() -> W) -> Result<Arc<CudaSlice<u16>>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(cached) = self.peek_bf16(key) {
            return Ok(cached);
        }
        let w_val = w();
        let w: &[u16] = &w_val;
        let bytes = std::mem::size_of_val(w) as u64;
        let upload_start = std::time::Instant::now();
        let uploaded = Arc::new(stream.clone_htod(w).map_err(|e| format!("host->device copy (w, bf16) failed: {e:?}"))?);
        self.upload_ns.fetch_add(upload_start.elapsed().as_nanos() as u64, Relaxed);
        self.cache_misses.fetch_add(1, Relaxed);
        self.cache_miss_bytes.fetch_add(bytes, Relaxed);
        // Mirror image of `cached_upload`'s own read of the other
        // caches -- see that method's doc comment on why reading them
        // before taking this cache's own lock keeps all three methods
        // from ever holding two of the three locks at once.
        let f32_used = self.weight_cache.lock().unwrap().used_bytes();
        let int8_used = self.weight_cache_int8.lock().unwrap().used_bytes();
        let mxfp4_used = self.weight_cache_mxfp4.lock().unwrap().used_bytes();
        let mut cache = self.weight_cache_bf16.lock().unwrap();
        if let Some(cached) = cache.get(key) {
            return Ok(cached);
        }
        let combined_budget = self.live_combined_budget_bytes(cache.used_bytes() + f32_used + int8_used + mxfp4_used);
        // Same reasoning as `cached_upload`'s own mirror-image line above:
        // `combined_budget` bounds all four caches *together*, so this
        // cache's own ceiling is that figure minus whatever the other
        // three already hold, not the combined figure itself.
        cache.set_budget_bytes(combined_budget.saturating_sub(f32_used + int8_used + mxfp4_used));
        cache.insert_if_idle(key.to_string(), Arc::clone(&uploaded), bytes, |v| Arc::strong_count(v) <= 1);
        Ok(uploaded)
    }

    /// Returns `key`'s cached device upload of a quantized tensor's raw
    /// int8 bytes plus its per-row scales (issue #118) -- same caching/
    /// eviction contract and the same narrow concurrency hazard as
    /// [`GpuMatmul::cached_upload`]'s own doc comment describes, just
    /// for `weight_cache_int8` instead of `weight_cache`, and with no
    /// host-side decode of any kind on either a hit or a miss: `data`/
    /// `scales` are already exactly the bytes this uploads, straight
    /// from `ModelWeights::get_int8_quantized`'s own zero-copy slices.
    fn cached_upload_int8(&self, stream: &Arc<CudaStream>, key: &str, data: &[i8], scales: &[f32]) -> Result<Arc<Int8Upload>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(cached) = self.weight_cache_int8.lock().unwrap().get(key) {
            self.cache_hits.fetch_add(1, Relaxed);
            return Ok(cached);
        }
        // `i8 as u8` is a bit-pattern reinterpretation, not a value
        // conversion (see `INT8_BITS_TO_F32_KERNEL_SRC`'s own doc
        // comment) -- `cudarc`'s `DeviceRepr` support is exercised
        // elsewhere in this module for `u8`/`u16`/`f32`, not `i8`.
        let data_bits: Vec<u8> = data.iter().map(|&v| v as u8).collect();
        let upload_start = std::time::Instant::now();
        let data_dev = stream.clone_htod(&data_bits).map_err(|e| format!("host->device copy (w, int8 data) failed: {e:?}"))?;
        let scales_dev = stream.clone_htod(scales).map_err(|e| format!("host->device copy (w, int8 scales) failed: {e:?}"))?;
        let bytes = data_bits.len() as u64 + std::mem::size_of_val(scales) as u64;
        self.upload_ns.fetch_add(upload_start.elapsed().as_nanos() as u64, Relaxed);
        self.cache_misses.fetch_add(1, Relaxed);
        self.cache_miss_bytes.fetch_add(bytes, Relaxed);
        let uploaded = Arc::new(Int8Upload { data: data_dev, scales: scales_dev });
        // Mirror image of `cached_upload`'s own read of the other
        // caches -- see that method's doc comment.
        let f32_used = self.weight_cache.lock().unwrap().used_bytes();
        let bf16_used = self.weight_cache_bf16.lock().unwrap().used_bytes();
        let mxfp4_used = self.weight_cache_mxfp4.lock().unwrap().used_bytes();
        let mut cache = self.weight_cache_int8.lock().unwrap();
        if let Some(cached) = cache.get(key) {
            return Ok(cached);
        }
        let combined_budget = self.live_combined_budget_bytes(cache.used_bytes() + f32_used + bf16_used + mxfp4_used);
        cache.set_budget_bytes(combined_budget.saturating_sub(f32_used + bf16_used + mxfp4_used));
        cache.insert_if_idle(key.to_string(), Arc::clone(&uploaded), bytes, |v| Arc::strong_count(v) <= 1);
        Ok(uploaded)
    }

    /// Returns `key`'s cached device upload of an MXFP4-packed expert's
    /// raw `blocks`/`scales` bytes (issue #134 point 3 step 2) -- same
    /// caching/eviction contract and the same narrow concurrency hazard
    /// as [`GpuMatmul::cached_upload`]'s own doc comment describes,
    /// just for `weight_cache_mxfp4` instead of `weight_cache`, and
    /// with no decode of any kind on either a hit or a miss (same
    /// posture as [`GpuMatmul::cached_upload_int8`]): `blocks`/`scales`
    /// are already exactly the bytes this uploads, straight from
    /// `weights::mxfp4::Mxfp4ExpertTensor::raw_expert_bytes`'s own
    /// zero-copy slices.
    fn cached_upload_mxfp4(&self, stream: &Arc<CudaStream>, key: &str, blocks: &[u8], scales: &[u8]) -> Result<Arc<Mxfp4Upload>, String> {
        use std::sync::atomic::Ordering::Relaxed;
        if let Some(cached) = self.weight_cache_mxfp4.lock().unwrap().get(key) {
            self.cache_hits.fetch_add(1, Relaxed);
            return Ok(cached);
        }
        let upload_start = std::time::Instant::now();
        let blocks_dev = stream.clone_htod(blocks).map_err(|e| format!("host->device copy (w, mxfp4 blocks) failed: {e:?}"))?;
        let scales_dev = stream.clone_htod(scales).map_err(|e| format!("host->device copy (w, mxfp4 scales) failed: {e:?}"))?;
        let bytes = (blocks.len() + scales.len()) as u64;
        self.upload_ns.fetch_add(upload_start.elapsed().as_nanos() as u64, Relaxed);
        self.cache_misses.fetch_add(1, Relaxed);
        self.cache_miss_bytes.fetch_add(bytes, Relaxed);
        let uploaded = Arc::new(Mxfp4Upload { blocks: blocks_dev, scales: scales_dev });
        // Mirror image of `cached_upload`'s own read of the other
        // caches -- see that method's doc comment.
        let f32_used = self.weight_cache.lock().unwrap().used_bytes();
        let bf16_used = self.weight_cache_bf16.lock().unwrap().used_bytes();
        let int8_used = self.weight_cache_int8.lock().unwrap().used_bytes();
        let mut cache = self.weight_cache_mxfp4.lock().unwrap();
        if let Some(cached) = cache.get(key) {
            return Ok(cached);
        }
        let combined_budget = self.live_combined_budget_bytes(cache.used_bytes() + f32_used + bf16_used + int8_used);
        cache.set_budget_bytes(combined_budget.saturating_sub(f32_used + bf16_used + int8_used));
        cache.insert_if_idle(key.to_string(), Arc::clone(&uploaded), bytes, |v| Arc::strong_count(v) <= 1);
        Ok(uploaded)
    }

    /// Same math as [`GpuMatmul::matmul_wt_cached`], but for a weight
    /// tensor that's BF16 on disk (issue #111, following on from #103's
    /// own measured ~38% cache-miss rate and #106's fix for the other
    /// ~62%): the raw BF16 bit pattern is uploaded and cached as-is, with
    /// no host-side decode to `f32` on a miss either -- not just a miss
    /// deferred until it's needed, as #106 made the F32 path, but one
    /// that never has to happen for this path at all. `a`/the output
    /// stay full `f32`, exactly as every other GEMM in this module:
    /// only the *weight*'s storage is BF16, not the computation.
    ///
    /// cuBLAS itself has no entry point this project found that accepts
    /// one BF16 operand and one `f32` operand in the same GEMM call --
    /// see this module's own doc comment for the real-hardware failure
    /// (`CUBLAS_STATUS_NOT_SUPPORTED`) and the documentation research
    /// that explains it: `cublasGemmEx`'s BF16 support always requires
    /// *both* `Atype` and `Btype` to be `CUDA_R_16BF` together, which
    /// would force `a`/`y` to lose precision too, a real regression this
    /// project's existing F32-throughout computation doesn't have today.
    /// This widens the cached BF16 bits to `f32` with
    /// [`GpuMatmul::bf16_to_f32`], a tiny kernel running on the device
    /// itself, into a scratch buffer that's *never* cached (unlike
    /// `weight_cache`'s own entries) -- re-widened on every call, even
    /// a repeat one against the same `key`, trading a cheap, trivially
    /// parallel bit-shift kernel launch for keeping this cache's own
    /// footprint at half of `weight_cache`'s equivalent `f32` entries.
    /// Returns `Err` immediately, without even uploading `w`, when
    /// [`GpuMatmul::bf16_to_f32`] is `None` (`nvrtc` unavailable on this
    /// machine) -- the caller's own fallback
    /// ([`Matmul::matmul_wt_cached_bf16_or_f32`]) then retries via the
    /// ordinary `f32` path instead.
    pub fn matmul_wt_bf16_cached<W: std::ops::Deref<Target = [u16]>>(&self, a: &[f32], key: &str, w: &dyn Fn() -> W, t: usize, n: usize, m: usize) -> Result<Vec<f32>, String> {
        if self.bf16_to_f32.is_none() {
            return Err("BF16->F32 GPU conversion kernel unavailable (nvrtc)".to_string());
        }
        let stream = self.ctx.default_stream();
        let w_dev = self.cached_upload_bf16(&stream, key, w)?;
        self.bf16_widen_and_gemm(&stream, a, &w_dev, t, n, m)
    }

    /// Fast path for [`Matmul::matmul_wt_cached_bf16_or_f32`]'s own
    /// dispatch (see [`GpuMatmul::peek_bf16`]'s doc comment for why this
    /// exists): if `key` is already resident in the BF16 weight cache,
    /// runs the widen+GEMM directly against it and returns `Some(..)`,
    /// so the caller never has to invoke its own `bf16_w` closure at
    /// all. Returns `None` (not an error) when `key` isn't cached yet,
    /// so the caller falls through to its existing first-touch path,
    /// which still has to call `bf16_w` once to even learn whether this
    /// tensor has a BF16 representation -- unavoidable on a genuine
    /// miss, since nothing is cached yet to answer that question from.
    pub fn matmul_wt_bf16_cached_if_resident(&self, a: &[f32], key: &str, t: usize, n: usize, m: usize) -> Option<Result<Vec<f32>, String>> {
        let w_dev = self.peek_bf16(key)?;
        if self.bf16_to_f32.is_none() {
            return Some(Err("BF16->F32 GPU conversion kernel unavailable (nvrtc)".to_string()));
        }
        let stream = self.ctx.default_stream();
        Some(self.bf16_widen_and_gemm(&stream, a, &w_dev, t, n, m))
    }

    /// The widen-to-`f32`-then-GEMM tail shared by
    /// [`GpuMatmul::matmul_wt_bf16_cached`] (miss path, `w_dev` freshly
    /// uploaded by [`GpuMatmul::cached_upload_bf16`]) and
    /// [`GpuMatmul::matmul_wt_bf16_cached_if_resident`] (hit path,
    /// `w_dev` already resident, no upload) -- both already know
    /// `self.bf16_to_f32` is `Some` by the time they call this.
    fn bf16_widen_and_gemm(&self, stream: &Arc<CudaStream>, a: &[f32], w_dev: &Arc<CudaSlice<u16>>, t: usize, n: usize, m: usize) -> Result<Vec<f32>, String> {
        let bf16_to_f32 = self.bf16_to_f32.as_ref().expect("caller already checked Some");
        let numel = m * n;
        let mut w_f32 = stream.alloc_zeros::<f32>(numel).map_err(|e| format!("device alloc (bf16->f32 scratch) failed: {e:?}"))?;
        let convert_start = std::time::Instant::now();
        // Safety: `numel` is exactly `w_dev`'s own element count (fixed
        // by whichever call first populated this cache entry, using
        // this same `n`/`m` -- a tensor's own shape never changes
        // between calls), and `w_f32` was just allocated to that same
        // `numel`, so the kernel's own bounds check (`i < numel`) never
        // reads or writes past either buffer.
        unsafe {
            stream
                .launch_builder(bf16_to_f32)
                .arg(&mut w_f32)
                .arg(&**w_dev)
                .arg(&numel)
                .launch(LaunchConfig::for_num_elems(numel as u32))
        }
        .map_err(|e| format!("BF16->F32 conversion kernel launch failed: {e:?}"))?;
        self.convert_ns.fetch_add(convert_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

        let a_dev = stream.clone_htod(a).map_err(|e| format!("host->device copy (a) failed: {e:?}"))?;
        let mut y_dev = stream.alloc_zeros::<f32>(t * m).map_err(|e| format!("device alloc failed: {e:?}"))?;
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: t as i32,
            k: n as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: n as i32,
            beta: 0.0,
            ldc: m as i32,
        };
        // Safety: same dimension/stride justification as
        // `matmul_wt_cached`'s own safety comment -- `cfg` is derived
        // entirely from `t`/`n`/`m`, and `w_f32`/`a_dev`/`y_dev` were
        // each allocated/copied to exactly those sizes. The conversion
        // kernel launch above and this `gemm` call both go through the
        // same stream, so CUDA's own in-order-per-stream guarantee
        // means this `gemm` never starts reading `w_f32` before the
        // kernel above has finished writing it, with no explicit
        // `synchronize()` needed between them.
        let gemm_start = std::time::Instant::now();
        unsafe { self.blas.gemm(cfg, &w_f32, &a_dev, &mut y_dev) }.map_err(|e| format!("cuBLAS gemm (widened bf16 weight) failed: {e:?}"))?;
        self.gemm_ns.fetch_add(gemm_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let dtoh_start = std::time::Instant::now();
        let y = stream.clone_dtoh(&y_dev).map_err(|e| format!("device->host copy failed: {e:?}"))?;
        self.dtoh_ns.fetch_add(dtoh_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(y)
    }

    /// Same math as [`GpuMatmul::matmul_wt_cached`], but for a weight
    /// tensor quantized by `ModelWeights::quantize` (`--quantize`,
    /// issue #118): the raw int8 bytes plus per-row scales are uploaded
    /// and cached as-is (via [`GpuMatmul::cached_upload_int8`]), with no
    /// host-side dequantize on a miss, and **never at all** on a hit --
    /// unlike today's behavior, where a quantized tensor's only GPU
    /// path is [`GpuMatmul::matmul_wt_cached`]'s plain `f32` cache, fed
    /// by a full host-side `QuantizedTensor::dequantize` on every single
    /// call this project's own measurement found (see this module's doc
    /// comment and `docs/benchmarks/gpu-wired-forward-pass-qwen2-llama.md`'s
    /// "Quantize vs BF16" finding) -- the actual bug this issue fixes.
    /// `data`/`scales` are plain borrowed slices, not a closure the way
    /// `matmul_wt_cached`/`matmul_wt_bf16_cached` take `w` as one:
    /// `ModelWeights::get_int8_quantized` is already cheap regardless of
    /// hit or miss (a `HashMap` lookup into already-quantized data, not
    /// a decode -- same reasoning as `bf16_w`'s own doc comment in
    /// `Matmul::matmul_wt_cached_bf16_or_f32`), so there's nothing to
    /// defer by wrapping it in one.
    ///
    /// Widens on the device with [`GpuMatmul::int8_to_f32`]
    /// (`f32 = i8_value * row_scale`, not a bit-shift -- see
    /// [`INT8_BITS_TO_F32_KERNEL_SRC`]'s own doc comment) into a scratch
    /// buffer that's never cached, same trade as `matmul_wt_bf16_cached`'s
    /// own widening step, then runs the ordinary `f32` `cublasGemm`
    /// already used everywhere else in this module. Returns `Err`
    /// immediately, without even uploading, when
    /// [`GpuMatmul::int8_to_f32`] is `None` (`nvrtc` unavailable) -- the
    /// caller's own fallback ([`Matmul::matmul_wt_cached_bf16_or_f32`])
    /// then retries via the ordinary `f32` path instead, same degrade
    /// posture as `matmul_wt_bf16_cached`'s own `None` case.
    // 7 parameters plus `&self`, one over clippy's default threshold --
    // `data`/`scales` are two distinct buffers (unlike `matmul_wt_bf16_cached`'s
    // single `w`), same reasoning as this module's other
    // `too_many_arguments` allowances.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_wt_int8_cached(&self, a: &[f32], key: &str, data: &[i8], scales: &[f32], t: usize, n: usize, m: usize) -> Result<Vec<f32>, String> {
        let Some(int8_to_f32) = &self.int8_to_f32 else {
            return Err("INT8->F32 GPU conversion kernel unavailable (nvrtc)".to_string());
        };
        let stream = self.ctx.default_stream();
        let w_dev = self.cached_upload_int8(&stream, key, data, scales)?;
        let numel = m * n;
        let row_width = n;
        let mut w_f32 = stream.alloc_zeros::<f32>(numel).map_err(|e| format!("device alloc (int8->f32 scratch) failed: {e:?}"))?;
        let convert_start = std::time::Instant::now();
        // Safety: `numel` is exactly `w_dev.data`'s own element count
        // (fixed by whichever call first populated this cache entry,
        // using this same `n`/`m` -- a tensor's own shape never changes
        // between calls), `w_dev.scales` has exactly `m` elements (one
        // per row), and `w_f32` was just allocated to that same `numel`
        // -- the kernel's own bounds checks (`col < row_width`, then `i <
        // numel`) never read or write past any of the three buffers, and
        // `blockIdx.y` (passed as `m` rows below) never exceeds
        // `scales`'s own last index.
        unsafe {
            stream
                .launch_builder(int8_to_f32)
                .arg(&mut w_f32)
                .arg(&w_dev.data)
                .arg(&w_dev.scales)
                .arg(&row_width)
                .arg(&numel)
                .launch(int8_widen_launch_config(row_width, m))
        }
        .map_err(|e| format!("INT8->F32 conversion kernel launch failed: {e:?}"))?;
        self.convert_ns.fetch_add(convert_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);

        let a_dev = stream.clone_htod(a).map_err(|e| format!("host->device copy (a) failed: {e:?}"))?;
        let mut y_dev = stream.alloc_zeros::<f32>(t * m).map_err(|e| format!("device alloc failed: {e:?}"))?;
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: m as i32,
            n: t as i32,
            k: n as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: n as i32,
            beta: 0.0,
            ldc: m as i32,
        };
        // Safety: same dimension/stride justification as
        // `matmul_wt_bf16_cached`'s own safety comment -- `cfg` is
        // derived entirely from `t`/`n`/`m`, and `w_f32`/`a_dev`/`y_dev`
        // were each allocated/copied to exactly those sizes. The
        // conversion kernel launch above and this `gemm` call both go
        // through the same stream, so CUDA's own in-order-per-stream
        // guarantee means this `gemm` never starts reading `w_f32`
        // before the kernel above has finished writing it, with no
        // explicit `synchronize()` needed between them.
        let gemm_start = std::time::Instant::now();
        unsafe { self.blas.gemm(cfg, &w_f32, &a_dev, &mut y_dev) }.map_err(|e| format!("cuBLAS gemm (widened int8 weight) failed: {e:?}"))?;
        self.gemm_ns.fetch_add(gemm_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        let dtoh_start = std::time::Instant::now();
        let y = stream.clone_dtoh(&y_dev).map_err(|e| format!("device->host copy failed: {e:?}"))?;
        self.dtoh_ns.fetch_add(dtoh_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(y)
    }

    /// Runs `batch_size = a_batch.len()` independent `matmul_wt`-shaped
    /// GEMMs -- same `(t, n, m)` shape, independent data -- in one
    /// `cublasSgemmBatched` call (issue #101, extended by #116 to pick
    /// BF16 or `f32` per batch index) instead of `batch_size` separate
    /// `matmul_wt_cached`/`matmul_wt_bf16_cached` calls. See this
    /// module's own doc comment for why the *pointer-array* batched
    /// GEMM was picked over `cublasSgemmStridedBatched`: every batch
    /// index's weight comes from [`GpuMatmul::cached_upload`] or
    /// [`GpuMatmul::cached_upload_bf16`] (issue #96/#97's own weight
    /// caches), whose entries are independent device allocations with
    /// no guaranteed stride between them -- exactly what this variant
    /// allows and the strided one does not.
    ///
    /// Each batch index independently picks
    /// [`GpuMatmul::upload_and_widen_bf16`]'s BF16-upload-plus-device-
    /// widen path when that index's tensor is BF16 on disk, falling back
    /// to the ordinary `f32` weight cache otherwise. A mixed batch (some
    /// indices BF16, some `f32`) is expected and handled per index, not
    /// an edge case: nothing about which tensors a checkpoint stores as
    /// BF16 lines up with which experts one decode step happens to
    /// select. `bf16_w_batch[i]()` returning `None` (this index's
    /// tensor is `f32` on disk) or `Some` whose widen itself fails (e.g.
    /// `nvrtc` unavailable) both fall through to `f32_w_batch[i]` for
    /// that index alone -- the other indices in the same batch are
    /// unaffected, unlike the single-call path's own all-or-nothing
    /// choice, since here each index already produces its own
    /// independent device pointer before the one shared
    /// `cublasSgemmBatched` call that combines them.
    ///
    /// `a_batch`, `keys`, `int8_w_batch`, `bf16_w_batch` and `f32_w_batch`
    /// must all have the same length; `keys[i]` is that index's cache
    /// key (same contract as [`GpuMatmul::matmul_wt_cached`]'s own
    /// `key`). `int8_w_batch[i]` (issue #118) is tried first per index,
    /// same reasoning and fallthrough order as
    /// `Matmul::matmul_wt_cached_bf16_or_f32`'s own single-call `int8_w`.
    /// `a_batch[i]` may repeat the same slice across multiple `i` --
    /// every expert's gate/up projection in one token's own `swiglu`
    /// call reads the same hidden-state row -- in which case its
    /// host->device upload happens only once (by host pointer identity,
    /// not by value: two different allocations holding equal bytes are
    /// *not* deduplicated, matching this project's existing stance on
    /// distinguishing identity from equality for caching purposes, see
    /// `matmul_wt_cached`'s own doc comment on `qwen3.rs`'s `tensor()`
    /// returning a fresh allocation each call under RAM pressure).
    /// `native_layout` is forwarded verbatim to
    /// [`GpuMatmul::run_batched_sgemm`] -- see that method's own doc
    /// comment for what it selects and why. When `true`, every closure
    /// here (and whatever this instance's BF16 cache already holds
    /// under `keys[i]`, on a cache hit) must hand back the weight's
    /// *raw*, un-transposed bytes, not `matmul_wt`-shaped
    /// out-features-major ones -- the caller's responsibility, not
    /// this method's, same as every other layout assumption this
    /// dispatcher trusts its closures to uphold.
    // 10 parameters, same clippy allowance and the same reasoning as
    // `Matmul::matmul_wt_cached_bf16_or_f32`'s own, plus the same
    // `int8_w_batch` type-complexity allowance as
    // `Matmul::try_matmul_wt_batched_cached_bf16_or_f32`'s own (this is
    // its direct GPU-only counterpart).
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn matmul_wt_batched_cached_bf16_or_f32<Wf, Wb, Wi, Ws>(
        &self,
        a_batch: &[&[f32]],
        keys: &[&str],
        int8_w_batch: &[Box<dyn Fn() -> Option<(Wi, Ws)> + '_>],
        bf16_w_batch: &[Box<dyn Fn() -> Option<Wb> + '_>],
        f32_w_batch: &[Box<dyn Fn() -> Wf + '_>],
        t: usize,
        n: usize,
        m: usize,
        native_layout: bool,
    ) -> Result<Vec<Vec<f32>>, String>
    where
        Wf: std::ops::Deref<Target = [f32]>,
        Wb: std::ops::Deref<Target = [u16]>,
        Wi: std::ops::Deref<Target = [i8]>,
        Ws: std::ops::Deref<Target = [f32]>,
    {
        let batch_size = a_batch.len();
        if keys.len() != batch_size || int8_w_batch.len() != batch_size || bf16_w_batch.len() != batch_size || f32_w_batch.len() != batch_size {
            return Err(format!(
                "matmul_wt_batched_cached_bf16_or_f32: mismatched batch lengths (a={batch_size}, keys={}, int8_w={}, bf16_w={}, f32_w={})",
                keys.len(),
                int8_w_batch.len(),
                bf16_w_batch.len(),
                f32_w_batch.len()
            ));
        }
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let stream = self.ctx.default_stream();
        let numel = m * n;
        let row_width = n;
        let mut w_dev: Vec<Arc<CudaSlice<f32>>> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            // Cache-hit fast path (see `GpuMatmul::peek_bf16`'s own doc
            // comment): if this index's `key` is already resident in the
            // BF16 cache, widen it directly, without ever calling
            // `bf16_w_batch[i]()` -- for a family whose closure does a
            // real CPU-side transpose (gpt-oss's fused per-expert
            // tensors, issue #134), that call is not free just because
            // this is a cache hit, unlike every other family's own
            // zero-copy closures.
            if let Some(bf16_dev) = self.peek_bf16(keys[i]) {
                let widened = match &self.bf16_to_f32 {
                    Some(bf16_to_f32) => self.widen_bf16_arc(&stream, bf16_to_f32, &bf16_dev, numel),
                    None => Err("BF16->F32 GPU conversion kernel unavailable (nvrtc)".to_string()),
                };
                let dev = match widened {
                    Ok(w) => w,
                    Err(e) => {
                        tracing::warn!(error = %e, "GPU batched bf16 widen failed for an already-cached item; falling back to the f32 cache for it");
                        self.cached_upload(&stream, keys[i], f32_w_batch[i].as_ref())?
                    }
                };
                w_dev.push(dev);
                continue;
            }
            let prep_start = std::time::Instant::now();
            let int8_result = int8_w_batch[i]();
            self.prep_ns.fetch_add(prep_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let int8_widened = self.int8_to_f32.as_ref().and_then(|int8_to_f32| int8_result.map(|(data, scales)| self.upload_and_widen_int8(&stream, int8_to_f32, keys[i], &data, &scales, row_width, m, numel)));
            let bf16_widened = || {
                let prep_start = std::time::Instant::now();
                let bf16_result = bf16_w_batch[i]();
                self.prep_ns.fetch_add(prep_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                self.bf16_to_f32.as_ref().and_then(|bf16_to_f32| bf16_result.map(|bits| self.upload_and_widen_bf16(&stream, bf16_to_f32, keys[i], &|| &*bits, numel)))
            };
            let dev = match int8_widened.or_else(bf16_widened) {
                Some(Ok(w)) => w,
                Some(Err(e)) => {
                    tracing::warn!(error = %e, "GPU batched int8/bf16 widen failed for this item; falling back to the f32 cache for it");
                    self.cached_upload(&stream, keys[i], f32_w_batch[i].as_ref())?
                }
                None => self.cached_upload(&stream, keys[i], f32_w_batch[i].as_ref())?,
            };
            w_dev.push(dev);
        }
        self.run_batched_sgemm(&stream, a_batch, w_dev, t, n, m, native_layout)
    }

    /// Uploads `key`'s raw BF16 bits (via [`GpuMatmul::cached_upload_bf16`],
    /// cached) and widens them to a fresh, *uncached* `f32` scratch
    /// buffer of `numel` elements (issue #111's own device-side widening
    /// kernel) -- the shared core
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] uses for each
    /// batch index that picks the BF16 path. Deliberately not shared
    /// with [`GpuMatmul::matmul_wt_bf16_cached`]'s own, separately
    /// hardware-verified copy of this same logic -- kept duplicated
    /// rather than risking a regression in that already-shipped,
    /// real-hardware-confirmed method for the sake of removing a dozen
    /// lines of duplication.
    fn upload_and_widen_bf16<W: std::ops::Deref<Target = [u16]>>(&self, stream: &Arc<CudaStream>, bf16_to_f32: &CudaFunction, key: &str, w: &dyn Fn() -> W, numel: usize) -> Result<Arc<CudaSlice<f32>>, String> {
        let w_dev = self.cached_upload_bf16(stream, key, w)?;
        self.widen_bf16_arc(stream, bf16_to_f32, &w_dev, numel)
    }

    /// The device-side widen-only step [`GpuMatmul::upload_and_widen_bf16`]
    /// (miss path, `w_dev` freshly uploaded) and the batched per-index
    /// loop in [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] (hit
    /// path, `w_dev` already resident via [`GpuMatmul::peek_bf16`], no
    /// upload and no `bf16_w_batch[i]()` call at all) both need --
    /// pulled out so the hit path never has to go through
    /// `cached_upload_bf16` (and therefore never has to pass it a
    /// closure) just to re-confirm something it already knows.
    fn widen_bf16_arc(&self, stream: &Arc<CudaStream>, bf16_to_f32: &CudaFunction, w_dev: &Arc<CudaSlice<u16>>, numel: usize) -> Result<Arc<CudaSlice<f32>>, String> {
        let mut w_f32 = stream.alloc_zeros::<f32>(numel).map_err(|e| format!("device alloc (bf16->f32 scratch) failed: {e:?}"))?;
        let convert_start = std::time::Instant::now();
        // Safety: same reasoning as `matmul_wt_bf16_cached`'s own
        // identical kernel launch -- `numel` is exactly `w_dev`'s own
        // element count and `w_f32` was just allocated to that same
        // `numel`.
        unsafe { stream.launch_builder(bf16_to_f32).arg(&mut w_f32).arg(&**w_dev).arg(&numel).launch(LaunchConfig::for_num_elems(numel as u32)) }.map_err(|e| format!("BF16->F32 conversion kernel launch failed: {e:?}"))?;
        self.convert_ns.fetch_add(convert_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Arc::new(w_f32))
    }

    /// Int8 mirror of [`GpuMatmul::upload_and_widen_bf16`] (issue #118):
    /// uploads `key`'s raw int8 bytes plus per-row scales (via
    /// [`GpuMatmul::cached_upload_int8`], cached) and widens them to a
    /// fresh, *uncached* `f32` scratch buffer of `numel` elements.
    /// Deliberately not shared with [`GpuMatmul::matmul_wt_int8_cached`]'s
    /// own copy of this same logic -- same "don't risk the single-call
    /// path for a dozen lines of duplication" reasoning as
    /// `upload_and_widen_bf16`'s own doc comment.
    // Same `too_many_arguments` allowance and reasoning as
    // `matmul_wt_int8_cached`'s own.
    #[allow(clippy::too_many_arguments)]
    fn upload_and_widen_int8(&self, stream: &Arc<CudaStream>, int8_to_f32: &CudaFunction, key: &str, data: &[i8], scales: &[f32], row_width: usize, rows: usize, numel: usize) -> Result<Arc<CudaSlice<f32>>, String> {
        let w_dev = self.cached_upload_int8(stream, key, data, scales)?;
        let mut w_f32 = stream.alloc_zeros::<f32>(numel).map_err(|e| format!("device alloc (int8->f32 scratch) failed: {e:?}"))?;
        let convert_start = std::time::Instant::now();
        // Safety: same reasoning as `matmul_wt_int8_cached`'s own
        // identical kernel launch.
        unsafe {
            stream
                .launch_builder(int8_to_f32)
                .arg(&mut w_f32)
                .arg(&w_dev.data)
                .arg(&w_dev.scales)
                .arg(&row_width)
                .arg(&numel)
                .launch(int8_widen_launch_config(row_width, rows))
        }
        .map_err(|e| format!("INT8->F32 conversion kernel launch failed: {e:?}"))?;
        self.convert_ns.fetch_add(convert_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Arc::new(w_f32))
    }

    /// MXFP4 mirror of [`GpuMatmul::upload_and_widen_int8`] (issue #134
    /// point 3 step 2): uploads `key`'s raw packed `blocks`/`scales`
    /// bytes (via [`GpuMatmul::cached_upload_mxfp4`], cached -- this is
    /// the call's only persistent VRAM cost) and widens them to a
    /// fresh, *uncached* BF16-bits scratch buffer of `out_features *
    /// in_features` elements -- re-decoded on every call, hit or miss,
    /// exactly the same trade [`GpuMatmul::widen_bf16_arc`] already
    /// makes for its own (already 2x-smaller) cached BF16 bits. Output
    /// feeds straight into [`GpuMatmul::run_batched_gemm_bf16_native`]
    /// unchanged -- see [`MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC`]'s own
    /// doc comment for why BF16 bits, not `f32`.
    #[allow(clippy::too_many_arguments)]
    fn upload_and_widen_mxfp4_to_bf16_bits(&self, stream: &Arc<CudaStream>, mxfp4_to_bf16_bits: &CudaFunction, key: &str, blocks: &[u8], scales: &[u8], out_features: usize, in_features: usize, groups: usize) -> Result<Arc<CudaSlice<u16>>, String> {
        let w_dev = self.cached_upload_mxfp4(stream, key, blocks, scales)?;
        let mut w_bf16 = stream.alloc_zeros::<u16>(out_features * in_features).map_err(|e| format!("device alloc (mxfp4->bf16-bits scratch) failed: {e:?}"))?;
        let convert_start = std::time::Instant::now();
        // Safety: `out_features`/`in_features`/`groups` are exactly
        // the dimensions `w_dev.blocks`/`w_dev.scales` were uploaded
        // for (`Mxfp4ExpertTensor::validate`'s own checked byte-length
        // match, carried all the way from the checkpoint header down
        // to this call's own arguments -- the caller, `gpt_oss.rs`,
        // never constructs these independently of that validated
        // struct), and `w_bf16` was just allocated to exactly
        // `out_features * in_features` elements, the kernel's own
        // total output size.
        unsafe {
            stream
                .launch_builder(mxfp4_to_bf16_bits)
                .arg(&mut w_bf16)
                .arg(&w_dev.blocks)
                .arg(&w_dev.scales)
                .arg(&out_features)
                .arg(&in_features)
                .arg(&groups)
                .launch(mxfp4_widen_launch_config(out_features, in_features))
        }
        .map_err(|e| format!("MXFP4->BF16 conversion kernel launch failed: {e:?}"))?;
        self.convert_ns.fetch_add(convert_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(Arc::new(w_bf16))
    }

    /// Direct-BF16 GPU GEMM path (issue #134's follow-up, step 2 of a
    /// 3-step plan after a real `nsys` trace on an 80GB H100, zero
    /// eviction, found `bf16_bits_to_f32` -- the kernel
    /// `matmul_wt_batched_cached_bf16_or_f32` above uses to widen the
    /// cached BF16 weight to `f32` on *every* call, hit or miss (see
    /// that method's own hit-path comment) -- consuming 67.7% of all
    /// real GPU kernel time on a 40-token gpt-oss decode, more than
    /// every cuBLAS call combined. Instead of widening the whole `n x
    /// m` weight matrix to `f32` and running an ordinary `f32` GEMM,
    /// this narrows the *activation* row to BF16 instead (tiny: `t x n`
    /// elements, vs. the weight's `n x m`) and calls
    /// `cublasGemmBatchedEx` directly with both operands tagged
    /// `CUDA_R_16BF` and the output tagged `CUDA_R_32F`
    /// (`CUBLAS_COMPUTE_32F` accumulation) -- a documented, standard
    /// cuBLAS combination (matching in/out dtype on A and B, a wider
    /// accumulation/output dtype), not the *mixed* A/B dtype combination
    /// (BF16 weight, `f32` activation) cuBLAS does not support in one
    /// call, which this method's narrowing step exists specifically to
    /// avoid needing.
    ///
    /// Returns `None` whenever any batch index's tensor isn't BF16 on
    /// disk, or [`GpuMatmul::peek_bf16`]/[`GpuMatmul::cached_upload_bf16`]
    /// itself fails -- *not* an `f32` fallback the way
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] has one: this
    /// is a narrowly-scoped, opt-in experimental path (gated behind
    /// `QUERN_GPT_OSS_BF16_NATIVE_GEMM` in `gpt_oss.rs`, its only caller
    /// so far), and that caller already has its own fully independent,
    /// separately hardware-verified fallback to retry with on `None` --
    /// kept side by side, unmodified, specifically so the two can be
    /// A/B compared rather than this one silently degrading into a code
    /// path indistinguishable from the other.
    ///
    /// Numerically **not** expected to match
    /// `matmul_wt_batched_cached_bf16_or_f32`'s own output bit-for-bit:
    /// that path keeps the activation in `f32` throughout and only
    /// narrows the *weight*; this one narrows both operands to BF16 --
    /// a strictly lower-precision computation overall, matching what
    /// the real checkpoint's own BF16/MXFP4 arithmetic looks like
    /// upstream, not an implementation detail of the widen-then-`f32`-
    /// GEMM approach. A caller verifying this path's output against a
    /// reference needs a BF16-precision tolerance, not exact equality.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_wt_batched_cached_bf16_native<Wb>(&self, a_batch: &[&[f32]], keys: &[&str], bf16_w_batch: &[Box<dyn Fn() -> Option<Wb> + '_>], t: usize, n: usize, m: usize, native_layout: bool) -> Option<Result<Vec<Vec<f32>>, String>>
    where
        Wb: std::ops::Deref<Target = [u16]>,
    {
        let batch_size = a_batch.len();
        if keys.len() != batch_size || bf16_w_batch.len() != batch_size {
            return Some(Err(format!(
                "matmul_wt_batched_cached_bf16_native: mismatched batch lengths (a={batch_size}, keys={}, bf16_w={})",
                keys.len(),
                bf16_w_batch.len()
            )));
        }
        if batch_size == 0 {
            return Some(Ok(Vec::new()));
        }
        let stream = self.ctx.default_stream();
        let mut w_dev: Vec<Arc<CudaSlice<u16>>> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            if let Some(cached) = self.peek_bf16(keys[i]) {
                w_dev.push(cached);
                continue;
            }
            let prep_start = std::time::Instant::now();
            let bits = bf16_w_batch[i]();
            self.prep_ns.fetch_add(prep_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let Some(bits) = bits else {
                // This index's tensor isn't BF16 on disk -- this path
                // has no `f32` fallback of its own (see this method's
                // own doc comment), so the whole batch bows out and
                // leaves the retry to the caller's separate, unmodified
                // dispatcher.
                return None;
            };
            match self.cached_upload_bf16(&stream, keys[i], &|| &*bits) {
                Ok(dev) => w_dev.push(dev),
                Err(e) => return Some(Err(e)),
            }
        }
        Some(self.run_batched_gemm_bf16_native(&stream, a_batch, w_dev, t, n, m, native_layout))
    }

    /// MXFP4-native sibling of
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_native`] (issue #134
    /// point 3 step 2): `mxfp4_w_batch[i]()` returns `Some((blocks,
    /// scales))` when index `i`'s tensor is MXFP4-backed, `None`
    /// otherwise -- same "whole batch bows out to `None` the moment
    /// any one index isn't" contract as that method's own (no
    /// partial-batch fallback; the caller's separate, unmodified
    /// fallback chain retries the entire batch). `n`/`m` are
    /// `in_features`/`out_features` respectively, same convention as
    /// every other call in this module.
    ///
    /// Unlike `matmul_wt_batched_cached_bf16_native`, there is no
    /// "skip the closure entirely on a cache hit" optimization here:
    /// that method's own closure does real CPU-side work worth
    /// avoiding (a transpose); this one's closure only ever hands back
    /// already-resolved byte slices (`Mxfp4ExpertTensor::
    /// raw_expert_bytes`'s own zero-copy slicing, not a decode), so
    /// calling it again costs nothing worth the extra code to skip.
    /// What actually matters for a repeat call -- the H2D upload -- is
    /// still skipped on a hit, inside
    /// [`GpuMatmul::cached_upload_mxfp4`] itself; only the device-side
    /// widen kernel runs again every time, by design (see
    /// [`MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC`]'s own doc comment).
    ///
    /// `native_layout` must be `true`:
    /// [`MXFP4_BLOCKS_TO_BF16_BITS_KERNEL_SRC`]'s widen kernel always
    /// writes `[in_features, out_features]` row-major (the one layout
    /// `dequantize_expert` itself produces), regardless of this flag's
    /// value -- unlike `matmul_wt_batched_cached_bf16_native`'s own
    /// `w_dev`, which a caller can hand over in either layout. Passing
    /// `false` would make `run_batched_gemm_bf16_native` read that
    /// buffer as if it were the *other* (transposed) layout, silently
    /// computing a wrong answer -- so this returns an explicit error
    /// instead, rather than relying on every future caller to already
    /// know this.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn matmul_wt_batched_cached_mxfp4_native<Wbytes>(&self, a_batch: &[&[f32]], keys: &[&str], mxfp4_w_batch: &[Box<dyn Fn() -> Option<(Wbytes, Wbytes)> + '_>], t: usize, n: usize, m: usize, native_layout: bool) -> Option<Result<Vec<Vec<f32>>, String>>
    where
        Wbytes: std::ops::Deref<Target = [u8]>,
    {
        let mxfp4_to_bf16_bits = self.mxfp4_to_bf16_bits.as_ref()?;
        if !native_layout {
            return Some(Err("matmul_wt_batched_cached_mxfp4_native: native_layout=false is not supported (the widen kernel's output is always native-layout) -- see this method's own doc comment".to_string()));
        }
        let batch_size = a_batch.len();
        if keys.len() != batch_size || mxfp4_w_batch.len() != batch_size {
            return Some(Err(format!(
                "matmul_wt_batched_cached_mxfp4_native: mismatched batch lengths (a={batch_size}, keys={}, mxfp4_w={})",
                keys.len(),
                mxfp4_w_batch.len()
            )));
        }
        if batch_size == 0 {
            return Some(Ok(Vec::new()));
        }
        if !n.is_multiple_of(crate::weights::mxfp4::BLOCK_SIZE) {
            return Some(Err(format!("matmul_wt_batched_cached_mxfp4_native: in_features={n} isn't a multiple of BLOCK_SIZE={}", crate::weights::mxfp4::BLOCK_SIZE)));
        }
        let groups = n / crate::weights::mxfp4::BLOCK_SIZE;
        let stream = self.ctx.default_stream();
        let mut w_dev: Vec<Arc<CudaSlice<u16>>> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let prep_start = std::time::Instant::now();
            let resolved = mxfp4_w_batch[i]();
            self.prep_ns.fetch_add(prep_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            let Some((blocks, scales)) = resolved else {
                // This index's tensor isn't MXFP4-backed -- this path
                // has no fallback of its own (see this method's own
                // doc comment), so the whole batch bows out and leaves
                // the retry to the caller's separate, unmodified
                // dispatcher.
                return None;
            };
            // Issue #134 review fix: `blocks`/`scales` come from an
            // arbitrary caller-supplied closure, not from this
            // method's own validated metadata (unlike
            // `Mxfp4ExpertTensor::raw_expert_bytes`'s own offset math,
            // already checked once in `validate`) -- a mismatched
            // length here would otherwise let the widen kernel below
            // read past the end of the uploaded device buffers, since
            // its thread/block indices are derived purely from
            // `out_features`/`in_features`/`groups`, never from the
            // actual slice lengths. Checked multiplication: `m`/
            // `groups` both come from this call's own parameters, but
            // treated as untrusted the same way `Mxfp4ExpertTensor::
            // validate` treats checkpoint-header values.
            let expect_blocks_len = m.checked_mul(groups).and_then(|v| v.checked_mul(crate::weights::mxfp4::BLOCK_BYTES));
            let expect_scales_len = m.checked_mul(groups);
            if expect_blocks_len != Some(blocks.len()) || expect_scales_len != Some(scales.len()) {
                return Some(Err(format!(
                    "matmul_wt_batched_cached_mxfp4_native: batch index {i}'s blocks/scales length ({}/{}) doesn't match out_features={m} * groups={groups} ({:?}/{:?} bytes expected)",
                    blocks.len(),
                    scales.len(),
                    expect_blocks_len,
                    expect_scales_len,
                )));
            }
            match self.upload_and_widen_mxfp4_to_bf16_bits(&stream, mxfp4_to_bf16_bits, keys[i], &blocks, &scales, m, n, groups) {
                Ok(dev) => w_dev.push(dev),
                Err(e) => return Some(Err(e)),
            }
        }
        let result = self.run_batched_gemm_bf16_native(&stream, a_batch, w_dev, t, n, m, native_layout);
        if result.is_ok() {
            self.mxfp4_native_kernel_calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Some(result)
    }

    /// [`GpuMatmul::run_batched_sgemm`]'s direct-BF16 sibling -- see
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_native`]'s own doc
    /// comment for the full rationale. Same pointer-array-batched
    /// `cublasGemmBatchedEx` shape and the same `native_layout`
    /// `transa`/`lda` selection as `run_batched_sgemm`, but `w_dev` here
    /// holds each weight's *raw* BF16 bits (`CudaSlice<u16>`, never
    /// widened to `f32` on the device at all), and the activation is
    /// narrowed to BF16 on the host
    /// ([`crate::ops::f32_slice_to_bf16_bits`]) before its own upload
    /// instead of staying `f32` -- cuBLAS requires `A`/`B` to share one
    /// data type for this call (`CUDA_R_16BF` here). `C` (the output)
    /// stays `CUDA_R_32F`: a documented, standard cuBLAS combination
    /// (wider accumulation and output dtype than the inputs), so the
    /// caller's own downstream `f32` arithmetic (residual add, RMSNorm,
    /// ...) needs no further widening.
    #[allow(clippy::too_many_arguments)]
    fn run_batched_gemm_bf16_native(&self, stream: &Arc<CudaStream>, a_batch: &[&[f32]], w_dev: Vec<Arc<CudaSlice<u16>>>, t: usize, n: usize, m: usize, native_layout: bool) -> Result<Vec<Vec<f32>>, String> {
        let batch_size = w_dev.len();

        // Same "upload each distinct `a` slice once, by host pointer
        // identity" dedup as `run_batched_sgemm`'s own -- just narrowed
        // to BF16 bits first, and uploaded as `u16` instead of `f32` (a
        // smaller transfer too, not just a different dtype tag).
        let mut a_by_ptr: Vec<(usize, Arc<CudaSlice<u16>>)> = Vec::new();
        let mut a_dev: Vec<Arc<CudaSlice<u16>>> = Vec::with_capacity(batch_size);
        for &a in a_batch {
            let ptr = a.as_ptr() as usize;
            let reused = a_by_ptr.iter().find(|(p, _)| *p == ptr).map(|(_, s)| Arc::clone(s));
            let slice = match reused {
                Some(s) => s,
                None => {
                    let narrow_start = std::time::Instant::now();
                    let bits = crate::ops::f32_slice_to_bf16_bits(a);
                    self.bf16_native_narrow_ns.fetch_add(narrow_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
                    let uploaded = Arc::new(stream.clone_htod(&bits).map_err(|e| format!("host->device copy (a, bf16-narrowed) failed: {e:?}"))?);
                    a_by_ptr.push((ptr, Arc::clone(&uploaded)));
                    uploaded
                }
            };
            a_dev.push(slice);
        }

        let mut c_dev: Vec<CudaSlice<f32>> = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            c_dev.push(stream.alloc_zeros::<f32>(t * m).map_err(|e| format!("device alloc failed: {e:?}"))?);
        }

        let mut records = Vec::with_capacity(batch_size * 3);
        let mut weight_ptrs: Vec<u64> = Vec::with_capacity(batch_size);
        let mut act_ptrs: Vec<u64> = Vec::with_capacity(batch_size);
        let mut out_ptrs: Vec<u64> = Vec::with_capacity(batch_size);
        for ((w, a), c) in w_dev.iter().zip(a_dev.iter()).zip(c_dev.iter_mut()) {
            let (wp, rw) = w.device_ptr(stream);
            let (ap, ra) = a.device_ptr(stream);
            let (cp, rc) = c.device_ptr_mut(stream);
            weight_ptrs.push(wp);
            act_ptrs.push(ap);
            out_ptrs.push(cp);
            records.push(rw);
            records.push(ra);
            records.push(rc);
        }

        let weight_ptr_arr = stream.clone_htod(&weight_ptrs).map_err(|e| format!("host->device copy (weight pointer array) failed: {e:?}"))?;
        let act_ptr_arr = stream.clone_htod(&act_ptrs).map_err(|e| format!("host->device copy (activation pointer array) failed: {e:?}"))?;
        let out_ptr_arr = stream.clone_htod(&out_ptrs).map_err(|e| format!("host->device copy (output pointer array) failed: {e:?}"))?;
        let (weight_arr_addr, _rwa) = weight_ptr_arr.device_ptr(stream);
        let (act_arr_addr, _raa) = act_ptr_arr.device_ptr(stream);
        let (out_arr_addr, _roa) = out_ptr_arr.device_ptr(stream);

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let (weight_transa, weight_lda) = if native_layout {
            (cublasOperation_t::CUBLAS_OP_N, m as i32)
        } else {
            (cublasOperation_t::CUBLAS_OP_T, n as i32)
        };
        let gemm_start = std::time::Instant::now();
        // Safety: same reasoning as `run_batched_sgemm`'s own identical
        // pointer-array safety comment -- every dimension/stride below
        // is derived entirely from `t`/`n`/`m`, and each of
        // `weight_arr_addr`/`act_arr_addr`/`out_arr_addr` points to a
        // device buffer of exactly `batch_size` addresses, each itself
        // already uploaded/allocated to exactly the size this call's
        // `m`/`n`/`k` imply -- `CUDA_R_16BF` for the weight and
        // activation arrays matches `w_dev`/`a_dev`'s own real on-device
        // byte layout (raw BF16 bits, `u16`-sized elements), and
        // `CUDA_R_32F` for the output array matches `c_dev`'s own `f32`
        // allocation.
        let status = unsafe {
            cublasGemmBatchedEx(
                *self.blas.handle(),
                weight_transa,
                cublasOperation_t::CUBLAS_OP_N,
                m as i32,
                t as i32,
                n as i32,
                (&alpha) as *const f32 as *const std::ffi::c_void,
                weight_arr_addr as *const *const std::ffi::c_void,
                cudaDataType_t::CUDA_R_16BF,
                weight_lda,
                act_arr_addr as *const *const std::ffi::c_void,
                cudaDataType_t::CUDA_R_16BF,
                n as i32,
                (&beta) as *const f32 as *const std::ffi::c_void,
                out_arr_addr as *const *mut std::ffi::c_void,
                cudaDataType_t::CUDA_R_32F,
                m as i32,
                batch_size as i32,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        };
        status.result().map_err(|e| format!("cuBLAS gemmBatchedEx (direct BF16) failed: {e:?}"))?;
        self.gemm_ns.fetch_add(gemm_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        drop(records);

        let dtoh_start = std::time::Instant::now();
        let mut out = Vec::with_capacity(batch_size);
        for c in &c_dev {
            out.push(stream.clone_dtoh(c).map_err(|e| format!("device->host copy failed: {e:?}"))?);
        }
        self.dtoh_ns.fetch_add(dtoh_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(out)
    }

    /// The batched-GEMM core
    /// [`GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`] uses once it
    /// has resolved its own `w_dev` (one already-on-device `f32` buffer
    /// per batch index, cached or freshly-widened-scratch, that
    /// method's own business, not this one's) -- split out as its own
    /// function rather than inlined, so a future second caller with a
    /// different way of producing `w_dev` (there was one, issue #101's
    /// original `f32`-only version, folded into #116's version instead
    /// of kept alongside it) doesn't have to duplicate everything from
    /// here on.
    ///
    /// `native_layout` (issue #134, from real profiling data: see
    /// `GptOssModel::transpose_expert_slice`'s own doc comment) selects
    /// which of two *already on-device, bit-identical-either-way*
    /// `w_dev` buffer layouts cuBLAS is told to expect, with no device
    /// work of its own:
    /// - `false` (every family before gpt-oss, and gpt-oss's own
    ///   single-call `expert_mlp` path): `w_dev` holds each weight
    ///   *out-features-major* (`[m, n]` row-major, i.e. the standard HF
    ///   `nn.Linear` layout) -- `transa=CUBLAS_OP_T, lda=n`, matching
    ///   `matmul_wt`'s own documented row-major-as-column-major-
    ///   transpose identity.
    /// - `true` (gpt-oss's fused expert tensors, when the caller's own
    ///   closures hand this method their *raw*, un-transposed bytes):
    ///   `w_dev` holds each weight *in-features-major* (`[n, m]` row-
    ///   major -- gpt-oss's own on-disk layout, unchanged) --
    ///   `transa=CUBLAS_OP_N, lda=m`. A `[n, m]` row-major buffer is
    ///   bit-identical to an `(m, n)` column-major buffer with `lda=m`
    ///   (same identity `matmul_wt`'s comment already relies on, just
    ///   with the dimensions swapped), so cuBLAS reads exactly the
    ///   right `m`x`n` operand straight from the untouched upload --
    ///   skipping `transpose_expert_slice`/`transpose_expert_slice_bf16`
    ///   entirely, which real RunPod profiling (issue #134's
    ///   `prep_ns` counter) found was ~80% of this family's own
    ///   `experts_ms` wall-clock time on the batched decode path.
    #[allow(clippy::too_many_arguments)]
    fn run_batched_sgemm(&self, stream: &Arc<CudaStream>, a_batch: &[&[f32]], w_dev: Vec<Arc<CudaSlice<f32>>>, t: usize, n: usize, m: usize, native_layout: bool) -> Result<Vec<Vec<f32>>, String> {
        let batch_size = w_dev.len();

        // Upload each distinct `a` slice (by host pointer identity) once,
        // reusing its device allocation for every batch index that
        // shares it -- see this method's own doc comment.
        let mut a_by_ptr: Vec<(usize, Arc<CudaSlice<f32>>)> = Vec::new();
        let mut a_dev: Vec<Arc<CudaSlice<f32>>> = Vec::with_capacity(batch_size);
        for &a in a_batch {
            let ptr = a.as_ptr() as usize;
            let reused = a_by_ptr.iter().find(|(p, _)| *p == ptr).map(|(_, s)| Arc::clone(s));
            let slice = match reused {
                Some(s) => s,
                None => {
                    let uploaded = Arc::new(stream.clone_htod(a).map_err(|e| format!("host->device copy (a) failed: {e:?}"))?);
                    a_by_ptr.push((ptr, Arc::clone(&uploaded)));
                    uploaded
                }
            };
            a_dev.push(slice);
        }

        let mut c_dev: Vec<CudaSlice<f32>> = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            c_dev.push(stream.alloc_zeros::<f32>(t * m).map_err(|e| format!("device alloc failed: {e:?}"))?);
        }

        // Collect each batch index's raw device address for the A
        // (weight), B (activation) and C (output) pointer arrays --
        // cuBLAS's "A"/"B" naming here matches `matmul_wt`'s own single-
        // call `gemm` (its `w_dev` is passed as the first/"A" argument,
        // `a_dev` as the second/"B"), not this method's own parameter
        // names. `_records` holds every `SyncOnDrop` guard alive until
        // after the raw FFI call below is issued to the stream -- same
        // "drop after the call that uses the pointer" contract
        // `cudarc`'s own `Gemm` impls follow (see `matmul_wt`'s comment
        // on this), just collected across the whole batch instead of one
        // call's worth.
        let mut records = Vec::with_capacity(batch_size * 3);
        let mut weight_ptrs: Vec<u64> = Vec::with_capacity(batch_size);
        let mut act_ptrs: Vec<u64> = Vec::with_capacity(batch_size);
        let mut out_ptrs: Vec<u64> = Vec::with_capacity(batch_size);
        // `c_dev.iter_mut()` (not indexing `c_dev[i]` in a loop), so each
        // `device_ptr_mut` call's mutable borrow is of a genuinely
        // disjoint element, not a fresh borrow of the whole `Vec` every
        // iteration -- the latter is what indexing would do, and the
        // borrow checker can't see that those borrows don't actually
        // overlap each other the way it can for `iter_mut`'s items.
        for ((w, a), c) in w_dev.iter().zip(a_dev.iter()).zip(c_dev.iter_mut()) {
            let (wp, rw) = w.device_ptr(stream);
            let (ap, ra) = a.device_ptr(stream);
            let (cp, rc) = c.device_ptr_mut(stream);
            weight_ptrs.push(wp);
            act_ptrs.push(ap);
            out_ptrs.push(cp);
            records.push(rw);
            records.push(ra);
            records.push(rc);
        }

        // Each pointer array is itself just data from cuBLAS's point of
        // view (an array of addresses) -- upload it like any other `u64`
        // buffer, then hand cuBLAS *its own* device address, reinterpreted
        // as an array of `f32` pointers (`CUdeviceptr` is a `u64` on every
        // platform CUDA targets, so this bit pattern is already a valid
        // pointer value; only its *type* is being corrected here, not its
        // bits).
        let weight_ptr_arr = stream.clone_htod(&weight_ptrs).map_err(|e| format!("host->device copy (weight pointer array) failed: {e:?}"))?;
        let act_ptr_arr = stream.clone_htod(&act_ptrs).map_err(|e| format!("host->device copy (activation pointer array) failed: {e:?}"))?;
        let out_ptr_arr = stream.clone_htod(&out_ptrs).map_err(|e| format!("host->device copy (output pointer array) failed: {e:?}"))?;
        let (weight_arr_addr, _rwa) = weight_ptr_arr.device_ptr(stream);
        let (act_arr_addr, _raa) = act_ptr_arr.device_ptr(stream);
        let (out_arr_addr, _roa) = out_ptr_arr.device_ptr(stream);

        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        // Safety: `cublasSgemmBatched` trusts the caller's claimed
        // dimensions/strides and pointer-array contents match the real
        // buffers -- `m`/`n`/`k`/`lda`/`ldb`/`ldc` below are derived
        // entirely from `t`/`n`/`m` themselves (not from untrusted
        // input, same reasoning as `matmul_wt`'s own safety comment), and
        // `weight_arr_addr`/`act_arr_addr`/`out_arr_addr` each point to a
        // device buffer of exactly `batch_size` addresses, each of which
        // was itself just allocated/uploaded to exactly the size this
        // call's `m`/`n`/`k` imply. `records` (held alive above, not yet
        // dropped) keeps every one of those addresses valid for the
        // duration of this call.
        let (weight_transa, weight_lda) = if native_layout {
            (cublasOperation_t::CUBLAS_OP_N, m as i32)
        } else {
            (cublasOperation_t::CUBLAS_OP_T, n as i32)
        };
        let gemm_start = std::time::Instant::now();
        let status = unsafe {
            cublasSgemmBatched(
                *self.blas.handle(),
                weight_transa,
                cublasOperation_t::CUBLAS_OP_N,
                m as i32,
                t as i32,
                n as i32,
                &alpha as *const f32,
                weight_arr_addr as *const *const f32,
                weight_lda,
                act_arr_addr as *const *const f32,
                n as i32,
                &beta as *const f32,
                out_arr_addr as *const *mut f32,
                m as i32,
                batch_size as i32,
            )
        };
        status.result().map_err(|e| format!("cuBLAS gemmBatched failed: {e:?}"))?;
        self.gemm_ns.fetch_add(gemm_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // Dropped explicitly, now that the call they guard has been
        // issued to the stream -- not just left to drop at the end of
        // the function, which would otherwise overlap this scope's own
        // later immutable borrows of `c_dev` below (`device_ptr_mut`'s
        // mutable borrow is tied to each `SyncOnDrop`'s lifetime).
        drop(records);

        let dtoh_start = std::time::Instant::now();
        let mut out = Vec::with_capacity(batch_size);
        for c in &c_dev {
            out.push(stream.clone_dtoh(c).map_err(|e| format!("device->host copy failed: {e:?}"))?);
        }
        self.dtoh_ns.fetch_add(dtoh_start.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(out)
    }

    /// Reconciles `gpu_cache` against the host `k_all`/`v_all` truth
    /// (issue #153, see this module's own doc comment on [`GpuKvCache`]):
    /// `k_all`/`v_all` must already include the new `tn` positions (same
    /// "caller appends first" contract as
    /// `ops::causal_gqa_attention`'s own doc comment), so
    /// `k_all.len() / kv_dim - tn` is how many positions the device
    /// mirror *should* already hold if it's still in sync.
    ///
    /// Common case (in sync, spare capacity): uploads only the new `tn`
    /// rows into the existing allocation's unused tail via
    /// `CudaSlice::slice_mut`/`stream.memcpy_htod` -- no reallocation, no
    /// re-upload of anything already resident. Resync case (first call
    /// for this cache, capacity exceeded, or `gpu_cache` was `None` --
    /// after a prior GPU error or a `LayerCache` `Clone`): allocates a
    /// fresh buffer sized `max(total_len, old_cap * 2)` and uploads the
    /// *entire* current `k_all`/`v_all`. See the module doc comment for
    /// why this is amortized O(1) per token overall despite looking like
    /// a full re-upload here.
    fn sync_kv_cache(&self, stream: &Arc<CudaStream>, gpu_cache: &mut Option<GpuKvCache>, k_all: &[f32], v_all: &[f32], kv_dim: usize, tn: usize) -> Result<(), String> {
        let total_len = k_all.len() / kv_dim;
        let prev_len = total_len - tn;
        let in_sync_with_room = matches!(gpu_cache, Some(c) if c.len == prev_len && total_len <= c.cap);
        if in_sync_with_room {
            let c = gpu_cache.as_mut().expect("in_sync_with_room implies Some");
            stream
                .memcpy_htod(&k_all[prev_len * kv_dim..total_len * kv_dim], &mut c.k.slice_mut(prev_len * kv_dim..total_len * kv_dim))
                .map_err(|e| format!("KV cache host->device append (k) failed: {e:?}"))?;
            stream
                .memcpy_htod(&v_all[prev_len * kv_dim..total_len * kv_dim], &mut c.v.slice_mut(prev_len * kv_dim..total_len * kv_dim))
                .map_err(|e| format!("KV cache host->device append (v) failed: {e:?}"))?;
            c.len = total_len;
            return Ok(());
        }
        let new_cap = match gpu_cache {
            Some(c) => total_len.max(c.cap * 2),
            None => total_len.max(MIN_GPU_KV_CACHE_CAPACITY),
        };
        let mut k_dev = stream.alloc_zeros::<f32>(new_cap * kv_dim).map_err(|e| format!("KV cache device alloc (k) failed: {e:?}"))?;
        let mut v_dev = stream.alloc_zeros::<f32>(new_cap * kv_dim).map_err(|e| format!("KV cache device alloc (v) failed: {e:?}"))?;
        stream.memcpy_htod(k_all, &mut k_dev.slice_mut(0..total_len * kv_dim)).map_err(|e| format!("KV cache host->device copy (k) failed: {e:?}"))?;
        stream.memcpy_htod(v_all, &mut v_dev.slice_mut(0..total_len * kv_dim)).map_err(|e| format!("KV cache host->device copy (v) failed: {e:?}"))?;
        *gpu_cache = Some(GpuKvCache { k: k_dev, v: v_dev, len: total_len, cap: new_cap });
        Ok(())
    }

    /// GPU counterpart of `ops::causal_gqa_attention` (issue #153): syncs
    /// `gpu_cache` (see [`GpuMatmul::sync_kv_cache`]), uploads `q`,
    /// launches [`CAUSAL_GQA_ATTENTION_KERNEL_SRC`], and downloads the
    /// attention output. `Err` on any failure -- including
    /// `causal_gqa_attention` (the compiled kernel) being `None`, i.e.
    /// `nvrtc` unavailable on this machine -- for [`Matmul::causal_gqa_attention`]
    /// to fall back to the CPU for that call.
    #[allow(clippy::too_many_arguments)]
    pub fn causal_gqa_attention(&self, q: &[f32], k_all: &[f32], v_all: &[f32], gpu_cache: &mut Option<GpuKvCache>, tn: usize, heads: usize, kv_heads: usize, head_dim: usize, start_pos: usize, window: Option<usize>, sinks: Option<&[f32]>) -> Result<Vec<f32>, String> {
        let kernel = self.causal_gqa_attention.as_ref().ok_or("causal GQA attention GPU kernel unavailable (nvrtc)")?;
        let stream = self.ctx.default_stream();
        let kv_dim = kv_heads * head_dim;
        self.sync_kv_cache(&stream, gpu_cache, k_all, v_all, kv_dim, tn)?;
        let cache = gpu_cache.as_ref().expect("sync_kv_cache always leaves gpu_cache populated on success");

        let q_dim = heads * head_dim;
        let q_dev = stream.clone_htod(q).map_err(|e| format!("host->device copy (q) failed: {e:?}"))?;
        let mut out_dev = stream.alloc_zeros::<f32>(tn * q_dim).map_err(|e| format!("device alloc (attention output) failed: {e:?}"))?;

        let cfg = causal_gqa_attention_launch_config(heads, tn, head_dim);
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let (t_i, heads_i, kv_heads_i, head_dim_i, start_pos_i) = (tn as i32, heads as i32, kv_heads as i32, head_dim as i32, start_pos as i32);
        let window_i = window.map(|w| w as i32).unwrap_or(-1);
        // `-FLT_MAX` sentinel per head when there are no real sinks --
        // see `CAUSAL_GQA_ATTENTION_KERNEL_SRC`'s own doc comment for why
        // that's an exact, not approximate, no-op.
        let sinks_host: std::borrow::Cow<[f32]> = match sinks {
            Some(s) => std::borrow::Cow::Borrowed(s),
            None => std::borrow::Cow::Owned(vec![f32::MIN; heads]),
        };
        let sinks_dev = stream.clone_htod(&sinks_host[..]).map_err(|e| format!("host->device copy (sinks) failed: {e:?}"))?;
        // Safety: the kernel trusts these claimed dimensions match the
        // real buffers -- `t_i`/`heads_i`/`kv_heads_i`/`head_dim_i`/
        // `start_pos_i` are derived entirely from this call's own
        // `tn`/`heads`/`kv_heads`/`head_dim`/`start_pos` (not untrusted
        // input); `q_dev` was just uploaded to exactly `tn*q_dim`
        // elements; `cache.k`/`cache.v` hold at least
        // `(start_pos+tn)*kv_dim` valid elements per `sync_kv_cache`'s
        // own contract (`cache.len == total_len == start_pos+tn` after
        // syncing); `out_dev` was just allocated to exactly `tn*q_dim`.
        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&q_dev)
                .arg(&cache.k)
                .arg(&cache.v)
                .arg(&mut out_dev)
                .arg(&t_i)
                .arg(&heads_i)
                .arg(&kv_heads_i)
                .arg(&head_dim_i)
                .arg(&start_pos_i)
                .arg(&scale)
                .arg(&window_i)
                .arg(&sinks_dev)
                .launch(cfg)
        }
        .map_err(|e| format!("causal GQA attention kernel launch failed: {e:?}"))?;
        stream.clone_dtoh(&out_dev).map_err(|e| format!("device->host copy (attention output) failed: {e:?}"))
    }

    /// GPU counterpart of `ops::rmsnorm` (issue #163): uploads `x` and
    /// `weight`, launches [`RMSNORM_KERNEL_SRC`] (one block per row),
    /// downloads the normalized result. `Err` on any failure -- including
    /// `rmsnorm` (the compiled kernel) being `None`, i.e. `nvrtc`
    /// unavailable on this machine -- for [`Matmul::rmsnorm`] to fall
    /// back to the CPU for that call.
    pub fn rmsnorm(&self, x: &[f32], t: usize, d: usize, weight: &[f32], eps: f32, unit_offset: bool) -> Result<Vec<f32>, String> {
        let kernel = self.rmsnorm.as_ref().ok_or("RMSNorm GPU kernel unavailable (nvrtc)")?;
        let stream = self.ctx.default_stream();
        let x_dev = stream.clone_htod(x).map_err(|e| format!("host->device copy (rmsnorm x) failed: {e:?}"))?;
        let w_dev = stream.clone_htod(weight).map_err(|e| format!("host->device copy (rmsnorm weight) failed: {e:?}"))?;
        let mut out_dev = stream.alloc_zeros::<f32>(x.len()).map_err(|e| format!("device alloc (rmsnorm output) failed: {e:?}"))?;

        let cfg = rmsnorm_launch_config(t, d);
        let (d_i, unit_offset_i) = (d as i32, unit_offset as i32);
        // Safety: `d_i` is this call's own `d`, matching how `x_dev`/
        // `out_dev` (each `t*d` elements) and `w_dev` (`d` elements) were
        // just sized/uploaded; `grid_dim.x == t` (see
        // `rmsnorm_launch_config`), so every block's own `row =
        // blockIdx.x` indexes a real row of `x_dev`/`out_dev`.
        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&x_dev)
                .arg(&mut out_dev)
                .arg(&w_dev)
                .arg(&d_i)
                .arg(&eps)
                .arg(&unit_offset_i)
                .launch(cfg)
        }
        .map_err(|e| format!("RMSNorm kernel launch failed: {e:?}"))?;
        stream.clone_dtoh(&out_dev).map_err(|e| format!("device->host copy (rmsnorm output) failed: {e:?}"))
    }

    /// GPU counterpart of `ops::apply_rope` (issue #163): computes the
    /// frequency table on the host (`ops::rope_freqs`, shared with the
    /// CPU path -- see [`APPLY_ROPE_KERNEL_SRC`]'s own doc comment for
    /// why), uploads it alongside `x`, launches the kernel, and writes
    /// the rotated result back into `x` -- same in-place contract as
    /// `ops::apply_rope`. `Err` on any failure, including the kernel
    /// being `None` (`nvrtc` unavailable), for [`Matmul::apply_rope`] to
    /// fall back to the CPU for that call, leaving `x` untouched (the
    /// CPU path then rotates it instead).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_rope(&self, x: &mut [f32], t: usize, n_heads: usize, head_dim: usize, start_pos: usize, theta: f32, scaling: Option<&crate::ops::RopeScaling>) -> Result<(), String> {
        let kernel = self.apply_rope.as_ref().ok_or("RoPE GPU kernel unavailable (nvrtc)")?;
        let half = head_dim / 2;
        let freqs = crate::ops::rope_freqs(head_dim, theta, scaling);
        let stream = self.ctx.default_stream();
        let mut x_dev = stream.clone_htod(&*x).map_err(|e| format!("host->device copy (rope x) failed: {e:?}"))?;
        let freqs_dev = stream.clone_htod(&freqs).map_err(|e| format!("host->device copy (rope freqs) failed: {e:?}"))?;
        let total = (t * n_heads * half) as i64;
        let cfg = LaunchConfig::for_num_elems(total.max(0) as u32);
        let (n_heads_i, head_dim_i, half_i, start_pos_i) = (n_heads as i32, head_dim as i32, half as i32, start_pos as i32);
        let attention_factor = crate::ops::RopeScaling::attention_factor(scaling);
        // Safety: `half_i`/`n_heads_i`/`head_dim_i` match how `x_dev`
        // (`t*n_heads*head_dim` elements) and `freqs_dev` (`half`
        // elements) were just sized/uploaded; the kernel's own `idx >=
        // total` guard discards the padding threads `for_num_elems`'s
        // rounding up to a full block can launch beyond the real work.
        unsafe {
            stream
                .launch_builder(kernel)
                .arg(&mut x_dev)
                .arg(&freqs_dev)
                .arg(&n_heads_i)
                .arg(&head_dim_i)
                .arg(&half_i)
                .arg(&start_pos_i)
                .arg(&total)
                .arg(&attention_factor)
                .launch(cfg)
        }
        .map_err(|e| format!("RoPE kernel launch failed: {e:?}"))?;
        let out = stream.clone_dtoh(&x_dev).map_err(|e| format!("device->host copy (rope x) failed: {e:?}"))?;
        x.copy_from_slice(&out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn available_is_false_without_the_gpu_feature() {
        #[cfg(not(feature = "gpu"))]
        assert!(!available());
    }

    /// An empty cache (`already_used_by_both = 0`) should get exactly
    /// `max_vram_pct%` of whatever's free -- the same figure
    /// `GpuMatmul::new`'s own one-time startup budget computes, since at
    /// that point the caches are equally empty.
    #[test]
    fn combined_budget_bytes_on_an_empty_cache_is_pct_of_free() {
        let total = 24_000_000_000u64;
        assert_eq!(combined_budget_bytes(total, 0, 80), total * 80 / 100);
    }

    /// The property the earlier, buggy formula lacked: as the two
    /// caches' own tracked usage grows while nothing else on the device
    /// changes (so `free_bytes` shrinks by exactly as much as
    /// `already_used_by_both` grows), the budget must stay constant, not
    /// climb towards the device's full capacity.
    #[test]
    fn combined_budget_bytes_does_not_ratchet_as_the_caches_grow() {
        let total = 24_000_000_000u64;
        let empty_budget = combined_budget_bytes(total, 0, 80);
        for used in [1_000_000_000u64, 10_000_000_000, 19_000_000_000, 23_999_999_999] {
            let free = total - used;
            assert_eq!(
                combined_budget_bytes(free, used, 80),
                empty_budget,
                "budget drifted at used={used} (free={free})"
            );
        }
    }

    /// The reactivity #111 actually wanted: if some *other* consumer on
    /// the same device (another process, a concurrent request's own
    /// scratch buffers) takes VRAM without either cache's own
    /// `used_bytes()` reflecting it, the shared budget must shrink in
    /// response, not stay pinned at the device's original full capacity.
    #[test]
    fn combined_budget_bytes_shrinks_when_something_else_uses_vram() {
        let total = 24_000_000_000u64;
        let baseline = combined_budget_bytes(total, 0, 80);
        let other_process_bytes = 4_000_000_000u64;
        let shrunk = combined_budget_bytes(total - other_process_bytes, 0, 80);
        assert!(shrunk < baseline);
        assert_eq!(shrunk, (total - other_process_bytes) * 80 / 100);
    }

    /// `max_vram_pct` over 100 must still behave as a hard cap at the
    /// full combined total, not overflow or exceed it.
    #[test]
    fn combined_budget_bytes_clamps_pct_over_100() {
        let total = 24_000_000_000u64;
        assert_eq!(combined_budget_bytes(total, 0, 150), combined_budget_bytes(total, 0, 100));
    }

    /// `Matmul::new(true)` must still produce a *working* dispatcher on
    /// a machine with no `gpu` feature (or no device) -- the whole point
    /// of `Matmul` is that `use_gpu = true` degrades to the CPU path
    /// rather than panicking or silently doing nothing. Runs regardless
    /// of the `gpu` feature or real hardware, unlike
    /// `matmul_wt_matches_cpu_on_random_input` below; tolerance-based
    /// (not exact equality) because `use_gpu = true` on a real device
    /// takes the actual cuBLAS path, whose floating-point accumulation
    /// order differs from the CPU's.
    #[test]
    fn matmul_dispatches_correctly_regardless_of_use_gpu() {
        let (t, n, m) = (4, 5, 3);
        let mut rng = crate::rng::Rng::new(7);
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let w: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let expected = crate::ops::matmul_wt(&a, &w, t, n, m);

        for use_gpu in [false, true] {
            let dispatcher = Matmul::new(use_gpu, DEFAULT_MAX_VRAM_PCT);
            let actual = dispatcher.matmul_wt(&a, &w, t, n, m);
            for (e, g) in expected.iter().zip(actual.iter()) {
                assert!((e - g).abs() < 1e-3, "use_gpu={use_gpu}: expected {e}, got {g}");
            }
        }
    }

    /// Only actually exercises `GpuMatmul` when both the `gpu` feature is
    /// compiled in *and* a real device initializes -- `cargo test` (no
    /// features) never runs this body at all; `cargo test --features gpu`
    /// on a machine with no CUDA device skips it via the `available()`
    /// check rather than failing, since "no GPU here" isn't a test
    /// failure. The only machine where this test has ever actually run is
    /// not this one -- see this module's own doc comment.
    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_matches_cpu_on_random_input() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (5, 7, 3);
        let mut rng = crate::rng::Rng::new(42);
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let w: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();

        let expected = crate::ops::matmul_wt(&a, &w, t, n, m);
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let actual = gpu.matmul_wt(&a, &w, t, n, m).expect("gemm should succeed on a real device");

        for (e, g) in expected.iter().zip(actual.iter()) {
            assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
        }
    }

    /// `GpuMatmul::causal_gqa_attention` (issue #153) must match
    /// `ops::causal_gqa_attention` across plain multi-head (`kv_heads ==
    /// heads`), GQA (`kv_heads < heads`), and MQA (`kv_heads == 1`)
    /// grouping, and across a sequence of calls simulating a real
    /// decode: a multi-token prefill (exercises `sync_kv_cache`'s resync
    /// path, the device cache's first allocation) followed by two
    /// single-token decode steps (exercises its common, in-sync-with-room
    /// append path). Same skip/availability posture as
    /// `matmul_wt_matches_cpu_on_random_input` above.
    #[test]
    #[cfg(feature = "gpu")]
    fn causal_gqa_attention_matches_cpu_on_random_input() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        for &(heads, kv_heads, head_dim) in &[(4usize, 4usize, 8usize), (4, 2, 8), (4, 1, 8)] {
            let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
            let mut rng = crate::rng::Rng::new(123);
            let mut gpu_cache: Option<GpuKvCache> = None;
            let mut host_k: Vec<f32> = Vec::new();
            let mut host_v: Vec<f32> = Vec::new();
            let q_dim = heads * head_dim;
            let kv_dim = kv_heads * head_dim;
            let mut start_pos = 0usize;

            for &tn in &[3usize, 1, 1] {
                let q: Vec<f32> = (0..tn * q_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
                let k_new: Vec<f32> = (0..tn * kv_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
                let v_new: Vec<f32> = (0..tn * kv_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
                host_k.extend_from_slice(&k_new);
                host_v.extend_from_slice(&v_new);

                let expected = crate::ops::causal_gqa_attention(&q, &host_k, &host_v, tn, heads, kv_heads, head_dim, start_pos, None, None);
                let actual = gpu
                    .causal_gqa_attention(&q, &host_k, &host_v, &mut gpu_cache, tn, heads, kv_heads, head_dim, start_pos, None, None)
                    .expect("attention kernel should succeed on a real device");

                for (e, g) in expected.iter().zip(actual.iter()) {
                    assert!((e - g).abs() < 1e-3, "heads={heads} kv_heads={kv_heads} head_dim={head_dim} start_pos={start_pos}: expected {e}, got {g}");
                }
                start_pos += tn;
            }
        }
    }

    /// Same property as `causal_gqa_attention_matches_cpu_on_random_input`
    /// above, specifically for the two gpt-oss-only parameters (issue
    /// #134): a sliding window and learned per-head sinks, exercised
    /// together since a real gpt-oss layer always has both (every layer
    /// has `sinks`; only half have a `window`).
    #[test]
    #[cfg(feature = "gpu")]
    fn causal_gqa_attention_window_and_sinks_match_cpu_on_random_input() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (heads, kv_heads, head_dim) = (4usize, 2usize, 8usize);
        let window = 3usize;
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let mut rng = crate::rng::Rng::new(321);
        let sinks: Vec<f32> = (0..heads).map(|_| rng.uniform() * 4.0 - 2.0).collect();
        let mut gpu_cache: Option<GpuKvCache> = None;
        let mut host_k: Vec<f32> = Vec::new();
        let mut host_v: Vec<f32> = Vec::new();
        let q_dim = heads * head_dim;
        let kv_dim = kv_heads * head_dim;
        let mut start_pos = 0usize;

        for &tn in &[3usize, 1, 1, 1] {
            let q: Vec<f32> = (0..tn * q_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let k_new: Vec<f32> = (0..tn * kv_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let v_new: Vec<f32> = (0..tn * kv_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            host_k.extend_from_slice(&k_new);
            host_v.extend_from_slice(&v_new);

            let expected = crate::ops::causal_gqa_attention(&q, &host_k, &host_v, tn, heads, kv_heads, head_dim, start_pos, Some(window), Some(&sinks));
            let actual = gpu
                .causal_gqa_attention(&q, &host_k, &host_v, &mut gpu_cache, tn, heads, kv_heads, head_dim, start_pos, Some(window), Some(&sinks))
                .expect("attention kernel should succeed on a real device");

            for (e, g) in expected.iter().zip(actual.iter()) {
                assert!((e - g).abs() < 1e-3, "start_pos={start_pos}: expected {e}, got {g}");
            }
            start_pos += tn;
        }
    }

    /// `GpuMatmul::rmsnorm` (issue #163) must match `ops::rmsnorm` for a
    /// multi-row batch (prefill-shaped, `t > 1`) and a single row
    /// (decode-shaped, `t == 1`) -- the two distinct launch-grid sizes
    /// ([`rmsnorm_launch_config`]'s `grid_dim.x == t`), both with `d`
    /// well past [`RMSNORM_BLOCK_DIM_MAX`] (so the kernel's own
    /// grid-stride column loop is actually exercised, not just its
    /// reduction) and `d` well under it. `unit_offset` is exercised too
    /// (Gemma's convention, even though no GPU-wired family uses it
    /// today -- see the kernel's own doc comment on why this dispatcher
    /// still supports it faithfully). Same skip/availability posture as
    /// `causal_gqa_attention_matches_cpu_on_random_input` above.
    #[test]
    #[cfg(feature = "gpu")]
    fn rmsnorm_matches_cpu_on_random_input() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let mut rng = crate::rng::Rng::new(321);
        for &(t, d, unit_offset) in &[(5usize, 4096usize, false), (1, 4096, false), (5, 16, true)] {
            let x: Vec<f32> = (0..t * d).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let weight: Vec<f32> = (0..d).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let eps = 1e-5f32;
            let expected = crate::ops::rmsnorm(&x, t, d, &weight, eps, unit_offset);
            let actual = gpu.rmsnorm(&x, t, d, &weight, eps, unit_offset).expect("rmsnorm kernel should succeed on a real device");
            for (e, g) in expected.iter().zip(actual.iter()) {
                assert!((e - g).abs() < 1e-3, "t={t} d={d} unit_offset={unit_offset}: expected {e}, got {g}");
            }
        }
    }

    /// `GpuMatmul::apply_rope` (issue #163) must match `ops::apply_rope`
    /// across a `start_pos > 0` decode step, plain RoPE (`scaling =
    /// None`) and "llama3" frequency-rescaled RoPE (`scaling = Some`,
    /// real `Llama-3.1-8B`-shaped parameters) -- the scaling case is the
    /// one that matters: `RoPE`'s own smoothing formula lives only in
    /// `ops::rope_freqs`, shared by both paths (see
    /// `APPLY_ROPE_KERNEL_SRC`'s own doc comment), so this is what would
    /// catch a mismatch between that shared computation and the
    /// kernel's much simpler elementwise use of it. Same skip/
    /// availability posture as `causal_gqa_attention_matches_cpu_on_random_input`
    /// above.
    #[test]
    #[cfg(feature = "gpu")]
    fn apply_rope_matches_cpu_on_random_input() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let mut rng = crate::rng::Rng::new(456);
        let (t, n_heads, head_dim, start_pos, theta) = (3usize, 4usize, 8usize, 17usize, 10000.0f32);
        let llama3_scaling = crate::ops::RopeScaling::Llama3(crate::ops::Llama3RopeScaling { factor: 8.0, low_freq_factor: 1.0, high_freq_factor: 4.0, original_max_position_embeddings: 8192.0 });
        let yarn_scaling = crate::ops::RopeScaling::Yarn(crate::ops::YarnRopeScaling { factor: 32.0, beta_fast: 32.0, beta_slow: 1.0, original_max_position_embeddings: 4096.0, truncate: false, attention_factor: 1.3465736 });
        for (label, scaling) in [("none", None), ("llama3", Some(&llama3_scaling)), ("yarn", Some(&yarn_scaling))] {
            let x: Vec<f32> = (0..t * n_heads * head_dim).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let mut expected = x.clone();
            crate::ops::apply_rope(&mut expected, t, n_heads, head_dim, start_pos, theta, scaling);
            let mut actual = x.clone();
            gpu.apply_rope(&mut actual, t, n_heads, head_dim, start_pos, theta, scaling).expect("rope kernel should succeed on a real device");
            for (e, g) in expected.iter().zip(actual.iter()) {
                assert!((e - g).abs() < 1e-3, "scaling={label}: expected {e}, got {g}");
            }
        }
    }

    /// `matmul_wt_cached` (issue #84) must still match the CPU, both on
    /// the first call for a `key` (upload-and-cache) and on a later call
    /// reusing it (cache hit) -- and a cache hit must also tolerate a
    /// *different* `a` than the one passed on the first call, since only
    /// `w` is meant to be cached. Same skip/availability posture as
    /// `matmul_wt_matches_cpu_on_random_input` above.
    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_cached_matches_cpu_and_reuses_the_upload_on_a_hit() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (5, 7, 3);
        let mut rng = crate::rng::Rng::new(99);
        let w: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");

        for _ in 0..2 {
            let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let expected = crate::ops::matmul_wt(&a, &w, t, n, m);
            let actual = gpu.matmul_wt_cached(&a, "shared.weight", &|| w.as_slice(), t, n, m).expect("gemm should succeed on a real device");
            for (e, g) in expected.iter().zip(actual.iter()) {
                assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
            }
        }
        assert_eq!(gpu.weight_cache.lock().unwrap().len(), 1, "both calls used the same key, so only one upload should be cached");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_cached_skips_the_closure_entirely_on_a_cache_hit() {
        // Issue #106: a GPU cache hit must never call `w` at all -- that's
        // the whole point (skipping the host-side decode a real caller's
        // closure would otherwise redo on every call, hit or not).
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (4, 6, 2);
        let mut rng = crate::rng::Rng::new(100);
        let w: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let calls = std::sync::atomic::AtomicU64::new(0);
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();

        gpu.matmul_wt_cached(&a, "only.weight", &|| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            w.as_slice()
        }, t, n, m)
            .expect("gemm should succeed on a real device");
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1, "first call is a miss, so the closure must run exactly once");

        for _ in 0..3 {
            gpu.matmul_wt_cached(&a, "only.weight", &|| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                w.as_slice()
            }, t, n, m)
                .expect("gemm should succeed on a real device");
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1, "every later call is a cache hit, so the closure must never run again");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn bf16_to_f32_kernel_is_available_and_widens_bit_patterns_correctly() {
        // Exercises `GpuMatmul::bf16_to_f32` directly, bypassing
        // `matmul_wt_bf16_cached` entirely -- this is specifically a
        // test of the `nvrtc`-compiled kernel's own correctness, not of
        // the gemm call that consumes its output (already covered by
        // `matmul_wt_bf16_cached_matches_cpu_reference...` below). Also
        // confirms `GpuMatmul::new` actually compiled this kernel
        // successfully on this real device, rather than silently
        // falling back to `None` (see this module's own doc comment on
        // why that fallback exists and when it triggers).
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let bf16_to_f32 = gpu.bf16_to_f32.as_ref().expect("nvrtc should have compiled this kernel on a real device");
        let mut rng = crate::rng::Rng::new(104);
        let numel = 37; // deliberately not a multiple of a typical block size
        let w_f32: Vec<f32> = (0..numel).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let w_bits: Vec<u16> = w_f32.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
        let expected: Vec<f32> = w_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();

        let stream = gpu.ctx.default_stream();
        let w_bits_dev = stream.clone_htod(&w_bits).unwrap();
        let mut out_dev = stream.alloc_zeros::<f32>(numel).unwrap();
        unsafe {
            stream
                .launch_builder(bf16_to_f32)
                .arg(&mut out_dev)
                .arg(&w_bits_dev)
                .arg(&numel)
                .launch(LaunchConfig::for_num_elems(numel as u32))
        }
        .expect("kernel launch should succeed on a real device");
        let actual = stream.clone_dtoh(&out_dev).unwrap();

        assert_eq!(actual, expected, "the widening kernel must reproduce exactly the same bits a host-side u32::<<16 widening would");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_bf16_cached_matches_cpu_reference_computed_from_the_same_truncated_weights() {
        // The CPU reference here deliberately uses the *already-BF16-
        // truncated* weight values widened back to f32, not the
        // original full-precision ones -- this test is checking that
        // this call's own device-side widening kernel + f32 gemm is
        // correct, not that storing a weight as BF16 loses no
        // information (it does, by design, same as every other BF16
        // weight this project loads -- see `safetensors.rs`'s own
        // `decode_bytes`).
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (5, 7, 3);
        let mut rng = crate::rng::Rng::new(101);
        let w_f32: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let w_bits: Vec<u16> = w_f32.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
        let w_truncated: Vec<f32> = w_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");

        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let expected = crate::ops::matmul_wt(&a, &w_truncated, t, n, m);
        let actual = gpu.matmul_wt_bf16_cached(&a, "bf16.weight", &|| w_bits.as_slice(), t, n, m).expect("widen+gemm should succeed on a real device");
        for (e, g) in expected.iter().zip(actual.iter()) {
            assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
        }
        assert_eq!(gpu.weight_cache_bf16.lock().unwrap().len(), 1);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_bf16_cached_skips_the_closure_entirely_on_a_cache_hit() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (4, 6, 2);
        let mut rng = crate::rng::Rng::new(102);
        let w_bits: Vec<u16> = (0..m * n).map(|_| rng.uniform().to_bits() as u16).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let calls = std::sync::atomic::AtomicU64::new(0);
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();

        gpu.matmul_wt_bf16_cached(&a, "only.weight", &|| {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            w_bits.as_slice()
        }, t, n, m)
            .expect("widen+gemm should succeed on a real device");
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1, "first call is a miss, so the closure must run exactly once");

        for _ in 0..3 {
            gpu.matmul_wt_bf16_cached(&a, "only.weight", &|| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                w_bits.as_slice()
            }, t, n, m)
                .expect("widen+gemm should succeed on a real device");
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1, "every later call is a cache hit, so the closure must never run again");
    }

    /// `Matmul::matmul_wt_cached_bf16_or_f32`'s own dispatch is the
    /// actual code path gpt-oss's (issue #134) expensive per-expert
    /// transpose `bf16_w` closures go through -- the test above only
    /// confirms `GpuMatmul::matmul_wt_bf16_cached` itself was always
    /// lazy; this confirms the *wrapper* around it (which used to call
    /// `bf16_w()` unconditionally, every call, to decide whether to
    /// even attempt the BF16 path at all) now skips it too on a hit.
    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_cached_bf16_or_f32_skips_the_bf16_closure_entirely_on_a_cache_hit() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (4, 6, 2);
        let mut rng = crate::rng::Rng::new(104);
        let w_bits: Vec<u16> = (0..m * n).map(|_| rng.uniform().to_bits() as u16).collect();
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let dispatcher = Matmul::new(true, DEFAULT_MAX_VRAM_PCT);
        let calls = std::sync::atomic::AtomicU64::new(0);
        let bf16_w = || -> Option<&[u16]> {
            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(w_bits.as_slice())
        };

        dispatcher.matmul_wt_cached_bf16_or_f32(&a, "only.weight", &|| None::<(&[i8], &[f32])>, &bf16_w, &|| w_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect::<Vec<f32>>(), t, n, m);
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1, "first call is a miss, so the wrapper's own bf16_w closure must run exactly once");

        for _ in 0..3 {
            dispatcher.matmul_wt_cached_bf16_or_f32(&a, "only.weight", &|| None::<(&[i8], &[f32])>, &bf16_w, &|| w_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect::<Vec<f32>>(), t, n, m);
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 1, "every later call is a GPU cache hit, so the wrapper must never call bf16_w again -- it already knows the answer from its own cache");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn f32_and_bf16_weight_caches_share_one_live_vram_budget() {
        // Not a test of real eviction-under-pressure (that needs a model
        // large enough to actually saturate a real device's VRAM, hence
        // confirmed on real hardware instead -- see
        // `docs/benchmarks/`) -- just confirming the wiring itself: an
        // upload on either cache is visible to the other's own
        // `live_combined_budget_bytes` computation, via each cache's
        // real `used_bytes()`, not two caches that only ever look at
        // their own.
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (3, 4, 2);
        let mut rng = crate::rng::Rng::new(103);
        let w_f32: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let w_bits: Vec<u16> = (0..m * n).map(|_| rng.uniform().to_bits() as u16).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();

        gpu.matmul_wt_cached(&a, "f32.weight", &|| w_f32.as_slice(), t, n, m).expect("gemm should succeed on a real device");
        gpu.matmul_wt_bf16_cached(&a, "bf16.weight", &|| w_bits.as_slice(), t, n, m).expect("widen+gemm should succeed on a real device");

        let f32_used = gpu.weight_cache.lock().unwrap().used_bytes();
        let bf16_used = gpu.weight_cache_bf16.lock().unwrap().used_bytes();
        assert!(f32_used > 0, "the f32 cache should have recorded its own upload");
        assert!(bf16_used > 0, "the bf16 cache should have recorded its own upload");
        assert_eq!(bf16_used, (m * n * std::mem::size_of::<u16>()) as u64, "the bf16 cache's own entry should cost half as many bytes as the same-shaped f32 one");
        assert_eq!(f32_used, (m * n * std::mem::size_of::<f32>()) as u64);

        let f32_budget = gpu.weight_cache.lock().unwrap().budget_bytes();
        let bf16_budget = gpu.weight_cache_bf16.lock().unwrap().budget_bytes();
        assert_eq!(f32_budget, bf16_budget + f32_used, "the bf16 cache's own ceiling must already have the f32 cache's usage subtracted out of the same shared total the f32 cache's own ceiling was computed from -- otherwise each cache could grow to the full shared allowance independently, summing to twice the intended VRAM ceiling (the real bug found on real hardware in issue #111's second qualification run)");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn int8_to_f32_kernel_is_available_and_widens_values_correctly() {
        // Issue #118's own mirror of `bf16_to_f32_kernel_is_available_
        // and_widens_bit_patterns_correctly` above -- exercises
        // `GpuMatmul::int8_to_f32` directly, bypassing
        // `matmul_wt_int8_cached` entirely, and confirms `GpuMatmul::new`
        // actually compiled it on this real device rather than silently
        // falling back to `None`.
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let int8_to_f32 = gpu.int8_to_f32.as_ref().expect("nvrtc should have compiled this kernel on a real device");
        let row_width = 5usize;
        let rows = 3usize;
        let numel = row_width * rows;
        let data: Vec<i8> = (0..numel as i64).map(|i| ((i * 37) % 127 - 63) as i8).collect();
        let data_bits: Vec<u8> = data.iter().map(|&v| v as u8).collect();
        let scales: Vec<f32> = vec![0.5, 1.25, -2.0];
        let expected: Vec<f32> = data.iter().enumerate().map(|(i, &v)| v as f32 * scales[i / row_width]).collect();

        let stream = gpu.ctx.default_stream();
        let data_dev = stream.clone_htod(&data_bits).unwrap();
        let scales_dev = stream.clone_htod(&scales).unwrap();
        let mut out_dev = stream.alloc_zeros::<f32>(numel).unwrap();
        unsafe {
            stream
                .launch_builder(int8_to_f32)
                .arg(&mut out_dev)
                .arg(&data_dev)
                .arg(&scales_dev)
                .arg(&row_width)
                .arg(&numel)
                .launch(int8_widen_launch_config(row_width, rows))
        }
        .expect("kernel launch should succeed on a real device");
        let actual = stream.clone_dtoh(&out_dev).unwrap();

        assert_eq!(actual, expected, "the widening kernel must reproduce exactly the same i8*scale values a host-side computation would");
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_int8_cached_matches_cpu_reference_computed_from_the_same_quantized_weights() {
        // Same posture as `matmul_wt_bf16_cached_matches_cpu_reference_
        // computed_from_the_same_truncated_weights` above: the CPU
        // reference dequantizes the *same* int8 data/scales this call
        // uploads, not the original full-precision values -- this test
        // checks the device-side widen+gemm is correct, not that int8
        // quantization itself is lossless (it isn't, by design).
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (5, 7, 3);
        let mut rng = crate::rng::Rng::new(106);
        let data: Vec<i8> = (0..m * n).map(|_| (rng.uniform() * 254.0 - 127.0) as i8).collect();
        let scales: Vec<f32> = (0..m).map(|_| rng.uniform() * 2.0 + 0.1).collect();
        let w_dequantized: Vec<f32> = data.iter().enumerate().map(|(i, &v)| v as f32 * scales[i / n]).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");

        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let expected = crate::ops::matmul_wt(&a, &w_dequantized, t, n, m);
        let actual = gpu.matmul_wt_int8_cached(&a, "int8.weight", &data, &scales, t, n, m).expect("widen+gemm should succeed on a real device");
        for (e, g) in expected.iter().zip(actual.iter()) {
            assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
        }
        assert_eq!(gpu.weight_cache_int8.lock().unwrap().len(), 1);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_int8_cached_reuses_the_upload_on_a_hit() {
        // Issue #118's own int8 mirror of `matmul_wt_cached_matches_cpu_
        // and_reuses_the_upload_on_a_hit` above -- `data`/`scales` are
        // plain slices here, not a closure (see `matmul_wt_int8_cached`'s
        // own doc comment on why: `get_int8_quantized` is already cheap
        // regardless of hit or miss, so there's nothing to defer), so
        // what this confirms is the *upload itself* -- not a host-side
        // decode -- only happens once per `key`.
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (4, 6, 2);
        let mut rng = crate::rng::Rng::new(107);
        let data: Vec<i8> = (0..m * n).map(|_| (rng.uniform() * 254.0 - 127.0) as i8).collect();
        let scales: Vec<f32> = (0..m).map(|_| rng.uniform() * 2.0 + 0.1).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");

        for _ in 0..3 {
            let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            gpu.matmul_wt_int8_cached(&a, "only.weight", &data, &scales, t, n, m).expect("widen+gemm should succeed on a real device");
        }
        let (hits, misses, _) = gpu.cache_stats();
        assert_eq!(misses, 1, "only the first call should be a genuine upload miss");
        assert_eq!(hits, 2, "the other two calls reuse the same cached upload");
        assert_eq!(gpu.weight_cache_int8.lock().unwrap().len(), 1);
    }

    #[test]
    #[cfg(feature = "gpu")]
    fn f32_bf16_and_int8_weight_caches_share_one_live_vram_budget() {
        // Three-cache extension of `f32_and_bf16_weight_caches_share_
        // one_live_vram_budget` above (issue #118) -- same "confirm the
        // wiring, not real eviction-under-pressure" posture.
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (3, 4, 2);
        let mut rng = crate::rng::Rng::new(108);
        let w_f32: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let w_bits: Vec<u16> = (0..m * n).map(|_| rng.uniform().to_bits() as u16).collect();
        let data: Vec<i8> = (0..m * n).map(|_| (rng.uniform() * 254.0 - 127.0) as i8).collect();
        let scales: Vec<f32> = (0..m).map(|_| rng.uniform() * 2.0 + 0.1).collect();
        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();

        gpu.matmul_wt_cached(&a, "f32.weight", &|| w_f32.as_slice(), t, n, m).expect("gemm should succeed on a real device");
        gpu.matmul_wt_bf16_cached(&a, "bf16.weight", &|| w_bits.as_slice(), t, n, m).expect("widen+gemm should succeed on a real device");
        gpu.matmul_wt_int8_cached(&a, "int8.weight", &data, &scales, t, n, m).expect("widen+gemm should succeed on a real device");

        let f32_used = gpu.weight_cache.lock().unwrap().used_bytes();
        let bf16_used = gpu.weight_cache_bf16.lock().unwrap().used_bytes();
        let int8_used = gpu.weight_cache_int8.lock().unwrap().used_bytes();
        assert!(f32_used > 0 && bf16_used > 0 && int8_used > 0, "all three caches should have recorded their own upload");
        assert_eq!(int8_used, (m * n + m * std::mem::size_of::<f32>()) as u64, "the int8 cache's own entry is data bytes plus one f32 scale per row");

        // Each cache's own ceiling is the *same* shared combined budget
        // minus whatever the *other two* already hold -- so adding each
        // cache's own usage back to its own ceiling must recover that
        // same combined figure from all three, same property the
        // two-cache version of this test checks between just two.
        let f32_budget = gpu.weight_cache.lock().unwrap().budget_bytes();
        let bf16_budget = gpu.weight_cache_bf16.lock().unwrap().budget_bytes();
        let int8_budget = gpu.weight_cache_int8.lock().unwrap().budget_bytes();
        let combined_from_f32 = f32_budget + bf16_used + int8_used;
        let combined_from_bf16 = bf16_budget + f32_used + int8_used;
        let combined_from_int8 = int8_budget + f32_used + bf16_used;
        assert_eq!(combined_from_f32, combined_from_bf16, "the f32 and bf16 caches must agree on the same shared combined budget");
        assert_eq!(combined_from_f32, combined_from_int8, "the f32 and int8 caches must agree on the same shared combined budget (the three-cache generalization this issue adds)");
    }

    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_bf16_or_f32_matches_cpu_on_a_mixed_batch() {
        // Issue #116: a real batch mixes BF16-on-disk and f32-on-disk
        // tensors (nothing about which experts a decode step selects
        // lines up with which of them happen to be stored as BF16), so
        // this test deliberately exercises both in one call, not just
        // one or the other -- same CPU-reference-from-the-truncated-
        // weights posture as `matmul_wt_bf16_cached_matches_cpu_reference...`
        // above, for the indices that go through the BF16 path.
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (3, 5, 2);
        let mut rng = crate::rng::Rng::new(105);
        let batch_size = 4;
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        // Every index reuses the *same* `a` slice (by pointer identity),
        // same as every real caller (`qwen3.rs`'s `moe_single_token_batched_gpu`
        // batches several experts against one shared hidden-state row) --
        // exercises the host->device upload dedup `run_batched_sgemm`
        // does for `a_batch`, not just the per-item weight resolution
        // this test is primarily about.
        let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a.as_slice()).collect();

        // Indices 0 and 2 are BF16 on disk; 1 and 3 are f32 on disk --
        // deliberately alternating, not grouped, so a bug that only
        // shows up when a BF16 index follows an f32 one (or vice versa)
        // isn't hidden by always picking the same order.
        let mut w_f32: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
        let mut w_bits: Vec<Vec<u16>> = Vec::with_capacity(batch_size);
        let mut expected: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            let raw: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            if i % 2 == 0 {
                let bits: Vec<u16> = raw.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
                let truncated: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
                expected.push(crate::ops::matmul_wt(&a, &truncated, t, n, m));
                w_bits.push(bits);
                w_f32.push(Vec::new());
            } else {
                expected.push(crate::ops::matmul_wt(&a, &raw, t, n, m));
                w_f32.push(raw);
                w_bits.push(Vec::new());
            }
        }

        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let keys: Vec<String> = (0..batch_size).map(|i| format!("mixed.weight.{i}")).collect();
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        // No index in this test is int8-quantized -- `matmul_wt_bf16_or_f32`'s
        // own int8/bf16 fallthrough per index is exercised separately
        // by `matmul_wt_int8_cached_matches_cpu_reference...` below;
        // every closure here just returns `None`.
        let int8_closures: Vec<Box<dyn Fn() -> Option<(Vec<i8>, Vec<f32>)>>> = (0..batch_size).map(|_| Box::new(|| None) as Box<dyn Fn() -> Option<(Vec<i8>, Vec<f32>)>>).collect();
        let bf16_closures: Vec<Box<dyn Fn() -> Option<Vec<u16>>>> = w_bits
            .iter()
            .cloned()
            .map(|bits| Box::new(move || if bits.is_empty() { None } else { Some(bits.clone()) }) as Box<dyn Fn() -> Option<Vec<u16>>>)
            .collect();
        let f32_closures: Vec<Box<dyn Fn() -> Vec<f32>>> = w_f32.iter().cloned().map(|w| Box::new(move || w.clone()) as Box<dyn Fn() -> Vec<f32>>).collect();

        let actual = gpu
            .matmul_wt_batched_cached_bf16_or_f32(&a_batch, &key_refs, &int8_closures, &bf16_closures, &f32_closures, t, n, m, false)
            .expect("batched widen+gemm should succeed on a real device");

        assert_eq!(actual.len(), expected.len());
        for (i, (e, g)) in expected.iter().zip(actual.iter()).enumerate() {
            for (ev, gv) in e.iter().zip(g.iter()) {
                assert!((ev - gv).abs() < 1e-3, "batch index {i}: expected {ev}, got {gv}");
            }
        }
        assert_eq!(gpu.weight_cache_bf16.lock().unwrap().len(), 2, "the two BF16-on-disk indices should have landed in the bf16 cache");
        assert_eq!(gpu.weight_cache.lock().unwrap().len(), 2, "the two f32-on-disk indices should have landed in the f32 cache");
    }

    /// Batched sibling of
    /// `matmul_wt_cached_bf16_or_f32_skips_the_bf16_closure_entirely_on_a_cache_hit`:
    /// `GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`'s own per-index
    /// loop used to call `bf16_w_batch[i]()` unconditionally too, for
    /// the same reason -- this is the exact loop
    /// `moe_single_token_batched_gpu` (issue #101/#116, and gpt-oss's
    /// own port, issue #134) runs once per decode step.
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_bf16_or_f32_skips_the_bf16_closures_entirely_on_a_cache_hit() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (1, 5, 2);
        let mut rng = crate::rng::Rng::new(106);
        let batch_size = 3;
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a.as_slice()).collect();
        let w_bits: Vec<Vec<u16>> = (0..batch_size).map(|_| (0..m * n).map(|_| rng.uniform().to_bits() as u16).collect()).collect();
        let keys: Vec<String> = (0..batch_size).map(|i| format!("batched-hit.weight.{i}")).collect();
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let calls = std::sync::atomic::AtomicU64::new(0);

        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let int8_closures: Vec<Box<dyn Fn() -> Option<(Vec<i8>, Vec<f32>)>>> = (0..batch_size).map(|_| Box::new(|| None) as Box<dyn Fn() -> Option<(Vec<i8>, Vec<f32>)>>).collect();
        let f32_closures: Vec<Box<dyn Fn() -> Vec<f32>>> =
            (0..batch_size).map(|_| Box::new(|| -> Vec<f32> { unreachable!("every index here is BF16 on disk; the f32 fallback must never run") }) as Box<dyn Fn() -> Vec<f32>>).collect();
        let counting_bf16_closures: Vec<Box<dyn Fn() -> Option<Vec<u16>>>> = w_bits
            .iter()
            .cloned()
            .map(|bits| {
                let calls = &calls;
                Box::new(move || {
                    calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    Some(bits.clone())
                }) as Box<dyn Fn() -> Option<Vec<u16>>>
            })
            .collect();

        gpu.matmul_wt_batched_cached_bf16_or_f32(&a_batch, &key_refs, &int8_closures, &counting_bf16_closures, &f32_closures, t, n, m, false)
            .expect("batched widen+gemm should succeed on a real device");
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), batch_size as u64, "first call: every index is a miss, so every bf16_w_batch[i] must run exactly once");

        for _ in 0..3 {
            gpu.matmul_wt_batched_cached_bf16_or_f32(&a_batch, &key_refs, &int8_closures, &counting_bf16_closures, &f32_closures, t, n, m, false)
                .expect("batched widen+gemm should succeed on a real device");
        }
        assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), batch_size as u64, "every later call is a GPU cache hit for every index, so bf16_w_batch[i] must never run again");
    }

    /// `native_layout: true` (issue #134, from real `prep_ns` profiling
    /// data -- see `GpuMatmul::run_batched_sgemm`'s own doc comment):
    /// gpt-oss's `moe_single_token_batched_gpu` hands this dispatcher
    /// raw, un-transposed `[n, m]` row-major bytes directly, so the
    /// correct CPU reference is `ops::matmul` (the native-layout
    /// contract), not `ops::matmul_wt` (every other call's own
    /// out-features-major contract, exercised by
    /// `matmul_wt_batched_cached_bf16_or_f32_matches_cpu_on_a_mixed_batch`
    /// above). Deliberately non-square (`n != m`) -- a transposed-vs-
    /// native `lda`/`transa` mixup would silently read past one
    /// dimension's own bytes and into the next weight's (or past the
    /// buffer's own end) the moment the two dimensions differ, where a
    /// square matrix would hide the bug. Covers both `t == 1` (decode,
    /// `moe_single_token_batched_gpu`'s own real shape) and `t > 1`
    /// (batch) in one test, each under its own keys so neither call
    /// can accidentally reuse the other's cached bytes.
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_bf16_or_f32_native_layout_matches_cpu_matmul_for_decode_and_batch() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (n, m) = (5, 7);
        let mut rng = crate::rng::Rng::new(134);
        let batch_size = 3;

        for (label, t) in [("decode", 1usize), ("batch", 4usize)] {
            let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a.as_slice()).collect();
            // Index 0 is BF16-on-disk (truncated, so the CPU reference
            // matches exactly what the widen kernel reconstructs);
            // index 1 is f32-on-disk; index 2 is BF16 again -- same
            // "don't always pick the same path" alternation as the
            // mixed-batch test above.
            let mut w_native: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
            let mut w_bits: Vec<Vec<u16>> = Vec::with_capacity(batch_size);
            let mut expected: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                // Native, un-transposed layout: `[n, m]` row-major, the
                // same shape `ops::matmul`'s own `w` parameter expects.
                let raw: Vec<f32> = (0..n * m).map(|_| rng.uniform() * 2.0 - 1.0).collect();
                if i == 1 {
                    expected.push(crate::ops::matmul(&a, &raw, t, n, m));
                    w_native.push(raw);
                    w_bits.push(Vec::new());
                } else {
                    let bits: Vec<u16> = raw.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
                    let truncated: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
                    expected.push(crate::ops::matmul(&a, &truncated, t, n, m));
                    w_bits.push(bits);
                    w_native.push(Vec::new());
                }
            }

            let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
            let keys: Vec<String> = (0..batch_size).map(|i| format!("native.{label}.weight.{i}")).collect();
            let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            let int8_closures: Vec<Box<dyn Fn() -> Option<(Vec<i8>, Vec<f32>)>>> = (0..batch_size).map(|_| Box::new(|| None) as Box<dyn Fn() -> Option<(Vec<i8>, Vec<f32>)>>).collect();
            let calls = std::sync::atomic::AtomicU64::new(0);
            let bf16_closures: Vec<Box<dyn Fn() -> Option<Vec<u16>>>> = w_bits
                .iter()
                .cloned()
                .map(|bits| {
                    let calls = &calls;
                    Box::new(move || {
                        if bits.is_empty() {
                            None
                        } else {
                            calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            Some(bits.clone())
                        }
                    }) as Box<dyn Fn() -> Option<Vec<u16>>>
                })
                .collect();
            let f32_closures: Vec<Box<dyn Fn() -> Vec<f32>>> = w_native.iter().cloned().map(|w| Box::new(move || w.clone()) as Box<dyn Fn() -> Vec<f32>>).collect();

            let actual = gpu
                .matmul_wt_batched_cached_bf16_or_f32(&a_batch, &key_refs, &int8_closures, &bf16_closures, &f32_closures, t, n, m, true)
                .unwrap_or_else(|e| panic!("[{label}] native-layout batched widen+gemm should succeed on a real device: {e}"));
            assert_eq!(actual.len(), expected.len(), "[{label}]");
            for (i, (e, g)) in expected.iter().zip(actual.iter()).enumerate() {
                for (ev, gv) in e.iter().zip(g.iter()) {
                    assert!((ev - gv).abs() < 1e-3, "[{label}] batch index {i}: expected {ev}, got {gv}");
                }
            }
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 2, "[{label}] first call: both BF16 indices are a miss, so each bf16_w_batch[i] runs exactly once");

            // Cache-hit repeat: `peek_bf16`'s widen-on-hit path never
            // calls `bf16_w_batch[i]()` again, but must still produce
            // the exact same `native_layout` result -- confirms the
            // layout choice isn't somehow only correct on the fresh-
            // upload path.
            let actual_again = gpu
                .matmul_wt_batched_cached_bf16_or_f32(&a_batch, &key_refs, &int8_closures, &bf16_closures, &f32_closures, t, n, m, true)
                .unwrap_or_else(|e| panic!("[{label}] native-layout batched widen+gemm (cache hit) should succeed on a real device: {e}"));
            assert_eq!(calls.load(std::sync::atomic::Ordering::Relaxed), 2, "[{label}] second call: every index is a GPU cache hit, so bf16_w_batch[i] must not run again");
            for (i, (e, g)) in expected.iter().zip(actual_again.iter()).enumerate() {
                for (ev, gv) in e.iter().zip(g.iter()) {
                    assert!((ev - gv).abs() < 1e-3, "[{label}] (cache hit) batch index {i}: expected {ev}, got {gv}");
                }
            }
        }
    }

    /// Issue #134, direct-BF16 GEMM path
    /// ([`GpuMatmul::matmul_wt_batched_cached_bf16_native`]): unlike
    /// `matmul_wt_batched_cached_bf16_or_f32`'s own CPU reference (which
    /// only narrows `w`, since that path widens BF16 weights to `f32` on
    /// the device and leaves the activation `a` as `f32` all the way
    /// through), this path narrows *both* operands to BF16 on the host
    /// before upload -- `cublasGemmBatchedEx` requires `A`/`B` to share
    /// one dtype (`CUDA_R_16BF`), so `a` goes through
    /// `ops::f32_slice_to_bf16_bits` (round-to-nearest-even) exactly
    /// like the real `gpt_oss.rs` call sites do. The correct reference
    /// therefore narrows+widens `a` the same way, on top of the existing
    /// truncate+widen-exactly convention the other tests in this file
    /// use for `w` (disk-stored BF16, so truncation -- not rounding --
    /// is what a real loader would have already done). `C` stays `f32`
    /// (`CUBLAS_COMPUTE_32F`), so the reference's own matmul can stay
    /// `f32` throughout once both inputs are widened back. Covers both
    /// `t == 1` (decode) and `t > 1` (batch/prefill), and both
    /// `native_layout` values (gpt-oss's `moe_single_token_batched_gpu`/
    /// `expert_mlp` always pass `true`, but `false` is cheap to cover
    /// too since `run_batched_gemm_bf16_native` branches on it the same
    /// way `run_batched_sgemm` does).
    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_batched_cached_bf16_native_matches_narrowed_reference_for_decode_and_batch() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (n, m) = (5, 7);
        let mut rng = crate::rng::Rng::new(1340);
        let batch_size = 3;

        for native_layout in [true, false] {
            for (label, t) in [("decode", 1usize), ("batch", 4usize)] {
                let a_raw: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
                let a_bits = crate::ops::f32_slice_to_bf16_bits(&a_raw);
                let a_narrowed: Vec<f32> = a_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
                let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a_raw.as_slice()).collect();

                let mut w_bits: Vec<Vec<u16>> = Vec::with_capacity(batch_size);
                let mut expected: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
                for _ in 0..batch_size {
                    let raw: Vec<f32> = (0..m * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
                    let bits: Vec<u16> = raw.iter().map(|f| (f.to_bits() >> 16) as u16).collect();
                    let truncated: Vec<f32> = bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
                    expected.push(if native_layout { crate::ops::matmul(&a_narrowed, &truncated, t, n, m) } else { crate::ops::matmul_wt(&a_narrowed, &truncated, t, n, m) });
                    w_bits.push(bits);
                }

                let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
                let keys: Vec<String> = (0..batch_size).map(|i| format!("native-bf16.{native_layout}.{label}.weight.{i}")).collect();
                let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
                let bf16_closures: Vec<Box<dyn Fn() -> Option<Vec<u16>>>> = w_bits.iter().cloned().map(|bits| Box::new(move || Some(bits.clone())) as Box<dyn Fn() -> Option<Vec<u16>>>).collect();

                let actual = gpu
                    .matmul_wt_batched_cached_bf16_native(&a_batch, &key_refs, &bf16_closures, t, n, m, native_layout)
                    .unwrap_or_else(|| panic!("[native_layout={native_layout}, {label}] every index is BF16 on disk, so this path must not bow out"))
                    .unwrap_or_else(|e| panic!("[native_layout={native_layout}, {label}] direct-BF16 batched gemm should succeed on a real device: {e}"));
                assert_eq!(actual.len(), expected.len(), "[native_layout={native_layout}, {label}]");
                for (i, (e, g)) in expected.iter().zip(actual.iter()).enumerate() {
                    for (ev, gv) in e.iter().zip(g.iter()) {
                        assert!((ev - gv).abs() < 1e-3, "[native_layout={native_layout}, {label}] batch index {i}: expected {ev}, got {gv}");
                    }
                }
            }
        }
    }

    /// `matmul_wt_batched_cached_bf16_native` has no `f32` fallback of
    /// its own (see its own doc comment) -- the moment *any* index in
    /// the batch isn't BF16 on disk, the whole call must bow out with
    /// `None` so the caller's separate, unmodified
    /// `try_matmul_wt_batched_cached_bf16_or_f32` dispatcher can retry
    /// the entire batch, rather than this path silently returning a
    /// partial or wrong result for the other indices.
    #[test]
    #[cfg(feature = "gpu")]
    fn matmul_wt_batched_cached_bf16_native_returns_none_when_any_index_is_not_bf16_on_disk() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (1, 5, 2);
        let mut rng = crate::rng::Rng::new(1341);
        let batch_size = 3;
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a.as_slice()).collect();
        let keys: Vec<String> = (0..batch_size).map(|i| format!("native-bf16-none.weight.{i}")).collect();
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        // Index 1 isn't BF16 on disk (closure returns `None`), same as
        // a real tensor that only exists as `f32` -- the other two
        // indices return `Some`, confirming the `None` wins even when
        // it isn't the first index checked.
        let bf16_closures: Vec<Box<dyn Fn() -> Option<Vec<u16>>>> = (0..batch_size)
            .map(|i| {
                if i == 1 {
                    Box::new(|| None) as Box<dyn Fn() -> Option<Vec<u16>>>
                } else {
                    let bits: Vec<u16> = (0..m * n).map(|_| rng.uniform().to_bits() as u16).collect();
                    Box::new(move || Some(bits.clone())) as Box<dyn Fn() -> Option<Vec<u16>>>
                }
            })
            .collect();

        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let result = gpu.matmul_wt_batched_cached_bf16_native(&a_batch, &key_refs, &bf16_closures, t, n, m, true);
        assert!(result.is_none(), "one non-BF16 index must make the whole batch bow out with None, not a partial result");
    }

    /// Issue #134 point 3 step 2's real MXFP4 GPU kernel, checked
    /// against a CPU reference that goes through the exact same steps
    /// as the real `gpt_oss.rs` call sites: random raw MXFP4
    /// `blocks`/`scales` decoded via
    /// [`crate::weights::mxfp4::dequantize_expert`] (the same function
    /// the CPU-fallback path already uses), then narrowed to BF16 via
    /// [`crate::ops::f32_to_bf16_round`] on both the weight and the
    /// activation (matching `run_batched_gemm_bf16_native`'s own
    /// narrowing of `a`), then a plain `f32` `matmul` -- BF16-precision
    /// tolerance, not exact equality, for the same reason
    /// `try_matmul_wt_batched_cached_mxfp4_native`'s own doc comment
    /// gives.
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_mxfp4_native_matches_dequantized_reference_for_decode_and_batch() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (n, m) = (64, 5); // n=in_features (2 groups of 32), m=out_features
        let groups = n / crate::weights::mxfp4::BLOCK_SIZE;
        let mut rng = crate::rng::Rng::new(1342);
        let batch_size = 3;

        for (label, t) in [("decode", 1usize), ("batch", 4usize)] {
            let a_raw: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
            let a_narrowed: Vec<f32> = a_raw.iter().map(|&x| f32::from_bits((crate::ops::f32_to_bf16_round(x) as u32) << 16)).collect();
            let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a_raw.as_slice()).collect();

            let mut raw_pairs: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(batch_size);
            let mut expected: Vec<Vec<f32>> = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                let blocks: Vec<u8> = (0..m * groups * crate::weights::mxfp4::BLOCK_BYTES).map(|_| (rng.uniform() * 256.0) as u8).collect();
                // Realistic scale range only (100..=150, comfortably
                // covering the 117..=128 actually observed in a real
                // checkpoint -- see the `weights::mxfp4` module doc
                // comment's own caveat about that range being a
                // sample, not a guarantee). A user review (2027-01-02)
                // found the previous `0..=254` range could and did
                // produce `scale_byte=253` paired with a `+-6.0`
                // nibble, overflowing the f32 reference to `+-inf` and
                // making this tolerance-based `abs(diff) < 1e-3`
                // assertion meaningless for that element. Infinity/NaN
                // behavior has its own dedicated exact-equality test
                // below instead of being mixed into this one.
                let scales: Vec<u8> = (0..m * groups).map(|_| 100u8 + (rng.uniform() * 51.0) as u8).collect();
                let decoded = crate::weights::mxfp4::dequantize_expert(&blocks, &scales, m, n);
                let w_narrowed: Vec<f32> = decoded.iter().map(|&x| f32::from_bits((crate::ops::f32_to_bf16_round(x) as u32) << 16)).collect();
                expected.push(crate::ops::matmul(&a_narrowed, &w_narrowed, t, n, m));
                raw_pairs.push((blocks, scales));
            }

            let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
            let keys: Vec<String> = (0..batch_size).map(|i| format!("native-mxfp4.{label}.weight.{i}")).collect();
            let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
            let mxfp4_closures: Vec<Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>> = raw_pairs.iter().cloned().map(|pair| Box::new(move || Some(pair.clone())) as Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>).collect();

            let actual = gpu
                .matmul_wt_batched_cached_mxfp4_native(&a_batch, &key_refs, &mxfp4_closures, t, n, m, true)
                .unwrap_or_else(|| panic!("[{label}] every index is MXFP4-backed, so this path must not bow out"))
                .unwrap_or_else(|e| panic!("[{label}] direct-MXFP4 batched gemm should succeed on a real device: {e}"));
            assert_eq!(actual.len(), expected.len(), "[{label}]");
            for (i, (e, g)) in expected.iter().zip(actual.iter()).enumerate() {
                for (ev, gv) in e.iter().zip(g.iter()) {
                    assert!((ev - gv).abs() < 1e-3, "[{label}] batch index {i}: expected {ev}, got {gv}");
                }
            }
        }
    }

    /// Dedicated, exact-equality coverage of the two non-finite cases
    /// the realistic test above deliberately excludes (user review,
    /// 2027-01-02): a scale byte large enough to overflow a legal
    /// (non-reserved) value to `+-inf`, and `scale_byte=255`'s
    /// spec-reserved "whole block is NaN" case (see `weights::mxfp4`'s
    /// own module doc comment). Both are checked against a CPU
    /// reference built the same way as the realistic test's own
    /// (`dequantize_expert` + BF16 narrowing + `ops::matmul`), but
    /// compared with `==`/`is_nan()` instead of a tolerance:
    /// IEEE-754 infinity and NaN propagation through multiply-add is
    /// bit-exact and deterministic on any conforming hardware, so
    /// there is no rounding noise here to tolerate, and a
    /// tolerance-based comparison would either panic on `NaN - NaN`
    /// (always `false`, not `< 1e-3`) or silently pass for the wrong
    /// reason on `inf - inf` (`NaN`, same problem). Each case is built
    /// as a single-group (`in_features=32`), single-output-feature
    /// (`out_features=1`) expert with only one nonzero element, so the
    /// expected result is unambiguous (see each case's own comment).
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_mxfp4_native_handles_infinity_and_nan_consistently_with_reference() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (1, 32, 1);
        let a: Vec<f32> = vec![1.0; n];
        let a_narrowed: Vec<f32> = a.iter().map(|&x| f32::from_bits((crate::ops::f32_to_bf16_round(x) as u32) << 16)).collect();

        // Case 1: every nibble is 0 (value 0.0) except nibble 7 (value
        // 6.0, at in-feature index 0), with `scale_byte=254` --
        // `6.0 * 2^(254-127) = 6.0 * 2^127`, which overflows f32 to
        // `+inf`; every other element decodes to exactly `0.0` (`0 *
        // 2^127` doesn't overflow). `matmul`'s single output is then
        // `1.0*inf + 31*(1.0*0.0) = inf`, not `NaN`, because none of
        // the zero elements are paired with a non-finite weight.
        let mut blocks_inf = vec![0u8; crate::weights::mxfp4::BLOCK_BYTES];
        blocks_inf[0] = 7; // low nibble of byte 0 -> in-feature index 0
        let scales_inf = vec![254u8];

        // Case 2: `scale_byte=255` makes the *entire* 32-element block
        // `NaN`, regardless of the (arbitrary) nibble bytes -- so the
        // single output is `NaN` no matter what `a` is (IEEE-754: any
        // term `x*NaN` or `x+NaN` is `NaN`).
        let blocks_nan = vec![0xABu8; crate::weights::mxfp4::BLOCK_BYTES];
        let scales_nan = vec![255u8];

        for (label, blocks, scales) in [("overflow-to-inf", blocks_inf, scales_inf), ("scale-0xff-to-nan", blocks_nan, scales_nan)] {
            let decoded = crate::weights::mxfp4::dequantize_expert(&blocks, &scales, m, n);
            let w_narrowed: Vec<f32> = decoded.iter().map(|&x| f32::from_bits((crate::ops::f32_to_bf16_round(x) as u32) << 16)).collect();
            let expected = crate::ops::matmul(&a_narrowed, &w_narrowed, t, n, m);

            let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
            let keys = [format!("native-mxfp4-nonfinite.{label}.weight.0")];
            let key_refs = [keys[0].as_str()];
            let blocks_c = blocks.clone();
            let scales_c = scales.clone();
            let mxfp4_closures: [Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>; 1] = [Box::new(move || Some((blocks_c.clone(), scales_c.clone())))];
            let a_batch = [a.as_slice()];

            let actual = gpu
                .matmul_wt_batched_cached_mxfp4_native(&a_batch, &key_refs, &mxfp4_closures, t, n, m, true)
                .unwrap_or_else(|| panic!("[{label}] every index is MXFP4-backed, so this path must not bow out"))
                .unwrap_or_else(|e| panic!("[{label}] direct-MXFP4 batched gemm should succeed on a real device: {e}"));
            assert_eq!(actual.len(), 1, "[{label}]");
            assert_eq!(expected.len(), 1, "[{label}]");
            if label == "overflow-to-inf" {
                assert_eq!(expected[0], f32::INFINITY, "[{label}] reference itself should be +inf -- test construction bug if not");
                assert_eq!(actual[0][0], f32::INFINITY, "[{label}] expected +inf, got {}", actual[0][0]);
            } else {
                assert!(expected[0].is_nan(), "[{label}] reference itself should be NaN -- test construction bug if not");
                assert!(actual[0][0].is_nan(), "[{label}] expected NaN, got {}", actual[0][0]);
            }
        }
    }

    /// Issue #134 review fix (2027-01-02): a caller-supplied
    /// `blocks`/`scales` pair whose length doesn't match
    /// `out_features * groups * BLOCK_BYTES`/`out_features * groups`
    /// must be rejected with an explicit `Err` before the widen kernel
    /// launches, not read out of bounds on the device.
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_mxfp4_native_rejects_mismatched_blocks_scales_length() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (1, 32, 2);
        let a: Vec<f32> = vec![1.0; n];
        let a_batch = [a.as_slice()];
        let keys = ["native-mxfp4-badlen.weight.0"];
        // Correct length would be m*groups*BLOCK_BYTES = 2*1*16 = 32
        // bytes; one byte short.
        let blocks = vec![0u8; 31];
        let scales = vec![100u8; 2];
        let mxfp4_closures: [Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>; 1] = [Box::new(move || Some((blocks.clone(), scales.clone())))];

        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let result = gpu.matmul_wt_batched_cached_mxfp4_native(&a_batch, &keys, &mxfp4_closures, t, n, m, true);
        match result {
            Some(Err(e)) => assert!(e.contains("doesn't match"), "unexpected error message: {e}"),
            Some(Ok(_)) => panic!("a mismatched blocks/scales length must not silently succeed"),
            None => panic!("a mismatched blocks/scales length must still return Some(Err(..)), not None"),
        }
    }

    /// Same "whole batch bows out to `None`" contract as
    /// `matmul_wt_batched_cached_bf16_native_returns_none_when_any_index_is_not_bf16_on_disk`,
    /// for the MXFP4-native path.
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_mxfp4_native_returns_none_when_any_index_is_not_mxfp4_backed() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (1, 32, 2);
        let groups = n / crate::weights::mxfp4::BLOCK_SIZE;
        let mut rng = crate::rng::Rng::new(1343);
        let batch_size = 3;
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let a_batch: Vec<&[f32]> = (0..batch_size).map(|_| a.as_slice()).collect();
        let keys: Vec<String> = (0..batch_size).map(|i| format!("native-mxfp4-none.weight.{i}")).collect();
        let key_refs: Vec<&str> = keys.iter().map(String::as_str).collect();
        let mxfp4_closures: Vec<Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>> = (0..batch_size)
            .map(|i| {
                if i == 1 {
                    Box::new(|| None) as Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>
                } else {
                    let blocks: Vec<u8> = (0..m * groups * crate::weights::mxfp4::BLOCK_BYTES).map(|_| (rng.uniform() * 256.0) as u8).collect();
                    let scales: Vec<u8> = (0..m * groups).map(|_| (rng.uniform() * 255.0) as u8).collect();
                    Box::new(move || Some((blocks.clone(), scales.clone()))) as Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>
                }
            })
            .collect();

        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let result = gpu.matmul_wt_batched_cached_mxfp4_native(&a_batch, &key_refs, &mxfp4_closures, t, n, m, true);
        assert!(result.is_none(), "one non-MXFP4 index must make the whole batch bow out with None, not a partial result");
    }

    /// `native_layout=false` must be an explicit `Err`, not a silently
    /// wrong answer -- see `matmul_wt_batched_cached_mxfp4_native`'s
    /// own doc comment for why this path can't honor that flag the way
    /// `matmul_wt_batched_cached_bf16_native` does.
    #[test]
    #[cfg(feature = "gpu")]
    #[allow(clippy::type_complexity)]
    fn matmul_wt_batched_cached_mxfp4_native_rejects_native_layout_false() {
        if !available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let (t, n, m) = (1, 32, 2);
        let groups = n / crate::weights::mxfp4::BLOCK_SIZE;
        let mut rng = crate::rng::Rng::new(1344);
        let a: Vec<f32> = (0..t * n).map(|_| rng.uniform() * 2.0 - 1.0).collect();
        let a_batch: Vec<&[f32]> = vec![a.as_slice()];
        let keys = ["native-mxfp4-layout.weight.0"];
        let blocks: Vec<u8> = (0..m * groups * crate::weights::mxfp4::BLOCK_BYTES).map(|_| (rng.uniform() * 256.0) as u8).collect();
        let scales: Vec<u8> = (0..m * groups).map(|_| (rng.uniform() * 255.0) as u8).collect();
        let mxfp4_closures: Vec<Box<dyn Fn() -> Option<(Vec<u8>, Vec<u8>)>>> = vec![Box::new(move || Some((blocks.clone(), scales.clone())))];

        let gpu = GpuMatmul::new(DEFAULT_MAX_VRAM_PCT).expect("device available per the check above");
        let result = gpu.matmul_wt_batched_cached_mxfp4_native(&a_batch, &keys, &mxfp4_closures, t, n, m, false);
        match result {
            Some(Err(e)) => assert!(e.contains("native_layout=false"), "unexpected error message: {e}"),
            Some(Ok(_)) => panic!("native_layout=false must not silently succeed"),
            None => panic!("native_layout=false must still return Some(Err(..)), not None"),
        }
    }
}
