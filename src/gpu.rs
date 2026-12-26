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
//! [`crate::cache::BoundedCache`] sized to a fraction of the device's
//! *free* VRAM at construction time (via `cudarc`'s `mem_get_info`, see
//! [`GpuMatmul::new`]), evicting the least-recently-used tensor first
//! once a new upload would exceed that budget -- dropping the evicted
//! entry's `Arc<CudaSlice<f32>>` frees the real device memory, with no
//! extra code needed for that part, since it falls out of `CudaSlice`'s
//! own `Drop` impl.
//!
//! [`GpuMatmul::matmul_wt_batched_cached`] (issue #101) targets a
//! different cost than any of the above: #99 groups tokens that share a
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

#[cfg(feature = "gpu")]
use cudarc::cublas::sys::{cublasOperation_t, cublasSgemmBatched};
#[cfg(feature = "gpu")]
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
#[cfg(feature = "gpu")]
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DevicePtrMut};
#[cfg(feature = "gpu")]
use std::sync::{Arc, Mutex};

#[cfg(feature = "gpu")]
use crate::cache::BoundedCache;

/// Default for `--max-vram-pct` when the flag isn't passed: higher than
/// `--max-ram-pct`'s own default of 50, because a GPU's VRAM -- unlike
/// host RAM -- isn't normally shared with an entire operating system or
/// other processes; the remaining headroom below 100 is for per-call
/// activation buffers (`a_dev`/`y_dev` in `GpuMatmul::matmul_wt`/
/// `matmul_wt_cached`), which are never cached and are allocated fresh on
/// every call, plus margin for concurrent requests under
/// `--continuous-batching`.
pub const DEFAULT_MAX_VRAM_PCT: u8 = 80;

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

/// Per-model GPU/CPU matmul dispatcher (issue #77) -- the one thing a
/// model's forward pass needs to hold and call instead of
/// `ops::matmul_wt` directly to pick up GPU offload, without a
/// `cfg(feature = "gpu")` at every call site: that cfg-gating lives here
/// instead, once.
pub struct Matmul {
    #[cfg(feature = "gpu")]
    gpu: Option<GpuMatmul>,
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
                    Self { gpu: Some(g) }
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
    /// upload instead of repeating it every call. `key` is ignored on the
    /// CPU path -- there's no device upload to cache there in the first
    /// place -- so a caller can always pass it, including on a machine
    /// with no GPU at all.
    ///
    /// `w` is a closure, not an already-materialized slice (issue #106):
    /// on a GPU cache *hit*, it is never called at all, so a caller whose
    /// `w()` does real work (`qwen3.rs`'s `tensor()`, a host-RAM decode
    /// on a miss there too) only pays that cost when the GPU cache
    /// didn't already have this tensor resident. See
    /// `docs/benchmarks/single-request-gpu-decode-profile.md` for the
    /// real-hardware measurement that found the RAM-side decode running
    /// unconditionally, before this fix, even on a GPU hit.
    pub fn matmul_wt_cached<W: std::ops::Deref<Target = [f32]>>(&self, a: &[f32], key: &str, w: &dyn Fn() -> W, t: usize, n: usize, m: usize) -> Vec<f32> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.matmul_wt_cached(a, key, w, t, n, m) {
                Ok(y) => return y,
                Err(e) => tracing::warn!(error = %e, "GPU matmul failed for this call; falling back to the CPU"),
            }
        }
        #[cfg(not(feature = "gpu"))]
        let _ = key;
        let w_val = w();
        crate::ops::matmul_wt(a, &w_val, t, n, m)
    }

    /// GPU-only batched variant (issue #101) of [`Matmul::matmul_wt_cached`]:
    /// runs `a_batch.len()` independent matmuls in one cuBLAS call via
    /// [`GpuMatmul::matmul_wt_batched_cached`] when a GPU is active, or
    /// returns `None` otherwise -- no GPU, and no CPU equivalent either:
    /// batching only helps amortize a *kernel-launch* cost that doesn't
    /// exist on the CPU path in the first place, so there's nothing for
    /// this to do there. `None` also on a GPU call that itself failed
    /// (logged here, same "degrade, don't crash" posture as every other
    /// GPU call in this module) -- either way, the caller's job is to
    /// fall back to its own per-item sequential path on `None`, the same
    /// result it would have produced before this method existed.
    /// `w_batch[i]` is a closure, not an already-materialized slice
    /// (issue #106, same reasoning as [`Matmul::matmul_wt_cached`]'s own
    /// doc comment) -- boxed (`Box<dyn Fn() -> W>`), since each batch
    /// index's closure closes over a *different* expert's tensor name
    /// and so has its own distinct, unnameable type; a plain `&[impl Fn()
    /// -> W]` can't hold a mix of those. `w_batch[i]` is only ever
    /// called when `keys[i]` misses the GPU weight cache.
    pub fn try_matmul_wt_batched_cached<W: std::ops::Deref<Target = [f32]>>(&self, a_batch: &[&[f32]], keys: &[&str], w_batch: &[Box<dyn Fn() -> W + '_>], t: usize, n: usize, m: usize) -> Option<Vec<Vec<f32>>> {
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            match gpu.matmul_wt_batched_cached(a_batch, keys, w_batch, t, n, m) {
                Ok(y) => return Some(y),
                Err(e) => tracing::warn!(error = %e, "GPU batched matmul failed for this call; falling back to the CPU per-item path"),
            }
        }
        #[cfg(not(feature = "gpu"))]
        {
            let _ = (a_batch, keys, w_batch, t, n, m);
        }
        None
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
            self.gpu.as_ref().map(GpuMatmul::cache_stats)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }

    /// Cumulative `(upload_ns, gemm_ns, dtoh_ns)` on the GPU path, or
    /// `None` on the CPU path (issue #103) -- see `GpuMatmul::timing_stats`'s
    /// own doc comment for what each phase covers and why it isn't a
    /// clean 3-way split of "real" compute time.
    pub fn gpu_timing_stats(&self) -> Option<(u64, u64, u64)> {
        #[cfg(feature = "gpu")]
        {
            self.gpu.as_ref().map(GpuMatmul::timing_stats)
        }
        #[cfg(not(feature = "gpu"))]
        {
            None
        }
    }
}

#[cfg(feature = "gpu")]
pub struct GpuMatmul {
    ctx: Arc<CudaContext>,
    blas: CudaBlas,
    /// Device-resident weight uploads, keyed by the caller-supplied tensor
    /// name (see this module's doc comment for why a name and not `w`'s
    /// host pointer). `Arc` because `CudaSlice` itself isn't `Clone` --
    /// a lookup hit clones the `Arc` (a refcount bump) rather than the
    /// underlying device buffer. Bounded and LRU-evicting (issue #96,
    /// see `cache.rs`'s own doc comment), sized to `max_vram_pct` percent
    /// of the device's free VRAM at construction time.
    weight_cache: Mutex<BoundedCache<String, Arc<CudaSlice<f32>>>>,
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
    /// it is. A call's own total minus these three is whatever's left
    /// over -- cache lookup/bookkeeping, pointer-array construction for
    /// the batched path, host-side `a`/`w` slice setup -- not timed
    /// individually, since none of those involve the device at all.
    upload_ns: std::sync::atomic::AtomicU64,
    gemm_ns: std::sync::atomic::AtomicU64,
    dtoh_ns: std::sync::atomic::AtomicU64,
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
        Ok(Self {
            ctx,
            blas,
            weight_cache: Mutex::new(BoundedCache::new(budget_bytes)),
            cache_hits: std::sync::atomic::AtomicU64::new(0),
            cache_misses: std::sync::atomic::AtomicU64::new(0),
            cache_miss_bytes: std::sync::atomic::AtomicU64::new(0),
            upload_ns: std::sync::atomic::AtomicU64::new(0),
            gemm_ns: std::sync::atomic::AtomicU64::new(0),
            dtoh_ns: std::sync::atomic::AtomicU64::new(0),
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

    /// Cumulative `(upload_ns, gemm_ns, dtoh_ns)` since this `GpuMatmul`
    /// was constructed (issue #103) -- see the fields' own doc comment
    /// for what each covers.
    pub fn timing_stats(&self) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (self.upload_ns.load(Relaxed), self.gemm_ns.load(Relaxed), self.dtoh_ns.load(Relaxed))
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
    /// [`crate::cache::BoundedCache::insert_if_idle`] for why this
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
        let mut cache = self.weight_cache.lock().unwrap();
        if let Some(cached) = cache.get(key) {
            // Another thread inserted this same key between our own miss
            // above and taking this second lock (see this method's own
            // doc comment) -- still a genuine miss from this call's own
            // perspective (it *did* decode/upload `w`), already counted.
            return Ok(cached);
        }
        cache.insert_if_idle(key.to_string(), Arc::clone(&uploaded), bytes, |v| Arc::strong_count(v) <= 1);
        Ok(uploaded)
    }

    /// Runs `batch_size = a_batch.len()` independent `matmul_wt`-shaped
    /// GEMMs -- same `(t, n, m)` shape, independent data -- in one
    /// `cublasSgemmBatched` call (issue #101) instead of `batch_size`
    /// separate `matmul_wt_cached` calls. See this module's own doc
    /// comment for why the *pointer-array* batched GEMM was picked over
    /// `cublasSgemmStridedBatched`: every `w_batch[i]` comes from
    /// [`GpuMatmul::cached_upload`] (issue #96/#97's own weight cache),
    /// whose entries are independent device allocations with no
    /// guaranteed stride between them -- exactly what this variant
    /// allows and the strided one does not.
    ///
    /// `a_batch`, `keys` and `w_batch` must all have the same length;
    /// `keys[i]` is `w_batch[i]`'s cache key (same contract as
    /// [`GpuMatmul::matmul_wt_cached`]'s own `key`). `a_batch[i]` may
    /// repeat the same slice across multiple `i` -- every expert's
    /// gate/up projection in one token's own `swiglu` call reads the
    /// same hidden-state row -- in which case its host->device upload
    /// happens only once (by host pointer identity, not by value: two
    /// different allocations holding equal bytes are *not* deduplicated,
    /// matching this project's existing stance on distinguishing identity
    /// from equality for caching purposes, see `matmul_wt_cached`'s own
    /// doc comment on `qwen3.rs`'s `tensor()` returning a fresh
    /// allocation each call under RAM pressure).
    pub fn matmul_wt_batched_cached<W: std::ops::Deref<Target = [f32]>>(
        &self,
        a_batch: &[&[f32]],
        keys: &[&str],
        w_batch: &[Box<dyn Fn() -> W + '_>],
        t: usize,
        n: usize,
        m: usize,
    ) -> Result<Vec<Vec<f32>>, String> {
        let batch_size = a_batch.len();
        if keys.len() != batch_size || w_batch.len() != batch_size {
            return Err(format!(
                "matmul_wt_batched_cached: mismatched batch lengths (a={batch_size}, keys={}, w={})",
                keys.len(),
                w_batch.len()
            ));
        }
        if batch_size == 0 {
            return Ok(Vec::new());
        }
        let stream = self.ctx.default_stream();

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

        let mut w_dev: Vec<Arc<CudaSlice<f32>>> = Vec::with_capacity(batch_size);
        for i in 0..batch_size {
            w_dev.push(self.cached_upload(&stream, keys[i], w_batch[i].as_ref())?);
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
            let (wp, rw) = w.device_ptr(&stream);
            let (ap, ra) = a.device_ptr(&stream);
            let (cp, rc) = c.device_ptr_mut(&stream);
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
        let (weight_arr_addr, _rwa) = weight_ptr_arr.device_ptr(&stream);
        let (act_arr_addr, _raa) = act_ptr_arr.device_ptr(&stream);
        let (out_arr_addr, _roa) = out_ptr_arr.device_ptr(&stream);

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
        let gemm_start = std::time::Instant::now();
        let status = unsafe {
            cublasSgemmBatched(
                *self.blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                m as i32,
                t as i32,
                n as i32,
                &alpha as *const f32,
                weight_arr_addr as *const *const f32,
                n as i32,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn available_is_false_without_the_gpu_feature() {
        #[cfg(not(feature = "gpu"))]
        assert!(!available());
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
}
