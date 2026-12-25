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

#[cfg(feature = "gpu")]
use cudarc::cublas::sys::cublasOperation_t;
#[cfg(feature = "gpu")]
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
#[cfg(feature = "gpu")]
use cudarc::driver::CudaContext;
#[cfg(feature = "gpu")]
use std::sync::Arc;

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
    /// path in this project (see `hw.rs`).
    pub fn new(use_gpu: bool) -> Self {
        #[cfg(feature = "gpu")]
        {
            if !use_gpu {
                return Self { gpu: None };
            }
            if !available() {
                tracing::warn!("--gpu requested but no CUDA device is available; using the CPU");
                return Self { gpu: None };
            }
            match GpuMatmul::new() {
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
}

#[cfg(feature = "gpu")]
pub struct GpuMatmul {
    ctx: Arc<CudaContext>,
    blas: CudaBlas,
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
    pub fn new() -> Result<Self, String> {
        let ctx = CudaContext::new(0).map_err(|e| format!("CUDA device init failed: {e:?}"))?;
        let stream = ctx.default_stream();
        let blas = CudaBlas::new(stream).map_err(|e| format!("cuBLAS init failed: {e:?}"))?;
        Ok(Self { ctx, blas })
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
            let dispatcher = Matmul::new(use_gpu);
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
        let gpu = GpuMatmul::new().expect("device available per the check above");
        let actual = gpu.matmul_wt(&a, &w, t, n, m).expect("gemm should succeed on a real device");

        for (e, g) in expected.iter().zip(actual.iter()) {
            assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
        }
    }
}
