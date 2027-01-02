//! Elementary numeric operations used by model forward passes (inference
//! only: no backward, training has been removed). `matmul`/`layernorm`/
//! `softmax`/`gelu` are used by GPT-2 (`model.rs`); `matmul_wt`/`rmsnorm`/
//! `apply_rope`/`causal_gqa_attention` by Gemma (`gemma.rs`) and Qwen2
//! (`qwen2.rs`), which also uses `silu` in place of `gelu` -- see each
//! one's doc comment for why they're different functions rather than one
//! shared, more general one.

use rayon::prelude::*;

/// Floor for `matmul`'s per-task output width (in elements): however many
/// threads are configured (see `hw::cpu_threads` and `--threads`), a task
/// doesn't get smaller than this, so dispatch/scheduling overhead can't
/// dominate over actual work. Measured empirically on distilgpt2: below
/// this, more threads make matmul *slower*, not faster.
const MIN_MATMUL_CHUNK: usize = 256;

/// Floor for `add_in_place`'s per-task chunk size (in elements), separate
/// from `MIN_MATMUL_CHUNK`: a plain scalar add costs roughly O(1) per
/// element, versus matmul's O(n) (a full dot product) per output element --
/// so a chunk sized for matmul's dispatch overhead to pay off is nowhere
/// near big enough to pay off here. Found empirically on this project's
/// own dev machine: a single unbatched residual add (one row, `d` often
/// ~1024) measurably regressed end-to-end decode latency at
/// `MIN_MATMUL_CHUNK`'s value, and stopped regressing at this one.
const MIN_ADD_CHUNK: usize = 16384;

/// `y[i] += a * x[i]` for every `i` (a "scaled vector add", classically
/// called AXPY) -- `matmul`'s innermost loop, pulled out into its own
/// function so SIMD and scalar versions can share one call site instead of
/// duplicating `matmul`'s threading/chunking logic per architecture. Not
/// `pub`: `matmul` is the only caller, same reasoning as `dot` below.
fn axpy(y: &mut [f32], a: f32, x: &[f32]) {
    debug_assert_eq!(y.len(), x.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: the feature check just above is exactly what
            // `#[target_feature(enable = ...)]` requires before calling a
            // function built with those instructions -- calling it without
            // that check would be undefined behavior on a CPU lacking them,
            // which is why this isn't simply written as a safe function.
            return unsafe { axpy_avx2(y, a, x) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: NEON is part of the aarch64 baseline ISA (see
        // `hw::simd_tier`'s doc comment) -- always present, no runtime
        // check needed the way AVX2 needs one on x86_64.
        return unsafe { axpy_neon(y, a, x) };
    }
    #[allow(unreachable_code)]
    axpy_scalar(y, a, x)
}

fn axpy_scalar(y: &mut [f32], a: f32, x: &[f32]) {
    for (yi, &xi) in y.iter_mut().zip(x) {
        *yi += a * xi;
    }
}

/// AVX2+FMA: 8 `f32` lanes (256 bits) per iteration, `y = fma(x, a, y)`;
/// whatever doesn't fill a full 8-lane step (`y.len() % 8`) falls back to
/// the scalar loop, same tail-handling shape as `dot_avx2` below.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_avx2(y: &mut [f32], a: f32, x: &[f32]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let va = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        // Safety: `i + 8 <= n == y.len() == x.len()`, so both 8-element
        // reads/writes starting at `i` stay in bounds; `loadu`/`storeu`
        // don't require any particular alignment, only that the range is
        // valid, which this loop guarantees on every iteration.
        unsafe {
            let vx = _mm256_loadu_ps(x.as_ptr().add(i));
            let vy = _mm256_loadu_ps(y.as_ptr().add(i));
            let vr = _mm256_fmadd_ps(vx, va, vy);
            _mm256_storeu_ps(y.as_mut_ptr().add(i), vr);
        }
        i += 8;
    }
    axpy_scalar(&mut y[i..], a, &x[i..]);
}

/// NEON: 4 `f32` lanes (128 bits) per iteration -- same structure as
/// `axpy_avx2`, just half the lane width (NEON has no 256-bit registers).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_neon(y: &mut [f32], a: f32, x: &[f32]) {
    use std::arch::aarch64::*;
    let n = y.len();
    let va = vdupq_n_f32(a);
    let mut i = 0;
    while i + 4 <= n {
        // Safety: same reasoning as `axpy_avx2`'s loop, 4 lanes instead of 8.
        unsafe {
            let vx = vld1q_f32(x.as_ptr().add(i));
            let vy = vld1q_f32(y.as_ptr().add(i));
            let vr = vfmaq_f32(vy, vx, va);
            vst1q_f32(y.as_mut_ptr().add(i), vr);
        }
        i += 4;
    }
    axpy_scalar(&mut y[i..], a, &x[i..]);
}

/// `y[i] += a * bf16_to_f32(x_bits[i])` for every `i` -- `axpy`'s BF16
/// counterpart, decoding each element only as it's consumed by the SIMD
/// lanes below instead of requiring the caller to have already widened
/// `x` to a whole `f32` buffer first (see `matmul_bf16_native`'s doc
/// comment for why that distinction is the entire point of this
/// function). `f32_bits = u32(bf16_bits) << 16` is exact (BF16 is simply
/// F32's top 16 bits with the bottom 16 zeroed, see `gpu.rs`'s identical
/// comment on its own CUDA widening kernel) -- so, for a given `n`, this
/// produces *bit-identical* output to decoding `x` to `f32` first and
/// calling `axpy`, since both walk the same `k` values in the same order
/// into the same FMA chain. Not `pub`: same reasoning as `axpy`.
fn axpy_bf16(y: &mut [f32], a: f32, x_bits: &[u16]) {
    debug_assert_eq!(y.len(), x_bits.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: see `axpy`'s identical check.
            return unsafe { axpy_bf16_avx2(y, a, x_bits) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: see `axpy`'s identical NEON branch.
        return unsafe { axpy_bf16_neon(y, a, x_bits) };
    }
    #[allow(unreachable_code)]
    axpy_bf16_scalar(y, a, x_bits)
}

fn axpy_bf16_scalar(y: &mut [f32], a: f32, x_bits: &[u16]) {
    for (yi, &xi) in y.iter_mut().zip(x_bits) {
        *yi += a * f32::from_bits((xi as u32) << 16);
    }
}

/// AVX2+FMA: widens 8 BF16 lanes to `f32` (zero-extend each `u16` to
/// `u32`, then shift left 16 -- the same bit-pattern widening as
/// `gpu.rs`'s CUDA kernel, just as an AVX2 intrinsic sequence instead of
/// a device-side loop) before the same `fmadd`/`storeu` `axpy_avx2` uses.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_bf16_avx2(y: &mut [f32], a: f32, x_bits: &[u16]) {
    use std::arch::x86_64::*;
    let n = y.len();
    let va = _mm256_set1_ps(a);
    let mut i = 0;
    while i + 8 <= n {
        // Safety: `i + 8 <= n == y.len() == x_bits.len()`, so the 8
        // `u16` lanes read here and the 8 `f32` lanes read/written in
        // `y` both stay in bounds; `loadu`/`storeu` need no particular
        // alignment, only a valid range, guaranteed by this bound.
        unsafe {
            let bits = _mm_loadu_si128(x_bits.as_ptr().add(i) as *const __m128i);
            let widened = _mm256_cvtepu16_epi32(bits);
            let shifted = _mm256_slli_epi32(widened, 16);
            let vx = _mm256_castsi256_ps(shifted);
            let vy = _mm256_loadu_ps(y.as_ptr().add(i));
            let vr = _mm256_fmadd_ps(vx, va, vy);
            _mm256_storeu_ps(y.as_mut_ptr().add(i), vr);
        }
        i += 8;
    }
    axpy_bf16_scalar(&mut y[i..], a, &x_bits[i..]);
}

/// NEON: same widening as `axpy_bf16_avx2`, 4 lanes (128 bits) at a time
/// instead of 8.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn axpy_bf16_neon(y: &mut [f32], a: f32, x_bits: &[u16]) {
    use std::arch::aarch64::*;
    let n = y.len();
    let va = vdupq_n_f32(a);
    let mut i = 0;
    while i + 4 <= n {
        // Safety: same reasoning as `axpy_bf16_avx2`'s loop, 4 lanes
        // instead of 8.
        unsafe {
            let bits16 = vld1_u16(x_bits.as_ptr().add(i));
            let widened = vmovl_u16(bits16);
            let shifted = vshlq_n_u32(widened, 16);
            let vx = vreinterpretq_f32_u32(shifted);
            let vy = vld1q_f32(y.as_ptr().add(i));
            let vr = vfmaq_f32(vy, vx, va);
            vst1q_f32(y.as_mut_ptr().add(i), vr);
        }
        i += 4;
    }
    axpy_bf16_scalar(&mut y[i..], a, &x_bits[i..]);
}

/// Dot product of two equal-length slices -- `matmul_wt`'s innermost loop,
/// pulled out for the same reason `axpy` is (see its doc comment). Not
/// `pub`: nothing outside `ops.rs` calls numeric kernels this granular
/// directly, every other module only ever goes through `matmul`/`matmul_wt`.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            // Safety: see `axpy`'s identical check just above.
            return unsafe { dot_avx2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Safety: see `axpy`'s identical NEON branch just above.
        return unsafe { dot_neon(a, b) };
    }
    #[allow(unreachable_code)]
    dot_scalar(a, b)
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// AVX2+FMA: accumulates 8 lanes at a time, then horizontally sums the
/// accumulator and adds the scalar tail -- the usual SIMD dot-product
/// shape (vectorize the multiply-adds, only the final reduction is
/// scalar).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut acc = _mm256_setzero_ps();
    let mut i = 0;
    while i + 8 <= n {
        // Safety: `i + 8 <= n == a.len() == b.len()`, so both 8-element
        // unaligned reads starting at `i` stay in bounds.
        unsafe {
            let va = _mm256_loadu_ps(a.as_ptr().add(i));
            let vb = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(va, vb, acc);
        }
        i += 8;
    }
    let mut lanes = [0f32; 8];
    // Safety: `lanes` is exactly 8 `f32` wide, matching the 256-bit `acc`.
    unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
    lanes.iter().sum::<f32>() + dot_scalar(&a[i..], &b[i..])
}

/// NEON: same shape as `dot_avx2`, 4 lanes (128 bits) instead of 8.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let n = a.len();
    let mut acc = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 4 <= n {
        // Safety: same reasoning as `dot_avx2`'s loop, 4 lanes instead of 8.
        unsafe {
            let va = vld1q_f32(a.as_ptr().add(i));
            let vb = vld1q_f32(b.as_ptr().add(i));
            acc = vfmaq_f32(acc, va, vb);
        }
        i += 4;
    }
    let mut lanes = [0f32; 4];
    // Safety: `lanes` is exactly 4 `f32` wide, matching the 128-bit `acc`.
    unsafe { vst1q_f32(lanes.as_mut_ptr(), acc) };
    lanes.iter().sum::<f32>() + dot_scalar(&a[i..], &b[i..])
}

/// y = a(t x n) @ w(n x m) -> t x m
///
/// Dispatches to the parallel thread pool exactly once per call, not once
/// per row: an earlier version called `par_chunks_mut` inside a `for i in
/// 0..t` loop, which was fine for decode (t=1, the common case once the KV
/// cache is warm) but, for prefill (t = prompt length, up to hundreds of
/// rows), re-entered the thread pool hundreds of times per call and made
/// generation several times *slower* with more threads instead of faster.
/// That fix originally branched on `t >= threads` rather than `t > 1`
/// below -- correct for decode (t=1) and prefill (t almost always >=
/// threads for any reasonable `--threads`), but issue #90 found a third
/// regime neither case anticipated: continuous batching's `t ==
/// batch_size`, small but not 1, which can land on *either* side of that
/// boundary depending on `--threads` alone -- and landing on the `else`
/// side meant `t` separate dispatches again, measured catastrophically
/// slower (issue #92). `t > 1` is the right question instead: whenever
/// there's more than one row, `rows_per_chunk` below already degrades
/// correctly even when `t < threads` (giving `rows_per_chunk == 1`, i.e.
/// `t` one-row chunks handled by rayon's own work-stealing in a *single*
/// dispatch, not `t` dispatches issued by this function itself).
pub fn matmul(a: &[f32], w: &[f32], t: usize, n: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * m];
    let threads = rayon::current_num_threads().max(1);
    if t > 1 {
        // Prefill-shaped call (many rows), or a batched decode step
        // (issue #64 -- several rows, but not necessarily >= threads):
        // give each task a handful of whole rows, so the inner loop
        // stays the cache-friendly "for each k, add to a contiguous run
        // of columns" pattern.
        let rows_per_chunk = (t / threads).max(1);
        out.par_chunks_mut(rows_per_chunk * m).enumerate().for_each(|(c, out_chunk)| {
            let row0 = c * rows_per_chunk;
            for (ri, out_row) in out_chunk.chunks_mut(m).enumerate() {
                let a_row = &a[(row0 + ri) * n..(row0 + ri + 1) * n];
                for k in 0..n {
                    let a_ik = a_row[k];
                    let w_row = &w[k * m..k * m + m];
                    axpy(out_row, a_ik, w_row);
                }
            }
        });
    } else {
        // Decode-shaped call (few rows, often just one): split each row's
        // columns across tasks instead, with a floor so a high thread count
        // can't slice it into pieces too tiny to be worth parallelizing.
        let chunk = (m / threads).max(MIN_MATMUL_CHUNK);
        for i in 0..t {
            let a_row = &a[i * n..(i + 1) * n];
            out[i * m..(i + 1) * m].par_chunks_mut(chunk).enumerate().for_each(|(c, out_chunk)| {
                let j0 = c * chunk;
                for k in 0..n {
                    let a_ik = a_row[k];
                    let w_row = &w[k * m + j0..k * m + j0 + out_chunk.len()];
                    axpy(out_chunk, a_ik, w_row);
                }
            });
        }
    }
    out
}

/// `matmul`'s BF16-native counterpart: `w_bits` holds the weight
/// matrix's raw BF16 bit pattern in `matmul`'s own in-features-major
/// `[n, m]` layout, instead of already-decoded `f32`. Issue #134's
/// gpt-oss MoE experts are the motivating caller: on the CPU-only path,
/// the previous approach (`tensor_row`'s BF16->F32 decode of the
/// *whole* selected expert row, then a plain `matmul` call against that
/// buffer) materializes a fresh ~31.6MiB (gate_up) / ~15.8MiB (down)
/// `f32` buffer on *every* call -- every decode step, every layer, with
/// nothing cached to amortize it (a bounded cache of those decoded rows
/// was tried and reverted: issue #134's own A/B test found its page-
/// fault/allocator churn from keeping hundreds of such buffers alive
/// outweighed its hit rate). This function instead decodes each BF16
/// element to `f32` only as `axpy_bf16`'s own SIMD lanes consume it,
/// one `axpy_bf16` row at a time, exactly like `matmul`'s own `axpy`
/// calls -- no intermediate buffer at all, decoded or not. Same `t > 1`
/// vs `t == 1` branching, same chunking, same call shape as `matmul`;
/// walking the same `k` values in the same order into the same FMA
/// chain as decoding `w_bits` to `f32` first and calling `matmul` would,
/// so (per `axpy_bf16`'s own doc comment) the two are bit-identical.
pub fn matmul_bf16_native(a: &[f32], w_bits: &[u16], t: usize, n: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * m];
    let threads = rayon::current_num_threads().max(1);
    if t > 1 {
        let rows_per_chunk = (t / threads).max(1);
        out.par_chunks_mut(rows_per_chunk * m).enumerate().for_each(|(c, out_chunk)| {
            let row0 = c * rows_per_chunk;
            for (ri, out_row) in out_chunk.chunks_mut(m).enumerate() {
                let a_row = &a[(row0 + ri) * n..(row0 + ri + 1) * n];
                for k in 0..n {
                    let a_ik = a_row[k];
                    let w_row = &w_bits[k * m..k * m + m];
                    axpy_bf16(out_row, a_ik, w_row);
                }
            }
        });
    } else {
        let chunk = (m / threads).max(MIN_MATMUL_CHUNK);
        for i in 0..t {
            let a_row = &a[i * n..(i + 1) * n];
            out[i * m..(i + 1) * m].par_chunks_mut(chunk).enumerate().for_each(|(c, out_chunk)| {
                let j0 = c * chunk;
                for k in 0..n {
                    let a_ik = a_row[k];
                    let w_row = &w_bits[k * m + j0..k * m + j0 + out_chunk.len()];
                    axpy_bf16(out_chunk, a_ik, w_row);
                }
            });
        }
    }
    out
}

/// Narrows one `f32` to its nearest BF16 bit pattern, round-to-nearest-
/// even on the 16 low bits a BF16 cast drops -- the numeric inverse of
/// this project's own *exact* BF16->F32 widen (`f32_bits =
/// u32(bf16_bits) << 16`, see `gpu.rs`'s `bf16_bits_to_f32` kernel doc
/// comment and `axpy_bf16`'s own). Narrowing, unlike widening, is
/// inherently lossy, so which of the two representable BF16 values a
/// given `f32` rounds to matters: plain truncation (`(bits >> 16) as
/// u16`) would silently round every halfway case toward zero, the same
/// small systematic bias this function avoids by rounding ties to even
/// -- the same rule IEEE-754 arithmetic itself uses, and the one every
/// other BF16 cast in ML tooling (TensorFlow, Eigen, PyTorch) implements
/// this same way. Exists for issue #134's direct-BF16 GPU GEMM path
/// (`gpu.rs`'s `run_batched_gemm_bf16_native`): narrowing the tiny
/// activation row to BF16 there, instead of widening the whole weight
/// matrix to `f32` as the existing path does, is the entire point of
/// that path. `allow(dead_code)`: its only caller lives behind the
/// optional `gpu` Cargo feature, so a build without it never calls this
/// -- kept `pub` and unconditionally compiled (not `#[cfg(feature =
/// "gpu")]` itself) so its own unit tests below still run, and this
/// rounding arithmetic stays verified, on a machine with no GPU feature
/// enabled at all.
#[allow(dead_code)]
pub fn f32_to_bf16_round(x: f32) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        // The rounding arithmetic below is only proven correct for
        // finite inputs: a NaN's mantissa bits are already all-ones, so
        // adding a rounding bias could in principle carry out of the
        // mantissa into the exponent and silently turn it into +-
        // infinity. Not expected to ever see a NaN activation in a
        // correctly behaving model, but mapping it to a real, quiet
        // BF16 NaN explicitly is cheaper than proving that can't happen.
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x0000_7fffu32 + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// [`f32_to_bf16_round`] applied element-wise. Same `allow(dead_code)`
/// reasoning as that function's own doc comment.
#[allow(dead_code)]
pub fn f32_slice_to_bf16_bits(xs: &[f32]) -> Vec<u16> {
    xs.iter().map(|&x| f32_to_bf16_round(x)).collect()
}

/// y = a(t x n) @ w(m x n)^T -> t x m, where `w` is stored *out-features*
/// major: row `j` is output feature `j`'s own `n`-length weight vector --
/// the layout every plain `nn.Linear` weight has in a Hugging Face
/// checkpoint (Gemma's `q_proj`/`k_proj`/.../`down_proj`, all bias-free).
/// `matmul`'s `w` is laid out the other way around (in-features major),
/// which is what GPT-2's `Conv1D` weights happen to already be -- the two
/// layouts need genuinely different inner loops (a running sum spread
/// across contiguous output columns here vs. a per-output-element dot
/// product there), so this is a second function rather than a transposed
/// call into the first. Branches on `t > 1`, not `t >= threads` -- see
/// `matmul`'s doc comment (issue #92) for why.
pub fn matmul_wt(a: &[f32], w: &[f32], t: usize, n: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * m];
    let threads = rayon::current_num_threads().max(1);
    if t > 1 {
        let rows_per_chunk = (t / threads).max(1);
        out.par_chunks_mut(rows_per_chunk * m).enumerate().for_each(|(c, out_chunk)| {
            let row0 = c * rows_per_chunk;
            for (ri, out_row) in out_chunk.chunks_mut(m).enumerate() {
                let a_row = &a[(row0 + ri) * n..(row0 + ri + 1) * n];
                for (j, o) in out_row.iter_mut().enumerate() {
                    let w_row = &w[j * n..(j + 1) * n];
                    *o = dot(a_row, w_row);
                }
            }
        });
    } else {
        let chunk = (m / threads).max(MIN_MATMUL_CHUNK);
        for i in 0..t {
            let a_row = &a[i * n..(i + 1) * n];
            out[i * m..(i + 1) * m].par_chunks_mut(chunk).enumerate().for_each(|(c, out_chunk)| {
                let j0 = c * chunk;
                for (jj, o) in out_chunk.iter_mut().enumerate() {
                    let w_row = &w[(j0 + jj) * n..(j0 + jj + 1) * n];
                    *o = dot(a_row, w_row);
                }
            });
        }
    }
    out
}

/// How many rows one rayon task gets when splitting `t` rows across the
/// current thread pool -- the same split `matmul`/`matmul_wt` use for
/// their own "many rows" branch, pulled out here since every row-
/// independent elementwise kernel below (`add_bias`, `layernorm`,
/// `rmsnorm`, `add_in_place`) needs the identical split and, unlike
/// matmul, never a column-split fallback: nothing here reduces *across*
/// rows (each row's own mean/variance/RMS is independent of every other
/// row's), so there's no "few rows, many columns" case worth a different
/// strategy -- a single row (`t == 1`, the common decode-step shape)
/// simply doesn't parallelize via this split, same as today.
fn rows_per_chunk(t: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    (t / threads).max(1)
}

/// Adds the bias (length m) to every row of y (t x m), in place.
pub fn add_bias(y: &mut [f32], bias: &[f32], t: usize, m: usize) {
    // A single row always ends up as exactly one chunk below (see
    // `rows_per_chunk`'s doc comment), so dispatching it through rayon
    // would be pure scheduling overhead for zero actual parallelism --
    // common enough (every plain, unbatched decode step) to special-case
    // rather than pay that cost every time.
    if t < 2 {
        for (v, b) in y.iter_mut().zip(bias) {
            *v += b;
        }
        return;
    }
    let rows_per_chunk = rows_per_chunk(t);
    y.par_chunks_mut(rows_per_chunk * m).for_each(|chunk| {
        for row in chunk.chunks_mut(m) {
            for (v, b) in row.iter_mut().zip(bias) {
                *v += b;
            }
        }
    });
}

/// Row-wise LayerNorm with learned gain/bias (as in GPT-2): normalizes
/// each position by its mean and variance, then applies `gain`/`bias`
/// (both of length `d`). `d` stays generic for reuse but here it's always D.
pub fn layernorm(x: &[f32], t: usize, d: usize, gain: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let norm_row = |row: &[f32], out_row: &mut [f32]| {
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for k in 0..d {
            out_row[k] = (row[k] - mean) * inv * gain[k] + bias[k];
        }
    };
    // See `add_bias`'s identical `t < 2` guard: a single row is always
    // exactly one chunk, so skip rayon's dispatch overhead for it.
    if t < 2 {
        if t == 1 {
            norm_row(x, &mut out);
        }
        return out;
    }
    let rows_per_chunk = rows_per_chunk(t);
    out.par_chunks_mut(rows_per_chunk * d).enumerate().for_each(|(c, out_chunk)| {
        let row0 = c * rows_per_chunk;
        for (ri, out_row) in out_chunk.chunks_mut(d).enumerate() {
            norm_row(&x[(row0 + ri) * d..(row0 + ri + 1) * d], out_row);
        }
    });
    out
}

/// `dst[i] += src[i]` for every `i` -- every forward pass's residual add
/// (`x += attention-output`, `x += MLP-output`), each position's addition
/// fully independent of every other, so unlike the row-wise kernels above
/// this splits the whole flat buffer directly rather than by row: there's
/// no per-row reduction here for a row boundary to matter to.
pub fn add_in_place(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    let threads = rayon::current_num_threads().max(1);
    let chunk = (dst.len() / threads).max(MIN_ADD_CHUNK);
    // Same reasoning as `rmsnorm`/`layernorm`/`add_bias`'s `t < 2` guard:
    // once the floor above is at least as big as the whole buffer, this
    // would still dispatch into rayon's parallel iterator machinery for
    // exactly one resulting chunk -- scheduling overhead paid for zero
    // parallelism. A single, unbatched row (`dst.len() == d`) hits this
    // on every decode step, so it's worth skipping explicitly rather
    // than trusting the chunk size alone to make it a no-op.
    if chunk >= dst.len() {
        for (a, b) in dst.iter_mut().zip(src) {
            *a += b;
        }
        return;
    }
    dst.par_chunks_mut(chunk).zip(src.par_chunks(chunk)).for_each(|(d, s)| {
        for (a, b) in d.iter_mut().zip(s) {
            *a += b;
        }
    });
}

/// Softmax in place, with max subtraction for numerical stability.
pub fn softmax(v: &mut [f32]) {
    let max = v.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for e in v.iter_mut() {
        *e = (*e - max).exp();
        sum += *e;
    }
    for e in v.iter_mut() {
        *e /= sum;
    }
}

/// Mixture-of-Experts top-k routing for one token's router logits
/// (`num_experts` long): softmax over *all* experts first, then pick the
/// `top_k` largest resulting probabilities, optionally renormalizing just
/// those `top_k` weights to sum to 1. Returns `(expert_index, weight)`
/// pairs, weight-descending.
///
/// Matches Hugging Face's reference `Qwen3MoeSparseMoeBlock.forward`
/// verbatim (confirmed against `modeling_qwen3_moe.py`, not assumed from
/// MoE routing in general): `routing_weights = softmax(router_logits)`,
/// *then* `torch.topk(routing_weights, top_k)` -- softmax before topk,
/// not topk-then-softmax (the two only differ in the renormalization
/// step below, but getting the order right is what `norm_topk_prob`
/// actually renormalizes). `norm_topk_prob` is `true` on both of this
/// project's real MoE targets (`Qwen3-30B-A3B`/`Qwen3-235B-A22B`).
pub fn moe_topk(router_logits: &[f32], top_k: usize, norm_topk_prob: bool) -> Vec<(usize, f32)> {
    let mut probs = router_logits.to_vec();
    softmax(&mut probs);

    let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
    ranked.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    ranked.truncate(top_k);

    if norm_topk_prob {
        let sum: f32 = ranked.iter().map(|(_, w)| w).sum();
        if sum > 0.0 {
            for (_, w) in ranked.iter_mut() {
                *w /= sum;
            }
        }
    }
    ranked
}

/// The MoE MLP block's routing/dispatch/combine logic (issue #99,
/// originally in `qwen3.rs`, moved here for issue #134 once `gpt_oss.rs`
/// needed the exact same grouping): `h` (`total_tn x d`, pre-computed)
/// and `router_logits` (`total_tn x num_experts`, already batched over
/// every token -- see the caller) are plain data, and
/// `apply_expert(expert_idx, gathered_rows, num_rows)` stands in for
/// "run this expert's FFN over these rows", real tensors and all, in
/// each caller's own forward pass.
///
/// Each token picks its own top-k experts (`moe_topk`, unchanged from
/// the per-token loop this replaces) -- only *when* each expert actually
/// runs is different: once per distinct expert touched by this batch, over
/// every token assigned to it at once (gathered into one contiguous `rows x
/// d` buffer), rather than once per (token, expert) pair. `matmul_wt`'s
/// own per-row computation (`dot(a_row, w_row)`, see its doc comment)
/// depends only on that row's own data, never on how many other rows share
/// the call -- so each individual expert's output row is numerically
/// unaffected by grouping. The one thing grouping *does* change: a given
/// token's selected experts get summed into its output in ascending
/// `expert_idx` order here, instead of the per-token loop's
/// weight-descending `moe_topk` order -- the same mathematical sum, but a
/// different floating-point addition order, which can differ by a few ULPs
/// once a token has more than 2 selected experts (floating-point addition
/// is commutative but not associative). Not a correctness bug, just the
/// usual floating-point reordering already implicit everywhere else in this
/// codebase's own `rayon`-chunked reductions -- see this function's own
/// test for a tolerance-based (not bit-exact) check against that naive
/// per-token loop.
#[allow(clippy::too_many_arguments)]
pub fn moe_dispatch_grouped_by_expert(
    h: &[f32],
    total_tn: usize,
    d: usize,
    router_logits: &[f32],
    num_experts: usize,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
    mut apply_expert: impl FnMut(usize, &[f32], usize) -> Vec<f32>,
) -> Vec<f32> {
    let mut assignments: Vec<Vec<(usize, f32)>> = vec![Vec::new(); num_experts];
    for t in 0..total_tn {
        let logits_t = &router_logits[t * num_experts..(t + 1) * num_experts];
        for (expert_idx, weight) in moe_topk(logits_t, num_experts_per_tok, norm_topk_prob) {
            assignments[expert_idx].push((t, weight));
        }
    }

    let mut out = vec![0f32; total_tn * d];
    for (expert_idx, tokens) in assignments.into_iter().enumerate() {
        if tokens.is_empty() {
            continue;
        }
        let mut gathered = vec![0f32; tokens.len() * d];
        for (row, &(t, _)) in tokens.iter().enumerate() {
            gathered[row * d..(row + 1) * d].copy_from_slice(&h[t * d..(t + 1) * d]);
        }
        let expert_out = apply_expert(expert_idx, &gathered, tokens.len());
        for (row, &(t, weight)) in tokens.iter().enumerate() {
            for i in 0..d {
                out[t * d + i] += weight * expert_out[row * d + i];
            }
        }
    }
    out
}

/// Tanh approximation of GELU ("gelu_new", the same one used by GPT-2/BERT,
/// and -- verified against Google's reference implementation -- by
/// Gemma's GeGLU MLP too).
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

/// RMSNorm (root-mean-square layer norm): normalizes each row by its RMS
/// only, with no mean subtraction (unlike `layernorm`), then scales by
/// `weight`. When `unit_offset` is true the scale applied is `1 + weight`
/// instead of plain `weight` -- Gemma's own convention, verified against
/// its reference implementation (LLaMA-style models use `unit_offset:
/// false`; `gemma.rs` always passes `true`, but the flag lives here since
/// the difference is in the norm math, not in anything Gemma-specific
/// about how it's called).
pub fn rmsnorm(x: &[f32], t: usize, d: usize, weight: &[f32], eps: f32, unit_offset: bool) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    let norm_row = |row: &[f32], out_row: &mut [f32]| {
        let mean_sq = row.iter().map(|v| v * v).sum::<f32>() / d as f32;
        let inv = 1.0 / (mean_sq + eps).sqrt();
        for k in 0..d {
            let w = if unit_offset { 1.0 + weight[k] } else { weight[k] };
            out_row[k] = row[k] * inv * w;
        }
    };
    // See `add_bias`'s identical `t < 2` guard: a single row is always
    // exactly one chunk, so skip rayon's dispatch overhead for it -- the
    // common case for a plain, unbatched decode step, called ~4x/layer
    // (`ln1`, `ln2`, Q-norm, K-norm), so that overhead isn't negligible.
    if t < 2 {
        if t == 1 {
            norm_row(x, &mut out);
        }
        return out;
    }
    let rows_per_chunk = rows_per_chunk(t);
    out.par_chunks_mut(rows_per_chunk * d).enumerate().for_each(|(c, out_chunk)| {
        let row0 = c * rows_per_chunk;
        for (ri, out_row) in out_chunk.chunks_mut(d).enumerate() {
            norm_row(&x[(row0 + ri) * d..(row0 + ri + 1) * d], out_row);
        }
    });
    out
}

/// "llama3" RoPE frequency rescaling (`rope_scaling.rope_type == "llama3"`
/// in a real `config.json`, e.g. Llama 3.2's): a one-time adjustment to
/// each dimension's base frequency, not anything position-dependent --
/// everything else about RoPE (rotate-half, `position * freq`, sin/cos)
/// stays identical to plain RoPE once `adjust` has rescaled `freq`.
/// Verified against `transformers`' `_compute_llama3_parameters`
/// (`modeling_rope_utils.py`): low frequencies (long wavelength, more than
/// `original_max_position_embeddings / low_freq_factor`) are divided by
/// `factor`; high frequencies (short wavelength, less than
/// `original_max_position_embeddings / high_freq_factor`) are left alone;
/// frequencies in between are linearly blended between the two. This
/// lets a model trained with a short context (`original_max_position_
/// embeddings`) extrapolate to the much longer one it's actually
/// configured for (`factor`x longer) without retraining.
pub struct Llama3RopeScaling {
    pub factor: f32,
    pub low_freq_factor: f32,
    pub high_freq_factor: f32,
    pub original_max_position_embeddings: f32,
}

impl Llama3RopeScaling {
    fn adjust(&self, freq: f32) -> f32 {
        let wavelen = 2.0 * std::f32::consts::PI / freq;
        let low_freq_wavelen = self.original_max_position_embeddings / self.low_freq_factor;
        let high_freq_wavelen = self.original_max_position_embeddings / self.high_freq_factor;
        if wavelen > low_freq_wavelen {
            freq / self.factor
        } else if wavelen < high_freq_wavelen {
            freq
        } else {
            let smooth = (self.original_max_position_embeddings / wavelen - self.low_freq_factor) / (self.high_freq_factor - self.low_freq_factor);
            (1.0 - smooth) * (freq / self.factor) + smooth * freq
        }
    }
}

/// YaRN RoPE scaling (`rope_scaling.rope_type == "yarn"` -- gpt-oss's real
/// `config.json`, confirmed by fetching it directly, not assumed: `factor:
/// 32`, `beta_fast: 32`, `beta_slow: 1`, `original_max_position_embeddings:
/// 4096`, `truncate: false`). Unlike `Llama3RopeScaling::adjust` (a pure
/// function of one frequency value), YaRN's ramp is a function of the
/// dimension index `k` itself (`find_correction_range`'s bounds are
/// dimension-index bounds, not frequency bounds) -- so `freqs` below
/// computes the whole `head_dim/2`-entry table directly, rather than
/// adjusting one already-computed frequency at a time the way
/// `rope_freqs` otherwise does. Verified against `transformers`'
/// `_compute_yarn_parameters`/`yarn_get_mscale` in `modeling_rope_utils.py`
/// (fetched directly), not assumed from the paper or from memory.
///
/// YaRN also rescales attention magnitude itself (`attention_factor`,
/// a.k.a. "mscale" in the paper): `GptOssRotaryEmbedding.forward`
/// multiplies both `cos` and `sin` by it before rotation (verified
/// against `modeling_gpt_oss.py`'s real `forward`), which -- since
/// rotation is linear in cos/sin -- is exactly equivalent to scaling
/// [`apply_rope`]'s rotated output by the same constant. Resolved once at
/// load time (`attention_factor` field when the config sets it
/// explicitly, else `0.1 * ln(factor) + 1.0` when `factor > 1`, else
/// `1.0` -- `yarn_get_mscale`'s default-`mscale`-of-1 case; gpt-oss's own
/// config never sets `mscale`/`mscale_all_dim`, so that other branch of
/// `yarn_get_mscale`'s caller isn't implemented here), not recomputed
/// every call.
pub struct YarnRopeScaling {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: f32,
    pub truncate: bool,
    pub attention_factor: f32,
}

impl YarnRopeScaling {
    /// `find_correction_dim`: inverse dimension formula, how many
    /// rotations correspond to dimension index `d` of `dim` at this
    /// `base`/`max_position_embeddings`.
    fn correction_dim(num_rotations: f32, dim: f32, base: f32, max_position_embeddings: f32) -> f32 {
        (dim * (max_position_embeddings / (num_rotations * 2.0 * std::f32::consts::PI)).ln()) / (2.0 * base.ln())
    }

    /// `find_correction_range`: the `[low, high]` dimension-index band
    /// the beta_fast/beta_slow rotation counts map to, clamped into
    /// `0..=dim-1` and floored/ceiled when `truncate` is set.
    fn correction_range(&self, dim: f32, base: f32) -> (f32, f32) {
        let mut low = Self::correction_dim(self.beta_fast, dim, base, self.original_max_position_embeddings);
        let mut high = Self::correction_dim(self.beta_slow, dim, base, self.original_max_position_embeddings);
        if self.truncate {
            low = low.floor();
            high = high.ceil();
        }
        (low.max(0.0), high.min(dim - 1.0))
    }

    /// The full `head_dim/2`-entry frequency table: blends plain RoPE
    /// ("extrapolation") and `factor`-divided RoPE ("interpolation") per
    /// dimension index via a linear ramp between `low`/`high`.
    fn freqs(&self, head_dim: usize, theta: f32) -> Vec<f32> {
        let half = head_dim / 2;
        let dim = head_dim as f32;
        let (low, high) = self.correction_range(dim, theta);
        let ramp_denom = if low == high { 0.001 } else { high - low };
        (0..half)
            .map(|k| {
                let pos_freq = theta.powf(2.0 * k as f32 / dim);
                let extrapolation = 1.0 / pos_freq;
                let interpolation = 1.0 / (self.factor * pos_freq);
                let ramp = ((k as f32 - low) / ramp_denom).clamp(0.0, 1.0);
                interpolation * ramp + extrapolation * (1.0 - ramp)
            })
            .collect()
    }
}

/// Which RoPE frequency rescaling (if any) applies -- `Llama3` (Llama
/// 3.1/3.2's own scheme) or `Yarn` (gpt-oss's). `rope_freqs`/`apply_rope`
/// dispatch on this instead of taking two separate `Option<...>`
/// parameters, since a config has at most one `rope_scaling` entry.
pub enum RopeScaling {
    Llama3(Llama3RopeScaling),
    Yarn(YarnRopeScaling),
}

impl RopeScaling {
    /// The uniform scalar [`apply_rope`] multiplies its rotated output
    /// by -- `1.0` for every scaling kind except `Yarn` (see
    /// `YarnRopeScaling`'s own doc comment), and for no scaling at all.
    pub(crate) fn attention_factor(scaling: Option<&RopeScaling>) -> f32 {
        match scaling {
            Some(RopeScaling::Yarn(y)) => y.attention_factor,
            _ => 1.0,
        }
    }
}

/// Precomputes RoPE's per-dimension-pair frequency table (`head_dim/2`
/// entries): `freq[k]` depends only on `k`/`theta`/`scaling`, never on
/// `t`/`i`/`n_heads`, so [`apply_rope`]'s own loop below computes it once
/// per call instead of redundantly on every `(i, h)` pair the way an
/// inlined version does it. Also what `gpu::GpuMatmul::apply_rope`
/// (issue #163) uploads once per call -- extracted here, not duplicated
/// in CUDA, so the "llama3" smoothing formula ([`RopeScaling::adjust`])
/// exists in exactly one place regardless of which path runs.
pub(crate) fn rope_freqs(head_dim: usize, theta: f32, scaling: Option<&RopeScaling>) -> Vec<f32> {
    // YaRN computes its whole table directly from the dimension index
    // (see `YarnRopeScaling::freqs`'s own doc comment for why it can't
    // be expressed as `Llama3RopeScaling::adjust`'s per-frequency form).
    if let Some(RopeScaling::Yarn(y)) = scaling {
        return y.freqs(head_dim, theta);
    }
    let half = head_dim / 2;
    (0..half)
        .map(|k| {
            let mut freq = theta.powf(-2.0 * k as f32 / head_dim as f32);
            if let Some(RopeScaling::Llama3(s)) = scaling {
                freq = s.adjust(freq);
            }
            freq
        })
        .collect()
}

/// Applies rotary position embeddings (RoPE) in place to `x`, laid out as
/// `t` positions x `n_heads` heads x `head_dim` (row-major, that order).
/// Rotates each head's vector as `head_dim / 2` pairs `(i, i + head_dim/2)`
/// -- the "rotate-half" convention (verified against Gemma's reference
/// implementation and matching HF's `LlamaRotaryEmbedding`), not the
/// "interleaved" `(2i, 2i+1)` pairing some other RoPE implementations use.
/// `start_pos` is the absolute position of `x`'s first row (see
/// `Gpt2Model::forward`'s identically-named parameter for why: the KV
/// cache only ever passes the newly-seen tokens here, not the whole
/// sequence). `scaling`, when `Some`, rescales the base frequency table
/// per `RopeScaling`'s doc comment before it's ever combined with a
/// position (Gemma/Qwen2 always pass `None`: plain RoPE, no rescaling).
/// YaRN scaling additionally rescales the rotated output itself by its
/// own `attention_factor` (see `RopeScaling::attention_factor`'s doc
/// comment) -- `1.0`, a no-op, for every other `scaling` value.
pub fn apply_rope(x: &mut [f32], t: usize, n_heads: usize, head_dim: usize, start_pos: usize, theta: f32, scaling: Option<&RopeScaling>) {
    let half = head_dim / 2;
    let freqs = rope_freqs(head_dim, theta, scaling);
    let attention_factor = RopeScaling::attention_factor(scaling);
    for i in 0..t {
        let pos = (start_pos + i) as f32;
        for h in 0..n_heads {
            let base = (i * n_heads + h) * head_dim;
            for k in 0..half {
                let (sin, cos) = (pos * freqs[k]).sin_cos();
                let (sin, cos) = (sin * attention_factor, cos * attention_factor);
                let x1 = x[base + k];
                let x2 = x[base + k + half];
                x[base + k] = x1 * cos - x2 * sin;
                x[base + k + half] = x2 * cos + x1 * sin;
            }
        }
    }
}

/// Causal grouped-query/multi-query attention: for the `t` new positions
/// (absolute positions `start_pos..start_pos+t`), each of `heads` query
/// heads attends over every cached key/value up to its own position (or,
/// when `window` is `Some(w)`, only the last `w` positions up to and
/// including its own -- gpt-oss's "sliding_attention" layers, confirmed
/// against `create_sliding_window_causal_mask`'s real semantics); query
/// head `qh` reads KV head `qh / (heads / kv_heads)` -- GQA grouping,
/// multi-query when `kv_heads == 1`, plain multi-head when `kv_heads ==
/// heads`. `k`/`v` must already include the new positions' own K/V (the
/// caller appends to its KV cache before calling this) and are laid out
/// `position x (kv_heads * head_dim)`; `q` is `t x (heads * head_dim)`.
/// Shared between Gemma's and Qwen2's forward passes (both always pass
/// `window: None, sinks: None` -- plain causal attention), and by
/// Llama/Qwen3/gpt-oss via `gpu::Matmul::causal_gqa_attention`'s own CPU
/// fallback.
///
/// `sinks`, when `Some`, is gpt-oss's own learned per-head "attention
/// sink" (`self_attn.sinks`, shape `[heads]`): one extra logit per head,
/// included in the softmax denominator at every position but matching no
/// real key/value row, so it only ever *lowers* every real position's
/// share of attention mass, never contributing to the weighted value sum
/// itself. Verified against `modeling_gpt_oss.py`'s real
/// `eager_attention_forward` (`combined_logits = cat([attn_weights,
/// sinks]); probs = softmax(combined_logits); scores = probs[..., :-1]`),
/// not assumed -- the sink logit is the raw parameter value, not itself
/// multiplied by `scale` the way every real `q . k` score is.
#[allow(clippy::too_many_arguments)] // a struct wrapper would cost callers more clarity than it buys here
pub fn causal_gqa_attention(q: &[f32], k: &[f32], v: &[f32], t: usize, heads: usize, kv_heads: usize, head_dim: usize, start_pos: usize, window: Option<usize>, sinks: Option<&[f32]>) -> Vec<f32> {
    let queries_per_kv = heads / kv_heads;
    let q_dim = heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut att = vec![0f32; t * q_dim];
    for qh in 0..heads {
        let kvh = qh / queries_per_kv;
        let qo = qh * head_dim;
        let ko = kvh * head_dim;
        for i in 0..t {
            let pos = start_pos + i;
            let j_start = match window {
                Some(w) => pos.saturating_sub(w - 1),
                None => 0,
            };
            let mut sc: Vec<f32> = (j_start..=pos)
                .map(|j| (0..head_dim).map(|e| q[i * q_dim + qo + e] * k[j * kv_dim + ko + e]).sum::<f32>() * scale)
                .collect();
            if let Some(s) = sinks {
                sc.push(s[qh]);
            }
            softmax(&mut sc);
            if sinks.is_some() {
                sc.pop();
            }
            for (j, w) in (j_start..=pos).zip(sc.iter()) {
                for e in 0..head_dim {
                    att[i * q_dim + qo + e] += w * v[j * kv_dim + ko + e];
                }
            }
        }
    }
    att
}

/// SiLU/swish activation (`x * sigmoid(x)`), the gating nonlinearity in
/// Qwen2's SwiGLU MLP (`hidden_act: "silu"` in its reference config,
/// verified against `modeling_qwen2.py`) -- unlike GPT-2/Gemma's GELU,
/// its own separate function since the two are genuinely different curves,
/// not different names for the same thing.
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_matches_hand_computed_product() {
        // a (2x3) @ w (3x2) -> (2x2), checked against values worked out by hand.
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let w = [7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let out = matmul(&a, &w, 2, 3, 2);
        assert_eq!(out, vec![58.0, 64.0, 139.0, 154.0]);
    }

    #[test]
    fn dot_matches_naive_sum_across_lane_boundaries() {
        // Lengths straddling both SIMD lane widths (4 for NEON, 8 for
        // AVX2): 0, 1, exactly one lane, one lane plus a remainder, two
        // lanes, and a longer run -- covers the tail-handling in both
        // `dot_avx2`/`dot_neon` and the plain scalar fallback.
        for n in [0usize, 1, 4, 7, 8, 9, 15, 16, 17, 100] {
            let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 + 1.0).collect();
            let b: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25 - 2.0).collect();
            let want: f32 = a.iter().zip(&b).map(|(x, y)| x * y).sum();
            let got = dot(&a, &b);
            assert!((got - want).abs() < 1e-2, "n={n}: got {got}, want {want}");
        }
    }

    #[test]
    fn axpy_matches_naive_scaled_add_across_lane_boundaries() {
        for n in [0usize, 1, 4, 7, 8, 9, 15, 16, 17, 100] {
            let a = 1.5f32;
            let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.5 + 1.0).collect();
            let mut y: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25 - 2.0).collect();
            let want: Vec<f32> = y.iter().zip(&x).map(|(yi, xi)| yi + a * xi).collect();
            axpy(&mut y, a, &x);
            for (got, want) in y.iter().zip(&want) {
                assert!((got - want).abs() < 1e-2, "n={n}: got {got}, want {want}");
            }
        }
    }

    #[test]
    fn axpy_bf16_matches_axpy_on_the_bf16_decoded_equivalent() {
        // Same lane-boundary coverage as `axpy_matches_naive_scaled_add_
        // across_lane_boundaries`, but comparing against `axpy` itself
        // (not a hand-rolled naive loop) fed the BF16-decoded `f32`
        // equivalent of `x_bits` -- per `axpy_bf16`'s own doc comment,
        // the two should be *bit-identical*, not just close, since BF16
        // widening is exact and both walk the same FMA order.
        for n in [0usize, 1, 4, 7, 8, 9, 15, 16, 17, 100] {
            let a = 1.5f32;
            // Values representable exactly in BF16's 8-bit mantissa, so
            // truncating f32 -> bf16 -> f32 round-trips exactly and the
            // two paths' inputs genuinely match (not just coincidentally
            // close after rounding).
            let x_bits: Vec<u16> = (0..n).map(|i| ((1.0f32 + i as f32 / 8.0).to_bits() >> 16) as u16).collect();
            let x_f32: Vec<f32> = x_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            let y_init: Vec<f32> = (0..n).map(|i| (n - i) as f32 * 0.25 - 2.0).collect();

            let mut y_bf16 = y_init.clone();
            axpy_bf16(&mut y_bf16, a, &x_bits);
            let mut y_f32 = y_init;
            axpy(&mut y_f32, a, &x_f32);
            assert_eq!(y_bf16, y_f32, "n={n}");
        }
    }

    #[test]
    fn matmul_bf16_native_matches_matmul_on_the_bf16_decoded_equivalent() {
        // Dimensions straddling both SIMD lane widths in *both* the
        // row count (`t`, selecting `matmul`'s `t > 1` vs `t == 1`
        // branch) and the column count (`m`, the axpy width) --
        // confirms the fused decode-and-accumulate kernel agrees with
        // decoding `w_bits` to `f32` first and calling `matmul`, on
        // dimensions that aren't a multiple of the SIMD width either.
        for &(t, n, m) in &[(1usize, 5usize, 6usize), (1, 8, 16), (3, 5, 6), (3, 8, 16), (2, 17, 9)] {
            let a: Vec<f32> = (0..t * n).map(|i| i as f32 * 0.1 - 1.0).collect();
            let w_bits: Vec<u16> = (0..n * m).map(|i| ((1.0f32 + i as f32 / 16.0).to_bits() >> 16) as u16).collect();
            let w_f32: Vec<f32> = w_bits.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();

            let got = matmul_bf16_native(&a, &w_bits, t, n, m);
            let want = matmul(&a, &w_f32, t, n, m);
            assert_eq!(got, want, "t={t} n={n} m={m}");
        }
    }

    #[test]
    fn f32_to_bf16_round_matches_known_bit_patterns() {
        // 1.0, -1.0 and 0.0 are exactly representable in BF16 (their low
        // 16 mantissa bits are already zero), so rounding must be a
        // no-op for them -- the same known-value sanity check every
        // other bit-manipulation routine in this file gets.
        assert_eq!(f32_to_bf16_round(1.0), 0x3f80);
        assert_eq!(f32_to_bf16_round(-1.0), 0xbf80);
        assert_eq!(f32_to_bf16_round(0.0), 0x0000);
    }

    #[test]
    fn f32_to_bf16_round_rounds_ties_to_even_not_toward_zero() {
        // `base`'s low 16 bits are exactly 0x8000 (the halfway point
        // between two adjacent BF16 values) with an *odd* top mantissa
        // bit (`0x0001`) -- ties-to-even must round this one up (odd ->
        // even), which plain truncation (`>> 16`) would instead round
        // down, silently discarding the tie. The paired case one ULP
        // below, with an *even* top mantissa bit, must round down
        // (already even, so the tie stays put) -- together these two
        // cases prove this is genuinely rounding to even, not just
        // rounding up on every tie. Top 16 bits are the BF16 payload,
        // low 16 bits are exactly the halfway tie pattern 0x8000.
        assert_eq!(f32_to_bf16_round(f32::from_bits(0x3f81_8000)), 0x3f82, "odd top mantissa bit on an exact tie must round up to the nearest even value");
        assert_eq!(f32_to_bf16_round(f32::from_bits(0x3f80_8000)), 0x3f80, "even top mantissa bit on an exact tie must round down, staying even");
    }

    #[test]
    fn f32_to_bf16_round_then_widen_is_close_to_the_original() {
        // Round-trip through BF16 loses precision by construction, but
        // the error must stay within BF16's own ~3-decimal-digit
        // precision (roughly 2^-8 relative for a normal value), not
        // something larger that would indicate a bug in the rounding
        // arithmetic rather than BF16's inherent resolution.
        for x in [1.0f32, -1.0, 3.14285, -2.71987, 1000.0, 0.001, 123456.0] {
            let bits = f32_to_bf16_round(x);
            let back = f32::from_bits((bits as u32) << 16);
            let rel_err = ((back - x) / x).abs();
            assert!(rel_err < 0.01, "x={x} back={back} rel_err={rel_err}");
        }
    }

    #[test]
    fn f32_to_bf16_round_preserves_nan() {
        assert!(f32::from_bits((f32_to_bf16_round(f32::NAN) as u32) << 16).is_nan());
    }

    #[test]
    fn f32_slice_to_bf16_bits_matches_elementwise() {
        let xs = [1.0f32, -2.5, 0.0, 3.14285];
        let got = f32_slice_to_bf16_bits(&xs);
        let want: Vec<u16> = xs.iter().map(|&x| f32_to_bf16_round(x)).collect();
        assert_eq!(got, want);
    }

    #[test]
    fn add_bias_adds_to_every_row() {
        let mut y = vec![0.0, 0.0, 1.0, 1.0];
        add_bias(&mut y, &[10.0, 20.0], 2, 2);
        assert_eq!(y, vec![10.0, 20.0, 11.0, 21.0]);
    }

    #[test]
    fn layernorm_normalizes_each_row_to_zero_mean_unit_variance() {
        let x = [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0];
        let gain = [1.0, 1.0, 1.0, 1.0];
        let bias = [0.0, 0.0, 0.0, 0.0];
        let out = layernorm(&x, 2, 4, &gain, &bias, 1e-5);
        for row in out.chunks(4) {
            let mean: f32 = row.iter().sum::<f32>() / 4.0;
            let var: f32 = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / 4.0;
            assert!(mean.abs() < 1e-4, "mean {mean} not ~0");
            assert!((var - 1.0).abs() < 1e-3, "var {var} not ~1");
        }
    }

    #[test]
    fn layernorm_applies_gain_and_bias_after_normalizing() {
        let x = [5.0, 5.0]; // zero variance: normalized row is all zeros
        let out = layernorm(&x, 1, 2, &[2.0, 3.0], &[1.0, 1.0], 1e-5);
        assert_eq!(out, vec![1.0, 1.0]); // 0 * gain + bias
    }

    #[test]
    fn softmax_sums_to_one_and_is_monotonic() {
        let mut v = [1.0, 2.0, 3.0];
        softmax(&mut v);
        let sum: f32 = v.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(v[0] < v[1] && v[1] < v[2]);
    }

    #[test]
    fn moe_topk_picks_the_k_largest_logits_in_weight_descending_order() {
        // Index 2 has the largest logit, then 0, then 4 -- 1 and 3 must
        // never be selected regardless of softmax's exact values.
        let logits = [5.0, 0.0, 10.0, -3.0, 2.0];
        let picked = moe_topk(&logits, 3, false);
        let indices: Vec<usize> = picked.iter().map(|(i, _)| *i).collect();
        assert_eq!(indices, vec![2, 0, 4]);
        assert!(picked[0].1 > picked[1].1 && picked[1].1 > picked[2].1, "weights must be descending: {picked:?}");
    }

    #[test]
    fn moe_topk_without_norm_topk_prob_keeps_raw_softmax_weights() {
        // Without renormalization, the top_k weights are a strict subset
        // of a full softmax's probabilities -- they must NOT sum to 1
        // (unless top_k happens to cover the whole distribution, not the
        // case here: 2 of 4 experts selected).
        let logits = [1.0, 2.0, 3.0, 4.0];
        let mut full = logits;
        softmax(&mut full);

        let picked = moe_topk(&logits, 2, false);
        assert_eq!(picked.len(), 2);
        for (idx, w) in &picked {
            assert!((w - full[*idx]).abs() < 1e-6, "expert {idx}: {w} should equal raw softmax prob {}", full[*idx]);
        }
        let sum: f32 = picked.iter().map(|(_, w)| w).sum();
        assert!(sum < 1.0 - 1e-6, "raw top-2-of-4 weights summed to {sum}, expected < 1");
    }

    #[test]
    fn moe_topk_with_norm_topk_prob_renormalizes_selected_weights_to_one() {
        let logits = [1.0, 2.0, 3.0, 4.0];
        let picked = moe_topk(&logits, 2, true);
        assert_eq!(picked.len(), 2);
        let sum: f32 = picked.iter().map(|(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-6, "renormalized top-k weights summed to {sum}, expected 1");
        // Renormalizing must preserve relative order/ratio between the
        // two selected experts, only rescale their combined total.
        assert!(picked[0].1 > picked[1].1);
    }

    /// Row-independent, expert-dependent, and deliberately not just a
    /// scale, so a gather/scatter indexing bug in
    /// `moe_dispatch_grouped_by_expert` would show up as a mismatch
    /// instead of accidentally cancelling out. Stands in for "run this
    /// expert's real FFN" in the test below -- the property under test
    /// is the dispatch/gather/scatter bookkeeping, not any real expert's
    /// own math.
    fn synthetic_expert_transform(expert_idx: usize, gathered: &[f32], rows: usize, d: usize) -> Vec<f32> {
        let scale = expert_idx as f32 + 1.0;
        (0..rows * d).map(|i| gathered[i] * scale + (i % d) as f32 * 0.1).collect()
    }

    /// Issue #99's core correctness property: grouping tokens by selected
    /// expert must give each token the same MoE output (modulo the
    /// floating-point reordering `moe_dispatch_grouped_by_expert`'s own doc
    /// comment explains) as the naive per-token loop it replaces -- fast
    /// and synthetic, no real checkpoint needed, since
    /// `moe_dispatch_grouped_by_expert` only takes plain data and a
    /// closure. `num_experts_per_tok = 3` (more than 2) is deliberate: it's
    /// exactly the case where summation order changes (floating-point
    /// addition is commutative but not associative), which is also why
    /// this compares with a tolerance instead of exact equality.
    #[test]
    fn moe_dispatch_grouped_by_expert_matches_naive_per_token_dispatch() {
        let total_tn = 7;
        let d = 4;
        let num_experts = 5;
        let num_experts_per_tok = 3;
        let norm_topk_prob = true;

        // Deterministic, not random -- same reasoning as this module's
        // other `moe_topk` fixtures: reproducible without needing a
        // seeded RNG.
        let h: Vec<f32> = (0..total_tn * d).map(|i| ((i % 13) as f32) * 0.37 - 2.0).collect();
        let router_logits: Vec<f32> = (0..total_tn * num_experts).map(|i| ((i * 7 % 11) as f32) * 0.53 - 2.5).collect();

        let grouped = moe_dispatch_grouped_by_expert(&h, total_tn, d, &router_logits, num_experts, num_experts_per_tok, norm_topk_prob, |e, g, r| {
            synthetic_expert_transform(e, g, r, d)
        });

        // Naive reference: exactly the per-token loop issue #99 replaced,
        // calling the very same expert transform one token at a time.
        let mut naive = vec![0f32; total_tn * d];
        for t in 0..total_tn {
            let logits_t = &router_logits[t * num_experts..(t + 1) * num_experts];
            for (expert_idx, weight) in moe_topk(logits_t, num_experts_per_tok, norm_topk_prob) {
                let h_t = &h[t * d..(t + 1) * d];
                let expert_out = synthetic_expert_transform(expert_idx, h_t, 1, d);
                for i in 0..d {
                    naive[t * d + i] += weight * expert_out[i];
                }
            }
        }

        assert_eq!(grouped.len(), naive.len());
        for (g, n) in grouped.iter().zip(naive.iter()) {
            assert!((g - n).abs() < 1e-4, "mismatch: grouped={g} naive={n}");
        }
    }

    #[test]
    fn moe_topk_matches_real_qwen3_moe_shape_128_experts_top_8() {
        // Mirrors Qwen3-30B-A3B/Qwen3-235B-A22B's real config
        // (num_experts=128, num_experts_per_tok=8, norm_topk_prob=true) --
        // not a toy size, to catch anything that only breaks at scale
        // (e.g. an accidental O(n^2) that's fine at n=4 but not n=128, or
        // a sort that silently drops ties).
        let num_experts = 128;
        let top_k = 8;
        // Deterministic pseudo-random-ish spread of logits, no RNG
        // dependency: distinct enough values that ties aren't an issue,
        // reproducible across runs.
        let logits: Vec<f32> = (0..num_experts).map(|i| ((i * 37 % 101) as f32) / 10.0).collect();

        let picked = moe_topk(&logits, top_k, true);
        assert_eq!(picked.len(), top_k);

        // No duplicate experts selected.
        let mut indices: Vec<usize> = picked.iter().map(|(i, _)| *i).collect();
        indices.sort_unstable();
        indices.dedup();
        assert_eq!(indices.len(), top_k, "selected experts must be distinct");

        // Every selected expert's logit must be >= every unselected one's
        // (the actual "top-k" property, independent of softmax/renorm).
        let min_selected_logit = picked.iter().map(|(i, _)| logits[*i]).fold(f32::INFINITY, f32::min);
        for (i, &logit) in logits.iter().enumerate() {
            if !indices.contains(&i) {
                assert!(logit <= min_selected_logit, "unselected expert {i} (logit {logit}) beats selected min {min_selected_logit}");
            }
        }

        let sum: f32 = picked.iter().map(|(_, w)| w).sum();
        assert!((sum - 1.0).abs() < 1e-5, "renormalized weights summed to {sum}, expected 1");
        assert!(picked.iter().all(|(_, w)| *w > 0.0 && w.is_finite()));
    }

    #[test]
    fn softmax_is_stable_on_large_inputs() {
        let mut v = [1000.0, 1001.0, 1002.0];
        softmax(&mut v);
        assert!(v.iter().all(|x| x.is_finite()));
        assert!((v.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn gelu_known_values() {
        assert_eq!(gelu(0.0), 0.0);
        assert!((gelu(1.0) - 0.8411919).abs() < 1e-5);
        assert!(gelu(-5.0).abs() < 1e-3); // saturates towards 0 for very negative x
    }

    #[test]
    fn matmul_wt_matches_hand_computed_product_with_transposed_weight() {
        // a (1x2) @ w(2x2)^T -> (1x2), w stored out-features-major: row 0 =
        // [1,2] (output feature 0's weights), row 1 = [3,4] (feature 1's).
        let a = [2.0, 3.0];
        let w = [1.0, 2.0, 3.0, 4.0];
        let out = matmul_wt(&a, &w, 1, 2, 2);
        assert_eq!(out, vec![8.0, 18.0]);
    }

    #[test]
    fn rmsnorm_normalizes_by_root_mean_square_not_mean_and_variance() {
        let x = [3.0, 4.0]; // mean-square = (9+16)/2 = 12.5, not centered first (unlike layernorm)
        let out = rmsnorm(&x, 1, 2, &[0.0, 0.0], 1e-6, true); // unit_offset: scale = 1+0 = 1
        assert!((out[0] - 0.84852815).abs() < 1e-5);
        assert!((out[1] - 1.1313709).abs() < 1e-5);
    }

    #[test]
    fn rmsnorm_unit_offset_flag_changes_the_applied_scale() {
        let x = [3.0, 4.0];
        let normed = rmsnorm(&x, 1, 2, &[0.0, 0.0], 1e-6, false); // scale = weight = 0 directly
        assert_eq!(normed, vec![0.0, 0.0]);
        let with_offset = rmsnorm(&x, 1, 2, &[0.0, 0.0], 1e-6, true); // scale = 1 + 0 = 1
        assert!(with_offset[0] > 0.0);
    }

    #[test]
    fn apply_rope_rotates_pairs_i_and_i_plus_half_by_position_dependent_angle() {
        // head_dim=4, one head, one position (pos=1): pair (0,2) uses
        // frequency theta^0=1 (angle=1 rad), pair (1,3) uses a much smaller
        // frequency (angle close to 0, so nearly unrotated).
        let mut x = [1.0, 0.0, 0.0, 1.0]; // [pair0.a, pair1.a, pair0.b, pair1.b]
        apply_rope(&mut x, 1, 1, 4, 1, 10000.0, None);
        let expected = [0.5403023, -0.009999833, 0.841_471, 0.999_95];
        for (actual, exp) in x.iter().zip(expected) {
            assert!((actual - exp).abs() < 1e-5, "{x:?} vs {expected:?}");
        }
    }

    #[test]
    fn apply_rope_at_position_zero_is_a_no_op() {
        // angle = pos * freq = 0 for every pair when pos=0, so cos=1,sin=0:
        // rotation is the identity regardless of head_dim/theta.
        let mut x = [1.0, 2.0, 3.0, 4.0];
        let original = x;
        apply_rope(&mut x, 1, 1, 4, 0, 10000.0, None);
        assert_eq!(x, original);
    }

    #[test]
    fn rope_scaling_adjust_matches_llama3_reference_values() {
        // Expected values computed independently in Python from
        // transformers' real `_compute_llama3_parameters`, using
        // Llama-3.2-1B's actual rope_scaling config (factor=32,
        // low_freq_factor=1, high_freq_factor=4,
        // original_max_position_embeddings=8192) and rope_theta=500000,
        // head_dim=64 -- i.e. freq = theta^(-2k/head_dim) for k in
        // {0, 8, 16, 24, 31}, covering all three branches of `adjust`.
        let scaling = Llama3RopeScaling {
            factor: 32.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 8192.0,
        };
        let theta = 500000.0_f32;
        let head_dim = 64.0_f32;
        let cases: [(f32, f32); 5] = [
            (0.0, 1.0),            // short wavelength: unchanged
            (8.0, 3.760_603e-2),   // short wavelength: unchanged
            (16.0, 4.295_568e-4),  // medium wavelength: blended
            (24.0, 1.661_967_4e-6), // long wavelength: freq / factor
            (31.0, 9.418_306_5e-8), // long wavelength: freq / factor
        ];
        for (k, expected) in cases {
            let freq = theta.powf(-2.0 * k / head_dim);
            let adjusted = scaling.adjust(freq);
            assert!(
                (adjusted - expected).abs() < expected.abs() * 1e-4 + 1e-12,
                "k={k}: adjust({freq:e}) = {adjusted:e}, expected {expected:e}"
            );
        }
    }

    #[test]
    fn causal_gqa_attention_matches_hand_computed_softmax_weighted_sum() {
        // 2 query heads sharing a single KV head (MQA), head_dim=2, one new
        // position (t=1) at start_pos=1 attending over 2 cached positions
        // (0 and 1, i.e. itself). Expected values hand-computed in Python
        // from the same scaled-dot-product-softmax formula.
        let q = [1.0, 0.0, 0.0, 1.0]; // head0=[1,0], head1=[0,1]
        let k = [1.0, 0.0, 0.0, 1.0]; // pos0=[1,0], pos1=[0,1]
        let v = [10.0, 20.0, 30.0, 40.0]; // pos0=[10,20], pos1=[30,40]
        let out = causal_gqa_attention(&q, &k, &v, 1, 2, 1, 2, 1, None, None);
        let expected = [16.604_769, 26.604_769, 23.395_231, 33.395_23];
        for (actual, exp) in out.iter().zip(expected) {
            assert!((actual - exp).abs() < 1e-4, "{out:?} vs {expected:?}");
        }
    }

    #[test]
    fn causal_gqa_attention_window_excludes_positions_outside_it() {
        let q = [1.0, 0.0, 0.0, 1.0];
        let k = [1.0, 0.0, 0.0, 1.0];
        let v = [10.0, 20.0, 30.0, 40.0];
        let out = causal_gqa_attention(&q, &k, &v, 1, 2, 1, 2, 1, Some(1), None);
        let expected = [30.0, 40.0, 30.0, 40.0];
        for (actual, exp) in out.iter().zip(expected) {
            assert!((actual - exp).abs() < 1e-4, "{out:?} vs {expected:?}");
        }
    }

    #[test]
    fn causal_gqa_attention_large_sink_suppresses_real_attention_mass() {
        let q = [1.0, 0.0];
        let k = [1.0, 0.0];
        let v = [10.0, 20.0];
        let sinks = [50.0];
        let out = causal_gqa_attention(&q, &k, &v, 1, 1, 1, 2, 0, None, Some(&sinks));
        for x in out {
            assert!(x.abs() < 1e-3, "expected near-zero output with a dominant sink, got {x}");
        }
    }

    #[test]
    fn yarn_freqs_blend_between_extrapolation_and_interpolation() {
        let scaling = YarnRopeScaling { factor: 32.0, beta_fast: 32.0, beta_slow: 1.0, original_max_position_embeddings: 4096.0, truncate: false, attention_factor: 1.0 };
        let head_dim = 64;
        let theta = 150000.0_f32;
        let freqs = scaling.freqs(head_dim, theta);
        assert_eq!(freqs.len(), head_dim / 2);

        let pos_freq = |k: usize| theta.powf(2.0 * k as f32 / head_dim as f32);
        let extrapolation0 = 1.0 / pos_freq(0);
        assert!((freqs[0] - extrapolation0).abs() < extrapolation0 * 1e-3, "k=0: {} vs extrapolation {extrapolation0}", freqs[0]);
        let last = head_dim / 2 - 1;
        let interpolation_last = 1.0 / (32.0 * pos_freq(last));
        assert!((freqs[last] - interpolation_last).abs() < interpolation_last.abs() * 0.5 + 1e-12, "k={last}: {} vs interpolation {interpolation_last}", freqs[last]);
        for w in freqs.windows(2) {
            assert!(w[0] >= w[1], "frequencies should be non-increasing: {freqs:?}");
        }
    }

    #[test]
    fn silu_matches_hand_computed_values() {
        assert!((silu(1.0) - 0.7310586).abs() < 1e-5);
        assert!((silu(-2.0) - (-0.23840584)).abs() < 1e-5);
        assert_eq!(silu(0.0), 0.0);
    }
}
