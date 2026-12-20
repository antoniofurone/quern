//! Elementary numeric operations used by the GPT-2 forward pass (inference
//! only: no backward, training has been removed).

use rayon::prelude::*;

/// Floor for `matmul`'s per-task output width (in elements): however many
/// threads are configured (see `hw::cpu_threads` and `--threads`), a task
/// doesn't get smaller than this, so dispatch/scheduling overhead can't
/// dominate over actual work. Measured empirically on distilgpt2: below
/// this, more threads make matmul *slower*, not faster.
const MIN_MATMUL_CHUNK: usize = 256;

/// y = a(t x n) @ w(n x m) -> t x m
///
/// Dispatches to the parallel thread pool exactly once per call, not once
/// per row: an earlier version called `par_chunks_mut` inside a `for i in
/// 0..t` loop, which was fine for decode (t=1, the common case once the KV
/// cache is warm) but, for prefill (t = prompt length, up to hundreds of
/// rows), re-entered the thread pool hundreds of times per call and made
/// generation several times *slower* with more threads instead of faster.
pub fn matmul(a: &[f32], w: &[f32], t: usize, n: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * m];
    let threads = rayon::current_num_threads().max(1);
    if t >= threads {
        // Prefill-shaped call (many rows): give each task a handful of
        // whole rows, so the inner loop stays the cache-friendly "for each
        // k, add to a contiguous run of columns" pattern.
        let rows_per_chunk = (t / threads).max(1);
        out.par_chunks_mut(rows_per_chunk * m).enumerate().for_each(|(c, out_chunk)| {
            let row0 = c * rows_per_chunk;
            for (ri, out_row) in out_chunk.chunks_mut(m).enumerate() {
                let a_row = &a[(row0 + ri) * n..(row0 + ri + 1) * n];
                for k in 0..n {
                    let a_ik = a_row[k];
                    let w_row = &w[k * m..k * m + m];
                    for (o, &wv) in out_row.iter_mut().zip(w_row) {
                        *o += a_ik * wv;
                    }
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
                    for (o, &wv) in out_chunk.iter_mut().zip(w_row) {
                        *o += a_ik * wv;
                    }
                }
            });
        }
    }
    out
}

/// Adds the bias (length m) to every row of y (t x m), in place.
pub fn add_bias(y: &mut [f32], bias: &[f32], t: usize, m: usize) {
    for i in 0..t {
        for j in 0..m {
            y[i * m + j] += bias[j];
        }
    }
}

/// Row-wise LayerNorm with learned gain/bias (as in GPT-2): normalizes
/// each position by its mean and variance, then applies `gain`/`bias`
/// (both of length `d`). `d` stays generic for reuse but here it's always D.
pub fn layernorm(x: &[f32], t: usize, d: usize, gain: &[f32], bias: &[f32], eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for i in 0..t {
        let row = &x[i * d..(i + 1) * d];
        let mean = row.iter().sum::<f32>() / d as f32;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for k in 0..d {
            out[i * d + k] = (row[k] - mean) * inv * gain[k] + bias[k];
        }
    }
    out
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

/// Tanh approximation of GELU ("gelu_new", the same one used by GPT-2/BERT).
pub fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x * x * x)).tanh())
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
}
