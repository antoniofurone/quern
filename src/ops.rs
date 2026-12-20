//! Elementary numeric operations used by the GPT-2 forward pass (inference
//! only: no backward, training has been removed).

/// y = a(t x n) @ w(n x m) -> t x m
pub fn matmul(a: &[f32], w: &[f32], t: usize, n: usize, m: usize) -> Vec<f32> {
    let mut out = vec![0f32; t * m];
    for i in 0..t {
        for k in 0..n {
            let a_ik = a[i * n + k];
            for j in 0..m {
                out[i * m + j] += a_ik * w[k * m + j];
            }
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
