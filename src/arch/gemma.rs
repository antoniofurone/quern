//! Gemma 1 (decoder-only: RoPE + RMSNorm + GQA/MQA + GeGLU), loaded from a
//! folder with `config.json` + `tokenizer.json` + either `model.safetensors`
//! or a sharded `model.safetensors.index.json` -- the format published by
//! Hugging Face, e.g. `google/gemma-2b` (gated: needs an accepted license
//! and an HF token to download, see the README). See issue #2.
//!
//! Verified against Google's own open-source reference implementation
//! (github.com/google/gemma_pytorch, Apache 2.0) and against the real
//! `google/gemma-2b` checkpoint end to end, not from memory alone.
//!
//! Architecture, differences from GPT-2 (`model.rs`):
//! - RoPE (`ops::apply_rope`) instead of a learned absolute position table:
//!   there's no `wpe`-equivalent tensor at all.
//! - RMSNorm with Gemma's own "+1" convention (`ops::rmsnorm`,
//!   `unit_offset: true`: `norm(x) * (1 + weight)`, not just `* weight` as
//!   in LLaMA) instead of LayerNorm. No bias anywhere in this architecture
//!   (`attention_bias: false` in every Gemma 1 config) -- every projection
//!   is a bare matmul, no `add_bias` call.
//! - GQA/MQA: `num_key_value_heads` can be smaller than `num_attention_heads`
//!   (down to 1, which `gemma-2b` actually uses -- true MQA, one shared K/V
//!   head for all 8 query heads); each K/V head serves `heads / kv_heads`
//!   query heads before computing attention scores.
//! - GeGLU MLP (`down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))`, three
//!   separate weight matrices) instead of a single GELU MLP.
//! - The token embedding is scaled by `sqrt(hidden_size)` right after
//!   lookup (`normalizer` in the reference); GPT-2 does no such scaling.
//!   The *output* projection (weight-tied to the same embedding matrix,
//!   same as GPT-2) uses the embedding un-scaled -- the reference computes
//!   logits from `self.embedder.weight` directly, scaling is only applied
//!   to the input lookup.
//! - Projection weights are plain `nn.Linear` (out-features-major), unlike
//!   GPT-2's `Conv1D` (in-features-major): every projection here uses
//!   `ops::matmul_wt`, not `ops::matmul`.
//!
//! KV cache and sliding-window handling (see `generate.rs`) work exactly
//! as for GPT-2: `forward` only processes the new tokens, starting at
//! `start_pos`; `generate.rs` slides and rebases positions the same way
//! for both model types.

use crate::hw;
use crate::json;
use crate::ops::{add_in_place, apply_rope, causal_gqa_attention, gelu, matmul_wt, rmsnorm};
use crate::weights::safetensors::{ModelWeights, TensorView};
use crate::text::sp_bpe::SentencePieceBpe;
use std::fs;

pub struct GemmaConfig {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub ff: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub eos_token_id: u32,
}

/// Holds tensor *names*, not decoded data -- same reasoning as GPT-2's
/// `Layer` (see `model.rs`'s module docs).
struct Layer {
    ln1_w: String,
    q_w: String,
    k_w: String,
    v_w: String,
    o_w: String,
    ln2_w: String,
    gate_w: String,
    up_w: String,
    down_w: String,
}

pub struct GemmaModel {
    pub cfg: GemmaConfig,
    tensors: ModelWeights,
    layers: Vec<Layer>,
}

/// Accumulated K/V for one layer: each entry is one position,
/// (t_seen x kv_heads*head_dim) -- narrower than GPT-2's (t_seen x D) when
/// `kv_heads < heads` (GQA/MQA).
#[derive(Clone)]
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// `Clone` is a plain deep copy of every layer's `Vec<f32>`: used by the
/// server's prefix cache (issue #21) to hand each request its own
/// independent copy of a reused cache instead of sharing one mutably
/// across requests.
#[derive(Clone)]
pub struct KvCache {
    layers: Vec<LayerCache>,
}

fn join(dir: &str, file: &str) -> String {
    format!("{}/{}", dir.trim_end_matches('/'), file)
}

impl GemmaModel {
    /// Loads model and tokenizer from a folder downloaded from Hugging
    /// Face (e.g. `google/gemma-2b`, after accepting its license -- see
    /// the README). `max_ram_pct` caps how much of the available RAM the
    /// weights may use (see `hw.rs`); above that, each shard is
    /// memory-mapped instead of read whole into memory (see
    /// `ModelWeights::load_dir`). `quantize` converts weight matrices to
    /// int8 after loading (see `ModelWeights::quantize`, issue #4).
    pub fn load(dir: &str, max_ram_pct: u8, quantize: bool) -> Result<(GemmaModel, SentencePieceBpe), String> {
        let config_path = join(dir, "config.json");
        let config_src = fs::read_to_string(&config_path).map_err(|e| format!("{config_path}: {e}"))?;
        let config = json::parse(&config_src)?;

        let get_usize = |key: &str| -> Result<usize, String> {
            config.get(key).and_then(json::Value::as_usize).ok_or_else(|| format!("config.json: campo '{key}' mancante o non numerico"))
        };
        let d = get_usize("hidden_size")?;
        let heads = get_usize("num_attention_heads")?;
        let kv_heads = get_usize("num_key_value_heads")?;
        let head_dim = get_usize("head_dim")?;
        let layers_n = get_usize("num_hidden_layers")?;
        let ff = get_usize("intermediate_size")?;
        let vocab = get_usize("vocab_size")?;
        let ctx = get_usize("max_position_embeddings")?;
        let eps = config.get("rms_norm_eps").and_then(json::Value::as_f64).unwrap_or(1e-6) as f32;
        let rope_theta = config.get("rope_theta").and_then(json::Value::as_f64).unwrap_or(10000.0) as f32;
        let eos_token_id = config.get("eos_token_id").and_then(json::Value::as_usize).unwrap_or(1) as u32;

        if heads % kv_heads != 0 {
            return Err(format!("config.json: num_attention_heads ({heads}) non multiplo di num_key_value_heads ({kv_heads})"));
        }

        let ram_budget = hw::ram_budget_bytes(max_ram_pct);
        let tensors = ModelWeights::load_dir(dir, ram_budget, quantize)?;
        if tensors.ram_cache_stats().is_some() {
            let working_set = layers_n as u64 * (hw::attn_layer_f32_bytes(d, heads * head_dim, kv_heads * head_dim) + hw::mlp_layer_f32_bytes(d, ff));
            hw::warn_if_ram_budget_thrashes(ram_budget, working_set);
        }

        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("model.layers.{l}.");
            layers.push(Layer {
                ln1_w: format!("{p}input_layernorm.weight"),
                q_w: format!("{p}self_attn.q_proj.weight"),
                k_w: format!("{p}self_attn.k_proj.weight"),
                v_w: format!("{p}self_attn.v_proj.weight"),
                o_w: format!("{p}self_attn.o_proj.weight"),
                ln2_w: format!("{p}post_attention_layernorm.weight"),
                gate_w: format!("{p}mlp.gate_proj.weight"),
                up_w: format!("{p}mlp.up_proj.weight"),
                down_w: format!("{p}mlp.down_proj.weight"),
            });
        }

        // Resolve every tensor name once here, so a missing/malformed
        // tensor fails loudly at load time (same reasoning as model.rs).
        for name in ["model.embed_tokens.weight", "model.norm.weight"] {
            tensors.get_f32_view(name)?;
        }
        for layer in &layers {
            for name in [&layer.ln1_w, &layer.q_w, &layer.k_w, &layer.v_w, &layer.o_w, &layer.ln2_w, &layer.gate_w, &layer.up_w, &layer.down_w] {
                tensors.get_f32_view(name)?;
            }
        }

        let cfg = GemmaConfig { vocab, ctx, d, heads, kv_heads, head_dim, layers: layers_n, ff, eps, rope_theta, eos_token_id };
        let model = GemmaModel { cfg, tensors, layers };

        let bpe = SentencePieceBpe::load(&join(dir, "tokenizer.json"))?;
        Ok((model, bpe))
    }

    /// Resolves a weight tensor by name into a `&[f32]` view, zero-copy in
    /// the common case (see `ModelWeights::get_f32_view`). Panics if `name`
    /// doesn't exist, which `load` has already ruled out for every name
    /// `forward` ever passes here.
    fn tensor(&self, name: &str) -> TensorView<'_> {
        self.tensors.get_f32_view(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Creates an empty KV cache, one entry per layer, for a new sequence.
    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.cfg.layers).map(|_| LayerCache { k: Vec::new(), v: Vec::new() }).collect() }
    }

    /// Runs the forward pass only on the new tokens `new_toks`, which start
    /// at the absolute position `start_pos` in the sequence -- same
    /// contract as `Gpt2Model::forward` (see its doc comment), so
    /// `generate.rs` drives both model types identically.
    pub fn forward(&self, new_toks: &[usize], start_pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let tn = new_toks.len();
        let d = self.cfg.d;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let hd = self.cfg.head_dim;
        let ff = self.cfg.ff;
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;

        let embed = self.tensor("model.embed_tokens.weight");
        let normalizer = (d as f32).sqrt();
        let mut x = vec![0f32; tn * d];
        for (i, &tok) in new_toks.iter().enumerate() {
            for k in 0..d {
                x[i * d + k] = embed[tok * d + k] * normalizer;
            }
        }

        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            // Attention block (pre-norm + residual).
            let ln1_w = self.tensor(&layer.ln1_w);
            let h = rmsnorm(&x, tn, d, &ln1_w, self.cfg.eps, true);

            let q_w = self.tensor(&layer.q_w);
            let mut q = matmul_wt(&h, &q_w, tn, d, q_dim);
            drop(q_w);
            let k_w = self.tensor(&layer.k_w);
            let mut k_new = matmul_wt(&h, &k_w, tn, d, kv_dim);
            drop(k_w);
            let v_w = self.tensor(&layer.v_w);
            let v_new = matmul_wt(&h, &v_w, tn, d, kv_dim);
            drop(v_w);

            apply_rope(&mut q, tn, heads, hd, start_pos, self.cfg.rope_theta, None);
            apply_rope(&mut k_new, tn, kv_heads, hd, start_pos, self.cfg.rope_theta, None);
            lc.k.extend_from_slice(&k_new);
            lc.v.extend_from_slice(&v_new);

            let att = causal_gqa_attention(&q, &lc.k, &lc.v, tn, heads, kv_heads, hd, start_pos, None, None);
            let o_w = self.tensor(&layer.o_w);
            let proj = matmul_wt(&att, &o_w, tn, q_dim, d);
            add_in_place(&mut x, &proj);

            // MLP block (pre-norm + residual): GeGLU, gelu_tanh(gate) * up.
            let ln2_w = self.tensor(&layer.ln2_w);
            let h = rmsnorm(&x, tn, d, &ln2_w, self.cfg.eps, true);
            let gate_w = self.tensor(&layer.gate_w);
            let mut gate = matmul_wt(&h, &gate_w, tn, d, ff);
            drop(gate_w);
            for e in gate.iter_mut() {
                *e = gelu(*e);
            }
            let up_w = self.tensor(&layer.up_w);
            let up = matmul_wt(&h, &up_w, tn, d, ff);
            drop(up_w);
            let fuse: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g * u).collect();
            let down_w = self.tensor(&layer.down_w);
            let down = matmul_wt(&fuse, &down_w, tn, ff, d);
            add_in_place(&mut x, &down);
        }

        let norm_w = self.tensor("model.norm.weight");
        let x = rmsnorm(&x, tn, d, &norm_w, self.cfg.eps, true);
        let last = &x[(tn - 1) * d..tn * d];
        // Output head = transposed (unscaled) embedding (weight tying), as in GPT-2.
        (0..self.cfg.vocab).map(|tok| (0..d).map(|e| last[e] * embed[tok * d + e]).sum()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires an accepted Hugging Face license + a read token to fetch
    /// `google/gemma-2b` (see the README) -- not committed to the repo, so
    /// this test is skipped with a clear message when the folder isn't
    /// there, the same way `sp_bpe.rs`'s real-tokenizer tests are.
    ///
    /// `max_ram_pct` is deliberately tiny (`1`, not the `100` a single
    /// standalone run could afford): this and the other families'
    /// equivalent tests can run concurrently in the same `cargo test`
    /// process, and since issue #43 landed, a generous budget would make
    /// each of them eagerly cache its BF16 weights as a full `f32` copy
    /// (gemma-2b's alone is several GB) -- fine one at a time, but
    /// together enough to OOM a modest machine. This test only calls
    /// `forward` a few times on a five-token prompt, so it doesn't need
    /// that cache's speed benefit anyway; forcing the lazy, RAM-frugal
    /// path here is the right call, not just a workaround.
    fn load_real_model() -> Option<(GemmaModel, SentencePieceBpe)> {
        match GemmaModel::load("models/gemma-2b", 1, false) {
            Ok(pair) => Some(pair),
            Err(_) => {
                eprintln!("skipping: models/gemma-2b not present (gated model, needs a Hugging Face token)");
                None
            }
        }
    }

    /// Same property `model.rs`'s equivalent test checks for GPT-2: running
    /// the forward pass token-by-token through the KV cache must give the
    /// same logits as a single forward pass over the whole sequence at
    /// once. For Gemma this also exercises GQA/MQA's K/V grouping and RoPE
    /// at a non-zero `start_pos`, neither of which GPT-2 has.
    ///
    /// `#[ignore]`d by default -- see `model.rs`'s equivalent test's own
    /// comment and README's "Testing" section.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn incremental_forward_matches_single_pass_forward() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        assert!(toks.len() > 2, "need more than one non-bos token to test incremental forward");

        let mut cache_full = model.new_cache();
        let logits_full = model.forward(&toks, 0, &mut cache_full);

        let mut cache_inc = model.new_cache();
        let mut logits_inc = model.forward(&toks[..1], 0, &mut cache_inc);
        for i in 1..toks.len() {
            logits_inc = model.forward(&toks[i..i + 1], i, &mut cache_inc);
        }

        assert_eq!(logits_full.len(), logits_inc.len());
        for (a, b) in logits_full.iter().zip(logits_inc.iter()) {
            assert!((a - b).abs() < 1e-2, "mismatch: {a} vs {b}");
        }
    }

    /// Numeric-parity check against a real reference implementation
    /// (issue #159) -- the property the test above doesn't cover: it
    /// checks internal coherence (incremental matches single-pass) but
    /// never compares against a real model's own logits, so it
    /// wouldn't catch a systematic bug (e.g. a wrong GQA/MQA head
    /// grouping or a missed `gelu_pytorch_tanh` approximation) that
    /// still produces coherent-looking, wrong output.
    ///
    /// Reference values are the top-8 next-token logits the real
    /// Hugging Face `transformers` library computes over
    /// `models/gemma-2b`, fed the exact token ids `bpe.encode` below
    /// produces for "The quick brown fox" -- including the leading
    /// `<bos>` this family's tokenizer prepends (see
    /// `scripts/reference_logits.py`; not derived from this crate's
    /// own implementation). `1e-2` tolerance matches the test above;
    /// actual drift measured when these values were generated was
    /// under `0.001` for every entry.
    ///
    /// `#[ignore]`d for the same reason as the test above.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn logits_match_real_transformers_reference() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let mut cache = model.new_cache();
        let logits = model.forward(&toks, 0, &mut cache);

        let reference: &[(usize, f32)] =
            &[(36271, -6.7816), (32292, -8.0971), (9902, -11.4135), (235269, -11.7200), (116163, -12.1456), (71773, -12.6218), (603, -12.8048), (178415, -12.9729)];
        let argmax = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert_eq!(argmax, reference[0].0, "argmax token id differs from the real reference implementation's");
        for &(id, expected) in reference {
            assert!((logits[id] - expected).abs() < 1e-2, "token {id}: quern={} reference={expected}", logits[id]);
        }
    }
}
