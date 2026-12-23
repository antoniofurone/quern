//! Qwen3 (decoder-only: RoPE + plain RMSNorm + GQA + SwiGLU + QK-Norm),
//! loaded from a folder with `config.json` + `vocab.json` + `merges.txt` +
//! `model.safetensors`, e.g. `Qwen/Qwen3-0.6B` (ungated, no token needed).
//! Scoped to the *dense* checkpoints only (0.6B/1.7B/4B/8B/14B/32B); the
//! larger Qwen3-MoE variants are out of scope (same reasoning as excluding
//! other families' MoE-sized siblings). See issue #50.
//!
//! Verified against Hugging Face transformers' own `modeling_qwen3.py`/
//! `configuration_qwen3.py` and against the real tensor names/shapes/dtypes
//! in `Qwen3-0.6B`'s and several other dense sizes' checkpoints (fetched
//! `config.json` and safetensors headers directly), not from memory alone.
//!
//! Architecture, differences from Qwen2 (`qwen2.rs`), which this is
//! otherwise identical to:
//! - **QK-Norm**: `q_norm.weight`/`k_norm.weight`, one `head_dim`-sized
//!   RMSNorm applied per head to Q and K right after their linear
//!   projection and *before* RoPE rotates them -- the one real
//!   architectural addition over Qwen2. Confirmed from the reference
//!   `Qwen3Attention.forward` (`self.q_norm(self.q_proj(...).view(...))`,
//!   same for k, both before `apply_rotary_pos_emb`) and from the real
//!   checkpoint's `*.self_attn.q_norm.weight`/`*.k_norm.weight` tensors,
//!   each shaped `[head_dim]` (shared across all heads and positions, not
//!   one norm per head).
//! - **No attention bias**: `attention_bias: false` in every dense Qwen3
//!   config -- unlike Qwen2's `q_proj`/`k_proj`/`v_proj` bias, confirmed
//!   absent from the real checkpoint's tensor names (no `*_proj.bias`
//!   anywhere under `self_attn`).
//! - **Output head may or may not be tied**: `tie_word_embeddings` is
//!   `true` for the smaller dense sizes (0.6B/1.7B/4B) and `false` for the
//!   larger ones (8B/14B/32B) -- and, confirmed directly from a real
//!   checkpoint's safetensors header, a *tied* checkpoint can still ship a
//!   separate (duplicated) `lm_head.weight` tensor at its own offset rather
//!   than omitting it. `load` below resolves this once, defensively: it
//!   uses `lm_head.weight` when the checkpoint has one, and falls back to
//!   `model.embed_tokens.weight` only when it doesn't -- never assumes
//!   tying from the config flag alone.
//! - Everything else is identical to Qwen2 and reused as-is: plain RMSNorm
//!   (`unit_offset: false`), SwiGLU MLP, no embedding scaling, `head_dim`
//!   read from config when present, GQA (`ops::causal_gqa_attention`) and
//!   RoPE (`ops::apply_rope`), no sliding window on any dense size
//!   (confirmed `null`/`false` across 0.6B through 14B).
//! - Tokenizer: byte-level BPE with Qwen2's own pre-tokenizer regex
//!   (`Bpe::load_qwen2`/`pretokenize_qwen2`) -- confirmed byte-for-byte
//!   identical `pre_tokenizer`/`post_processor`/`decoder` between
//!   `Qwen2.5-0.5B`'s and `Qwen3-0.6B`'s real `tokenizer.json`. No `<bos>`
//!   prepended (plain `ByteLevel` post-processor, not a
//!   `TemplateProcessing` one).
//!
//! KV cache and incremental decoding work exactly as for GPT-2/Gemma/
//! Qwen2: `forward` only processes the new tokens, starting at `start_pos`.

use crate::bpe::Bpe;
use crate::hw;
use crate::json;
use crate::ops::{apply_rope, causal_gqa_attention, matmul_wt, rmsnorm, silu};
use crate::safetensors::ModelWeights;
use std::fs;

pub struct Qwen3Config {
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
    q_norm_w: String,
    k_w: String,
    k_norm_w: String,
    v_w: String,
    o_w: String,
    ln2_w: String,
    gate_w: String,
    up_w: String,
    down_w: String,
}

pub struct Qwen3Model {
    pub cfg: Qwen3Config,
    tensors: ModelWeights,
    layers: Vec<Layer>,
    /// `lm_head.weight` when the checkpoint has its own, else
    /// `model.embed_tokens.weight` (see this module's doc comment).
    lm_head_name: String,
}

/// Accumulated K/V for one layer: each entry is one position,
/// (t_seen x kv_heads*head_dim) -- same shape as Qwen2's `LayerCache`.
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct KvCache {
    layers: Vec<LayerCache>,
}

fn join(dir: &str, file: &str) -> String {
    format!("{}/{}", dir.trim_end_matches('/'), file)
}

impl Qwen3Model {
    /// Loads model and tokenizer from a folder downloaded from Hugging
    /// Face (e.g. `Qwen/Qwen3-0.6B`, ungated). `max_ram_pct` caps how much
    /// of the available RAM the weights may use (see `hw.rs`); above that,
    /// the model is memory-mapped instead of read whole into memory (see
    /// `ModelWeights::load_dir`). `quantize` converts weight matrices to
    /// int8 after loading (see `ModelWeights::quantize`, issue #4).
    pub fn load(dir: &str, max_ram_pct: u8, quantize: bool) -> Result<(Qwen3Model, Bpe), String> {
        let config_path = join(dir, "config.json");
        let config_src = fs::read_to_string(&config_path).map_err(|e| format!("{config_path}: {e}"))?;
        let config = json::parse(&config_src)?;

        let get_usize = |key: &str| -> Result<usize, String> {
            config.get(key).and_then(json::Value::as_usize).ok_or_else(|| format!("config.json: campo '{key}' mancante o non numerico"))
        };
        let d = get_usize("hidden_size")?;
        let heads = get_usize("num_attention_heads")?;
        let kv_heads = get_usize("num_key_value_heads")?;
        // Not always hidden_size / num_attention_heads: an explicit
        // `head_dim` in config.json, when present, takes priority (same
        // reasoning as qwen2.rs/gemma.rs).
        let head_dim = match config.get("head_dim").and_then(json::Value::as_usize) {
            Some(hd) => hd,
            None => d / heads,
        };
        let layers_n = get_usize("num_hidden_layers")?;
        let ff = get_usize("intermediate_size")?;
        let vocab = get_usize("vocab_size")?;
        let ctx = get_usize("max_position_embeddings")?;
        let eps = config.get("rms_norm_eps").and_then(json::Value::as_f64).unwrap_or(1e-6) as f32;
        let rope_theta = config.get("rope_theta").and_then(json::Value::as_f64).unwrap_or(10000.0) as f32;
        let eos_token_id = config.get("eos_token_id").and_then(json::Value::as_usize).unwrap_or(151645) as u32;

        if heads % kv_heads != 0 {
            return Err(format!("config.json: num_attention_heads ({heads}) non multiplo di num_key_value_heads ({kv_heads})"));
        }

        let ram_budget = hw::ram_budget_bytes(max_ram_pct);
        let tensors = ModelWeights::load_dir(dir, ram_budget, quantize)?;

        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("model.layers.{l}.");
            layers.push(Layer {
                ln1_w: format!("{p}input_layernorm.weight"),
                q_w: format!("{p}self_attn.q_proj.weight"),
                q_norm_w: format!("{p}self_attn.q_norm.weight"),
                k_w: format!("{p}self_attn.k_proj.weight"),
                k_norm_w: format!("{p}self_attn.k_norm.weight"),
                v_w: format!("{p}self_attn.v_proj.weight"),
                o_w: format!("{p}self_attn.o_proj.weight"),
                ln2_w: format!("{p}post_attention_layernorm.weight"),
                gate_w: format!("{p}mlp.gate_proj.weight"),
                up_w: format!("{p}mlp.up_proj.weight"),
                down_w: format!("{p}mlp.down_proj.weight"),
            });
        }

        // A checkpoint with its own `lm_head.weight` uses it; a genuinely
        // tied one (no such tensor saved) falls back to the input
        // embedding (see this module's doc comment on tying).
        let lm_head_name =
            if tensors.get_f32_view("lm_head.weight").is_ok() { "lm_head.weight".to_string() } else { "model.embed_tokens.weight".to_string() };

        // Resolve every tensor name once here, so a missing/malformed
        // tensor fails loudly at load time (same reasoning as model.rs).
        for name in ["model.embed_tokens.weight", "model.norm.weight", lm_head_name.as_str()] {
            tensors.get_f32_view(name)?;
        }
        for layer in &layers {
            for name in [&layer.ln1_w, &layer.q_w, &layer.q_norm_w, &layer.k_w, &layer.k_norm_w, &layer.v_w, &layer.o_w, &layer.ln2_w, &layer.gate_w, &layer.up_w, &layer.down_w] {
                tensors.get_f32_view(name)?;
            }
        }

        let cfg = Qwen3Config { vocab, ctx, d, heads, kv_heads, head_dim, layers: layers_n, ff, eps, rope_theta, eos_token_id };
        let model = Qwen3Model { cfg, tensors, layers, lm_head_name };

        let bpe = Bpe::load_qwen2(&join(dir, "vocab.json"), &join(dir, "merges.txt"), &join(dir, "tokenizer.json"))?;
        Ok((model, bpe))
    }

    /// Resolves a weight tensor by name into a `&[f32]` view, zero-copy in
    /// the common case (see `ModelWeights::get_f32_view`). Panics if `name`
    /// doesn't exist, which `load` has already ruled out for every name
    /// `forward` ever passes here.
    fn tensor(&self, name: &str) -> std::borrow::Cow<'_, [f32]> {
        self.tensors.get_f32_view(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Creates an empty KV cache, one entry per layer, for a new sequence.
    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.cfg.layers).map(|_| LayerCache { k: Vec::new(), v: Vec::new() }).collect() }
    }

    /// Runs the forward pass only on the new tokens `new_toks`, which start
    /// at the absolute position `start_pos` in the sequence -- same
    /// contract as `Gpt2Model::forward`/`GemmaModel::forward`/
    /// `Qwen2Model::forward`, so `generate.rs` drives every model type
    /// identically.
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
        let mut x = vec![0f32; tn * d];
        for (i, &tok) in new_toks.iter().enumerate() {
            x[i * d..(i + 1) * d].copy_from_slice(&embed[tok * d..(tok + 1) * d]);
        }
        drop(embed);

        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            // Attention block (pre-norm + residual).
            let ln1_w = self.tensor(&layer.ln1_w);
            let h = rmsnorm(&x, tn, d, &ln1_w, self.cfg.eps, false);

            let q_w = self.tensor(&layer.q_w);
            let mut q = matmul_wt(&h, &q_w, tn, d, q_dim);
            drop(q_w);
            let k_w = self.tensor(&layer.k_w);
            let mut k_new = matmul_wt(&h, &k_w, tn, d, kv_dim);
            drop(k_w);
            let v_w = self.tensor(&layer.v_w);
            let v_new = matmul_wt(&h, &v_w, tn, d, kv_dim);
            drop(v_w);

            // QK-Norm: one head_dim-sized RMSNorm applied per head, before
            // RoPE (see this module's doc comment). `q`/`k_new` are laid
            // out position-major then head then dim, so treating them as
            // (tn*heads) / (tn*kv_heads) rows of `hd` applies it per head.
            let q_norm_w = self.tensor(&layer.q_norm_w);
            q = rmsnorm(&q, tn * heads, hd, &q_norm_w, self.cfg.eps, false);
            drop(q_norm_w);
            let k_norm_w = self.tensor(&layer.k_norm_w);
            k_new = rmsnorm(&k_new, tn * kv_heads, hd, &k_norm_w, self.cfg.eps, false);
            drop(k_norm_w);

            apply_rope(&mut q, tn, heads, hd, start_pos, self.cfg.rope_theta, None);
            apply_rope(&mut k_new, tn, kv_heads, hd, start_pos, self.cfg.rope_theta, None);
            lc.k.extend_from_slice(&k_new);
            lc.v.extend_from_slice(&v_new);

            let att = causal_gqa_attention(&q, &lc.k, &lc.v, tn, heads, kv_heads, hd, start_pos);
            let o_w = self.tensor(&layer.o_w);
            let proj = matmul_wt(&att, &o_w, tn, q_dim, d);
            for i in 0..tn * d {
                x[i] += proj[i];
            }

            // MLP block (pre-norm + residual): SwiGLU, silu(gate) * up.
            let ln2_w = self.tensor(&layer.ln2_w);
            let h = rmsnorm(&x, tn, d, &ln2_w, self.cfg.eps, false);
            let gate_w = self.tensor(&layer.gate_w);
            let mut gate = matmul_wt(&h, &gate_w, tn, d, ff);
            drop(gate_w);
            for e in gate.iter_mut() {
                *e = silu(*e);
            }
            let up_w = self.tensor(&layer.up_w);
            let up = matmul_wt(&h, &up_w, tn, d, ff);
            drop(up_w);
            let fuse: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g * u).collect();
            let down_w = self.tensor(&layer.down_w);
            let down = matmul_wt(&fuse, &down_w, tn, ff, d);
            for i in 0..tn * d {
                x[i] += down[i];
            }
        }

        let norm_w = self.tensor("model.norm.weight");
        let x = rmsnorm(&x, tn, d, &norm_w, self.cfg.eps, false);
        let last = &x[(tn - 1) * d..tn * d];
        let lm_head = self.tensor(&self.lm_head_name);
        (0..self.cfg.vocab).map(|tok| (0..d).map(|e| last[e] * lm_head[tok * d + e]).sum()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires `models/Qwen3-0.6B` (see `scripts/fetch_hf_model.py` --
    /// ungated, no token needed), not committed to the repo, so this test
    /// is skipped with a clear message when the folder isn't there, the
    /// same way `qwen2.rs`'s real-model test is.
    ///
    /// `max_ram_pct` is deliberately tiny -- see `qwen2.rs`'s equivalent
    /// helper for why (issue #43's BF16 caching, combined with several
    /// families' tests loading concurrently, can OOM a modest machine at
    /// a generous budget; this test doesn't need that cache's speed
    /// benefit for a short prompt).
    fn load_real_model() -> Option<(Qwen3Model, Bpe)> {
        match Qwen3Model::load("models/Qwen3-0.6B", 1, false) {
            Ok(pair) => Some(pair),
            Err(_) => {
                eprintln!("skipping: models/Qwen3-0.6B not present");
                None
            }
        }
    }

    /// Same property `model.rs`/`gemma.rs`/`qwen2.rs`'s equivalent tests
    /// check: running the forward pass token-by-token through the KV cache
    /// must give the same logits as a single forward pass over the whole
    /// sequence at once. For Qwen3 this also exercises QK-Norm and the
    /// resolved `lm_head.weight`/tied-embedding output head.
    #[test]
    fn incremental_forward_matches_single_pass_forward() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        assert!(toks.len() > 2, "need more than one token to test incremental forward");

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
}
