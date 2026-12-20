//! The model: GPT-2 (standard architecture: LayerNorm with bias, learned
//! positions, scaled causal multi-head attention, MLP with GELU), loaded
//! from a folder with `config.json` + `vocab.json` + `merges.txt` +
//! `model.safetensors` in the format published by Hugging Face for the
//! GPT-2 family (`gpt2`, `distilgpt2`, `gpt2-medium`, ...). Inference only:
//! no backward, no training.
//!
//! KV cache: `forward` only processes the new tokens passed to it
//! (`new_toks`), starting at the absolute position `start_pos`; the K/V
//! projections of tokens already seen stay in `KvCache` instead of being
//! recomputed. `start_pos` must stay below `n_positions` (GPT-2's learned
//! position table has that many rows): `generate.rs` enforces this by
//! sliding the cache — dropping the oldest tokens and rebasing positions to
//! 0 — once the window fills up.

use crate::bpe::Bpe;
use crate::hw;
use crate::json;
use crate::ops::{add_bias, gelu, layernorm, matmul, softmax};
use crate::safetensors::SafeTensors;
use std::fs;

pub struct Gpt2Config {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub heads: usize,
    pub layers: usize,
    pub ff: usize,
    pub eps: f32,
    pub eos_token_id: u32,
}

struct Layer {
    ln1_w: Vec<f32>,
    ln1_b: Vec<f32>,
    attn_w: Vec<f32>, // D x 3D
    attn_b: Vec<f32>, // 3D
    proj_w: Vec<f32>, // D x D
    proj_b: Vec<f32>, // D
    ln2_w: Vec<f32>,
    ln2_b: Vec<f32>,
    fc_w: Vec<f32>,  // D x FF
    fc_b: Vec<f32>,  // FF
    fc2_w: Vec<f32>, // FF x D
    fc2_b: Vec<f32>, // D
}

pub struct Gpt2Model {
    pub cfg: Gpt2Config,
    wte: Vec<f32>, // vocab x D
    wpe: Vec<f32>, // ctx x D
    layers: Vec<Layer>,
    ln_f_w: Vec<f32>,
    ln_f_b: Vec<f32>,
}

/// Accumulated K/V for one layer: each entry is one position, (t_seen x D).
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Cache of the K/V projections of all layers, for a single sequence being
/// generated. Created with `Gpt2Model::new_cache` and passed by `&mut` to
/// every call to `forward`.
pub struct KvCache {
    layers: Vec<LayerCache>,
}

fn join(dir: &str, file: &str) -> String {
    format!("{}/{}", dir.trim_end_matches('/'), file)
}

impl Gpt2Model {
    /// Loads model and tokenizer from a folder downloaded with
    /// `scripts/fetch_hf_model.py` (or a manual equivalent). `max_ram_pct`
    /// caps how much of the available RAM the weights may use (see `hw.rs`);
    /// above that, `model.safetensors` is memory-mapped instead of read
    /// whole into memory.
    pub fn load(dir: &str, max_ram_pct: u8) -> Result<(Gpt2Model, Bpe), String> {
        let config_path = join(dir, "config.json");
        let config_src = fs::read_to_string(&config_path).map_err(|e| format!("{config_path}: {e}"))?;
        let config = json::parse(&config_src)?;

        let get_usize = |key: &str| -> Result<usize, String> {
            config.get(key).and_then(json::Value::as_usize).ok_or_else(|| format!("config.json: campo '{key}' mancante o non numerico"))
        };
        let d = get_usize("n_embd")?;
        let heads = get_usize("n_head")?;
        let layers_n = get_usize("n_layer")?;
        let vocab = get_usize("vocab_size")?;
        let ctx = config
            .get("n_positions")
            .or_else(|| config.get("n_ctx"))
            .and_then(json::Value::as_usize)
            .ok_or("config.json: campo 'n_positions'/'n_ctx' mancante")?;
        let eps = config.get("layer_norm_epsilon").and_then(json::Value::as_f64).unwrap_or(1e-5) as f32;
        let eos_token_id = config.get("eos_token_id").and_then(json::Value::as_usize).unwrap_or(50256) as u32;

        let ram_budget = hw::ram_budget_bytes(max_ram_pct);
        let st = SafeTensors::load(&join(dir, "model.safetensors"), ram_budget)?;
        let wte = st.get_f32("transformer.wte.weight")?;
        let wpe = st.get_f32("transformer.wpe.weight")?;
        let ln_f_w = st.get_f32("transformer.ln_f.weight")?;
        let ln_f_b = st.get_f32("transformer.ln_f.bias")?;

        let mut layers = Vec::with_capacity(layers_n);
        let mut ff = 4 * d; // overwritten below based on the actual shape of the first layer
        for l in 0..layers_n {
            let p = format!("transformer.h.{l}.");
            let fc_w = st.get_f32(&format!("{p}mlp.c_fc.weight"))?;
            ff = fc_w.len() / d;
            layers.push(Layer {
                ln1_w: st.get_f32(&format!("{p}ln_1.weight"))?,
                ln1_b: st.get_f32(&format!("{p}ln_1.bias"))?,
                attn_w: st.get_f32(&format!("{p}attn.c_attn.weight"))?,
                attn_b: st.get_f32(&format!("{p}attn.c_attn.bias"))?,
                proj_w: st.get_f32(&format!("{p}attn.c_proj.weight"))?,
                proj_b: st.get_f32(&format!("{p}attn.c_proj.bias"))?,
                ln2_w: st.get_f32(&format!("{p}ln_2.weight"))?,
                ln2_b: st.get_f32(&format!("{p}ln_2.bias"))?,
                fc_w,
                fc_b: st.get_f32(&format!("{p}mlp.c_fc.bias"))?,
                fc2_w: st.get_f32(&format!("{p}mlp.c_proj.weight"))?,
                fc2_b: st.get_f32(&format!("{p}mlp.c_proj.bias"))?,
            });
        }

        let cfg = Gpt2Config { vocab, ctx, d, heads, layers: layers_n, ff, eps, eos_token_id };
        let model = Gpt2Model { cfg, wte, wpe, layers, ln_f_w, ln_f_b };

        let bpe = Bpe::load(&join(dir, "vocab.json"), &join(dir, "merges.txt"))?;
        Ok((model, bpe))
    }

    /// Creates an empty KV cache, one entry per layer, for a new sequence.
    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.cfg.layers).map(|_| LayerCache { k: Vec::new(), v: Vec::new() }).collect() }
    }

    /// Runs the forward pass only on the new tokens `new_toks`, which start
    /// at the absolute position `start_pos` in the sequence (0 for the full
    /// prompt, then the current length for each generated token). Updates
    /// `cache` with the K/V of the new tokens and returns the logits of the
    /// last of the passed tokens.
    pub fn forward(&self, new_toks: &[usize], start_pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let tn = new_toks.len();
        let d = self.cfg.d;
        let heads = self.cfg.heads;
        let hd = d / heads;
        let ff = self.cfg.ff;

        let mut x = vec![0f32; tn * d];
        for (i, &tok) in new_toks.iter().enumerate() {
            let pos = start_pos + i;
            for k in 0..d {
                x[i * d + k] = self.wte[tok * d + k] + self.wpe[pos * d + k];
            }
        }

        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            // Attention block (pre-norm + residual).
            let h = layernorm(&x, tn, d, &layer.ln1_w, &layer.ln1_b, self.cfg.eps);
            let mut qkv = matmul(&h, &layer.attn_w, tn, d, 3 * d);
            add_bias(&mut qkv, &layer.attn_b, tn, 3 * d);
            let mut q = vec![0f32; tn * d];
            for i in 0..tn {
                q[i * d..(i + 1) * d].copy_from_slice(&qkv[i * 3 * d..i * 3 * d + d]);
                lc.k.extend_from_slice(&qkv[i * 3 * d + d..i * 3 * d + 2 * d]);
                lc.v.extend_from_slice(&qkv[i * 3 * d + 2 * d..i * 3 * d + 3 * d]);
            }

            // Causal attention: every new query sees all cached K/V up to
            // its own absolute position (tokens already seen included).
            let mut att = vec![0f32; tn * d];
            let scale = 1.0 / (hd as f32).sqrt();
            for head in 0..heads {
                let o = head * hd;
                for i in 0..tn {
                    let pos = start_pos + i;
                    let mut sc: Vec<f32> = (0..=pos)
                        .map(|j| (0..hd).map(|e| q[i * d + o + e] * lc.k[j * d + o + e]).sum::<f32>() * scale)
                        .collect();
                    softmax(&mut sc);
                    for (j, w) in sc.iter().enumerate() {
                        for e in 0..hd {
                            att[i * d + o + e] += w * lc.v[j * d + o + e];
                        }
                    }
                }
            }
            let mut proj = matmul(&att, &layer.proj_w, tn, d, d);
            add_bias(&mut proj, &layer.proj_b, tn, d);
            for i in 0..tn * d {
                x[i] += proj[i];
            }

            // MLP block (pre-norm + residual).
            let h = layernorm(&x, tn, d, &layer.ln2_w, &layer.ln2_b, self.cfg.eps);
            let mut u = matmul(&h, &layer.fc_w, tn, d, ff);
            add_bias(&mut u, &layer.fc_b, tn, ff);
            for e in u.iter_mut() {
                *e = gelu(*e);
            }
            let mut m = matmul(&u, &layer.fc2_w, tn, ff, d);
            add_bias(&mut m, &layer.fc2_b, tn, d);
            for i in 0..tn * d {
                x[i] += m[i];
            }
        }

        let x = layernorm(&x, tn, d, &self.ln_f_w, &self.ln_f_b, self.cfg.eps);
        let last = &x[(tn - 1) * d..tn * d];
        // Output head = transposed embedding (weight tying), as in GPT-2.
        (0..self.cfg.vocab).map(|tok| (0..d).map(|e| last[e] * self.wte[tok * d + e]).sum()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires `models/distilgpt2` (see `scripts/fetch_hf_model.py`): checks
    /// that running the forward pass token-by-token through the KV cache
    /// gives the same logits as a single forward pass over the whole
    /// sequence at once -- the property `generate.rs`'s sliding-window shift
    /// relies on when it rebuilds the cache for a retained window.
    #[test]
    fn incremental_forward_matches_single_pass_forward() {
        let (model, bpe) = Gpt2Model::load("models/distilgpt2", 100).unwrap();
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        assert!(toks.len() > 1, "need more than one token to test incremental forward");

        let mut cache_full = model.new_cache();
        let logits_full = model.forward(&toks, 0, &mut cache_full);

        let mut cache_inc = model.new_cache();
        let mut logits_inc = model.forward(&toks[..1], 0, &mut cache_inc);
        for i in 1..toks.len() {
            logits_inc = model.forward(&toks[i..i + 1], i, &mut cache_inc);
        }

        assert_eq!(logits_full.len(), logits_inc.len());
        for (a, b) in logits_full.iter().zip(logits_inc.iter()) {
            assert!((a - b).abs() < 1e-3, "logits diverge: {a} vs {b}");
        }
    }
}
