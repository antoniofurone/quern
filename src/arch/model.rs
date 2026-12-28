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
//!
//! Weights aren't decoded up front into owned `Vec<f32>` fields: `Gpt2Model`
//! keeps the `ModelWeights` (and, when the model is bigger than the RAM
//! budget, its memory-mapped file(s)) alive, and `Layer` only stores tensor
//! *names*. `forward` resolves each weight into a `&[f32]` view right
//! before using it (`ModelWeights::get_f32_view`, zero-copy in the common
//! case). This is what lets a model bigger than RAM run at all: the OS
//! pages in only the bytes a forward pass actually touches, and can evict
//! them under memory pressure, instead of this process holding every
//! tensor resident as a separate decoded copy forever. `forward` stays
//! `&self` (no interior mutability) precisely so one loaded model can be
//! shared, lock-free, across concurrent requests once there's a server
//! (#6) — each request only needs its own `KvCache`.

use crate::text::bpe::Bpe;
use crate::hw;
use crate::json;
use crate::ops::{add_bias, add_in_place, gelu, layernorm, matmul, softmax};
use crate::weights::safetensors::{ModelWeights, TensorView};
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

/// Holds tensor *names*, not decoded data: weights are resolved against
/// `Gpt2Model::tensors` on demand inside `forward` (see `Gpt2Model::tensor`),
/// not materialized up front. See the module docs on why.
struct Layer {
    ln1_w: String,
    ln1_b: String,
    attn_w: String, // D x 3D
    attn_b: String, // 3D
    proj_w: String, // D x D
    proj_b: String, // D
    ln2_w: String,
    ln2_b: String,
    fc_w: String,  // D x FF
    fc_b: String,  // FF
    fc2_w: String, // FF x D
    fc2_b: String, // D
}

pub struct Gpt2Model {
    pub cfg: Gpt2Config,
    tensors: ModelWeights,
    layers: Vec<Layer>,
}

/// Accumulated K/V for one layer: each entry is one position, (t_seen x D).
#[derive(Clone)]
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Cache of the K/V projections of all layers, for a single sequence being
/// generated. Created with `Gpt2Model::new_cache` and passed by `&mut` to
/// every call to `forward`. `Clone` is a plain deep copy of every layer's
/// `Vec<f32>` (no GPU-resident state to duplicate -- see the module docs):
/// used by the server's prefix cache (issue #21) to hand each request its
/// own independent copy of a reused cache instead of sharing one mutably
/// across requests.
#[derive(Clone)]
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
    /// whole into memory. `quantize` converts weight matrices to int8 after
    /// loading (see `safetensors::ModelWeights::quantize`, issue #4).
    pub fn load(dir: &str, max_ram_pct: u8, quantize: bool) -> Result<(Gpt2Model, Bpe), String> {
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
        let tensors = ModelWeights::load_dir(dir, ram_budget, quantize)?;

        let mut layers = Vec::with_capacity(layers_n);
        let mut ff = 4 * d; // overwritten below based on the actual shape of the first layer
        for l in 0..layers_n {
            let p = format!("transformer.h.{l}.");
            let fc_w = format!("{p}mlp.c_fc.weight");
            ff = tensors.get_f32_view(&fc_w)?.len() / d;
            layers.push(Layer {
                ln1_w: format!("{p}ln_1.weight"),
                ln1_b: format!("{p}ln_1.bias"),
                attn_w: format!("{p}attn.c_attn.weight"),
                attn_b: format!("{p}attn.c_attn.bias"),
                proj_w: format!("{p}attn.c_proj.weight"),
                proj_b: format!("{p}attn.c_proj.bias"),
                ln2_w: format!("{p}ln_2.weight"),
                ln2_b: format!("{p}ln_2.bias"),
                fc_w,
                fc_b: format!("{p}mlp.c_fc.bias"),
                fc2_w: format!("{p}mlp.c_proj.weight"),
                fc2_b: format!("{p}mlp.c_proj.bias"),
            });
        }
        if tensors.ram_cache_stats().is_some() {
            // GPT-2 has no GQA and a combined `c_attn.weight` instead of
            // separate q/k/v matrices -- `q_dim = kv_dim = d` still gives
            // the right total element count (see `attn_layer_f32_bytes`'s
            // doc comment).
            let working_set = layers_n as u64 * (hw::attn_layer_f32_bytes(d, d, d) + hw::mlp_layer_f32_bytes(d, ff));
            hw::warn_if_ram_budget_thrashes(ram_budget, working_set);
        }

        // Resolve every tensor name once here, so a missing/malformed
        // tensor fails loudly at load time -- not deep inside the first
        // `forward` call, possibly only once a request reaches a layer or
        // weight a quick smoke test never touched.
        for name in ["transformer.wte.weight", "transformer.wpe.weight", "transformer.ln_f.weight", "transformer.ln_f.bias"] {
            tensors.get_f32_view(name)?;
        }
        for layer in &layers {
            for name in [
                &layer.ln1_w, &layer.ln1_b, &layer.attn_w, &layer.attn_b, &layer.proj_w, &layer.proj_b, &layer.ln2_w, &layer.ln2_b, &layer.fc_w,
                &layer.fc_b, &layer.fc2_w, &layer.fc2_b,
            ] {
                tensors.get_f32_view(name)?;
            }
        }

        let cfg = Gpt2Config { vocab, ctx, d, heads, layers: layers_n, ff, eps, eos_token_id };
        let model = Gpt2Model { cfg, tensors, layers };

        let bpe = Bpe::load(&join(dir, "vocab.json"), &join(dir, "merges.txt"))?;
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

        let wte = self.tensor("transformer.wte.weight");
        let wpe = self.tensor("transformer.wpe.weight");
        let mut x = vec![0f32; tn * d];
        for (i, &tok) in new_toks.iter().enumerate() {
            let pos = start_pos + i;
            for k in 0..d {
                x[i * d + k] = wte[tok * d + k] + wpe[pos * d + k];
            }
        }
        drop(wpe);

        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            // Attention block (pre-norm + residual).
            let ln1_w = self.tensor(&layer.ln1_w);
            let ln1_b = self.tensor(&layer.ln1_b);
            let h = layernorm(&x, tn, d, &ln1_w, &ln1_b, self.cfg.eps);
            let attn_w = self.tensor(&layer.attn_w);
            let attn_b = self.tensor(&layer.attn_b);
            let mut qkv = matmul(&h, &attn_w, tn, d, 3 * d);
            add_bias(&mut qkv, &attn_b, tn, 3 * d);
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
            let proj_w = self.tensor(&layer.proj_w);
            let proj_b = self.tensor(&layer.proj_b);
            let mut proj = matmul(&att, &proj_w, tn, d, d);
            add_bias(&mut proj, &proj_b, tn, d);
            add_in_place(&mut x, &proj);

            // MLP block (pre-norm + residual).
            let ln2_w = self.tensor(&layer.ln2_w);
            let ln2_b = self.tensor(&layer.ln2_b);
            let h = layernorm(&x, tn, d, &ln2_w, &ln2_b, self.cfg.eps);
            let fc_w = self.tensor(&layer.fc_w);
            let fc_b = self.tensor(&layer.fc_b);
            let mut u = matmul(&h, &fc_w, tn, d, ff);
            add_bias(&mut u, &fc_b, tn, ff);
            for e in u.iter_mut() {
                *e = gelu(*e);
            }
            let fc2_w = self.tensor(&layer.fc2_w);
            let fc2_b = self.tensor(&layer.fc2_b);
            let mut m = matmul(&u, &fc2_w, tn, ff, d);
            add_bias(&mut m, &fc2_b, tn, d);
            add_in_place(&mut x, &m);
        }

        let ln_f_w = self.tensor("transformer.ln_f.weight");
        let ln_f_b = self.tensor("transformer.ln_f.bias");
        let x = layernorm(&x, tn, d, &ln_f_w, &ln_f_b, self.cfg.eps);
        let last = &x[(tn - 1) * d..tn * d];
        // Output head = transposed embedding (weight tying), as in GPT-2.
        (0..self.cfg.vocab).map(|tok| (0..d).map(|e| last[e] * wte[tok * d + e]).sum()).collect()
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
    ///
    /// `#[ignore]`d by default along with every other family's equivalent
    /// test (see README's "Testing" section): real-model tests loading
    /// full weights are the slow, heavy part of the suite, and `cargo
    /// test`'s default parallelism means several load at once, competing
    /// for RAM/CPU on a single dev machine -- run explicitly via `cargo
    /// test -- --ignored --test-threads=1` instead.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn incremental_forward_matches_single_pass_forward() {
        let (model, bpe) = Gpt2Model::load("models/distilgpt2", 100, false).unwrap();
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

    /// Numeric-parity check against a real reference implementation
    /// (issue #159) -- the property the test above doesn't cover: it
    /// checks internal coherence (incremental matches single-pass) but
    /// never compares against a real model's own logits, so it
    /// wouldn't catch a systematic bug (e.g. a dropped bias term or a
    /// wrong weight-tying for the output head) that still produces
    /// coherent-looking, wrong output.
    ///
    /// Reference values are the top-8 next-token logits the real
    /// Hugging Face `transformers` library computes over
    /// `models/distilgpt2`, fed the exact token ids `bpe.encode` below
    /// produces for "The quick brown fox" (see
    /// `scripts/reference_logits.py`; not derived from this crate's
    /// own implementation). `1e-2` tolerance is looser than the test
    /// above's `1e-3` on purpose, to match every other family's
    /// equivalent test; actual drift measured when these values were
    /// generated was `0.0` for every entry.
    ///
    /// `#[ignore]`d for the same reason as the test above.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn logits_match_real_transformers_reference() {
        let (model, bpe) = Gpt2Model::load("models/distilgpt2", 100, false).unwrap();
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let mut cache = model.new_cache();
        let logits = model.forward(&toks, 0, &mut cache);

        let reference: &[(usize, f32)] =
            &[(274, -53.0853), (318, -54.5185), (11, -55.2289), (13, -55.3373), (290, -55.5740), (468, -55.5938), (326, -55.7527), (373, -55.8100)];
        let argmax = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert_eq!(argmax, reference[0].0, "argmax token id differs from the real reference implementation's");
        for &(id, expected) in reference {
            assert!((logits[id] - expected).abs() < 1e-2, "token {id}: quern={} reference={expected}", logits[id]);
        }
    }
}
