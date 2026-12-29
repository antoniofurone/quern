//! Llama 3.2 (decoder-only: RoPE with the "llama3" frequency rescaling +
//! plain RMSNorm + GQA + SwiGLU), loaded from a folder with `config.json`
//! + `tokenizer.json` + `model.safetensors`, e.g. `meta-llama/
//! Llama-3.2-1B` (gated on Hugging Face: the user must accept the license
//!   and provide a token -- see `scripts/fetch_hf_model.py`). See issue #36.
//!
//! Verified against Hugging Face transformers' own `modeling_llama.py`/
//! `modeling_rope_utils.py` and against the real tensor names/shapes and
//! `tokenizer.json` in `Llama-3.2-1B`'s checkpoint, not from memory alone.
//!
//! Architecture, differences from Qwen2 (`qwen2.rs`), which this is
//! otherwise closest to:
//! - No bias anywhere (`attention_bias: false`, `mlp_bias: false` in the
//!   real config, confirmed by the checkpoint's tensor names too: no
//!   `*.bias` tensor exists at all) -- unlike Qwen2's q/k/v bias, Llama 3
//!   is bare `matmul_wt` everywhere, like Gemma 1.
//! - RoPE frequency rescaling (`ops::RopeScaling`, built from `config.
//!   json`'s `rope_scaling` object): lets a model pretrained on a short
//!   context (`original_max_position_embeddings`, 8192 for Llama-3.2-1B)
//!   extrapolate to the much longer one it's actually configured for
//!   (`max_position_embeddings`, 131072 here -- a 16x/`factor`=32x
//!   relationship, not 1:1). Everything else about RoPE (rotate-half,
//!   `position * freq`) is unchanged -- see `RopeScaling`'s own doc
//!   comment for the formula. Absent from Gemma 1/Qwen2 (verified: neither
//!   real config.json has a `rope_scaling` field at all).
//! - Weight tying (`tie_word_embeddings: true` for the 1B/3B sizes, unlike
//!   most other Llama 3 sizes) -- same transposed-embedding output head as
//!   GPT-2/Gemma/Qwen2, confirmed by the checkpoint having no separate
//!   `lm_head.weight` tensor.
//! - Tokenizer: same byte-level BPE scheme as GPT-2/Qwen2 (`bpe.rs`), but
//!   with its own pre-tokenizer regex (`Bpe::load_llama3`/
//!   `pretokenize_llama3`) and, critically, published embedded in
//!   `tokenizer.json` instead of separate `vocab.json`/`merges.txt` files
//!   (confirmed absent: both 404 on download). `<|begin_of_text|>` is
//!   always prepended (verified: a `TemplateProcessing` post-processor,
//!   like Gemma's `<bos>` handling), unlike Qwen2's plain `ByteLevel`.
//! - SwiGLU MLP, causal GQA attention: identical formulas to Qwen2's,
//!   reused as-is (`ops::silu`, `ops::causal_gqa_attention`) -- verified
//!   `LlamaMLP.forward` is the same `down_proj(silu(gate_proj(x)) *
//!   up_proj(x))`, and `LlamaAttention` the same `softmax(QK^T /
//!   sqrt(head_dim))`, not assumed purely by family resemblance.
//! - No embedding scaling, same as Qwen2 (unlike Gemma's `sqrt(hidden_size)`).
//!
//! KV cache and sliding-window handling (see `generate.rs`) work exactly
//! as for the other three families: `forward` only processes the new
//! tokens, starting at `start_pos`.

use crate::text::bpe::Bpe;
use crate::gpu;
use crate::hw;
use crate::json;
use crate::ops::{add_in_place, silu, Llama3RopeScaling, RopeScaling};
use crate::weights::safetensors::{ModelWeights, TensorView};
use std::fs;

pub struct LlamaConfig {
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
    pub rope_scaling: Option<RopeScaling>,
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

pub struct LlamaModel {
    pub cfg: LlamaConfig,
    tensors: ModelWeights,
    layers: Vec<Layer>,
    /// GPU/CPU matmul dispatch (issue #85, mirroring Qwen3's #77 wiring) --
    /// see `gpu::Matmul`'s own doc comment. Every weight-matrix matmul in
    /// `forward` goes through this instead of calling `ops::matmul_wt`
    /// directly.
    matmul: gpu::Matmul,
}

/// Accumulated K/V for one layer: each entry is one position,
/// (t_seen x kv_heads*head_dim) -- same shape as Gemma's/Qwen2's
/// `LayerCache`. `gpu_cache` is `k`/`v`'s device-resident mirror (issue
/// #153, see `gpu::GpuKvCache`'s own doc comment) -- lazily populated by
/// `gpu::Matmul::causal_gqa_attention`, never constructed directly here.
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    gpu_cache: Option<gpu::GpuKvCache>,
}

/// A plain deep copy of `k`/`v`, same as the derived `Clone` this
/// replaces -- `gpu_cache` is deliberately *not* cloned (device memory
/// can't be cheaply deep-copied, and there is no need to: resetting it to
/// `None` just means the next `causal_gqa_attention` call resyncs it
/// fresh from `k`/`v`, the same path a GPU error already takes).
impl Clone for LayerCache {
    fn clone(&self) -> Self {
        Self { k: self.k.clone(), v: self.v.clone(), gpu_cache: None }
    }
}

/// `Clone` is a plain deep copy of every layer's `Vec<f32>` (the GPU-backed
/// `matmul` lives on `LlamaModel`, not here -- see the module docs): used
/// by the server's prefix cache (issue #21) to hand each request its own
/// independent copy of a reused cache instead of sharing one mutably
/// across requests.
#[derive(Clone)]
pub struct KvCache {
    layers: Vec<LayerCache>,
}

fn join(dir: &str, file: &str) -> String {
    format!("{}/{}", dir.trim_end_matches('/'), file)
}

impl LlamaModel {
    /// Loads model and tokenizer from a folder downloaded from Hugging
    /// Face (e.g. `meta-llama/Llama-3.2-1B`, gated: needs an accepted
    /// license + token, see `scripts/fetch_hf_model.py`). `max_ram_pct`
    /// caps how much of the available RAM the weights may use (see
    /// `hw.rs`); above that, the model is memory-mapped instead of read
    /// whole into memory (see `ModelWeights::load_dir`). `quantize`
    /// converts weight matrices to int8 after loading (see
    /// `ModelWeights::quantize`, issue #4). `use_gpu`/`max_vram_pct`
    /// request GPU offload for every matmul in `forward` (issue #85) --
    /// same contract as `Qwen3Model::load`'s: `gpu::Matmul::new` itself
    /// falls back to the CPU when the `gpu` feature isn't built in, no
    /// CUDA device is available, or GPU init fails, in which case
    /// `max_vram_pct` is simply unused.
    pub fn load(dir: &str, max_ram_pct: u8, quantize: bool, use_gpu: bool, max_vram_pct: u8) -> Result<(LlamaModel, Bpe), String> {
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
        // reasoning as Qwen2's loader -- see this module's doc comment).
        let head_dim = match config.get("head_dim").and_then(json::Value::as_usize) {
            Some(hd) => hd,
            None => d / heads,
        };
        let layers_n = get_usize("num_hidden_layers")?;
        let ff = get_usize("intermediate_size")?;
        let vocab = get_usize("vocab_size")?;
        let ctx = get_usize("max_position_embeddings")?;
        let eps = config.get("rms_norm_eps").and_then(json::Value::as_f64).unwrap_or(1e-5) as f32;
        let rope_theta = config.get("rope_theta").and_then(json::Value::as_f64).unwrap_or(10000.0) as f32;
        let eos_token_id = config.get("eos_token_id").and_then(json::Value::as_usize).unwrap_or(128001) as u32;

        // `rope_scaling` is absent entirely for models that don't need the
        // "llama3" frequency rescaling (see `RopeScaling`'s doc comment) --
        // `None` here means `apply_rope` behaves exactly like plain RoPE,
        // same as Gemma/Qwen2's calls.
        let rope_scaling = match config.get("rope_scaling") {
            Some(rs) => {
                let get_f32 = |key: &str| -> Result<f32, String> {
                    rs.get(key).and_then(json::Value::as_f64).map(|v| v as f32).ok_or_else(|| format!("config.json: rope_scaling.'{key}' mancante o non numerico"))
                };
                Some(RopeScaling::Llama3(Llama3RopeScaling {
                    factor: get_f32("factor")?,
                    low_freq_factor: get_f32("low_freq_factor")?,
                    high_freq_factor: get_f32("high_freq_factor")?,
                    original_max_position_embeddings: get_f32("original_max_position_embeddings")?,
                }))
            }
            None => None,
        };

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

        let cfg = LlamaConfig { vocab, ctx, d, heads, kv_heads, head_dim, layers: layers_n, ff, eps, rope_theta, rope_scaling, eos_token_id };
        let model = LlamaModel { cfg, tensors, layers, matmul: gpu::Matmul::new(use_gpu, max_vram_pct) };

        let bpe = Bpe::load_llama3(&join(dir, "tokenizer.json"))?;
        Ok((model, bpe))
    }

    /// Resolves a weight tensor by name into a `&[f32]` view, zero-copy in
    /// the common case (see `ModelWeights::get_f32_view`). Panics if `name`
    /// doesn't exist, which `load` has already ruled out for every name
    /// `forward` ever passes here.
    fn tensor(&self, name: &str) -> TensorView<'_> {
        self.tensors.get_f32_view(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Resolves just one `row_len`-wide row of a weight tensor (issue
    /// #112, mirroring `Qwen3Model::tensor_row`) -- same panic contract
    /// as [`LlamaModel::tensor`]. Used for the embedding lookup below
    /// instead of [`LlamaModel::tensor`] (`get_f32_view`, the whole
    /// tensor) because under `--quantize`, dequantizing the *whole*
    /// embedding table on every call just to read one row out of it
    /// measured ~437ms/token on real hardware (RunPod, 2026-12-27,
    /// issue #118's own diagnostic session, on `qwen3.rs`'s equivalent
    /// call before `ModelWeights::get_f32_row` itself was fixed to stop
    /// doing that) -- dwarfing every other per-token cost combined.
    /// `qwen2.rs`/`llama.rs` never had this method at all before this
    /// issue, always using the whole-tensor path for the embedding
    /// lookup; fixing `get_f32_row` alone doesn't help them without
    /// also routing through it here.
    fn tensor_row(&self, name: &str, row: usize, row_len: usize) -> TensorView<'_> {
        self.tensors.get_f32_row(name, row, row_len).unwrap_or_else(|e| panic!("riga {row} di '{name}' risolta a load() ma non a forward(): {e}"))
    }

    /// `name`'s raw BF16 bit pattern, or `None` if it's F32 on disk (see
    /// `gpu::Matmul::matmul_wt_cached_bf16_or_f32`'s own doc) -- same
    /// panic contract as [`LlamaModel::tensor`] for the "name genuinely
    /// missing" case (ruled out by `load`), but a missing BF16 encoding is
    /// a legitimate, expected outcome here, not a bug.
    fn tensor_bf16_bits(&self, name: &str) -> Option<std::borrow::Cow<'_, [u16]>> {
        self.tensors.get_bf16_bits(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// `name`'s raw int8 data and per-row scales, or `None` if this
    /// model wasn't loaded with `--quantize` (issue #118, see
    /// `gpu::Matmul::matmul_wt_cached_bf16_or_f32`'s own doc) -- same
    /// panic contract as [`LlamaModel::tensor`] for the "name genuinely
    /// missing" case (ruled out by `load`).
    fn tensor_int8_quantized(&self, name: &str) -> Option<(&[i8], &[f32])> {
        self.tensors.get_int8_quantized(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Creates an empty KV cache, one entry per layer, for a new sequence.
    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.cfg.layers).map(|_| LayerCache { k: Vec::new(), v: Vec::new(), gpu_cache: None }).collect() }
    }

    /// Runs the forward pass only on the new tokens `new_toks`, which start
    /// at the absolute position `start_pos` in the sequence -- same
    /// contract as `Gpt2Model::forward`/`GemmaModel::forward`/
    /// `Qwen2Model::forward`, so `generate.rs` drives all four model types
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
        let scaling = self.cfg.rope_scaling.as_ref();

        let mut x = vec![0f32; tn * d];
        for (i, &tok) in new_toks.iter().enumerate() {
            let row = self.tensor_row("model.embed_tokens.weight", tok, d);
            x[i * d..(i + 1) * d].copy_from_slice(&row);
        }

        for (layer, lc) in self.layers.iter().zip(cache.layers.iter_mut()) {
            // Attention block (pre-norm + residual), no bias anywhere.
            let ln1_w = self.tensor(&layer.ln1_w);
            let h = self.matmul.rmsnorm(&x, tn, d, &ln1_w, self.cfg.eps, false);

            let mut q = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.q_w, &|| self.tensor_int8_quantized(&layer.q_w), &|| self.tensor_bf16_bits(&layer.q_w), &|| self.tensor(&layer.q_w), tn, d, q_dim);
            let mut k_new = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.k_w, &|| self.tensor_int8_quantized(&layer.k_w), &|| self.tensor_bf16_bits(&layer.k_w), &|| self.tensor(&layer.k_w), tn, d, kv_dim);
            let v_new = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.v_w, &|| self.tensor_int8_quantized(&layer.v_w), &|| self.tensor_bf16_bits(&layer.v_w), &|| self.tensor(&layer.v_w), tn, d, kv_dim);

            self.matmul.apply_rope(&mut q, tn, heads, hd, start_pos, self.cfg.rope_theta, scaling);
            self.matmul.apply_rope(&mut k_new, tn, kv_heads, hd, start_pos, self.cfg.rope_theta, scaling);
            lc.k.extend_from_slice(&k_new);
            lc.v.extend_from_slice(&v_new);

            let att = self.matmul.causal_gqa_attention(&q, &lc.k, &lc.v, &mut lc.gpu_cache, tn, heads, kv_heads, hd, start_pos, None, None);
            let proj = self.matmul.matmul_wt_cached_bf16_or_f32(&att, &layer.o_w, &|| self.tensor_int8_quantized(&layer.o_w), &|| self.tensor_bf16_bits(&layer.o_w), &|| self.tensor(&layer.o_w), tn, q_dim, d);
            add_in_place(&mut x, &proj);

            // MLP block (pre-norm + residual): SwiGLU, silu(gate) * up.
            let ln2_w = self.tensor(&layer.ln2_w);
            let h = self.matmul.rmsnorm(&x, tn, d, &ln2_w, self.cfg.eps, false);
            let mut gate = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.gate_w, &|| self.tensor_int8_quantized(&layer.gate_w), &|| self.tensor_bf16_bits(&layer.gate_w), &|| self.tensor(&layer.gate_w), tn, d, ff);
            for e in gate.iter_mut() {
                *e = silu(*e);
            }
            let up = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.up_w, &|| self.tensor_int8_quantized(&layer.up_w), &|| self.tensor_bf16_bits(&layer.up_w), &|| self.tensor(&layer.up_w), tn, d, ff);
            let fuse: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g * u).collect();
            let down = self.matmul.matmul_wt_cached_bf16_or_f32(&fuse, &layer.down_w, &|| self.tensor_int8_quantized(&layer.down_w), &|| self.tensor_bf16_bits(&layer.down_w), &|| self.tensor(&layer.down_w), tn, ff, d);
            add_in_place(&mut x, &down);
        }

        let norm_w = self.tensor("model.norm.weight");
        let x = self.matmul.rmsnorm(&x, tn, d, &norm_w, self.cfg.eps, false);
        let last = &x[(tn - 1) * d..tn * d];
        // Output head = transposed embedding (weight tying), routed
        // through the same GPU-capable matmul as every other weight in
        // this forward pass instead of a CPU-only loop (issue #125) --
        // same tensor Qwen3's own tied-embedding fallback uses this way
        // (`qwen3.rs`'s `lm_head_name`). Unlike the input embedding
        // lookup above (`tensor_row`/`get_f32_row`, which bypasses both
        // weight caches entirely), this is the first call site that ever
        // asks either cache to hold the whole embedding table.
        self.matmul.matmul_wt_cached_bf16_or_f32(
            last,
            "model.embed_tokens.weight",
            &|| self.tensor_int8_quantized("model.embed_tokens.weight"),
            &|| self.tensor_bf16_bits("model.embed_tokens.weight"),
            &|| self.tensor("model.embed_tokens.weight"),
            1,
            d,
            self.cfg.vocab,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires `models/Llama-3.2-1B` (gated on Hugging Face, not
    /// committed to the repo -- see the README's model-download section):
    /// this test is skipped with a clear message when the folder isn't
    /// there, the same way `gemma.rs`'s/`qwen2.rs`'s real-model tests are.
    ///
    /// `max_ram_pct` is deliberately tiny -- see `gemma.rs`'s equivalent
    /// helper for why (issue #43's BF16 caching, combined with several
    /// families' tests loading concurrently, can OOM a modest machine at
    /// a generous budget; this test doesn't need that cache's speed
    /// benefit for a five-token prompt).
    fn load_real_model() -> Option<(LlamaModel, Bpe)> {
        match LlamaModel::load("models/Llama-3.2-1B", 1, false, false, gpu::DEFAULT_MAX_VRAM_PCT) {
            Ok(pair) => Some(pair),
            Err(_) => {
                eprintln!("skipping: models/Llama-3.2-1B not present (gated model, needs a Hugging Face token)");
                None
            }
        }
    }

    /// Same property `model.rs`/`gemma.rs`/`qwen2.rs`'s equivalent tests
    /// check: running the forward pass token-by-token through the KV cache
    /// must give the same logits as a single forward pass over the whole
    /// sequence at once. For Llama 3 this also exercises the "llama3" RoPE
    /// frequency rescaling at non-zero `start_pos` (plain RoPE's position-
    /// zero no-op doesn't exercise the scaling math at all).
    ///
    /// `#[ignore]`d by default -- see `model.rs`'s equivalent test's own
    /// comment and README's "Testing" section.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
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

    /// Numeric-parity check against a real reference implementation
    /// (issue #159) -- the property the test above doesn't cover: it
    /// checks internal coherence (incremental matches single-pass) but
    /// never compares against a real model's own logits, so it
    /// wouldn't catch a systematic bug (e.g. a wrong "llama3" RoPE
    /// rescaling) that still produces coherent-looking, wrong output.
    ///
    /// Reference values are the top-8 next-token logits the real
    /// Hugging Face `transformers` library computes over
    /// `models/Llama-3.2-1B`, fed the exact token ids `bpe.encode`
    /// below produces for "The quick brown fox" -- including the
    /// leading `<|begin_of_text|>` this family's tokenizer prepends
    /// (see `scripts/reference_logits.py`; not derived from this
    /// crate's own implementation). `1e-2` tolerance matches the test
    /// above; actual drift measured when these values were generated
    /// was under `0.001` for every entry.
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
            &[(35308, 22.8977), (27096, 20.7808), (198, 18.4916), (7940, 18.4053), (11, 17.9615), (503, 17.4289), (30102, 17.0653), (374, 16.8804)];
        let argmax = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert_eq!(argmax, reference[0].0, "argmax token id differs from the real reference implementation's");
        for &(id, expected) in reference {
            assert!((logits[id] - expected).abs() < 1e-2, "token {id}: quern={} reference={expected}", logits[id]);
        }
    }
}
