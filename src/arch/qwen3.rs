//! Qwen3 (decoder-only: RoPE + plain RMSNorm + GQA + SwiGLU + QK-Norm),
//! loaded from a folder with `config.json` + `vocab.json` + `merges.txt` +
//! `model.safetensors`, e.g. `Qwen/Qwen3-0.6B` (ungated, no token needed).
//! Covers both the dense checkpoints (0.6B/1.7B/4B/8B/14B/32B, see issue
//! #50) and the MoE ones (`Qwen3-30B-A3B`/`Qwen3-235B-A22B`, see issue
//! #65) -- same file, same attention/RoPE/QK-Norm code, only the FFN
//! block differs per layer (see "MoE" below).
//!
//! ## MoE (issue #65)
//!
//! `Qwen3-30B-A3B`/`Qwen3-235B-A22B` ship `num_experts`/
//! `num_experts_per_tok` in `config.json` (absent from every dense
//! checkpoint -- confirmed, not assumed) and, per layer, these tensors
//! instead of a single dense MLP: `mlp.gate.weight` (the router,
//! `[num_experts, hidden_size]`) and, for each expert `e` in
//! `0..num_experts`, `mlp.experts.{e}.gate_proj.weight`/`up_proj.weight`/
//! `down_proj.weight` (each shaped like the dense MLP's own but with
//! `moe_intermediate_size` instead of `intermediate_size`). No shared
//! expert on either real target (confirmed: no `shared_expert*` tensor
//! anywhere in either checkpoint's `model.safetensors.index.json`).
//!
//! Per-layer dense-vs-MoE selection (confirmed from HF's
//! `Qwen3MoeDecoderLayer.__init__`, copied verbatim, not reconstructed
//! from the "every layer is MoE" shape both real targets happen to have):
//! a layer is MoE when `layer_idx not in mlp_only_layers` AND
//! `num_experts > 0` AND `(layer_idx + 1) % decoder_sparse_step == 0`.
//! Both real targets have `mlp_only_layers: []` and `decoder_sparse_step:
//! 1`, so that condition holds for every layer regardless of the exact
//! off-by-one -- the `(layer_idx + 1) % ... == 0` form is implemented
//! for forward compatibility with a future MoE checkpoint that actually
//! mixes dense and sparse layers, not something either real target
//! exercises today.
//!
//! Routing itself (`ops::moe_topk`): softmax the router's logits over
//! *all* experts, pick the `num_experts_per_tok` largest resulting
//! probabilities, renormalize just those to sum to 1 when
//! `norm_topk_prob` is set (`true` on both real targets). Each selected
//! expert runs the same SwiGLU MLP as the dense path (just
//! `moe_intermediate_size` wide instead of `intermediate_size`), and its
//! output is scaled by the router weight and summed into the layer's
//! MLP output. Done per-token, not per-batch like the dense path's single
//! matmul over all `tn` tokens at once: different tokens route to
//! different experts, so there's no shared weight matrix to batch
//! against (see `forward`'s MLP block below).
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

use crate::text::bpe::Bpe;
use crate::gpu;
use crate::hw;
use crate::json;
use crate::ops::{add_in_place, moe_topk, silu};
use crate::weights::safetensors::{ModelWeights, TensorView};
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs;
use std::sync::Mutex;
use std::time::Instant;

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
    /// `num_experts_per_tok`, `moe_intermediate_size`, `norm_topk_prob`
    /// -- `None` on every dense checkpoint (see this module's doc
    /// comment's "MoE" section). Which *layers* are MoE vs. dense is a
    /// per-`Layer` decision (see `Mlp` below), not global: a future
    /// checkpoint could mix the two even though neither real target does.
    pub moe: Option<MoeConfig>,
}

pub struct MoeConfig {
    pub num_experts_per_tok: usize,
    pub moe_ff: usize,
    pub norm_topk_prob: bool,
}

/// One tensor-name triple for a dense SwiGLU MLP, or for one expert's own
/// SwiGLU MLP inside an `Mlp::Moe` block -- same three projections either
/// way, just a different `intermediate_size`.
struct SwiGluWeights {
    gate_w: String,
    up_w: String,
    down_w: String,
}

/// A layer's FFN block: either the single dense MLP every non-MoE
/// checkpoint (and, per `decoder_sparse_step`/`mlp_only_layers`, possibly
/// some layers of an MoE one) uses, or a router plus every expert's own
/// MLP (see this module's doc comment's "MoE" section).
enum Mlp {
    Dense(SwiGluWeights),
    Moe { router_w: String, experts: Vec<SwiGluWeights> },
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
    mlp: Mlp,
}

pub struct Qwen3Model {
    pub cfg: Qwen3Config,
    tensors: ModelWeights,
    layers: Vec<Layer>,
    /// `lm_head.weight` when the checkpoint has its own, else
    /// `model.embed_tokens.weight` (see this module's doc comment).
    lm_head_name: String,
    /// GPU/CPU matmul dispatch (issue #77) -- see `gpu::Matmul`'s own doc
    /// comment. Every `ops::matmul_wt` call in this file goes through
    /// this instead, dense and MoE paths alike.
    matmul: gpu::Matmul,
    /// Issue #161 diagnostic: cumulative `(layer_idx, expert_idx) -> times
    /// selected` counts, recorded by [`Qwen3Model::moe_single_token`]
    /// (the single-token decode path only -- `moe_dispatch_grouped_by_expert`'s
    /// own batched/prefill path isn't instrumented here, since the
    /// question this exists to answer is specifically about steady-state
    /// decode under `quern serve`/the CLI's own decode loop, not prefill).
    /// Always collected (a handful of `HashMap` inserts per layer per
    /// token, negligible next to a GEMM), but only ever read by
    /// [`Qwen3Model::log_expert_pick_diagnostic`], itself only called when
    /// `QUERN_LOG_EXPERT_PICKS` is set (see `generate.rs`) -- #161 needs
    /// real per-expert selection-frequency data before any eviction-policy
    /// change is worth writing, see that issue's own text.
    expert_picks: Mutex<HashMap<(usize, usize), u64>>,
}

/// Accumulated K/V for one layer: each entry is one position,
/// (t_seen x kv_heads*head_dim) -- same shape as Qwen2's `LayerCache`.
/// `gpu_cache` is `k`/`v`'s device-resident mirror (issue #153, see
/// `gpu::GpuKvCache`'s own doc comment) -- lazily populated by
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

/// `Clone` is a plain deep copy of every layer's `Vec<f32>`: used by the
/// server's prefix cache (issue #21) to hand each request its own
/// independent copy of a reused cache instead of sharing one mutably
/// across requests.
#[derive(Clone)]
pub struct KvCache {
    layers: Vec<LayerCache>,
}

/// One sequence's contribution to a batched forward-pass call (see
/// `forward_batch`, issue #64): its newly-seen tokens, their absolute
/// start position, and its own KV cache to extend -- exactly the three
/// arguments `forward` takes for a single sequence, bundled so several
/// can be passed together.
pub struct BatchItem<'a> {
    pub new_toks: &'a [usize],
    pub start_pos: usize,
    pub cache: &'a mut KvCache,
}

fn join(dir: &str, file: &str) -> String {
    format!("{}/{}", dir.trim_end_matches('/'), file)
}

/// The MoE MLP block's routing/dispatch/combine logic (issue #99),
/// factored out of `forward_batch`'s `Mlp::Moe` match arm as a free
/// function so it's unit-testable without a real checkpoint: `h` (`total_tn
/// x d`, pre-computed) and `router_logits` (`total_tn x num_experts`,
/// already batched over every token -- see the caller) are plain data, and
/// `apply_expert(expert_idx, gathered_rows, num_rows)` stands in for
/// "run this expert's SwiGLU over these rows", real tensors and all, in
/// `forward_batch` itself.
///
/// Each token picks its own top-k experts (`ops::moe_topk`, unchanged from
/// the per-token loop this replaces) -- only *when* each expert actually
/// runs is different: once per distinct expert touched by this batch, over
/// every token assigned to it at once (gathered into one contiguous `rows x
/// d` buffer), rather than once per (token, expert) pair. `ops::matmul_wt`'s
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
/// per-token loop. Grouping is most valuable as the batch grows, e.g. under
/// `--continuous-batching`; a single-token decode step has nothing to group
/// and runs through the exact same code, just with every expert touched by
/// at most one token.
#[allow(clippy::too_many_arguments)]
fn moe_dispatch_grouped_by_expert(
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

impl Qwen3Model {
    /// Loads model and tokenizer from a folder downloaded from Hugging
    /// Face (e.g. `Qwen/Qwen3-0.6B`, ungated). `max_ram_pct` caps how much
    /// of the available RAM the weights may use (see `hw.rs`); above that,
    /// the model is memory-mapped instead of read whole into memory (see
    /// `ModelWeights::load_dir`). `quantize` converts weight matrices to
    /// int8 after loading (see `ModelWeights::quantize`, issue #4).
    /// `use_gpu` requests GPU offload for every matmul in `forward` (see
    /// `gpu::Matmul`'s own doc comment, issue #77) -- degrades to the CPU
    /// path on any machine/build where that isn't actually usable, never
    /// fails just because GPU was asked for and isn't there. `max_vram_pct`
    /// (issue #96) caps how much of the GPU's free VRAM the weight-upload
    /// cache may use; unused when `use_gpu` is `false` or no device is
    /// actually available.
    pub fn load(dir: &str, max_ram_pct: u8, quantize: bool, use_gpu: bool, max_vram_pct: u8) -> Result<(Qwen3Model, Bpe), String> {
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

        // Absent on every dense checkpoint, present on both real MoE
        // targets (see this module's doc comment's "MoE" section) --
        // `num_experts` is the field this project treats as the MoE
        // on/off switch, since it's the one that's actually absent
        // rather than zero on a dense config.
        let num_experts = config.get("num_experts").and_then(json::Value::as_usize);
        let moe_cfg = match num_experts {
            Some(n) if n > 0 => Some(MoeConfig {
                num_experts_per_tok: get_usize("num_experts_per_tok")?,
                moe_ff: get_usize("moe_intermediate_size")?,
                norm_topk_prob: !matches!(config.get("norm_topk_prob"), Some(json::Value::Bool(false))),
            }),
            _ => None,
        };
        // `decoder_sparse_step`/`mlp_only_layers` decide, per layer,
        // dense vs. MoE (see this module's doc comment) -- read
        // regardless of whether `num_experts` is set, since the
        // per-layer condition below short-circuits on `num_experts` (via
        // `moe_cfg`/`num_experts`) anyway when it's absent.
        let decoder_sparse_step = config.get("decoder_sparse_step").and_then(json::Value::as_usize).unwrap_or(1).max(1);
        let mlp_only_layers: Vec<usize> = config.get("mlp_only_layers").and_then(json::Value::as_arr).map(|items| items.iter().filter_map(json::Value::as_usize).collect()).unwrap_or_default();

        let ram_budget = hw::ram_budget_bytes(max_ram_pct);
        let tensors = ModelWeights::load_dir(dir, ram_budget, quantize)?;

        // Per-token working-set estimate for `warn_if_ram_budget_thrashes`
        // below (issue #107): every layer's attention, plus either its
        // dense MLP or just its *active* experts, since that's the minimum
        // any single token's forward pass must decode regardless of which
        // experts the router actually picks.
        let mut working_set = 0u64;
        let mut layers = Vec::with_capacity(layers_n);
        for l in 0..layers_n {
            let p = format!("model.layers.{l}.");

            // Verbatim from HF's `Qwen3MoeDecoderLayer.__init__` (see this
            // module's doc comment): MoE only when not in
            // `mlp_only_layers`, `num_experts > 0`, and `(l+1) %
            // decoder_sparse_step == 0`.
            let is_moe_layer = num_experts.is_some_and(|n| n > 0) && !mlp_only_layers.contains(&l) && (l + 1) % decoder_sparse_step == 0;
            working_set += hw::attn_layer_f32_bytes(d, heads * head_dim, kv_heads * head_dim);
            working_set += match &moe_cfg {
                Some(moe) if is_moe_layer => hw::moe_mlp_layer_f32_bytes(d, moe.moe_ff, moe.num_experts_per_tok),
                _ => hw::mlp_layer_f32_bytes(d, ff),
            };
            let mlp = if is_moe_layer && moe_cfg.is_some() {
                let experts = (0..num_experts.unwrap())
                    .map(|e| {
                        let ep = format!("{p}mlp.experts.{e}.");
                        SwiGluWeights { gate_w: format!("{ep}gate_proj.weight"), up_w: format!("{ep}up_proj.weight"), down_w: format!("{ep}down_proj.weight") }
                    })
                    .collect();
                Mlp::Moe { router_w: format!("{p}mlp.gate.weight"), experts }
            } else {
                Mlp::Dense(SwiGluWeights { gate_w: format!("{p}mlp.gate_proj.weight"), up_w: format!("{p}mlp.up_proj.weight"), down_w: format!("{p}mlp.down_proj.weight") })
            };

            layers.push(Layer {
                ln1_w: format!("{p}input_layernorm.weight"),
                q_w: format!("{p}self_attn.q_proj.weight"),
                q_norm_w: format!("{p}self_attn.q_norm.weight"),
                k_w: format!("{p}self_attn.k_proj.weight"),
                k_norm_w: format!("{p}self_attn.k_norm.weight"),
                v_w: format!("{p}self_attn.v_proj.weight"),
                o_w: format!("{p}self_attn.o_proj.weight"),
                ln2_w: format!("{p}post_attention_layernorm.weight"),
                mlp,
            });
        }
        if tensors.ram_cache_stats().is_some() {
            hw::warn_if_ram_budget_thrashes(ram_budget, working_set);
        }

        // A checkpoint with its own `lm_head.weight` uses it; a genuinely
        // tied one (no such tensor saved) falls back to the input
        // embedding (see this module's doc comment on tying).
        let lm_head_name =
            if tensors.get_f32_view("lm_head.weight").is_ok() { "lm_head.weight".to_string() } else { "model.embed_tokens.weight".to_string() };

        // Resolve every tensor name once here, so a missing/malformed
        // tensor fails loudly at load time (same reasoning as model.rs).
        // For an MoE layer this means resolving every expert's three
        // tensors up front too -- e.g. 128 experts x 3 x 48 layers for
        // `Qwen3-30B-A3B` -- deliberately: a checkpoint missing even one
        // expert's weights should fail at load, not partway through a
        // generation once that expert happens to get routed to.
        for name in ["model.embed_tokens.weight", "model.norm.weight", lm_head_name.as_str()] {
            tensors.get_f32_view(name)?;
        }
        for layer in &layers {
            for name in [&layer.ln1_w, &layer.q_w, &layer.q_norm_w, &layer.k_w, &layer.k_norm_w, &layer.v_w, &layer.o_w, &layer.ln2_w] {
                tensors.get_f32_view(name)?;
            }
            match &layer.mlp {
                Mlp::Dense(w) => {
                    for name in [&w.gate_w, &w.up_w, &w.down_w] {
                        tensors.get_f32_view(name)?;
                    }
                }
                Mlp::Moe { router_w, experts } => {
                    tensors.get_f32_view(router_w)?;
                    for w in experts {
                        for name in [&w.gate_w, &w.up_w, &w.down_w] {
                            tensors.get_f32_view(name)?;
                        }
                    }
                }
            }
        }

        let cfg = Qwen3Config { vocab, ctx, d, heads, kv_heads, head_dim, layers: layers_n, ff, eps, rope_theta, eos_token_id, moe: moe_cfg };
        let model = Qwen3Model { cfg, tensors, layers, lm_head_name, matmul: gpu::Matmul::new(use_gpu, max_vram_pct), expert_picks: Mutex::new(HashMap::new()) };

        let bpe = Bpe::load_qwen2(&join(dir, "vocab.json"), &join(dir, "merges.txt"), &join(dir, "tokenizer.json"))?;
        Ok((model, bpe))
    }

    /// Resolves a weight tensor by name into a `&[f32]` view, zero-copy in
    /// the common case (see `ModelWeights::get_f32_view`). Panics if `name`
    /// doesn't exist, which `load` has already ruled out for every name
    /// `forward` ever passes here.
    fn tensor(&self, name: &str) -> TensorView<'_> {
        self.tensors.get_f32_view(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Issue #161 diagnostic: emits one `tracing::info!` line summarizing
    /// `expert_picks`' cumulative counts for this whole process's
    /// lifetime (every decode step so far across every request, not just
    /// one generation) -- called from `generate.rs` only when
    /// `QUERN_LOG_EXPERT_PICKS` is set, see that call site's own comment.
    /// Encodes the full `(layer, expert) -> count` map as one compact
    /// `"layer:expert=count"` CSV-ish string field rather than a nested
    /// structure, since `tracing`'s field values are flat
    /// strings/numbers/bools -- `cloud/runpod/remote/analyze_expert_picks.py`
    /// parses it back out. Also logs a few immediately-readable summary
    /// numbers (distinct (layer,expert) pairs actually touched, total
    /// picks) so a human skimming the log doesn't have to parse the CSV
    /// field just to sanity-check the run.
    pub(crate) fn log_expert_pick_diagnostic(&self) {
        let counts = self.expert_picks.lock().unwrap_or_else(|e| e.into_inner());
        let total_picks: u64 = counts.values().sum();
        let distinct_pairs = counts.len();
        let mut entries: Vec<String> = counts.iter().map(|(&(layer, expert), &n)| format!("{layer}:{expert}={n}")).collect();
        entries.sort_unstable();
        let csv = entries.join(",");
        tracing::info!(total_picks, distinct_pairs, expert_pick_counts = csv, "expert pick diagnostic (issue #161)");
    }

    /// Resolves just one `row_len`-wide row of a weight tensor (issue
    /// #112) -- same panic contract as [`Qwen3Model::tensor`], since
    /// `name`/`row`/`row_len` are all under this module's own control
    /// (never user input), not a resource that can validly be absent.
    fn tensor_row(&self, name: &str, row: usize, row_len: usize) -> TensorView<'_> {
        self.tensors
            .get_f32_row(name, row, row_len)
            .unwrap_or_else(|e| panic!("riga {row} di '{name}' risolta a load() ma non a forward(): {e}"))
    }

    /// `name`'s raw BF16 bit pattern, or `None` if it's F32 on disk
    /// (issue #111) -- same panic contract as [`Qwen3Model::tensor`] for
    /// the "name genuinely missing" case (ruled out by `load`), but a
    /// missing BF16 encoding is a legitimate, expected outcome here, not
    /// a bug: most tensors in a checkpoint are BF16, but not
    /// necessarily every one of them (see `SafeTensors::get_bf16_bits`'s
    /// own doc comment).
    fn tensor_bf16_bits(&self, name: &str) -> Option<std::borrow::Cow<'_, [u16]>> {
        self.tensors.get_bf16_bits(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// `name`'s raw int8 data and per-row scales, or `None` if this
    /// model wasn't loaded with `--quantize` (issue #118) -- same panic
    /// contract as [`Qwen3Model::tensor`] for the "name genuinely
    /// missing" case (ruled out by `load`).
    fn tensor_int8_quantized(&self, name: &str) -> Option<(&[i8], &[f32])> {
        self.tensors.get_int8_quantized(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Creates an empty KV cache, one entry per layer, for a new sequence.
    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.cfg.layers).map(|_| LayerCache { k: Vec::new(), v: Vec::new(), gpu_cache: None }).collect() }
    }

    /// One SwiGLU MLP (`silu(gate) * up`, then `down`) over `rows` rows of
    /// `d`-wide input, through an `ff`-wide intermediate -- shared by the
    /// dense MLP path (`rows = tn`, `ff = self.cfg.ff`) and by each
    /// selected expert in the MoE path (`rows = 1`, `ff = moe.moe_ff`),
    /// since the math is identical either way (see this module's doc
    /// comment's "MoE" section).
    fn swiglu(&self, h: &[f32], rows: usize, d: usize, ff: usize, w: &SwiGluWeights) -> Vec<f32> {
        let mut gate = self.matmul.matmul_wt_cached_bf16_or_f32(h, &w.gate_w, &|| self.tensor_int8_quantized(&w.gate_w), &|| self.tensor_bf16_bits(&w.gate_w), &|| self.tensor(&w.gate_w), rows, d, ff);
        for e in gate.iter_mut() {
            *e = silu(*e);
        }
        let up = self.matmul.matmul_wt_cached_bf16_or_f32(h, &w.up_w, &|| self.tensor_int8_quantized(&w.up_w), &|| self.tensor_bf16_bits(&w.up_w), &|| self.tensor(&w.up_w), rows, d, ff);
        let fuse: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| g * u).collect();
        self.matmul.matmul_wt_cached_bf16_or_f32(&fuse, &w.down_w, &|| self.tensor_int8_quantized(&w.down_w), &|| self.tensor_bf16_bits(&w.down_w), &|| self.tensor(&w.down_w), rows, ff, d)
    }

    /// For a single token (`total_tn == 1` in `forward_batch`'s caller --
    /// `moe_dispatch_grouped_by_expert` has nothing to group in that
    /// case, since each of this token's own selected experts only ever
    /// has this one token assigned to it): runs this token's
    /// `num_experts_per_tok` selected experts' SwiGLU as 3 batched GPU
    /// GEMM calls (gate, up, down) via
    /// `gpu::Matmul::try_matmul_wt_batched_cached` instead of
    /// `num_experts_per_tok` separate sequential `swiglu` calls, each
    /// paying its own cuBLAS kernel-launch overhead for a small amount
    /// of real compute (issue #101). Falls back to exactly the
    /// sequential per-expert loop this replaces -- same result, just
    /// slower -- whenever no GPU is active, or the batched GPU call
    /// itself failed; see `moe_single_token_batched_gpu`'s own doc
    /// comment for why recomputing the whole token from scratch is
    /// simpler than threading a partial result into the fallback.
    fn moe_single_token(&self, layer_idx: usize, h_row: &[f32], d: usize, router_logits: &[f32], moe: &MoeConfig, experts: &[SwiGluWeights]) -> Vec<f32> {
        let picks = moe_topk(router_logits, moe.num_experts_per_tok, moe.norm_topk_prob);

        // Issue #161 diagnostic -- see `expert_picks`'s own doc comment.
        // A poisoned lock (a prior panic while holding it) is treated the
        // same as "diagnostics unavailable this call", not propagated:
        // losing one call's worth of counts is harmless, but a real
        // decode step panicking over a stats mutex would not be.
        if let Ok(mut counts) = self.expert_picks.lock() {
            for &(expert_idx, _) in &picks {
                *counts.entry((layer_idx, expert_idx)).or_insert(0) += 1;
            }
        }

        let down = match self.moe_single_token_batched_gpu(h_row, d, moe.moe_ff, &picks, experts) {
            Some(down) => down,
            None => picks.iter().map(|&(expert_idx, _)| self.swiglu(h_row, 1, d, moe.moe_ff, &experts[expert_idx])).collect(),
        };

        let mut out = vec![0f32; d];
        for (i, &(_, weight)) in picks.iter().enumerate() {
            for j in 0..d {
                out[j] += weight * down[i][j];
            }
        }
        out
    }

    /// GPU-only batched half of `moe_single_token`: runs `picks.len()`
    /// experts' gate/up/down projections as 3
    /// `try_matmul_wt_batched_cached` calls (one per projection, each
    /// batching across every pick) instead of `picks.len()` sequential
    /// `swiglu` calls. Returns `None` -- caller falls back to the
    /// sequential path -- whenever any of the three doesn't take the
    /// GPU path (no GPU active, or a transient failure partway through):
    /// recomputing the whole token from scratch in that rare case is
    /// simpler, and no more expensive, than threading whichever
    /// projection(s) did succeed back into the fallback loop.
    fn moe_single_token_batched_gpu<'s>(&'s self, h_row: &[f32], d: usize, ff: usize, picks: &[(usize, f32)], experts: &'s [SwiGluWeights]) -> Option<Vec<Vec<f32>>> {
        // One per batch index's own BF16-bits-or-none closure, used
        // three times below (gate/up/down) -- named so
        // `matmul_wt_batched_cached_bf16_or_f32`'s own per-item choice
        // (issue #116) doesn't need this type spelled out three times.
        type Bf16BitsClosure<'s> = Box<dyn Fn() -> Option<std::borrow::Cow<'s, [u16]>> + 's>;
        // Int8 mirror of `Bf16BitsClosure` (issue #118) -- `(&[i8],
        // &[f32])` straight from `tensor_int8_quantized`, no `Cow`
        // needed since that path never decodes, see its own doc comment.
        type Int8QuantizedClosure<'s> = Box<dyn Fn() -> Option<(&'s [i8], &'s [f32])> + 's>;

        let a_batch: Vec<&[f32]> = picks.iter().map(|_| h_row).collect();

        let gate_keys: Vec<&str> = picks.iter().map(|&(e, _)| experts[e].gate_w.as_str()).collect();
        let gate_int8_closures: Vec<Int8QuantizedClosure<'s>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].gate_w.as_str();
                Box::new(move || self.tensor_int8_quantized(name)) as Int8QuantizedClosure<'s>
            })
            .collect();
        let gate_bf16_closures: Vec<Bf16BitsClosure<'s>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].gate_w.as_str();
                Box::new(move || self.tensor_bf16_bits(name)) as Bf16BitsClosure<'s>
            })
            .collect();
        let gate_f32_closures: Vec<Box<dyn Fn() -> TensorView<'s> + 's>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].gate_w.as_str();
                Box::new(move || self.tensor(name)) as Box<dyn Fn() -> TensorView<'s> + 's>
            })
            .collect();
        let mut gate = self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&a_batch, &gate_keys, &gate_int8_closures, &gate_bf16_closures, &gate_f32_closures, 1, d, ff)?;

        let up_keys: Vec<&str> = picks.iter().map(|&(e, _)| experts[e].up_w.as_str()).collect();
        let up_int8_closures: Vec<Int8QuantizedClosure<'s>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].up_w.as_str();
                Box::new(move || self.tensor_int8_quantized(name)) as Int8QuantizedClosure<'s>
            })
            .collect();
        let up_bf16_closures: Vec<Bf16BitsClosure<'s>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].up_w.as_str();
                Box::new(move || self.tensor_bf16_bits(name)) as Bf16BitsClosure<'s>
            })
            .collect();
        let up_f32_closures: Vec<Box<dyn Fn() -> TensorView<'s> + 's>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].up_w.as_str();
                Box::new(move || self.tensor(name)) as Box<dyn Fn() -> TensorView<'s> + 's>
            })
            .collect();
        let up = self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&a_batch, &up_keys, &up_int8_closures, &up_bf16_closures, &up_f32_closures, 1, d, ff)?;

        let fused: Vec<Vec<f32>> = gate
            .iter_mut()
            .zip(up.iter())
            .map(|(g, u)| {
                for e in g.iter_mut() {
                    *e = silu(*e);
                }
                g.iter().zip(u).map(|(x, y)| x * y).collect()
            })
            .collect();

        let down_keys: Vec<&str> = picks.iter().map(|&(e, _)| experts[e].down_w.as_str()).collect();
        let down_int8_closures: Vec<Int8QuantizedClosure<'s>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].down_w.as_str();
                Box::new(move || self.tensor_int8_quantized(name)) as Int8QuantizedClosure<'s>
            })
            .collect();
        let down_bf16_closures: Vec<Bf16BitsClosure<'s>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].down_w.as_str();
                Box::new(move || self.tensor_bf16_bits(name)) as Bf16BitsClosure<'s>
            })
            .collect();
        let down_f32_closures: Vec<Box<dyn Fn() -> TensorView<'s> + 's>> = picks
            .iter()
            .map(|&(e, _)| {
                let name = experts[e].down_w.as_str();
                Box::new(move || self.tensor(name)) as Box<dyn Fn() -> TensorView<'s> + 's>
            })
            .collect();
        let fused_slices: Vec<&[f32]> = fused.iter().map(|v| v.as_slice()).collect();
        let down = self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&fused_slices, &down_keys, &down_int8_closures, &down_bf16_closures, &down_f32_closures, 1, ff, d)?;

        Some(down)
    }

    /// Runs the forward pass only on the new tokens `new_toks`, which start
    /// at the absolute position `start_pos` in the sequence -- same
    /// contract as `Gpt2Model::forward`/`GemmaModel::forward`/
    /// `Qwen2Model::forward`, so `generate.rs` drives every model type
    /// identically. A thin single-item wrapper around `forward_batch`
    /// (issue #64): this way the single-sequence path this project's
    /// other four families still use, and every existing test/caller of
    /// it, stays byte-for-byte the same code as batch-of-one through
    /// `forward_batch`, rather than a second, separately-maintained copy
    /// of the same math that could quietly drift from it.
    pub fn forward(&self, new_toks: &[usize], start_pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let mut items = [BatchItem { new_toks, start_pos, cache }];
        self.forward_batch(&mut items).pop().expect("forward_batch returns exactly one result per input item")
    }

    /// Runs the forward pass over several sequences' newly-seen tokens at
    /// once (issue #64's "true continuous/dynamic batching"), one
    /// `BatchItem` per sequence, each with its own `start_pos` and KV
    /// cache to extend. Returns one vocab-sized logits vector per item
    /// (that item's *last* new token's logits only -- same contract as
    /// `forward`), in the same order as `items`.
    ///
    /// The actual "merge several sequences into one matmul" this issue
    /// asks for: every linear projection in this file (q/k/v/o, the dense
    /// MLP's three SwiGLU matmuls, QK-Norm, both RMSNorms, and the final
    /// `lm_head` projection) is *row-independent* -- each row's output
    /// depends only on that row's own input, never another row's. So
    /// concatenating every item's rows into one bigger `[total_tn x d]`
    /// buffer and calling `ops::matmul_wt`/`rmsnorm` on it *once* for the
    /// whole batch produces exactly the same numbers as calling them once
    /// per item, just as one (bigger, more efficient) call instead of N
    /// small ones -- no padding, no masking needed for any of these,
    /// unlike a padded-batch design.
    ///
    /// Only two things are genuinely per-item, not concatenable:
    /// - **Attention** (`apply_rope`/`causal_gqa_attention`): each item has
    ///   its own absolute `start_pos` and its own KV cache, so a query
    ///   must only ever attend to *its own* sequence's cached keys, never
    ///   another item's that happens to sit next to it in the
    ///   concatenated buffer. These run per item, in a loop, slicing the
    ///   item's own rows out of the concatenated q/k/v and copying the
    ///   result back into the concatenated attention-output buffer at the
    ///   same offset.
    /// - **MoE routing** (`Mlp::Moe`): each token picks its own top-k
    ///   experts, so which rows feed which expert's `swiglu` call isn't
    ///   known until every token's router logits and top-k choice are
    ///   computed -- unlike every other per-layer op here, which batches
    ///   unconditionally because every row always takes the same path.
    ///   The MoE branch below batches what it can up front (router
    ///   logits, one matmul over every token) and then groups tokens by
    ///   selected expert so each expert's `swiglu` still runs once per
    ///   batch instead of once per token (issue #99) -- concatenating
    ///   items helps this grouping too, since more tokens in one batch
    ///   means more chances several of them share an expert.
    pub fn forward_batch(&self, items: &mut [BatchItem]) -> Vec<Vec<f32>> {
        let d = self.cfg.d;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let hd = self.cfg.head_dim;
        let ff = self.cfg.ff;
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;

        // Row offset of each item's first token within every concatenated
        // per-layer buffer below -- `offsets[i]..offsets[i] + tn(i)` is
        // item `i`'s own slice of every one of them.
        let tns: Vec<usize> = items.iter().map(|it| it.new_toks.len()).collect();
        let mut offsets = Vec::with_capacity(items.len());
        let mut total_tn = 0usize;
        for &tn in &tns {
            offsets.push(total_tn);
            total_tn += tn;
        }

        // Timed separately from the per-layer attn_ms/moe_ms below
        // (issue #103, following up on an independent review's own
        // correct observation that the original instrumentation missed
        // this): `self.tensor` always materializes the *whole* decoded
        // tensor, even though only one row per token is ever read out
        // of it here -- on a host-RAM cache miss (see
        // `ModelWeights::Cached`'s own doc comment), that's a full
        // BF16->F32 decode of the entire embedding matrix (~1.16GiB on
        // `Qwen3-30B-A3B`) to read a handful of rows. `lm_head` below
        // genuinely needs every row (every output feature contributes
        // to every vocab logit), so that read isn't wasteful the same
        // way -- timed separately for exactly that reason, not lumped
        // together with this one.
        // Per-category cache-miss deltas (issue #103, directly answering
        // an independent review's request to break miss/byte counts down
        // by category -- embedding, experts and lm_head, with attention
        // and the router split out too since they're cheap to add once
        // this snapshot-diff machinery exists and tell apart two more
        // plausible suspects raised alongside those three): each
        // category's `self.matmul`/`self.tensors` miss counts are already
        // cumulative *process-wide* counters (see `gpu_cache_stats`/
        // `ram_cache_stats`'s own doc comments), so snapshotting them
        // immediately before and after a narrow code region that only
        // ever touches that one category's tensors and taking the
        // difference attributes exactly that region's own misses to it --
        // no new per-tensor instrumentation needed in `gpu.rs`/
        // `safetensors.rs` beyond what already exists.
        let cache_snapshot = |matmul: &gpu::Matmul, tensors: &ModelWeights| -> (u64, u64, u64, u64) {
            let (gm, gb) = matmul.gpu_cache_stats().map(|(_, m, b)| (m, b)).unwrap_or((0, 0));
            let (rm, rb) = tensors.ram_cache_stats().map(|(_, m, b)| (m, b)).unwrap_or((0, 0));
            (gm, gb, rm, rb)
        };

        let embed_start = Instant::now();
        let (embed_gm0, embed_gb0, embed_rm0, embed_rb0) = cache_snapshot(&self.matmul, &self.tensors);
        // Issue #112: only the current token's own row is ever read out
        // of the embedding matrix -- `tensor_row` decodes/reads just that
        // row's bytes, instead of `tensor`'s whole-matrix fetch (and,
        // for a BF16 model, a whole-matrix RAM-cache entry) for a single
        // row's worth of real use.
        let mut x = vec![0f32; total_tn * d];
        for (item, &off) in items.iter().zip(&offsets) {
            for (i, &tok) in item.new_toks.iter().enumerate() {
                let row = self.tensor_row("model.embed_tokens.weight", tok, d);
                x[(off + i) * d..(off + i + 1) * d].copy_from_slice(&row);
            }
        }
        let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
        let (embed_gm1, embed_gb1, embed_rm1, embed_rb1) = cache_snapshot(&self.matmul, &self.tensors);
        let embed_gpu_miss = embed_gm1 - embed_gm0;
        let embed_gpu_miss_bytes = embed_gb1 - embed_gb0;
        let embed_ram_miss = embed_rm1 - embed_rm0;
        let embed_ram_miss_bytes = embed_rb1 - embed_rb0;

        // Aggregate, per-call timing (issue #103): attn_ms/moe_ms are
        // summed across every layer below, not logged per layer -- same
        // granularity as the existing `step_ms`/`forward_ms` lines in
        // `generate.rs`, one level deeper. Answers the open question
        // from #101's own write-up ("the real bottleneck is elsewhere")
        // with a measurement instead of another guess: does a lone
        // decode step's ~1 second go mostly to MoE, as assumed, or does
        // attention -- which never dispatches to the GPU at all, unlike
        // every matmul in this file -- account for a surprising share of
        // it?
        let mut attn_ms = 0.0f64;
        let mut moe_ms = 0.0f64;

        let (mut attn_gpu_miss, mut attn_gpu_miss_bytes, mut attn_ram_miss, mut attn_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut mlp_norm_gpu_miss, mut mlp_norm_gpu_miss_bytes, mut mlp_norm_ram_miss, mut mlp_norm_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut router_gpu_miss, mut router_gpu_miss_bytes, mut router_ram_miss, mut router_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut experts_gpu_miss, mut experts_gpu_miss_bytes, mut experts_ram_miss, mut experts_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let attn_start = Instant::now();
            let (attn_gm0, attn_gb0, attn_rm0, attn_rb0) = cache_snapshot(&self.matmul, &self.tensors);
            // Attention block (pre-norm + residual). The norm and the
            // q/k/v projections run once, over every item's rows
            // concatenated -- see this method's doc comment.
            let ln1_w = self.tensor(&layer.ln1_w);
            let h = self.matmul.rmsnorm(&x, total_tn, d, &ln1_w, self.cfg.eps, false);

            let mut q = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.q_w, &|| self.tensor_int8_quantized(&layer.q_w), &|| self.tensor_bf16_bits(&layer.q_w), &|| self.tensor(&layer.q_w), total_tn, d, q_dim);
            let mut k_new = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.k_w, &|| self.tensor_int8_quantized(&layer.k_w), &|| self.tensor_bf16_bits(&layer.k_w), &|| self.tensor(&layer.k_w), total_tn, d, kv_dim);
            let v_new = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.v_w, &|| self.tensor_int8_quantized(&layer.v_w), &|| self.tensor_bf16_bits(&layer.v_w), &|| self.tensor(&layer.v_w), total_tn, d, kv_dim);

            // QK-Norm: one head_dim-sized RMSNorm applied per head, before
            // RoPE (see this module's doc comment) -- still row-independent
            // over the whole concatenated batch (treating it as
            // (total_tn*heads) / (total_tn*kv_heads) rows of `hd`).
            let q_norm_w = self.tensor(&layer.q_norm_w);
            q = self.matmul.rmsnorm(&q, total_tn * heads, hd, &q_norm_w, self.cfg.eps, false);
            drop(q_norm_w);
            let k_norm_w = self.tensor(&layer.k_norm_w);
            k_new = self.matmul.rmsnorm(&k_new, total_tn * kv_heads, hd, &k_norm_w, self.cfg.eps, false);
            drop(k_norm_w);

            // RoPE and attention are per-item (see this method's doc
            // comment): each item rotates by its own `start_pos` and
            // attends only over its own KV cache, never another item's.
            //
            // Run across items with rayon, not a plain sequential loop:
            // measured directly (see docs/benchmarks/continuous-batching.md)
            // running this sequentially made a batch of concurrent
            // requests *slower* than not batching them at all, on CPU --
            // `apply_rope`/`causal_gqa_attention` are the only
            // non-`matmul_wt` work in this whole method (see `ops.rs`:
            // only `matmul`/`matmul_wt` use rayon there), so when every
            // item's step ran on its own OS thread (no batching), the OS
            // scheduler gave each one real parallelism here for free;
            // concatenating items onto one coordinator thread (see
            // `generate::run_batcher`) took that away unless this loop
            // asks rayon for it back explicitly.
            //
            // `q`/`k_new` need *disjoint mutable* slices per item to
            // rotate in place -- built once with `split_at_mut` since
            // items aren't equal length (a plain `chunks_mut` can't vary
            // its chunk size); `v_new` only needs reading, so an
            // immutable slice per item is enough.
            let (mut q_rest, mut k_rest) = (q.as_mut_slice(), k_new.as_mut_slice());
            let mut q_chunks = Vec::with_capacity(items.len());
            let mut k_chunks = Vec::with_capacity(items.len());
            for &tn in &tns {
                let (q_chunk, q_r) = q_rest.split_at_mut(tn * q_dim);
                q_chunks.push(q_chunk);
                q_rest = q_r;
                let (k_chunk, k_r) = k_rest.split_at_mut(tn * kv_dim);
                k_chunks.push(k_chunk);
                k_rest = k_r;
            }

            let att_parts: Vec<Vec<f32>> = items
                .par_iter_mut()
                .zip(q_chunks)
                .zip(k_chunks)
                .zip(&offsets)
                .map(|(((item, q_item), k_item), &off)| {
                    let tn = item.new_toks.len();
                    // Issue #163: same concurrent-kernel-launch exposure
                    // as the `causal_gqa_attention` call below -- each
                    // call allocates its own device buffers, no shared
                    // mutable state across items, same reasoning applies.
                    self.matmul.apply_rope(q_item, tn, heads, hd, item.start_pos, self.cfg.rope_theta, None);
                    self.matmul.apply_rope(k_item, tn, kv_heads, hd, item.start_pos, self.cfg.rope_theta, None);

                    let lc = &mut item.cache.layers[layer_idx];
                    lc.k.extend_from_slice(k_item);
                    lc.v.extend_from_slice(&v_new[off * kv_dim..(off + tn) * kv_dim]);

                    // Issue #153: each item owns its own `lc.gpu_cache`
                    // (no shared mutable device state across concurrent
                    // items), but under `--continuous-batching` with 2+
                    // items this *does* call into the shared
                    // `self.matmul`'s GPU attention kernel concurrently
                    // from multiple rayon threads for the first time for a
                    // custom (non-cuBLAS) kernel -- see `gpu.rs`'s own doc
                    // comment and this project's `--max-concurrent`
                    // convention (`serve/server.rs`) for why that's not a
                    // new category of risk, just a first for this
                    // particular kernel.
                    self.matmul.causal_gqa_attention(q_item, &lc.k, &lc.v, &mut lc.gpu_cache, tn, heads, kv_heads, hd, item.start_pos)
                })
                .collect();

            let mut att = vec![0f32; total_tn * q_dim];
            for ((part, &off), &tn) in att_parts.into_iter().zip(&offsets).zip(&tns) {
                att[off * q_dim..(off + tn) * q_dim].copy_from_slice(&part);
            }

            let proj = self.matmul.matmul_wt_cached_bf16_or_f32(&att, &layer.o_w, &|| self.tensor_int8_quantized(&layer.o_w), &|| self.tensor_bf16_bits(&layer.o_w), &|| self.tensor(&layer.o_w), total_tn, q_dim, d);
            add_in_place(&mut x, &proj);
            attn_ms += attn_start.elapsed().as_secs_f64() * 1000.0;
            let (attn_gm1, attn_gb1, attn_rm1, attn_rb1) = cache_snapshot(&self.matmul, &self.tensors);
            attn_gpu_miss += attn_gm1 - attn_gm0;
            attn_gpu_miss_bytes += attn_gb1 - attn_gb0;
            attn_ram_miss += attn_rm1 - attn_rm0;
            attn_ram_miss_bytes += attn_rb1 - attn_rb0;

            let moe_start = Instant::now();
            // MLP block (pre-norm + residual): SwiGLU, silu(gate) * up --
            // either one dense MLP over every item's rows concatenated, or
            // (MoE) every token's own top-k experts, grouped by expert
            // across the whole batch so each expert's swiglu runs once
            // over every token routed to it instead of once per
            // (token, expert) pair (issue #99 -- see
            // `moe_dispatch_grouped_by_expert`'s own doc comment for why
            // this is mathematically identical to the naive per-token loop
            // it replaces, modulo the usual floating-point reordering).
            // `ln2_w` is its own category ("mlp_norm"), not folded into
            // `attn` or `router`/`experts`: it runs unconditionally for
            // both `Mlp::Dense` and `Mlp::Moe` layers, before either
            // branch's own snapshot starts -- a gap an earlier version
            // of this instrumentation missed (its per-category sum came
            // up exactly 48/step short of the real cumulative RAM-miss
            // count on a 48-layer model, i.e. exactly one missed tensor
            // per layer, caught by an independent review of #103's own
            // published numbers).
            let (mlp_norm_gm0, mlp_norm_gb0, mlp_norm_rm0, mlp_norm_rb0) = cache_snapshot(&self.matmul, &self.tensors);
            let ln2_w = self.tensor(&layer.ln2_w);
            let h = self.matmul.rmsnorm(&x, total_tn, d, &ln2_w, self.cfg.eps, false);
            let (mlp_norm_gm1, mlp_norm_gb1, mlp_norm_rm1, mlp_norm_rb1) = cache_snapshot(&self.matmul, &self.tensors);
            mlp_norm_gpu_miss += mlp_norm_gm1 - mlp_norm_gm0;
            mlp_norm_gpu_miss_bytes += mlp_norm_gb1 - mlp_norm_gb0;
            mlp_norm_ram_miss += mlp_norm_rm1 - mlp_norm_rm0;
            mlp_norm_ram_miss_bytes += mlp_norm_rb1 - mlp_norm_rb0;
            let down = match &layer.mlp {
                Mlp::Dense(w) => self.swiglu(&h, total_tn, d, ff, w),
                Mlp::Moe { router_w, experts } => {
                    let moe = self.cfg.moe.as_ref().expect("Mlp::Moe layer without a MoeConfig -- load()'s own invariant");
                    let (router_gm0, router_gb0, router_rm0, router_rb0) = cache_snapshot(&self.matmul, &self.tensors);
                    // Router logits are row-independent (same weight
                    // matrix for every token), same reasoning as every
                    // other projection in this file -- one batched call
                    // over every token instead of one call per token.
                    let router_logits = self.matmul.matmul_wt_cached_bf16_or_f32(&h, router_w, &|| self.tensor_int8_quantized(router_w), &|| self.tensor_bf16_bits(router_w), &|| self.tensor(router_w), total_tn, d, experts.len());
                    let (router_gm1, router_gb1, router_rm1, router_rb1) = cache_snapshot(&self.matmul, &self.tensors);
                    router_gpu_miss += router_gm1 - router_gm0;
                    router_gpu_miss_bytes += router_gb1 - router_gb0;
                    router_ram_miss += router_rm1 - router_rm0;
                    router_ram_miss_bytes += router_rb1 - router_rb0;
                    // A lone decode step (no concurrent/continuous-batched
                    // load) has nothing for `moe_dispatch_grouped_by_expert`
                    // to group -- every one of its selected experts only
                    // ever has this one token assigned. `moe_single_token`
                    // (issue #101) targets exactly that case instead, on
                    // the GPU path; `total_tn > 1` (prefill, or several
                    // items batched together) keeps the existing grouped
                    // dispatch, since overlap *between different tokens*
                    // sharing an expert is already #99's own territory.
                    let (experts_gm0, experts_gb0, experts_rm0, experts_rb0) = cache_snapshot(&self.matmul, &self.tensors);
                    let out = if total_tn == 1 {
                        self.moe_single_token(layer_idx, &h, d, &router_logits, moe, experts)
                    } else {
                        moe_dispatch_grouped_by_expert(&h, total_tn, d, &router_logits, experts.len(), moe.num_experts_per_tok, moe.norm_topk_prob, |expert_idx, gathered, rows| {
                            self.swiglu(gathered, rows, d, moe.moe_ff, &experts[expert_idx])
                        })
                    };
                    let (experts_gm1, experts_gb1, experts_rm1, experts_rb1) = cache_snapshot(&self.matmul, &self.tensors);
                    experts_gpu_miss += experts_gm1 - experts_gm0;
                    experts_gpu_miss_bytes += experts_gb1 - experts_gb0;
                    experts_ram_miss += experts_rm1 - experts_rm0;
                    experts_ram_miss_bytes += experts_rb1 - experts_rb0;
                    out
                }
            };
            add_in_place(&mut x, &down);
            moe_ms += moe_start.elapsed().as_secs_f64() * 1000.0;
        }

        let lm_head_start = Instant::now();
        let (lm_head_gm0, lm_head_gb0, lm_head_rm0, lm_head_rb0) = cache_snapshot(&self.matmul, &self.tensors);
        let norm_w = self.tensor("model.norm.weight");
        let x = self.matmul.rmsnorm(&x, total_tn, d, &norm_w, self.cfg.eps, false);

        // Only each item's *last* row ever needs its logits (same
        // contract as `forward`) -- concatenate just those (one per
        // item, not per token) and run `lm_head` once over that much
        // smaller batch. `vocab` (151936 on every real Qwen3 checkpoint)
        // makes this the single most expensive matmul in the whole
        // forward pass, so batching it across items matters as much as
        // batching the per-layer projections above.
        let mut last_rows = vec![0f32; items.len() * d];
        for (i, &off) in offsets.iter().enumerate() {
            let tn = tns[i];
            last_rows[i * d..(i + 1) * d].copy_from_slice(&x[(off + tn - 1) * d..(off + tn) * d]);
        }
        let logits = self.matmul.matmul_wt_cached_bf16_or_f32(&last_rows, &self.lm_head_name, &|| self.tensor_int8_quantized(&self.lm_head_name), &|| self.tensor_bf16_bits(&self.lm_head_name), &|| self.tensor(&self.lm_head_name), items.len(), d, self.cfg.vocab);
        let lm_head_ms = lm_head_start.elapsed().as_secs_f64() * 1000.0;
        let (lm_head_gm1, lm_head_gb1, lm_head_rm1, lm_head_rb1) = cache_snapshot(&self.matmul, &self.tensors);
        let lm_head_gpu_miss = lm_head_gm1 - lm_head_gm0;
        let lm_head_gpu_miss_bytes = lm_head_gb1 - lm_head_gb0;
        let lm_head_ram_miss = lm_head_rm1 - lm_head_rm0;
        let lm_head_ram_miss_bytes = lm_head_rb1 - lm_head_rb0;

        // Cumulative, process-wide counters (same contract as every other
        // `*_cache_stats`/`*_timing_stats` call in this method): logged as
        // raw running totals, not diffed against a previous call here --
        // whatever consumes these logs (today, the Python analysis in
        // `cloud/runpod/remote/qwen3_moe_profile_single_token_decode.sh`)
        // diffs consecutive `forward_batch breakdown` lines itself to get
        // a given step's own share. `unwrap_or` collapses "no GPU active"
        // / "host-RAM weights not cached at all" to 0 rather than omitting
        // the fields, so every log line has the same shape regardless of
        // build/config -- simpler to parse than a field that sometimes
        // isn't there.
        let (gh, gm, gb) = self.matmul.gpu_cache_stats().unwrap_or((0, 0, 0));
        let (rh, rm, rb) = self.tensors.ram_cache_stats().unwrap_or((0, 0, 0));
        let (upload_ns, gemm_ns, dtoh_ns, convert_ns) = self.matmul.gpu_timing_stats().unwrap_or((0, 0, 0, 0));
        let (decode_ns, lock_ns) = self.tensors.ram_timing_stats().unwrap_or((0, 0));
        tracing::debug!(
            total_tn, embed_ms, attn_ms, moe_ms, lm_head_ms,
            gpu_cache_hits = gh, gpu_cache_misses = gm, gpu_cache_miss_bytes = gb,
            ram_cache_hits = rh, ram_cache_misses = rm, ram_cache_miss_bytes = rb,
            gpu_upload_ns = upload_ns, gpu_gemm_ns = gemm_ns, gpu_dtoh_ns = dtoh_ns, gpu_convert_ns = convert_ns,
            ram_decode_ns = decode_ns, ram_lock_ns = lock_ns,
            embed_gpu_miss, embed_gpu_miss_bytes, embed_ram_miss, embed_ram_miss_bytes,
            attn_gpu_miss, attn_gpu_miss_bytes, attn_ram_miss, attn_ram_miss_bytes,
            mlp_norm_gpu_miss, mlp_norm_gpu_miss_bytes, mlp_norm_ram_miss, mlp_norm_ram_miss_bytes,
            router_gpu_miss, router_gpu_miss_bytes, router_ram_miss, router_ram_miss_bytes,
            experts_gpu_miss, experts_gpu_miss_bytes, experts_ram_miss, experts_ram_miss_bytes,
            lm_head_gpu_miss, lm_head_gpu_miss_bytes, lm_head_ram_miss, lm_head_ram_miss_bytes,
            "forward_batch breakdown"
        );

        logits.chunks(self.cfg.vocab).map(<[f32]>::to_vec).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Row-independent, expert-dependent, and deliberately not just a
    /// scale, so a gather/scatter indexing bug in
    /// `moe_dispatch_grouped_by_expert` would show up as a mismatch
    /// instead of accidentally cancelling out. Stands in for "run this
    /// expert's real SwiGLU" in
    /// `moe_dispatch_grouped_by_expert_matches_naive_per_token_dispatch`
    /// below -- the property under test is the dispatch/gather/scatter
    /// bookkeeping, not SwiGLU's own math (already covered elsewhere by
    /// `ops::tests`).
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

        // Deterministic, not random -- same reasoning as `ops::tests`'
        // `moe_topk` fixtures: reproducible without needing a seeded RNG.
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
    ///
    /// Loads once per test binary run, not once per test (issue #85's
    /// local-test-time measurement): three `#[ignore]`d tests below each
    /// used to call this independently, so `cargo test -- --ignored
    /// --test-threads=1` paid for three separate disk loads of the same
    /// `Qwen3-0.6B` checkpoint -- `OnceLock` makes every caller after the
    /// first just borrow the same loaded model instead.
    fn load_real_model() -> Option<&'static (Qwen3Model, Bpe)> {
        static MODEL: std::sync::OnceLock<Option<(Qwen3Model, Bpe)>> = std::sync::OnceLock::new();
        MODEL
            .get_or_init(|| match Qwen3Model::load("models/Qwen3-0.6B", 1, false, false, gpu::DEFAULT_MAX_VRAM_PCT) {
                Ok(pair) => Some(pair),
                Err(_) => {
                    eprintln!("skipping: models/Qwen3-0.6B not present");
                    None
                }
            })
            .as_ref()
    }

    /// Same property `model.rs`/`gemma.rs`/`qwen2.rs`'s equivalent tests
    /// check: running the forward pass token-by-token through the KV cache
    /// must give the same logits as a single forward pass over the whole
    /// sequence at once. For Qwen3 this also exercises QK-Norm and the
    /// resolved `lm_head.weight`/tied-embedding output head. Dense-only
    /// (`models/Qwen3-0.6B`): the MoE path (issue #65) has no real
    /// checkpoint small enough to test here -- see this module's doc
    /// comment's "MoE" section and `ops::tests::moe_topk_*` for what MoE
    /// coverage exists instead.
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

    /// Issue #64's core correctness property: batching several sequences
    /// into one `forward_batch` call must give each sequence exactly the
    /// logits it would have gotten running alone through `forward`, step
    /// for step -- the whole point of concatenating rows instead of
    /// padding is that no sequence's math is affected by whichever other
    /// sequences happen to share its batch. Two prompts of deliberately
    /// different lengths, each run for a prefill step plus two decode
    /// steps, batched together at every step: this exercises the
    /// variable-length concatenation (and per-item KV cache/`start_pos`)
    /// that a padded-batch design would instead need a mask for.
    ///
    /// `#[ignore]`d for the same reason as the test above.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn batched_forward_matches_sequential_forward_per_item() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks_a: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let toks_b: Vec<usize> = bpe.encode("A completely different, and noticeably longer, prompt about something else entirely").into_iter().map(|t| t as usize).collect();
        assert!(toks_a.len() > 2 && toks_b.len() > 2, "need more than one token each to exercise a multi-token prefill");
        assert_ne!(toks_a.len(), toks_b.len(), "need two differently-sized prompts to exercise concatenation with mismatched lengths");

        // Sequential baseline: each sequence run entirely on its own.
        let mut cache_a = model.new_cache();
        let logits_a_prefill = model.forward(&toks_a, 0, &mut cache_a);
        let logits_a_decode1 = model.forward(&toks_a[0..1], toks_a.len(), &mut cache_a);
        let logits_a_decode2 = model.forward(&toks_a[1..2], toks_a.len() + 1, &mut cache_a);

        let mut cache_b = model.new_cache();
        let logits_b_prefill = model.forward(&toks_b, 0, &mut cache_b);
        let logits_b_decode1 = model.forward(&toks_b[0..1], toks_b.len(), &mut cache_b);
        let logits_b_decode2 = model.forward(&toks_b[1..2], toks_b.len() + 1, &mut cache_b);

        // Batched version: the same three steps, each batching both
        // sequences into one `forward_batch` call.
        let mut bcache_a = model.new_cache();
        let mut bcache_b = model.new_cache();
        let batch_prefill = model.forward_batch(&mut [
            BatchItem { new_toks: &toks_a, start_pos: 0, cache: &mut bcache_a },
            BatchItem { new_toks: &toks_b, start_pos: 0, cache: &mut bcache_b },
        ]);
        let batch_decode1 = model.forward_batch(&mut [
            BatchItem { new_toks: &toks_a[0..1], start_pos: toks_a.len(), cache: &mut bcache_a },
            BatchItem { new_toks: &toks_b[0..1], start_pos: toks_b.len(), cache: &mut bcache_b },
        ]);
        let batch_decode2 = model.forward_batch(&mut [
            BatchItem { new_toks: &toks_a[1..2], start_pos: toks_a.len() + 1, cache: &mut bcache_a },
            BatchItem { new_toks: &toks_b[1..2], start_pos: toks_b.len() + 1, cache: &mut bcache_b },
        ]);

        let check = |name: &str, seq: &[f32], batch: &[f32]| {
            assert_eq!(seq.len(), batch.len());
            for (a, b) in seq.iter().zip(batch.iter()) {
                assert!((a - b).abs() < 1e-2, "{name}: mismatch {a} vs {b}");
            }
        };
        check("prefill a", &logits_a_prefill, &batch_prefill[0]);
        check("prefill b", &logits_b_prefill, &batch_prefill[1]);
        check("decode1 a", &logits_a_decode1, &batch_decode1[0]);
        check("decode1 b", &logits_b_decode1, &batch_decode1[1]);
        check("decode2 a", &logits_a_decode2, &batch_decode2[0]);
        check("decode2 b", &logits_b_decode2, &batch_decode2[1]);
    }

    /// Numeric-parity check against a real reference implementation
    /// (issue #159) -- the property none of this module's other tests
    /// cover: they check internal coherence (incremental matches
    /// single-pass, batched matches sequential) but never compare
    /// against a real model's own logits at all, so none of them would
    /// catch a systematic bug (wrong RoPE base, mis-grouped GQA heads,
    /// a dropped QK-Norm) that still produces coherent-looking, wrong
    /// output. Dense-only, same as this module's other real-weights
    /// tests -- see this module's doc comment's "MoE" section for why.
    ///
    /// Reference values are the top-8 next-token logits the real
    /// Hugging Face `transformers` library computes over
    /// `models/Qwen3-0.6B`, fed the exact token ids `bpe.encode` below
    /// produces for "The quick brown fox" (see
    /// `scripts/reference_logits.py` -- not derived from this crate's
    /// own implementation). `1e-2` tolerance matches the other
    /// real-weights tests above; actual drift measured when these
    /// values were generated was under `0.001` for every entry.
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
            &[(34208, 21.7581), (7784, 16.4738), (26005, 16.3382), (29002, 15.9998), (11, 15.5770), (502, 15.5237), (374, 15.1923), (198, 14.9860)];
        let argmax = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert_eq!(argmax, reference[0].0, "argmax token id differs from the real reference implementation's");
        for &(id, expected) in reference {
            assert!((logits[id] - expected).abs() < 1e-2, "token {id}: quern={} reference={expected}", logits[id]);
        }
    }

    /// `moe_single_token` (issue #101) restructures how a lone decode
    /// step's selected experts get dispatched -- `moe_topk`'s own
    /// weight-descending order, instead of `moe_dispatch_grouped_by_
    /// expert`'s ascending-expert_idx order it replaces for this case
    /// (see that function's own doc comment for why that reordering is
    /// expected, not a bug) -- so this checks the two paths
    /// *conceptually* agree, not that they're bit-exact. No real MoE
    /// checkpoint is small enough to load here (same limit
    /// `incremental_forward_matches_single_pass_forward` notes above),
    /// so this builds a synthetic MoE layer out of `models/Qwen3-0.6B`'s
    /// own real dense MLP tensors instead: every layer in a dense
    /// checkpoint shares one `intermediate_size`, so a handful of
    /// *different* layers' real `mlp.{gate,up,down}_proj.weight`
    /// tensors are valid, genuinely different-data stand-ins for
    /// "experts" of a uniform shape -- enough to exercise the real
    /// `self.tensor`/`self.swiglu` calls `moe_single_token` actually
    /// makes, not just a closure standing in for them the way
    /// `moe_dispatch_grouped_by_expert_matches_naive_per_token_dispatch`
    /// above does. Runs on the CPU fallback path regardless of
    /// `--features gpu` (no GPU on this machine, see this module's own
    /// doc comment) -- `moe_single_token_batched_gpu_matches_cpu` below
    /// covers the GPU path itself.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn moe_single_token_matches_grouped_dispatch_at_batch_size_one() {
        let Some((model, _bpe)) = load_real_model() else { return };
        let d = model.cfg.d;
        let num_experts = 4.min(model.cfg.layers);
        assert!(num_experts >= 2, "need at least 2 layers to build distinct synthetic experts");
        let moe = MoeConfig { num_experts_per_tok: 2, moe_ff: model.cfg.ff, norm_topk_prob: true };
        let experts: Vec<SwiGluWeights> = (0..num_experts)
            .map(|l| {
                let p = format!("model.layers.{l}.");
                SwiGluWeights { gate_w: format!("{p}mlp.gate_proj.weight"), up_w: format!("{p}mlp.up_proj.weight"), down_w: format!("{p}mlp.down_proj.weight") }
            })
            .collect();

        // A deterministic hidden-state row and router logits -- not an
        // actual router output (there's no real router weight to read
        // for a synthetic layer like this), just plausible-shaped input
        // data to drive the same dispatch math both paths share.
        let h_row: Vec<f32> = (0..d).map(|i| ((i % 17) as f32) * 0.21 - 1.5).collect();
        let router_logits: Vec<f32> = (0..num_experts).map(|i| ((i * 5 % 7) as f32) * 0.9 - 2.0).collect();

        let single = model.moe_single_token(0, &h_row, d, &router_logits, &moe, &experts);

        // Issue #161 diagnostic: this call must have recorded exactly
        // this token's own top-k picks under layer_idx=0, each counted
        // once -- the same picks `moe_topk` itself would compute from
        // the same router logits.
        let expected_picks = moe_topk(&router_logits, moe.num_experts_per_tok, moe.norm_topk_prob);
        let recorded = model.expert_picks.lock().unwrap();
        assert_eq!(recorded.len(), expected_picks.len(), "one (layer, expert) entry per pick, no double-counting");
        for &(expert_idx, _) in &expected_picks {
            assert_eq!(recorded.get(&(0, expert_idx)), Some(&1), "expert {expert_idx} should be recorded once under layer 0");
        }
        drop(recorded);

        let grouped = moe_dispatch_grouped_by_expert(&h_row, 1, d, &router_logits, num_experts, moe.num_experts_per_tok, moe.norm_topk_prob, |expert_idx, gathered, rows| {
            model.swiglu(gathered, rows, d, moe.moe_ff, &experts[expert_idx])
        });

        assert_eq!(single.len(), grouped.len());
        for (a, b) in single.iter().zip(grouped.iter()) {
            assert!((a - b).abs() < 1e-3, "mismatch: {a} vs {b}");
        }
    }

    /// GPU-only counterpart to the test above: `moe_single_token_batched_gpu`
    /// must produce the same result as the CPU fallback it stands in
    /// for, on real weights. Same skip/availability posture as
    /// `gpu.rs`'s own GPU-gated tests -- this only actually *runs* on a
    /// machine with both the `gpu` feature compiled in and a real CUDA
    /// device, neither of which this project's own dev machine has (see
    /// `gpu.rs`'s module doc comment); `docs/benchmarks/` is where a run
    /// on rented hardware gets recorded instead.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    #[cfg(feature = "gpu")]
    fn moe_single_token_batched_gpu_matches_cpu() {
        if !gpu::available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let Some((cpu_model, _bpe)) = load_real_model() else { return };
        let Ok((gpu_model, _bpe2)) = Qwen3Model::load("models/Qwen3-0.6B", 1, false, true, gpu::DEFAULT_MAX_VRAM_PCT) else {
            panic!("models/Qwen3-0.6B present (per load_real_model above) but failed to load with --gpu");
        };
        let d = cpu_model.cfg.d;
        let num_experts = 4.min(cpu_model.cfg.layers);
        assert!(num_experts >= 2, "need at least 2 layers to build distinct synthetic experts");
        let moe = MoeConfig { num_experts_per_tok: 2, moe_ff: cpu_model.cfg.ff, norm_topk_prob: true };
        let experts: Vec<SwiGluWeights> = (0..num_experts)
            .map(|l| {
                let p = format!("model.layers.{l}.");
                SwiGluWeights { gate_w: format!("{p}mlp.gate_proj.weight"), up_w: format!("{p}mlp.up_proj.weight"), down_w: format!("{p}mlp.down_proj.weight") }
            })
            .collect();
        let h_row: Vec<f32> = (0..d).map(|i| ((i % 17) as f32) * 0.21 - 1.5).collect();
        let router_logits: Vec<f32> = (0..num_experts).map(|i| ((i * 5 % 7) as f32) * 0.9 - 2.0).collect();

        let picks = moe_topk(&router_logits, moe.num_experts_per_tok, moe.norm_topk_prob);
        let cpu_down: Vec<Vec<f32>> = picks.iter().map(|&(e, _)| cpu_model.swiglu(&h_row, 1, d, moe.moe_ff, &experts[e])).collect();
        let gpu_down = gpu_model
            .moe_single_token_batched_gpu(&h_row, d, moe.moe_ff, &picks, &experts)
            .expect("--gpu active and available() true above, so the batched GPU path must actually run");

        assert_eq!(cpu_down.len(), gpu_down.len());
        for (cpu_row, gpu_row) in cpu_down.iter().zip(gpu_down.iter()) {
            for (c, g) in cpu_row.iter().zip(gpu_row.iter()) {
                assert!((c - g).abs() < 1e-3, "expected {c}, got {g}");
            }
        }
    }
}
