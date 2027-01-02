//! gpt-oss-20b (decoder-only: YaRN RoPE + plain RMSNorm + GQA with
//! alternating sliding-window/full attention and per-head learned
//! attention sinks + fused-tensor MoE with a clamped SwiGLU), loaded from
//! a folder with `config.json` + `tokenizer.json` + `model.safetensors*`.
//! Issue #134. The official `openai/gpt-oss-20b` checkpoint ships its
//! expert weights MXFP4-quantized (`quantization_config.quant_method:
//! "mxfp4"`), which this project's loader can't decode -- load a BF16
//! mirror instead (same tensor names/shapes, confirmed real, documented
//! in `docs/models/gpt-oss.md`): e.g. `unsloth/gpt-oss-20b-BF16`.
//!
//! Verified directly against Hugging Face `transformers`' own
//! `modeling_gpt_oss.py`/`configuration_gpt_oss.py` and against the real
//! `openai/gpt-oss-20b` `config.json` and the BF16 mirror's
//! `model.safetensors.index.json`/safetensors headers (all fetched
//! directly), not from memory alone.
//!
//! Architecture, differences from Qwen3 (`qwen3.rs`), which this is
//! otherwise closest to (GQA + RoPE + MoE):
//!
//! - **Attention bias**: every one of q/k/v/o carries a `.bias` tensor
//!   (`attention_bias: true`) -- Qwen2's bias pattern (`ops::add_bias`),
//!   not Qwen3's "no bias anywhere".
//! - **Attention sinks**: a per-layer, per-head learned scalar
//!   (`self_attn.sinks`, `[heads]`) appended as one extra (valueless)
//!   logit before softmax -- see `ops::causal_gqa_attention`'s own
//!   `sinks` parameter (added for this issue) for the exact placement,
//!   confirmed against `eager_attention_forward`'s real
//!   `combined_logits = cat([attn_weights, sinks]); probs =
//!   softmax(combined_logits); scores = probs[..., :-1]` (the sink's own
//!   softmax weight is dropped, never multiplied into a value row).
//! - **Alternating sliding-window/full attention**: `layer_types[l]`
//!   (`"sliding_attention"` or `"full_attention"`) resolved once per
//!   layer at load, not assumed -- every even layer index is
//!   `sliding_attention` with `sliding_window: 128` on the real
//!   checkpoint, every odd one `full_attention`, but this reads the real
//!   per-layer list rather than assuming that alternation holds. See
//!   `ops::causal_gqa_attention`'s own `window` parameter -- `kv_idx >
//!   q_idx - sliding_window` confirmed directly against `transformers`'
//!   `masking_utils.sliding_window_overlay`.
//! - **YaRN RoPE** (`rope_scaling.rope_type: "yarn"`), not Llama 3's
//!   scheme -- see `ops::YarnRopeScaling`'s own doc comment for the full
//!   derivation, including its `attention_factor` ("mscale"), resolved
//!   once here at load time (`0.1 * ln(factor) + 1.0`, `yarn_get_mscale`'s
//!   default case) since gpt-oss's own config never sets it explicitly.
//! - **No QK-Norm**: unlike Qwen3, Q/K go straight from their linear
//!   projection into RoPE (confirmed: no `q_norm`/`k_norm` tensor in the
//!   real checkpoint).
//! - **MoE on every layer, fused per-layer tensors, no dense layers at
//!   all**: unlike Qwen3 (`mlp.experts.{e}.{gate,up,down}_proj.weight`,
//!   one tensor per expert, with some checkpoints mixing dense and MoE
//!   layers), gpt-oss has exactly one choice -- MoE, unconditionally,
//!   every layer -- and each layer's experts are fused into one tensor
//!   spanning all of them: `mlp.experts.gate_up_proj` (`[num_experts,
//!   hidden_size, 2*intermediate_size]`) and `mlp.experts.down_proj`
//!   (`[num_experts, intermediate_size, hidden_size]`), each with its own
//!   per-expert bias (`gate_up_proj_bias`/`down_proj_bias`). Both are
//!   stored **"un-transposed"** (`[in, out]`, confirmed from the real
//!   `GptOssExperts.forward`'s plain, non-transposed `current_state @
//!   self.gate_up_proj[expert_idx]`) -- the opposite convention from
//!   every other weight tensor in this project (`matmul_wt`/
//!   `gpu::Matmul::matmul_wt_*` everywhere else assume `[out, in]`).
//!   `GptOssModel::expert_mlp` transposes just the one selected expert's
//!   own slice on demand (`transpose_expert_slice`), not the whole fused
//!   tensor eagerly -- see that function's own doc comment for why.
//! - **Clamped SwiGLU with even/odd-interleaved gate/up, not
//!   first-half/second-half**: `gate, up = gate_up[..., ::2],
//!   gate_up[..., 1::2]`; `gate = min(gate, limit)`; `up = clamp(up,
//!   -limit, limit)`; `glu = gate * sigmoid(gate * alpha)`; `out = (up +
//!   1) * glu` -- `limit`/`alpha` are `swiglu_limit`/`swiglu_alpha` in
//!   `config.json`; the latter is absent from every real config seen so
//!   far (including this one), so its class default, `1.702` (confirmed
//!   from `configuration_gpt_oss.py` directly), is used when it's absent.
//! - **Router has a bias too**: `mlp.router.weight`/`mlp.router.bias`,
//!   confirmed from the real checkpoint -- `ops::add_bias` after the
//!   router's own `matmul_wt`. Routing itself (`topk` then
//!   `softmax`-over-just-the-top-k) is mathematically identical to
//!   `ops::moe_topk(logits, top_k, norm_topk_prob=true)` (softmax over
//!   *all* experts, truncate to the top `k`, renormalize) -- the common
//!   softmax denominator cancels -- so no new routing code was needed,
//!   just a plain reuse of `moe_topk` with `norm_topk_prob` hardcoded
//!   `true` (gpt-oss's own router always renormalizes; there's no such
//!   config flag to read here, unlike Qwen3's).
//! - **`lm_head.weight` is its own tensor, never tied**:
//!   `tie_word_embeddings: false` on the real config, and a real,
//!   separate `lm_head.weight` tensor confirmed in the checkpoint --
//!   unlike Qwen3's defensive "fall back to the embedding when there's no
//!   separate tensor", this always resolves `lm_head.weight` directly and
//!   fails loudly at load if it's ever missing.
//! - **Single-sequence `forward` only, no `forward_batch`**:
//!   continuous/dynamic batching (issue #64) is an explicit,
//!   optional-per-family addition on top of the base single-sequence
//!   contract every family (including this one) already satisfies --
//!   `generate.rs` falls back to sequential per-request `forward` calls
//!   for any family without a `forward_batch`, same as Gemma/GPT-2 today.
//! - Tokenizer: `Bpe::load_gpt_oss`/`pretokenize_gpt_oss` (see `bpe.rs`'s
//!   doc comment) -- gpt-oss's own `o200k`-style regex, embedded
//!   vocab/merges like Llama 3's own single-`tokenizer.json` format, but
//!   no token auto-prepended (`ByteLevel` post-processor).
//!
//! KV cache and incremental decoding work exactly as for every other
//! family: `forward` only processes the new tokens, starting at
//! `start_pos` -- sliding-window attention only changes how far back a
//! query looks, not what the cache stores (the `full_attention` layers
//! still need the whole history cached).

use crate::text::bpe::Bpe;
use crate::gpu;
use crate::hw;
use crate::json;
use crate::ops::{add_bias, add_in_place, moe_dispatch_grouped_by_expert, moe_topk, RopeScaling, YarnRopeScaling};
use crate::weights::mxfp4::Mxfp4ExpertTensor;
use crate::weights::safetensors::{ModelWeights, TensorView};
use rayon::prelude::*;
use std::fs;
use std::time::Instant;

pub struct GptOssConfig {
    pub vocab: usize,
    pub ctx: usize,
    pub d: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub layers: usize,
    /// Expert FFN width (`intermediate_size` in `config.json`) -- gpt-oss
    /// has no separate dense `intermediate_size`, since every layer is
    /// MoE (see this module's doc comment).
    pub ff: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub eos_token_id: u32,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    pub swiglu_limit: f32,
    pub swiglu_alpha: f32,
    /// Always `RopeScaling::Yarn` for this family -- see this module's
    /// doc comment's "YaRN RoPE" bullet.
    pub rope_scaling: RopeScaling,
}

/// Holds tensor *names*, not decoded data -- same reasoning as GPT-2's
/// `Layer` (see `model.rs`'s module docs). `gate_up_w`/`down_w` name the
/// *whole* fused, all-experts tensor (see this module's doc comment's
/// "MoE" section) -- never resolved via `tensor`/`get_f32_view`, only
/// ever sliced one expert's row at a time via `tensor_row`/`get_f32_row`.
struct Layer {
    ln1_w: String,
    q_w: String,
    q_b: String,
    k_w: String,
    k_b: String,
    v_w: String,
    v_b: String,
    o_w: String,
    o_b: String,
    sinks_w: String,
    /// `Some(sliding_window)` for a `"sliding_attention"` layer, `None`
    /// for `"full_attention"` -- resolved once here from `layer_types[l]`
    /// (see this module's doc comment), not re-read at every forward call.
    window: Option<usize>,
    ln2_w: String,
    router_w: String,
    router_b: String,
    gate_up_w: String,
    gate_up_b: String,
    down_w: String,
    down_b: String,
    /// `Some` when this layer's checkpoint stores `gate_up_w`/`down_w`
    /// MXFP4-packed (`<name>_blocks`/`<name>_scales`, issue #134 point
    /// 3 -- see `weights::mxfp4`'s own module doc comment) rather than
    /// as a plain BF16/F32 tensor under that exact name. `None` for
    /// every checkpoint this project has ever actually loaded before
    /// this field existed (the BF16 mirror): `tensor_row`/
    /// `tensor_bf16_bits_row` behave exactly as before whenever both of
    /// these stay `None`, which is the only case any existing test
    /// exercises.
    gate_up_mxfp4: Option<Mxfp4ExpertTensor>,
    down_mxfp4: Option<Mxfp4ExpertTensor>,
}

/// Detects whether `name` is stored as MXFP4-packed `<name>_blocks`/
/// `<name>_scales` instead of the plain tensor `GptOssModel::load`'s
/// usual `get_f32_row` validation (right after the layer-building loop
/// this is called from) expects. `Ok(None)` whenever the plain tensor
/// is present (every checkpoint this project has ever actually loaded
/// before this function existed, i.e. the BF16 mirror) *or* when
/// neither form exists at all (that case is left to the validation
/// loop's own `get_f32_row(name, ...)` call to report as "missing",
/// exactly as it always has -- this function only ever turns a
/// genuinely-missing tensor into `Ok(None)`, never swallows it as a
/// false negative for the MXFP4 case). `Err` only for a checkpoint
/// whose `_blocks`/`_scales` exist but don't pass
/// [`Mxfp4ExpertTensor::validate`]'s own dtype/shape/byte-length
/// checks -- failing loudly here, at load time, instead of reading as
/// "must be the plain-tensor case" and panicking much later inside
/// `forward`.
fn resolve_mxfp4_expert_tensor(tensors: &ModelWeights, name: &str, num_experts: usize, out_features: usize, in_features: usize) -> Result<Option<Mxfp4ExpertTensor>, String> {
    if tensors.tensor_info(name).is_ok() {
        return Ok(None);
    }
    let blocks_name = format!("{name}_blocks");
    if tensors.tensor_info(&blocks_name).is_err() {
        return Ok(None);
    }
    let scales_name = format!("{name}_scales");
    Mxfp4ExpertTensor::validate(tensors, &blocks_name, &scales_name, num_experts, out_features, in_features).map(Some)
}

pub struct GptOssModel {
    pub cfg: GptOssConfig,
    tensors: ModelWeights,
    layers: Vec<Layer>,
    /// GPU/CPU matmul dispatch -- see `gpu::Matmul`'s own doc comment.
    /// Every `ops::matmul_wt` call in this file goes through this instead,
    /// including the per-expert projections (see `expert_mlp`).
    matmul: gpu::Matmul,
    /// `Some` only when `QUERN_GPT_OSS_MOE_KEY_DIAG` is set at `load()`
    /// time -- see [`MoeKeyDiag`]'s own doc comment. Boxed so `None`
    /// (the default) costs this struct nothing beyond one pointer-sized
    /// tag, instead of inlining `MoeKeyDiag`'s own several
    /// `Mutex`-guarded `HashMap`/`HashSet` fields into every
    /// `GptOssModel` regardless of whether this is ever turned on
    /// (`clippy::large_enum_variant` on `generate.rs`'s `LoadedModel`
    /// caught this growing too large to stay inline once the locality
    /// diagnostic's own two extra maps were added). Every call site
    /// below checks it with `if let Some(diag) = &self.moe_key_diag`
    /// before doing any of its own, otherwise-skipped extra cache-lock
    /// work.
    moe_key_diag: Option<Box<MoeKeyDiag>>,
    /// Issue #134's direct-BF16 GPU GEMM path (see
    /// `gpu::Matmul::try_matmul_wt_batched_cached_bf16_native`'s own doc
    /// comment), opt-in via `QUERN_GPT_OSS_BF16_NATIVE_GEMM`, checked
    /// once at `load()` time like `moe_key_diag`'s own env var. `false`
    /// (the default) means every call site below behaves exactly as it
    /// did before this field existed -- this is a plain `bool`, not an
    /// `Option`, since unlike `MoeKeyDiag` there is no extra per-call
    /// state to avoid allocating when it's off, just a branch.
    bf16_native_gemm: bool,
    /// Issue #134 point 3 step 2's real GPU kernel for MXFP4-backed
    /// experts (see `gpu::Matmul::try_matmul_wt_batched_cached_mxfp4_native`'s
    /// own doc comment), opt-in via `QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL`,
    /// checked once at `load()` time like `bf16_native_gemm`'s own env
    /// var, and tried *before* it at every call site: an MXFP4-backed
    /// expert's `expert_tensor_bf16_bits_row` always returns `None`
    /// (see that method's own doc comment), so `bf16_native_gemm`
    /// would bow out for it anyway today -- trying this path first is
    /// just trying the one that actually applies before the one that
    /// doesn't, not resolving a real race between the two. `false`
    /// (the default) means every call site below behaves exactly as
    /// it did before this field existed.
    mxfp4_native_kernel: bool,
    /// Always-on, CPU-only-path counterpart to the GPU path's own
    /// `prep_ns`/`gemm_ns` split (see `gpu::GpuMatmul`'s doc comment):
    /// `expert_mlp`'s `!self.matmul.is_gpu_active()` branch times its
    /// own `tensor_row` call (the BF16->F32 decode of that expert's
    /// whole row, uncached on this path -- see `tensor_row`'s own doc
    /// comment) separately from the `ops::matmul` call that follows it,
    /// so a real CPU run can show how much of its own wall-clock time
    /// is decode vs. actual compute, the same question `prep_ns` answers
    /// on the GPU side. Cheap enough (two `Instant::now()` calls per
    /// expert projection) to leave on unconditionally, unlike
    /// `MoeKeyDiag`.
    cpu_moe_decode_ns: std::sync::atomic::AtomicU64,
    cpu_moe_matmul_ns: std::sync::atomic::AtomicU64,
    /// Per-thread (`RUSAGE_THREAD`, not `RUSAGE_SELF` -- a Copilot-review
    /// request on the first version of this profiling pass: separate
    /// out real disk I/O from pure in-memory BF16->F32 conversion, which
    /// `cpu_moe_decode_ns` alone can't tell apart) minor/major page-fault
    /// deltas across the same `tensor_row` calls `cpu_moe_decode_ns`
    /// times: a minor fault means the page was already in the OS page
    /// cache, just not yet mapped into this process; a major fault means
    /// a real read from disk. `RUSAGE_THREAD`, not the process-wide
    /// `RUSAGE_SELF`, so this stays meaningful even if `quern serve
    /// --max-concurrent` runs more than one request's own forward pass
    /// at once on this model -- still only correct for a single-
    /// sequence, single-shot profiling run like this diagnostic is meant
    /// for, same caveat as `MoeKeyDiag`'s own.
    cpu_moe_decode_minflt: std::sync::atomic::AtomicU64,
    cpu_moe_decode_majflt: std::sync::atomic::AtomicU64,
}

/// `(minor, major)` page-fault counts for the calling thread so far
/// (`getrusage(RUSAGE_THREAD, ...)`), for `cpu_moe_decode_minflt`/
/// `cpu_moe_decode_majflt` to diff across a `tensor_row` call.
/// `RUSAGE_THREAD` is Linux-specific -- not in `libc`'s own macOS
/// bindings, let alone Windows' -- and this project's CI builds and
/// tests the plain (non-`--gpu`) configuration on `windows-latest`
/// (`.github/workflows/ci.yml`), the exact build this function's only
/// caller (`expert_mlp`'s CPU-only branch) runs under. `(0, 0)`
/// everywhere else: both counters this feeds are diagnostic-only and
/// already read as "this platform doesn't support it" elsewhere in
/// this same function (the `rc != 0` case below).
#[cfg(target_os = "linux")]
fn thread_page_faults() -> (u64, u64) {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_THREAD, &mut usage) };
    if rc != 0 {
        return (0, 0);
    }
    (usage.ru_minflt as u64, usage.ru_majflt as u64)
}

#[cfg(not(target_os = "linux"))]
fn thread_page_faults() -> (u64, u64) {
    (0, 0)
}

/// Opt-in (env var `QUERN_GPT_OSS_MOE_KEY_DIAG`, checked once at
/// `load()`), classifies every GPU weight-cache miss the MoE dispatch
/// sees into one of three disjoint causes the aggregate `hit_rate`
///
/// Every call site skips `record` entirely for an MXFP4-backed expert
/// (`layer.gate_up_mxfp4`/`down_mxfp4` is `Some`): this diagnostic's
/// `resident` bit comes from [`gpu::Matmul::gpu_cache_contains_bf16`],
/// which only ever answers for the BF16 weight cache, while an
/// MXFP4-backed tensor always takes the F32 cache path instead (its
/// `expert_tensor_bf16_bits_row` always returns `None`). Recording
/// anyway would misreport every resident MXFP4 expert as a fresh
/// miss, and count its byte length as the BF16 size instead of the
/// real F32 size actually uploaded -- disabled here rather than fixed,
/// until this diagnostic gets its own F32-cache-aware accounting.
/// this module already logs can't tell apart on its own (issue #134,
/// from a Copilot review of a 73.7% figure measured on a real RunPod
/// run): a `cold` miss (this *logical* expert -- the same `(layer_idx,
/// is_down, expert_idx)`, regardless of which cache key format asked
/// for it) has never been loaded at all yet in this run; a
/// `cross_layout` miss (this logical expert *was* already loaded, just
/// under the *other* layout's own key -- `expert_mlp`'s prefill-time
/// transposed key vs `moe_single_token_batched_gpu`'s own `.native`
/// decode-time key for the same expert -- specifically the "two
/// copies of the same expert" cost a future layout-unification fix
/// would eliminate); or a real `eviction` miss (this *exact* key was
/// already loaded once under this same layout, and has since been
/// pushed out of the GPU cache's own budget to make room for
/// something else, the one cause a bigger cache budget or a smarter
/// eviction policy could actually help with).
///
/// Deliberately gated behind an explicit opt-in, not left always-on
/// like this module's existing per-category timing counters: every
/// classification needs its own extra GPU-cache-lock peek
/// ([`gpu::Matmul::gpu_cache_contains_bf16`]) on top of the real
/// dispatch call for that same key, plus two more `Mutex`-guarded
/// `HashSet` lookups -- real, measurable overhead a production (or
/// even an ordinary benchmarking) run shouldn't pay by default.
/// `Mutex`, not `RefCell`: `forward_batch` can run on a shared
/// `GptOssModel` from multiple threads at once under `quern serve
/// --max-concurrent`, and this diagnostic has to be safe there too,
/// even though nobody has yet measured whether its own lock
/// contention is acceptable under real concurrency -- it's meant for
/// a single-sequence, single-shot profiling run like every other
/// `RUST_LOG=debug` breakdown in this module, not left on in a
/// deployed server.
#[derive(Default)]
struct MoeKeyDiag {
    seen_physical_keys: std::sync::Mutex<std::collections::HashSet<String>>,
    seen_logical_experts: std::sync::Mutex<std::collections::HashSet<(usize, bool, usize)>>,
    cold_misses: std::sync::atomic::AtomicU64,
    cold_miss_bytes: std::sync::atomic::AtomicU64,
    cross_layout_misses: std::sync::atomic::AtomicU64,
    cross_layout_miss_bytes: std::sync::atomic::AtomicU64,
    eviction_misses: std::sync::atomic::AtomicU64,
    eviction_miss_bytes: std::sync::atomic::AtomicU64,
    /// Expert-selection locality (issue #134's follow-up to the
    /// cross_layout fix: before touching the GPU cache's eviction
    /// policy or its budget, find out whether real routing has any
    /// locality a smarter policy could actually exploit, or whether
    /// each decode step's `top_k`-of-`num_local_experts` picks are
    /// close enough to uniform-random that only a bigger budget would
    /// help). Keyed by `(layer_idx, expert_idx)`, counting every pick
    /// regardless of hit/miss -- unlike the fields above, this is about
    /// the router's own behavior, not the cache's.
    selection_counts: std::sync::Mutex<std::collections::HashMap<(usize, usize), u64>>,
    /// This step's picked `expert_idx`s per `layer_idx`, as of the last
    /// `record_selection` call for that layer -- compared against the
    /// *next* call for the same layer to measure step-to-step reuse.
    last_step_picks: std::sync::Mutex<std::collections::HashMap<usize, Vec<usize>>>,
    total_picks: std::sync::atomic::AtomicU64,
    /// Of `total_picks`, how many were also present in that same
    /// layer's immediately preceding step's own pick set -- a
    /// zero-vs-nonzero answer to "is there exploitable temporal
    /// locality," not just "is routing concentrated on a few experts
    /// overall" (`selection_counts` answers that second question).
    reused_from_prev_step: std::sync::atomic::AtomicU64,
    /// The full ordered sequence of `record` calls -- `(key, byte_len,
    /// was_hit)`, in call order, every one of them, not just the
    /// misses -- so a real run's cache behavior can be replayed offline
    /// against a *different* eviction policy at the *same* budget
    /// (issue #134's follow-up to the locality fields above: a 46.1%
    /// step-to-step reuse rate shows locality exists, but not that any
    /// particular alternative to plain LRU would actually turn more of
    /// it into hits -- that needs a real trace-based simulation, not a
    /// guess). `trace_log_pos` tracks how much of this `Vec` the
    /// caller's own debug-log line has already emitted, so each
    /// `forward_batch` call logs only the entries added since the
    /// previous one (same delta-logging shape as every other
    /// per-call field in this module), not the whole trace over again.
    access_trace: std::sync::Mutex<Vec<(String, u64, bool)>>,
    trace_log_pos: std::sync::atomic::AtomicUsize,
}

impl MoeKeyDiag {
    /// Pure classification logic, independent of any real GPU cache --
    /// `resident` is the caller's own already-resolved "is `key`
    /// currently in the GPU BF16 cache" answer (a real
    /// `gpu_cache_contains_bf16`-backed check in production, a fixed
    /// `bool` in this method's own unit tests below), kept as a plain
    /// parameter instead of this method reaching into the GPU cache
    /// itself so the three-way classification is unit-testable without
    /// `--features gpu` or a real device at all. Call *before* the
    /// real dispatch call for this same `key` -- calling it after would
    /// see the cache already updated by that call and misclassify
    /// every miss as a hit.
    fn record(&self, key: &str, logical: (usize, bool, usize), byte_len: u64, resident: bool) {
        self.access_trace.lock().unwrap().push((key.to_string(), byte_len, resident));
        if resident {
            return;
        }
        let key_seen_before = {
            let mut keys = self.seen_physical_keys.lock().unwrap();
            !keys.insert(key.to_string())
        };
        let expert_seen_before = {
            let mut experts = self.seen_logical_experts.lock().unwrap();
            !experts.insert(logical)
        };
        use std::sync::atomic::Ordering::Relaxed;
        if key_seen_before {
            // This exact key was resolved before (by definition, that
            // earlier resolution must have landed it in the cache) and
            // is missing now -- it was evicted since.
            self.eviction_misses.fetch_add(1, Relaxed);
            self.eviction_miss_bytes.fetch_add(byte_len, Relaxed);
        } else if expert_seen_before {
            // First time *this* key was asked for, but this logical
            // expert was already loaded under its other layout's key.
            self.cross_layout_misses.fetch_add(1, Relaxed);
            self.cross_layout_miss_bytes.fetch_add(byte_len, Relaxed);
        } else {
            // Neither this key nor this logical expert, under any
            // layout, has ever been asked for before in this run.
            self.cold_misses.fetch_add(1, Relaxed);
            self.cold_miss_bytes.fetch_add(byte_len, Relaxed);
        }
    }

    /// `(cold_misses, cold_miss_bytes, cross_layout_misses,
    /// cross_layout_miss_bytes, eviction_misses, eviction_miss_bytes)`,
    /// cumulative since this struct was created.
    fn snapshot(&self) -> (u64, u64, u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.cold_misses.load(Relaxed),
            self.cold_miss_bytes.load(Relaxed),
            self.cross_layout_misses.load(Relaxed),
            self.cross_layout_miss_bytes.load(Relaxed),
            self.eviction_misses.load(Relaxed),
            self.eviction_miss_bytes.load(Relaxed),
        )
    }

    /// Records one decode step's `top_k` picks for `layer_idx` (the
    /// router's own output, before any cache lookup) -- call once per
    /// layer per decode step, regardless of hit/miss. Pure logic, no
    /// GPU or real cache involved, same reasoning as `record`.
    fn record_selection(&self, layer_idx: usize, expert_idxs: &[usize]) {
        {
            let mut counts = self.selection_counts.lock().unwrap();
            for &e in expert_idxs {
                *counts.entry((layer_idx, e)).or_insert(0) += 1;
            }
        }
        let reused = {
            let mut last = self.last_step_picks.lock().unwrap();
            let reused = last.get(&layer_idx).map_or(0, |prev| expert_idxs.iter().filter(|e| prev.contains(e)).count());
            last.insert(layer_idx, expert_idxs.to_vec());
            reused
        };
        use std::sync::atomic::Ordering::Relaxed;
        self.total_picks.fetch_add(expert_idxs.len() as u64, Relaxed);
        self.reused_from_prev_step.fetch_add(reused as u64, Relaxed);
    }

    /// `(total_picks, reused_from_prev_step, distinct_experts_touched,
    /// max_single_expert_picks)` -- the last two describe
    /// *concentration* (how few `(layer_idx, expert_idx)` pairs account
    /// for how many picks), the first two describe *temporal* locality
    /// (would a recency-aware policy, not just a bigger budget, help).
    fn locality_snapshot(&self) -> (u64, u64, usize, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let counts = self.selection_counts.lock().unwrap();
        let distinct = counts.len();
        let max_count = counts.values().copied().max().unwrap_or(0);
        (self.total_picks.load(Relaxed), self.reused_from_prev_step.load(Relaxed), distinct, max_count)
    }

    /// Every `(key, byte_len, was_hit)` entry `record` has pushed to
    /// `access_trace` since the last call to this method, formatted as
    /// `key,byte_len,hit;key,byte_len,hit;...` (`hit` is `1`/`0`) --
    /// `;`/`,` never appear in a real cache key (see this module's own
    /// `#{expert}.native`-style key format), so no escaping is needed.
    /// Empty string if nothing new since the last call. Advances
    /// `trace_log_pos` as a side effect -- call once per `forward_batch`
    /// invocation, same as every other delta-logged field here, not
    /// from more than one place.
    fn trace_delta_str(&self) -> String {
        use std::sync::atomic::Ordering::Relaxed;
        let trace = self.access_trace.lock().unwrap();
        let pos = self.trace_log_pos.load(Relaxed);
        let delta = &trace[pos.min(trace.len())..];
        let s = delta.iter().map(|(k, b, hit)| format!("{k},{b},{}", u8::from(*hit))).collect::<Vec<_>>().join(";");
        self.trace_log_pos.store(trace.len(), Relaxed);
        s
    }
}

#[cfg(test)]
mod moe_key_diag_tests {
    use super::MoeKeyDiag;

    /// The three categories are mutually exclusive and exhaustive over
    /// a hand-picked sequence of calls that deliberately exercises all
    /// three, plus the `resident` (not-a-miss-at-all) short circuit --
    /// no GPU or real cache involved, just `record`'s own `resident`
    /// parameter standing in for one.
    #[test]
    fn record_classifies_cold_cross_layout_eviction_and_resident_correctly() {
        let diag = MoeKeyDiag::default();
        // 1. First-ever touch of this logical expert, under its
        //    native key: cold.
        diag.record("0.gate_up#5.native", (0, false, 5), 100, false);
        // 2. Same logical expert, now asked for under the *other*
        //    layout's key (never requested before): cross-layout.
        diag.record("0.gate_up#5", (0, false, 5), 100, false);
        // 3. A cache hit for some unrelated key: not a miss at all,
        //    must not be classified or counted as anything.
        diag.record("1.down#2.native", (1, true, 2), 50, true);
        // 4. The *same* key as step 1, asked for again and missing
        //    this time: genuine eviction (that key was seen before).
        diag.record("0.gate_up#5.native", (0, false, 5), 100, false);
        // 5. A brand new key/expert never seen before: cold again.
        diag.record("2.down#7.native", (2, true, 7), 75, false);

        let (cold, cold_bytes, cross, cross_bytes, evict, evict_bytes) = diag.snapshot();
        assert_eq!(cold, 2, "steps 1 and 5");
        assert_eq!(cold_bytes, 175);
        assert_eq!(cross, 1, "step 2");
        assert_eq!(cross_bytes, 100);
        assert_eq!(evict, 1, "step 4");
        assert_eq!(evict_bytes, 100);
    }

    /// Step 1 (layer 0): picks {1,2,3} -- no previous step for this
    /// layer, so 0 reused. Step 2 (layer 0): picks {2,3,4} -- 2 of
    /// these (2 and 3) were in step 1's own set, so 2 reused. Step 1
    /// (layer 1, interleaved to confirm per-layer state doesn't leak
    /// across layers): picks {1,2,3} again -- still 0 reused, since
    /// layer 1 has no history of its own yet. `distinct` counts
    /// `(layer_idx, expert_idx)` pairs, so layer 0's expert 2 and layer
    /// 1's expert 2 are two different entries.
    #[test]
    fn record_selection_tracks_concentration_and_step_to_step_reuse_per_layer() {
        let diag = MoeKeyDiag::default();
        diag.record_selection(0, &[1, 2, 3]);
        diag.record_selection(0, &[2, 3, 4]);
        diag.record_selection(1, &[1, 2, 3]);

        let (total_picks, reused, distinct, max_count) = diag.locality_snapshot();
        assert_eq!(total_picks, 9, "3 picks x 3 calls");
        assert_eq!(reused, 2, "only the layer-0 step-2 call has any history to reuse from");
        // (0,1):1 (0,2):2 (0,3):2 (0,4):1 (1,1):1 (1,2):1 (1,3):1 -- 7 distinct pairs.
        assert_eq!(distinct, 7);
        assert_eq!(max_count, 2, "(0,2) and (0,3) were each picked twice");
    }

    /// Two `record` calls (a resident hit, then a real miss), one
    /// `trace_delta_str` call in between to confirm it only emits
    /// what's new since the *previous* call (the resident hit is
    /// included too -- the trace is every call, not just misses), then
    /// a second, empty call after no new activity.
    #[test]
    fn trace_delta_str_emits_only_what_is_new_since_the_last_call() {
        let diag = MoeKeyDiag::default();
        diag.record("a.native", (0, false, 1), 10, true);
        assert_eq!(diag.trace_delta_str(), "a.native,10,1");
        assert_eq!(diag.trace_delta_str(), "", "nothing new since the previous call");
        diag.record("b.native", (0, true, 2), 20, false);
        diag.record("a.native", (0, false, 1), 10, false);
        assert_eq!(diag.trace_delta_str(), "b.native,20,0;a.native,10,0");
    }
}

/// Accumulated K/V for one layer: each entry is one position, (t_seen x
/// kv_heads*head_dim) -- same shape as every other family's `LayerCache`.
/// `gpu_cache` is `k`/`v`'s device-resident mirror (see `gpu::GpuKvCache`'s
/// own doc comment) -- lazily populated by `gpu::Matmul::causal_gqa_attention`,
/// never constructed directly here.
struct LayerCache {
    k: Vec<f32>,
    v: Vec<f32>,
    gpu_cache: Option<gpu::GpuKvCache>,
}

/// A plain deep copy of `k`/`v`, same as the derived `Clone` this replaces
/// -- `gpu_cache` is deliberately *not* cloned, same reasoning as every
/// other family's identical `impl Clone for LayerCache`.
impl Clone for LayerCache {
    fn clone(&self) -> Self {
        Self { k: self.k.clone(), v: self.v.clone(), gpu_cache: None }
    }
}

/// `Clone` is a plain deep copy of every layer's `Vec<f32>`: used by the
/// server's prefix cache to hand each request its own independent copy of
/// a reused cache instead of sharing one mutably across requests.
#[derive(Clone)]
pub struct KvCache {
    layers: Vec<LayerCache>,
}

/// One sequence's contribution to a batched forward-pass call (see
/// `forward_batch`, issue #64, ported from `qwen3.rs`'s own): its
/// newly-seen tokens, their absolute start position, and its own KV
/// cache to extend -- exactly the three arguments `forward` takes for a
/// single sequence, bundled so several can be passed together.
pub struct BatchItem<'a> {
    pub new_toks: &'a [usize],
    pub start_pos: usize,
    pub cache: &'a mut KvCache,
}

fn join(dir: &str, file: &str) -> String {
    format!("{}/{}", dir.trim_end_matches('/'), file)
}

impl GptOssModel {
    /// Loads model and tokenizer from a folder (e.g. a downloaded BF16
    /// mirror of `openai/gpt-oss-20b` -- see this module's doc comment for
    /// why the official checkpoint itself can't load here). `max_ram_pct`/
    /// `quantize`/`use_gpu`/`max_vram_pct` have the same contract as every
    /// other family's `load` (see `qwen3.rs`'s own doc comment).
    pub fn load(dir: &str, max_ram_pct: u8, quantize: bool, use_gpu: bool, max_vram_pct: u8) -> Result<(GptOssModel, Bpe), String> {
        let config_path = join(dir, "config.json");
        let config_src = fs::read_to_string(&config_path).map_err(|e| format!("{config_path}: {e}"))?;
        let config = json::parse(&config_src)?;

        let get_usize = |key: &str| -> Result<usize, String> {
            config.get(key).and_then(json::Value::as_usize).ok_or_else(|| format!("config.json: campo '{key}' mancante o non numerico"))
        };
        let d = get_usize("hidden_size")?;
        let heads = get_usize("num_attention_heads")?;
        let kv_heads = get_usize("num_key_value_heads")?;
        let head_dim = match config.get("head_dim").and_then(json::Value::as_usize) {
            Some(hd) => hd,
            None => d / heads,
        };
        let layers_n = get_usize("num_hidden_layers")?;
        let ff = get_usize("intermediate_size")?;
        let vocab = get_usize("vocab_size")?;
        let ctx = get_usize("max_position_embeddings")?;
        let eps = config.get("rms_norm_eps").and_then(json::Value::as_f64).unwrap_or(1e-5) as f32;
        let rope_theta = config.get("rope_theta").and_then(json::Value::as_f64).unwrap_or(150000.0) as f32;
        let eos_token_id = config.get("eos_token_id").and_then(json::Value::as_usize).unwrap_or(200002) as u32;
        let num_local_experts = get_usize("num_local_experts")?;
        // Real config.json ships both `num_experts_per_tok` and
        // `experts_per_token` with the same value (confirmed directly) --
        // prefer the former (the name every other MoE family in this
        // project already uses), falling back to the latter only if it's
        // ever absent.
        let num_experts_per_tok = config
            .get("num_experts_per_tok")
            .or_else(|| config.get("experts_per_token"))
            .and_then(json::Value::as_usize)
            .ok_or_else(|| "config.json: campo 'num_experts_per_tok'/'experts_per_token' mancante o non numerico".to_string())?;
        let swiglu_limit = config.get("swiglu_limit").and_then(json::Value::as_f64).unwrap_or(7.0) as f32;
        // Absent from every real config seen so far -- see this module's
        // doc comment's "Clamped SwiGLU" bullet.
        let swiglu_alpha = config.get("swiglu_alpha").and_then(json::Value::as_f64).unwrap_or(1.702) as f32;

        if heads % kv_heads != 0 {
            return Err(format!("config.json: num_attention_heads ({heads}) non multiplo di num_key_value_heads ({kv_heads})"));
        }

        // YaRN RoPE scaling -- gpt-oss always sets this (see this
        // module's doc comment), so, unlike `llama.rs`'s `Option`al
        // `rope_scaling`, its absence here is a load error, not a
        // "plain RoPE" fallback.
        let rs = config.get("rope_scaling").and_then(json::Value::as_obj).ok_or_else(|| "config.json: campo 'rope_scaling' mancante".to_string())?;
        if rs.get("rope_type").and_then(json::Value::as_str) != Some("yarn") {
            return Err("config.json: rope_scaling.rope_type atteso 'yarn'".to_string());
        }
        let get_rs_f32 = |key: &str| -> Result<f32, String> {
            rs.get(key).and_then(json::Value::as_f64).map(|v| v as f32).ok_or_else(|| format!("config.json: rope_scaling.'{key}' mancante o non numerico"))
        };
        let factor = get_rs_f32("factor")?;
        // `yarn_get_mscale`'s default case (`mscale`/`mscale_all_dim`
        // unset, which holds for every real gpt-oss config) -- see
        // `ops::YarnRopeScaling`'s own doc comment.
        let attention_factor = if factor > 1.0 { 0.1 * factor.ln() + 1.0 } else { 1.0 };
        let rope_scaling = RopeScaling::Yarn(YarnRopeScaling {
            factor,
            beta_fast: get_rs_f32("beta_fast")?,
            beta_slow: get_rs_f32("beta_slow")?,
            original_max_position_embeddings: get_rs_f32("original_max_position_embeddings")?,
            truncate: matches!(rs.get("truncate"), Some(json::Value::Bool(true))),
            attention_factor,
        });

        let sliding_window = get_usize("sliding_window")?;
        let layer_types = config.get("layer_types").and_then(json::Value::as_arr).ok_or_else(|| "config.json: campo 'layer_types' mancante".to_string())?;
        if layer_types.len() != layers_n {
            return Err(format!("config.json: layer_types ha {} voci, attese {layers_n}", layer_types.len()));
        }

        let ram_budget = hw::ram_budget_bytes(max_ram_pct);
        let tensors = ModelWeights::load_dir(dir, ram_budget, quantize)?;
        if tensors.ram_cache_stats().is_some() {
            // Attention tensors (every layer) plus `lm_head.weight`
            // (always its own, separate tensor here -- see this module's
            // doc comment's "lm_head.weight is its own tensor, never
            // tied") are the only things that ever go through the lazy
            // BF16->F32 RAM decode cache this budget governs -- the MoE
            // expert tensors never do (see `expert_mlp`'s own doc
            // comment: `tensor_row`/`get_f32_row` always bypasses it), nor
            // does `model.embed_tokens.weight` during decode (read one
            // row at a time, same reason), so both are deliberately left
            // out of this estimate.
            //
            // `lm_head.weight` was missing from this estimate until a
            // real RunPod profiling session (issue #134, 2026-12-29)
            // caught it: on gpt-oss-20b it alone is ~2.3GB
            // (`hw::lm_head_f32_bytes`'s own doc comment has the full
            // story), large enough that omitting it let this warning
            // stay silent on a pod whose cgroup RAM limit made the real
            // (attn + lm_head) working set exceed the cache budget even
            // though attention weights alone fit under it -- the RAM
            // decode cache then measurably thrashed to a confirmed 0%
            // hit rate for the whole generation.
            let working_set =
                layers_n as u64 * hw::attn_layer_f32_bytes(d, heads * head_dim, kv_heads * head_dim) + hw::lm_head_f32_bytes(vocab, d);
            hw::warn_if_ram_budget_thrashes(ram_budget, working_set);
        }

        let mut layers = Vec::with_capacity(layers_n);
        for (l, lt) in layer_types.iter().enumerate() {
            let p = format!("model.layers.{l}.");
            let window = match lt.as_str() {
                Some("sliding_attention") => Some(sliding_window),
                Some("full_attention") => None,
                other => return Err(format!("config.json: layer_types[{l}] = {other:?}, atteso 'sliding_attention' o 'full_attention'")),
            };
            let gate_up_w = format!("{p}mlp.experts.gate_up_proj");
            let down_w = format!("{p}mlp.experts.down_proj");
            // MXFP4 detection (issue #134 point 3): `out_features`/
            // `in_features` here match this struct's own "un-
            // transposed [in,out]" convention documented on this
            // module's own doc comment -- `gate_up_w` is
            // `[num_experts, d, 2*ff]` (in=d, out=2*ff), `down_w` is
            // `[num_experts, ff, d]` (in=ff, out=d).
            let gate_up_mxfp4 = resolve_mxfp4_expert_tensor(&tensors, &gate_up_w, num_local_experts, 2 * ff, d)?;
            let down_mxfp4 = resolve_mxfp4_expert_tensor(&tensors, &down_w, num_local_experts, d, ff)?;
            layers.push(Layer {
                ln1_w: format!("{p}input_layernorm.weight"),
                q_w: format!("{p}self_attn.q_proj.weight"),
                q_b: format!("{p}self_attn.q_proj.bias"),
                k_w: format!("{p}self_attn.k_proj.weight"),
                k_b: format!("{p}self_attn.k_proj.bias"),
                v_w: format!("{p}self_attn.v_proj.weight"),
                v_b: format!("{p}self_attn.v_proj.bias"),
                o_w: format!("{p}self_attn.o_proj.weight"),
                o_b: format!("{p}self_attn.o_proj.bias"),
                sinks_w: format!("{p}self_attn.sinks"),
                window,
                ln2_w: format!("{p}post_attention_layernorm.weight"),
                router_w: format!("{p}mlp.router.weight"),
                router_b: format!("{p}mlp.router.bias"),
                gate_up_w,
                gate_up_b: format!("{p}mlp.experts.gate_up_proj_bias"),
                down_w,
                down_b: format!("{p}mlp.experts.down_proj_bias"),
                gate_up_mxfp4,
                down_mxfp4,
            });
        }

        // Resolve every tensor name once here, so a missing/malformed
        // tensor fails loudly at load time (same reasoning as model.rs).
        // `gate_up_w`/`down_w`/their biases are validated via
        // `get_f32_row` (one expert's own row window), never
        // `get_f32_view` (the whole fused, all-experts tensor) -- see
        // this struct's own doc comment for why. `gate_up_w`/`down_w`
        // themselves are skipped here when `gate_up_mxfp4`/
        // `down_mxfp4` is `Some`: `resolve_mxfp4_expert_tensor` above
        // already validated that pair (dtype/shape/byte-length) via
        // `Mxfp4ExpertTensor::validate`, and the plain tensor this
        // `get_f32_row` call would look for genuinely doesn't exist on
        // an MXFP4 checkpoint. Biases stay unconditional: the real
        // checkpoint's own `gate_up_proj_bias`/`down_proj_bias` are
        // plain BF16 even when the weight itself is MXFP4-packed
        // (confirmed directly from its safetensors header, see
        // `weights::mxfp4`'s module doc comment).
        for name in ["model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"] {
            tensors.get_f32_view(name)?;
        }
        for layer in &layers {
            for name in [&layer.ln1_w, &layer.q_w, &layer.q_b, &layer.k_w, &layer.k_b, &layer.v_w, &layer.v_b, &layer.o_w, &layer.o_b, &layer.sinks_w, &layer.ln2_w, &layer.router_w, &layer.router_b]
            {
                tensors.get_f32_view(name)?;
            }
            if layer.gate_up_mxfp4.is_none() {
                tensors.get_f32_row(&layer.gate_up_w, 0, d * 2 * ff)?;
            }
            tensors.get_f32_row(&layer.gate_up_b, 0, 2 * ff)?;
            if layer.down_mxfp4.is_none() {
                tensors.get_f32_row(&layer.down_w, 0, ff * d)?;
            }
            tensors.get_f32_row(&layer.down_b, 0, d)?;
        }

        let cfg = GptOssConfig { vocab, ctx, d, heads, kv_heads, head_dim, layers: layers_n, ff, eps, rope_theta, eos_token_id, num_local_experts, num_experts_per_tok, swiglu_limit, swiglu_alpha, rope_scaling };
        let moe_key_diag = std::env::var_os("QUERN_GPT_OSS_MOE_KEY_DIAG").map(|_| Box::new(MoeKeyDiag::default()));
        let bf16_native_gemm = std::env::var_os("QUERN_GPT_OSS_BF16_NATIVE_GEMM").is_some();
        let mxfp4_native_kernel = std::env::var_os("QUERN_GPT_OSS_MXFP4_NATIVE_KERNEL").is_some();
        let model = GptOssModel {
            cfg,
            tensors,
            layers,
            matmul: gpu::Matmul::new(use_gpu, max_vram_pct),
            moe_key_diag,
            bf16_native_gemm,
            mxfp4_native_kernel,
            cpu_moe_decode_ns: std::sync::atomic::AtomicU64::new(0),
            cpu_moe_matmul_ns: std::sync::atomic::AtomicU64::new(0),
            cpu_moe_decode_minflt: std::sync::atomic::AtomicU64::new(0),
            cpu_moe_decode_majflt: std::sync::atomic::AtomicU64::new(0),
        };

        let bpe = Bpe::load_gpt_oss(&join(dir, "tokenizer.json"))?;
        Ok((model, bpe))
    }

    /// Resolves a weight tensor by name into a `&[f32]` view, zero-copy in
    /// the common case (see `ModelWeights::get_f32_view`). Panics if `name`
    /// doesn't exist, which `load` has already ruled out for every name
    /// `forward` ever passes here except the fused MoE tensors (never
    /// passed here at all -- see `tensor_row`).
    fn tensor(&self, name: &str) -> TensorView<'_> {
        self.tensors.get_f32_view(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Resolves just one `row_len`-wide row of a weight tensor, bypassing
    /// the whole-tensor RAM decode cache entirely (issue #112) -- the only
    /// way `gate_up_w`/`down_w` (and their biases) are ever read, see this
    /// module's doc comment's "MoE" section. Same panic contract as
    /// [`GptOssModel::tensor`].
    fn tensor_row(&self, name: &str, row: usize, row_len: usize) -> TensorView<'_> {
        self.tensors.get_f32_row(name, row, row_len).unwrap_or_else(|e| panic!("riga {row} di '{name}' risolta a load() ma non a forward(): {e}"))
    }

    /// `name`'s raw BF16 bit pattern, or `None` if it's F32 on disk --
    /// same panic contract as [`GptOssModel::tensor`] for the "name
    /// genuinely missing" case (ruled out by `load`), but a missing BF16
    /// encoding is a legitimate, expected outcome here, not a bug.
    fn tensor_bf16_bits(&self, name: &str) -> Option<std::borrow::Cow<'_, [u16]>> {
        self.tensors.get_bf16_bits(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Row-windowed counterpart to [`GptOssModel::tensor_bf16_bits`],
    /// same "bypasses the whole-tensor RAM decode cache entirely" and
    /// panic contract as [`GptOssModel::tensor_row`] -- the raw-BF16-bits
    /// equivalent of it, used by `expert_mlp`'s `bf16_w` closures so an
    /// expert's own fused-tensor row can be cached on the GPU at half
    /// the byte footprint of the `f32`-only path this module used to be
    /// stuck with (see this module's doc comment's "MoE" section:
    /// unlike every other weight, the real checkpoint's fused MoE
    /// tensors have no per-expert *name* to hand `tensor_bf16_bits`
    /// directly -- only a row within the whole-experts tensor).
    fn tensor_bf16_bits_row(&self, name: &str, row: usize, row_len: usize) -> Option<std::borrow::Cow<'_, [u16]>> {
        self.tensors.get_bf16_bits_row(name, row, row_len).unwrap_or_else(|e| panic!("riga {row} di '{name}' risolta a load() ma non a forward(): {e}"))
    }

    /// Like [`GptOssModel::tensor_row`], but for the two tensors
    /// (`gate_up_w`/`down_w`) that may be MXFP4-packed (issue #134
    /// point 3) instead of a plain BF16/F32 tensor under `name` --
    /// falls back to [`Mxfp4ExpertTensor::decode_expert`] when `name`
    /// isn't found at all *and* `mxfp4` is `Some` (this layer's own
    /// `gate_up_mxfp4`/`down_mxfp4`, `None` for every checkpoint
    /// without this path, unchanged behavior then). `expert_idx` here
    /// is both `tensor_row`'s own `row` argument (plain-tensor case)
    /// and `decode_expert`'s own `expert_idx` (packed case) -- the
    /// project's per-expert row convention for this fused tensor and
    /// MXFP4's own per-expert decode are both "this one expert's
    /// entire flattened `[in_features, out_features]` slice", nothing
    /// further to reconcile between the two.
    fn expert_tensor_row(&self, name: &str, mxfp4: &Option<Mxfp4ExpertTensor>, expert_idx: usize, row_len: usize) -> TensorView<'_> {
        match mxfp4 {
            Some(mx) => TensorView::Owned(mx.decode_expert(&self.tensors, expert_idx).unwrap_or_else(|e| panic!("decodifica MXFP4 di '{name}' esperto {expert_idx}: {e}"))),
            None => self.tensors.get_f32_row(name, expert_idx, row_len).unwrap_or_else(|e| panic!("riga {expert_idx} di '{name}' risolta a load() ma non a forward(): {e}")),
        }
    }

    /// Like [`GptOssModel::tensor_bf16_bits_row`], but for
    /// `gate_up_w`/`down_w`: returns `None` immediately, without
    /// attempting the plain-BF16 lookup at all, whenever `mxfp4` is
    /// `Some` -- an MXFP4-packed tensor has no BF16 bits on disk under
    /// `name` (`get_bf16_bits_row` would otherwise panic on "tensore
    /// mancante" instead of returning the `None` every caller already
    /// reads as "fall back to the f32 path", which is the correct
    /// outcome here, not an error).
    fn expert_tensor_bf16_bits_row(&self, name: &str, mxfp4: &Option<Mxfp4ExpertTensor>, expert_idx: usize, row_len: usize) -> Option<std::borrow::Cow<'_, [u16]>> {
        if mxfp4.is_some() {
            return None;
        }
        self.tensor_bf16_bits_row(name, expert_idx, row_len)
    }

    /// `name`'s raw int8 data and per-row scales, or `None` if this model
    /// wasn't loaded with `--quantize` -- same panic contract as
    /// [`GptOssModel::tensor`] for the "name genuinely missing" case.
    fn tensor_int8_quantized(&self, name: &str) -> Option<(&[i8], &[f32])> {
        self.tensors.get_int8_quantized(name).unwrap_or_else(|e| panic!("tensore '{name}' risolto a load() ma non a forward(): {e}"))
    }

    /// Creates an empty KV cache, one entry per layer, for a new sequence.
    pub fn new_cache(&self) -> KvCache {
        KvCache { layers: (0..self.cfg.layers).map(|_| LayerCache { k: Vec::new(), v: Vec::new(), gpu_cache: None }).collect() }
    }

    /// One expert's own clamped-SwiGLU MLP (see this module's doc
    /// comment) over `rows` rows of `d`-wide input `gathered` -- the
    /// per-expert counterpart to `qwen3.rs`'s `swiglu`, with three
    /// differences: the fused/transposed weight tensors
    /// (`transpose_expert_slice`), a bias after each of the two matmuls,
    /// and the even/odd-interleaved, clamped gate/up split instead of a
    /// plain `silu(gate) * up`. Never gets its weight data via
    /// `self.tensor` -- always `tensor_row`, since `gate_up_w`/`down_w`
    /// name the whole fused, all-experts tensor (see this module's doc
    /// comment's "MoE" section).
    /// Even/odd interleave + clamp + clamped-SwiGLU (see this module's
    /// doc comment's "Clamped SwiGLU" bullet) -- shared by `expert_mlp`'s
    /// CPU-only and GPU branches, and by `moe_single_token_batched_gpu`'s
    /// own identical inline version (kept separate there, not switched
    /// to call this, to avoid touching that already-hardware-verified
    /// batched path for the sake of removing a dozen duplicated lines).
    fn clamped_swiglu(gate_up: &[f32], rows: usize, ff: usize, limit: f32, alpha: f32) -> Vec<f32> {
        let mut fused = vec![0f32; rows * ff];
        for r in 0..rows {
            for i in 0..ff {
                let gate = gate_up[r * 2 * ff + 2 * i].min(limit);
                let up = gate_up[r * 2 * ff + 2 * i + 1].clamp(-limit, limit);
                let glu = gate * (1.0 / (1.0 + (-(gate * alpha)).exp()));
                fused[r * ff + i] = (up + 1.0) * glu;
            }
        }
        fused
    }

    fn expert_mlp<'s>(&'s self, layer_idx: usize, expert_idx: usize, gathered: &[f32], rows: usize, layer: &'s Layer) -> Vec<f32> {
        let d = self.cfg.d;
        let ff = self.cfg.ff;

        // CPU-only fast path: gpt-oss's fused per-expert tensors are
        // stored *un*-transposed on disk (`[in_features, out_features]`
        // -- `ops::matmul`'s own weight layout, not `ops::matmul_wt`'s,
        // see this module's doc comment's "MoE" section), so
        // `ops::matmul_bf16_native` can run directly against this
        // expert's raw BF16 bits with no transpose at all -- the GPU
        // path below uses that same native layout too (issue #134's
        // layout-unification fix), through the GPU weight cache instead
        // of straight from `tensors`. There is no equivalent cache on
        // this CPU-only path (a bounded cache of decoded rows was tried
        // and reverted: issue #134's own same-pod A/B test found its
        // page-fault/allocator churn from keeping hundreds of large
        // buffers alive outweighed its hit rate) -- but unlike the
        // earlier version of this branch, there's no large buffer to
        // cache *or* allocate fresh each call either: `matmul_bf16_native`
        // decodes each BF16 element to `f32` only as its own SIMD lanes
        // consume it, never materializing this expert's whole row (for
        // this model's real `d`/`ff`, 2880 each: ~31.6MiB gate_up /
        // ~15.8MiB down) as `f32` at all. Falls back to the `f32`-decode-
        // then-`matmul` path only if this tensor isn't BF16 on disk (an
        // all-F32 checkpoint; never true for the real checkpoints this
        // module documents, but not assumed here). `cpu_moe_decode_ns`
        // now times the (near-zero-cost, no decode) raw-bits-row fetch,
        // and `cpu_moe_matmul_ns` the now-fused convert-and-accumulate
        // call -- same two counters as before the native kernel existed,
        // so before/after profiling runs stay comparable.
        if !self.matmul.is_gpu_active() {
            use std::sync::atomic::Ordering::Relaxed;
            let t0 = Instant::now();
            let (minflt0, majflt0) = thread_page_faults();
            let gate_up_bits = self.expert_tensor_bf16_bits_row(&layer.gate_up_w, &layer.gate_up_mxfp4, expert_idx, d * 2 * ff);
            let (minflt1, majflt1) = thread_page_faults();
            self.cpu_moe_decode_ns.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
            self.cpu_moe_decode_minflt.fetch_add(minflt1.saturating_sub(minflt0), Relaxed);
            self.cpu_moe_decode_majflt.fetch_add(majflt1.saturating_sub(majflt0), Relaxed);
            let t1 = Instant::now();
            let mut gate_up = match &gate_up_bits {
                Some(bits) => crate::ops::matmul_bf16_native(gathered, bits, rows, d, 2 * ff),
                None => crate::ops::matmul(gathered, &self.expert_tensor_row(&layer.gate_up_w, &layer.gate_up_mxfp4, expert_idx, d * 2 * ff), rows, d, 2 * ff),
            };
            self.cpu_moe_matmul_ns.fetch_add(t1.elapsed().as_nanos() as u64, Relaxed);
            add_bias(&mut gate_up, &self.tensor_row(&layer.gate_up_b, expert_idx, 2 * ff), rows, 2 * ff);
            let fused = Self::clamped_swiglu(&gate_up, rows, ff, self.cfg.swiglu_limit, self.cfg.swiglu_alpha);
            let t2 = Instant::now();
            let (minflt2, majflt2) = thread_page_faults();
            let down_bits = self.expert_tensor_bf16_bits_row(&layer.down_w, &layer.down_mxfp4, expert_idx, ff * d);
            let (minflt3, majflt3) = thread_page_faults();
            self.cpu_moe_decode_ns.fetch_add(t2.elapsed().as_nanos() as u64, Relaxed);
            self.cpu_moe_decode_minflt.fetch_add(minflt3.saturating_sub(minflt2), Relaxed);
            self.cpu_moe_decode_majflt.fetch_add(majflt3.saturating_sub(majflt2), Relaxed);
            let t3 = Instant::now();
            let mut down = match &down_bits {
                Some(bits) => crate::ops::matmul_bf16_native(&fused, bits, rows, ff, d),
                None => crate::ops::matmul(&fused, &self.expert_tensor_row(&layer.down_w, &layer.down_mxfp4, expert_idx, ff * d), rows, ff, d),
            };
            self.cpu_moe_matmul_ns.fetch_add(t3.elapsed().as_nanos() as u64, Relaxed);
            add_bias(&mut down, &self.tensor_row(&layer.down_b, expert_idx, d), rows, d);
            return down;
        }

        // `.native`, batched-with-batch_size=1 (issue #134, from real
        // `MoeKeyDiag` data: 40.2% of every GPU cache miss on a real
        // RunPod decode run was this exact expert, already loaded --
        // just under the *other* call site's own, different key/layout
        // -- this path used to use the transposed layout and a plain
        // key here, while `moe_single_token_batched_gpu` used the
        // native layout and a `.native` key for the very same expert).
        // Sharing both the key *and* the layout with that method lets
        // prefill and decode land in the exact same GPU cache entry,
        // instead of each keeping its own separate copy. Reuses the
        // batched dispatcher (already hardware-verified for
        // `moe_single_token_batched_gpu`'s own `t=1` case) with a
        // single-item batch instead of adding `native_layout` support
        // to the *single-call* dispatcher every other family's own
        // projections also go through -- this keeps the blast radius
        // of this change to gpt-oss's own code. Falls back to the CPU
        // reference computation (same math as the early-return branch
        // above) on `None` -- a transient GPU failure, or (impossible
        // here, since `is_gpu_active()` was already checked above, but
        // kept for the same reason `moe_single_token_batched_gpu`
        // keeps its own) no GPU active at all.
        let key_gu = format!("{layer_idx}.mlp.experts.gate_up_proj#{expert_idx}.native");
        if let Some(diag) = &self.moe_key_diag {
            if let Some(mx) = &layer.gate_up_mxfp4 {
                if self.mxfp4_native_kernel {
                    diag.record(&key_gu, (layer_idx, false, expert_idx), mx.raw_expert_byte_len(), self.matmul.gpu_cache_contains_mxfp4(&key_gu));
                }
            } else {
                diag.record(&key_gu, (layer_idx, false, expert_idx), (d * 2 * ff * 2) as u64, self.matmul.gpu_cache_contains_bf16(&key_gu));
            }
        }
        let gu_keys = [key_gu.as_str()];
        let gu_int8 = [Box::new(|| None::<(&'s [i8], &'s [f32])>) as Box<dyn Fn() -> Option<(&'s [i8], &'s [f32])> + 's>];
        let gu_bf16 = [Box::new(move || self.expert_tensor_bf16_bits_row(&layer.gate_up_w, &layer.gate_up_mxfp4, expert_idx, d * 2 * ff)) as Box<dyn Fn() -> Option<std::borrow::Cow<'s, [u16]>> + 's>];
        let gu_f32 = [Box::new(move || self.expert_tensor_row(&layer.gate_up_w, &layer.gate_up_mxfp4, expert_idx, d * 2 * ff).into_owned()) as Box<dyn Fn() -> Vec<f32> + 's>];
        let gu_mxfp4 = [Box::new(move || layer.gate_up_mxfp4.as_ref().and_then(|mx| mx.raw_expert_bytes(&self.tensors, expert_idx).ok())) as Box<dyn Fn() -> Option<(&'s [u8], &'s [u8])> + 's>];
        // Issue #134's direct-BF16 GEMM path (opt-in, see
        // `bf16_native_gemm`'s own doc comment): same A/B arrangement as
        // `moe_single_token_batched_gpu`'s own two call sites, just a
        // single-item batch here (prefill, `rows` possibly > 1).
        // Issue #134 point 3 step 2's real MXFP4 kernel (opt-in, see
        // `mxfp4_native_kernel`'s own doc comment) is tried first: an
        // MXFP4-backed expert's `gu_bf16` closure above always returns
        // `None` (no decoded BF16 cache entry for it), so there is no
        // real race between the two paths for the same expert, just an
        // order that tries the one that can apply before the one that
        // can't.
        let gate_up_batched = if self.mxfp4_native_kernel {
            self.matmul
                .try_matmul_wt_batched_cached_mxfp4_native(&[gathered], &gu_keys, &gu_mxfp4, rows, d, 2 * ff, true)
                .or_else(|| {
                    if self.bf16_native_gemm {
                        self.matmul
                            .try_matmul_wt_batched_cached_bf16_native(&[gathered], &gu_keys, &gu_bf16, rows, d, 2 * ff, true)
                            .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[gathered], &gu_keys, &gu_int8, &gu_bf16, &gu_f32, rows, d, 2 * ff, true))
                    } else {
                        self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[gathered], &gu_keys, &gu_int8, &gu_bf16, &gu_f32, rows, d, 2 * ff, true)
                    }
                })
        } else if self.bf16_native_gemm {
            self.matmul
                .try_matmul_wt_batched_cached_bf16_native(&[gathered], &gu_keys, &gu_bf16, rows, d, 2 * ff, true)
                .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[gathered], &gu_keys, &gu_int8, &gu_bf16, &gu_f32, rows, d, 2 * ff, true))
        } else {
            self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[gathered], &gu_keys, &gu_int8, &gu_bf16, &gu_f32, rows, d, 2 * ff, true)
        };
        let mut gate_up = match gate_up_batched {
            Some(mut v) => v.remove(0),
            None => crate::ops::matmul(gathered, &self.expert_tensor_row(&layer.gate_up_w, &layer.gate_up_mxfp4, expert_idx, d * 2 * ff), rows, d, 2 * ff),
        };
        add_bias(&mut gate_up, &self.tensor_row(&layer.gate_up_b, expert_idx, 2 * ff), rows, 2 * ff);

        let fused = Self::clamped_swiglu(&gate_up, rows, ff, self.cfg.swiglu_limit, self.cfg.swiglu_alpha);

        let key_down = format!("{layer_idx}.mlp.experts.down_proj#{expert_idx}.native");
        if let Some(diag) = &self.moe_key_diag {
            if let Some(mx) = &layer.down_mxfp4 {
                if self.mxfp4_native_kernel {
                    diag.record(&key_down, (layer_idx, true, expert_idx), mx.raw_expert_byte_len(), self.matmul.gpu_cache_contains_mxfp4(&key_down));
                }
            } else {
                diag.record(&key_down, (layer_idx, true, expert_idx), (ff * d * 2) as u64, self.matmul.gpu_cache_contains_bf16(&key_down));
            }
        }
        let down_keys = [key_down.as_str()];
        let down_int8 = [Box::new(|| None::<(&'s [i8], &'s [f32])>) as Box<dyn Fn() -> Option<(&'s [i8], &'s [f32])> + 's>];
        let down_bf16 = [Box::new(move || self.expert_tensor_bf16_bits_row(&layer.down_w, &layer.down_mxfp4, expert_idx, ff * d)) as Box<dyn Fn() -> Option<std::borrow::Cow<'s, [u16]>> + 's>];
        let down_f32 = [Box::new(move || self.expert_tensor_row(&layer.down_w, &layer.down_mxfp4, expert_idx, ff * d).into_owned()) as Box<dyn Fn() -> Vec<f32> + 's>];
        let down_mxfp4 = [Box::new(move || layer.down_mxfp4.as_ref().and_then(|mx| mx.raw_expert_bytes(&self.tensors, expert_idx).ok())) as Box<dyn Fn() -> Option<(&'s [u8], &'s [u8])> + 's>];
        // Same opt-in direct-BF16 path as the gate_up block above, and
        // the same MXFP4-native-kernel-first ordering in front of it.
        let down_batched = if self.mxfp4_native_kernel {
            self.matmul
                .try_matmul_wt_batched_cached_mxfp4_native(&[fused.as_slice()], &down_keys, &down_mxfp4, rows, ff, d, true)
                .or_else(|| {
                    if self.bf16_native_gemm {
                        self.matmul
                            .try_matmul_wt_batched_cached_bf16_native(&[fused.as_slice()], &down_keys, &down_bf16, rows, ff, d, true)
                            .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[fused.as_slice()], &down_keys, &down_int8, &down_bf16, &down_f32, rows, ff, d, true))
                    } else {
                        self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[fused.as_slice()], &down_keys, &down_int8, &down_bf16, &down_f32, rows, ff, d, true)
                    }
                })
        } else if self.bf16_native_gemm {
            self.matmul
                .try_matmul_wt_batched_cached_bf16_native(&[fused.as_slice()], &down_keys, &down_bf16, rows, ff, d, true)
                .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[fused.as_slice()], &down_keys, &down_int8, &down_bf16, &down_f32, rows, ff, d, true))
        } else {
            self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&[fused.as_slice()], &down_keys, &down_int8, &down_bf16, &down_f32, rows, ff, d, true)
        };
        let mut down = match down_batched {
            Some(mut v) => v.remove(0),
            None => crate::ops::matmul(&fused, &self.expert_tensor_row(&layer.down_w, &layer.down_mxfp4, expert_idx, ff * d), rows, ff, d),
        };
        add_bias(&mut down, &self.tensor_row(&layer.down_b, expert_idx, d), rows, d);
        down
    }

    /// `(cpu_moe_decode_ns, cpu_moe_matmul_ns, cpu_moe_decode_minflt,
    /// cpu_moe_decode_majflt)`, cumulative since this model was loaded
    /// -- see `cpu_moe_decode_ns`'s own doc comment on `GptOssModel`.
    /// All four stay `0` for the lifetime of a `--gpu` run, since
    /// `expert_mlp`'s CPU-only branch they time is never reached then.
    fn cpu_moe_timing_stats(&self) -> (u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        (
            self.cpu_moe_decode_ns.load(Relaxed),
            self.cpu_moe_matmul_ns.load(Relaxed),
            self.cpu_moe_decode_minflt.load(Relaxed),
            self.cpu_moe_decode_majflt.load(Relaxed),
        )
    }

    /// For a single token (`tn == 1` in `forward`'s own MoE block): runs
    /// this token's `num_experts_per_tok` selected experts' clamped
    /// SwiGLU as 2 batched GPU GEMM calls (gate_up, down) via
    /// `gpu::Matmul::try_matmul_wt_batched_cached_bf16_or_f32`, instead
    /// of `moe_dispatch_grouped_by_expert` degenerating -- for a single
    /// token, there's nothing to *group*, every selected expert sees
    /// exactly this one row -- into `num_experts_per_tok` separate
    /// sequential `expert_mlp` calls, each paying its own cuBLAS
    /// kernel-launch and weight-cache-lookup overhead for a tiny amount
    /// of real compute. Same reasoning, and the same origin issue
    /// (#101), as `qwen3.rs`'s own `moe_single_token_batched_gpu` --
    /// just one batched call fewer, since gpt-oss's fused `gate_up_proj`
    /// covers what qwen3's separately-named `gate_w`/`up_w` need two
    /// calls for. `None` -- caller falls back to
    /// `moe_dispatch_grouped_by_expert` exactly as it already did before
    /// this method existed -- whenever either batched call doesn't take
    /// the GPU path (no GPU active, or a transient failure partway
    /// through): recomputing from scratch in that rare case is simpler
    /// than threading a partial result back into the fallback.
    fn moe_single_token_batched_gpu<'s>(&'s self, layer_idx: usize, h_row: &[f32], router_logits: &[f32], layer: &'s Layer) -> Option<Vec<f32>> {
        let d = self.cfg.d;
        let ff = self.cfg.ff;
        let picks = moe_topk(router_logits, self.cfg.num_experts_per_tok, true);
        if let Some(diag) = &self.moe_key_diag {
            let expert_idxs: Vec<usize> = picks.iter().map(|&(e, _)| e).collect();
            diag.record_selection(layer_idx, &expert_idxs);
        }

        type Int8Closure<'s> = Box<dyn Fn() -> Option<(&'s [i8], &'s [f32])> + 's>;
        // `Cow<'s, [u16]>`, not `Vec<u16>`: `tensor_bf16_bits_row` (via
        // `get_bf16_bits_row`) already returns `Cow::Borrowed`, a
        // zero-copy slice straight into the backing mmap/bytes, on the
        // common little-endian-aligned path -- forcing it into an owned
        // `Vec` here (as the pre-#134-native-layout version of this
        // closure did implicitly, via `transpose_expert_slice_bf16`,
        // which has to allocate anyway; and as an earlier version of
        // this *native-layout* closure still did, via a now-removed
        // `.map(Cow::into_owned)`) paid a real ~33MiB/~16MiB memcpy on
        // every cache miss for nothing: `Cow` already satisfies
        // `matmul_wt_batched_cached_bf16_or_f32`'s own `Wb: Deref<Target
        // = [u16]>` bound directly.
        type Bf16Closure<'s> = Box<dyn Fn() -> Option<std::borrow::Cow<'s, [u16]>> + 's>;
        type F32Closure<'s> = Box<dyn Fn() -> Vec<f32> + 's>;
        type Mxfp4Closure<'s> = Box<dyn Fn() -> Option<(&'s [u8], &'s [u8])> + 's>;

        let a_batch: Vec<&[f32]> = picks.iter().map(|_| h_row).collect();

        // `.native` keys (issue #134, from real `prep_ns` profiling
        // data -- see `GpuMatmul::run_batched_sgemm`'s own doc comment):
        // these closures hand back `tensor_bf16_bits_row`/`tensor_row`'s
        // own raw, *un*-transposed bytes directly -- no
        // `transpose_expert_slice`/`transpose_expert_slice_bf16` call at
        // all -- since this method's own GPU call now tells cuBLAS to
        // read gpt-oss's native on-disk layout as-is
        // (`native_layout: true`). Must not share a cache key with
        // `expert_mlp`'s single-call path just below (`total_tn > 1`,
        // same tensors, but still the transposed layout every other
        // family's weights use) -- the `.native` suffix keeps the two
        // layouts' cached bytes from ever colliding under the same key,
        // even across a prefill call and the decode calls that follow it
        // in the same generation.
        let gu_keys: Vec<String> = picks.iter().map(|&(e, _)| format!("{layer_idx}.mlp.experts.gate_up_proj#{e}.native")).collect();
        let gu_key_refs: Vec<&str> = gu_keys.iter().map(String::as_str).collect();
        let gu_int8: Vec<Int8Closure<'s>> = picks.iter().map(|_| Box::new(|| None) as Int8Closure<'s>).collect();
        let gu_bf16: Vec<Bf16Closure<'s>> = picks
            .iter()
            .map(|&(e, _)| Box::new(move || self.expert_tensor_bf16_bits_row(&layer.gate_up_w, &layer.gate_up_mxfp4, e, d * 2 * ff)) as Bf16Closure<'s>)
            .collect();
        let gu_f32: Vec<F32Closure<'s>> = picks.iter().map(|&(e, _)| Box::new(move || self.expert_tensor_row(&layer.gate_up_w, &layer.gate_up_mxfp4, e, d * 2 * ff).into_owned()) as F32Closure<'s>).collect();
        let gu_mxfp4: Vec<Mxfp4Closure<'s>> = picks.iter().map(|&(e, _)| Box::new(move || layer.gate_up_mxfp4.as_ref().and_then(|mx| mx.raw_expert_bytes(&self.tensors, e).ok())) as Mxfp4Closure<'s>).collect();
        // `is_gpu_active()` guard (issue #134 bug fix, found via a real
        // CPU-mode profiling run reporting a nonsense 415-cold/1409-
        // eviction classification): this whole method runs on *every*
        // single-token decode step regardless of GPU activity -- it
        // only falls back to `None`, via `?` below, once the batched
        // call itself discovers there's no GPU. Without this guard,
        // `gpu_cache_contains_bf16` always answers "not resident" on a
        // CPU-only run (there is no GPU cache to be resident in), so
        // every one of these calls got classified as a real miss
        // (cold or eviction) even though no actual GPU cache was ever
        // touched.
        if self.matmul.is_gpu_active() {
            if let Some(diag) = &self.moe_key_diag {
                if let Some(mx) = &layer.gate_up_mxfp4 {
                    if self.mxfp4_native_kernel {
                        for (key, &(e, _)) in gu_key_refs.iter().zip(picks.iter()) {
                            diag.record(key, (layer_idx, false, e), mx.raw_expert_byte_len(), self.matmul.gpu_cache_contains_mxfp4(key));
                        }
                    }
                } else {
                    for (key, &(e, _)) in gu_key_refs.iter().zip(picks.iter()) {
                        diag.record(key, (layer_idx, false, e), (d * 2 * ff * 2) as u64, self.matmul.gpu_cache_contains_bf16(key));
                    }
                }
            }
        }
        // Issue #134's direct-BF16 GEMM path (opt-in, see
        // `bf16_native_gemm`'s own doc comment): tried first when
        // enabled, falling through to the unmodified dispatch below on
        // `None` (not all-BF16 for this batch, or no GPU active) -- the
        // two are kept side by side specifically so they can be A/B
        // compared, not so one silently replaces the other.
        let mut gate_up = if self.mxfp4_native_kernel {
            self.matmul
                .try_matmul_wt_batched_cached_mxfp4_native(&a_batch, &gu_key_refs, &gu_mxfp4, 1, d, 2 * ff, true)
                .or_else(|| {
                    if self.bf16_native_gemm {
                        self.matmul
                            .try_matmul_wt_batched_cached_bf16_native(&a_batch, &gu_key_refs, &gu_bf16, 1, d, 2 * ff, true)
                            .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&a_batch, &gu_key_refs, &gu_int8, &gu_bf16, &gu_f32, 1, d, 2 * ff, true))
                    } else {
                        self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&a_batch, &gu_key_refs, &gu_int8, &gu_bf16, &gu_f32, 1, d, 2 * ff, true)
                    }
                })
        } else if self.bf16_native_gemm {
            self.matmul
                .try_matmul_wt_batched_cached_bf16_native(&a_batch, &gu_key_refs, &gu_bf16, 1, d, 2 * ff, true)
                .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&a_batch, &gu_key_refs, &gu_int8, &gu_bf16, &gu_f32, 1, d, 2 * ff, true))
        } else {
            self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&a_batch, &gu_key_refs, &gu_int8, &gu_bf16, &gu_f32, 1, d, 2 * ff, true)
        }?;

        let limit = self.cfg.swiglu_limit;
        let alpha = self.cfg.swiglu_alpha;
        let fused: Vec<Vec<f32>> = picks
            .iter()
            .zip(gate_up.iter_mut())
            .map(|(&(e, _), gu)| {
                add_bias(gu, &self.tensor_row(&layer.gate_up_b, e, 2 * ff), 1, 2 * ff);
                let mut out = vec![0f32; ff];
                for i in 0..ff {
                    let gate = gu[2 * i].min(limit);
                    let up = gu[2 * i + 1].clamp(-limit, limit);
                    let glu = gate * (1.0 / (1.0 + (-(gate * alpha)).exp()));
                    out[i] = (up + 1.0) * glu;
                }
                out
            })
            .collect();

        let down_keys: Vec<String> = picks.iter().map(|&(e, _)| format!("{layer_idx}.mlp.experts.down_proj#{e}.native")).collect();
        let down_key_refs: Vec<&str> = down_keys.iter().map(String::as_str).collect();
        let down_int8: Vec<Int8Closure<'s>> = picks.iter().map(|_| Box::new(|| None) as Int8Closure<'s>).collect();
        let down_bf16: Vec<Bf16Closure<'s>> = picks
            .iter()
            .map(|&(e, _)| Box::new(move || self.expert_tensor_bf16_bits_row(&layer.down_w, &layer.down_mxfp4, e, ff * d)) as Bf16Closure<'s>)
            .collect();
        let down_f32: Vec<F32Closure<'s>> = picks.iter().map(|&(e, _)| Box::new(move || self.expert_tensor_row(&layer.down_w, &layer.down_mxfp4, e, ff * d).into_owned()) as F32Closure<'s>).collect();
        let down_mxfp4: Vec<Mxfp4Closure<'s>> = picks.iter().map(|&(e, _)| Box::new(move || layer.down_mxfp4.as_ref().and_then(|mx| mx.raw_expert_bytes(&self.tensors, e).ok())) as Mxfp4Closure<'s>).collect();
        // Same `is_gpu_active()` guard as the gate_up block above.
        if self.matmul.is_gpu_active() {
            if let Some(diag) = &self.moe_key_diag {
                if let Some(mx) = &layer.down_mxfp4 {
                    if self.mxfp4_native_kernel {
                        for (key, &(e, _)) in down_key_refs.iter().zip(picks.iter()) {
                            diag.record(key, (layer_idx, true, e), mx.raw_expert_byte_len(), self.matmul.gpu_cache_contains_mxfp4(key));
                        }
                    }
                } else {
                    for (key, &(e, _)) in down_key_refs.iter().zip(picks.iter()) {
                        diag.record(key, (layer_idx, true, e), (ff * d * 2) as u64, self.matmul.gpu_cache_contains_bf16(key));
                    }
                }
            }
        }
        let fused_slices: Vec<&[f32]> = fused.iter().map(|v| v.as_slice()).collect();
        // Same opt-in direct-BF16 path as the gate_up block above.
        let mut down = if self.mxfp4_native_kernel {
            self.matmul
                .try_matmul_wt_batched_cached_mxfp4_native(&fused_slices, &down_key_refs, &down_mxfp4, 1, ff, d, true)
                .or_else(|| {
                    if self.bf16_native_gemm {
                        self.matmul
                            .try_matmul_wt_batched_cached_bf16_native(&fused_slices, &down_key_refs, &down_bf16, 1, ff, d, true)
                            .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&fused_slices, &down_key_refs, &down_int8, &down_bf16, &down_f32, 1, ff, d, true))
                    } else {
                        self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&fused_slices, &down_key_refs, &down_int8, &down_bf16, &down_f32, 1, ff, d, true)
                    }
                })
        } else if self.bf16_native_gemm {
            self.matmul
                .try_matmul_wt_batched_cached_bf16_native(&fused_slices, &down_key_refs, &down_bf16, 1, ff, d, true)
                .or_else(|| self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&fused_slices, &down_key_refs, &down_int8, &down_bf16, &down_f32, 1, ff, d, true))
        } else {
            self.matmul.try_matmul_wt_batched_cached_bf16_or_f32(&fused_slices, &down_key_refs, &down_int8, &down_bf16, &down_f32, 1, ff, d, true)
        }?;

        let mut out = vec![0f32; d];
        for (i, &(e, weight)) in picks.iter().enumerate() {
            add_bias(&mut down[i], &self.tensor_row(&layer.down_b, e, d), 1, d);
            for j in 0..d {
                out[j] += weight * down[i][j];
            }
        }
        Some(out)
    }

    /// Runs the forward pass only on the new tokens `new_toks`, which
    /// start at the absolute position `start_pos` in the sequence -- same
    /// contract as every other family's `forward` (see `qwen2.rs`'s own
    /// doc comment), so `generate.rs` drives every model type identically.
    /// A thin single-item wrapper around `forward_batch` (issue #64,
    /// ported from `qwen3.rs`'s own identical reasoning): the
    /// single-sequence path stays byte-for-byte the same code as
    /// batch-of-one through `forward_batch`, rather than a second,
    /// separately-maintained copy of the same math that could quietly
    /// drift from it.
    pub fn forward(&self, new_toks: &[usize], start_pos: usize, cache: &mut KvCache) -> Vec<f32> {
        let mut items = [BatchItem { new_toks, start_pos, cache }];
        self.forward_batch(&mut items).pop().expect("forward_batch returns exactly one result per input item")
    }

    /// Runs the forward pass over several sequences' newly-seen tokens at
    /// once (issue #64's "true continuous/dynamic batching"), ported from
    /// `qwen3.rs`'s own `forward_batch` -- see its doc comment for the
    /// full "concatenate every item's rows into one bigger buffer" design
    /// and why that's exact, not an approximation, for every
    /// row-independent op. Two gpt-oss-specific differences from that
    /// design: every q/k/v/o projection here carries a bias (`add_bias`,
    /// `attention_bias: true` -- absent from Qwen3 entirely), and every
    /// layer is MoE (no `Mlp::Dense`/`decoder_sparse_step` branch to
    /// consider -- gpt-oss has no dense layers at all, see this module's
    /// doc comment). Attention is still genuinely per-item (own
    /// `start_pos`, own KV cache, own window/sinks-via-`layer` though
    /// those are the *same* for every item since they're per-layer, not
    /// per-sequence) and still run across items with `rayon`, same
    /// reasoning as `qwen3.rs`'s own (concurrent requests get real OS
    /// thread parallelism without batching; concatenating them onto one
    /// coordinator thread takes that away unless this loop asks for it
    /// back explicitly). Now carries the same fine-grained per-category
    /// (embed/attn/mlp_norm/router/experts/lm_head) cache-miss and
    /// timing breakdown `qwen3.rs`'s own `forward_batch` has (issues
    /// #103/#107) -- added once real RunPod numbers (still ~150-200x
    /// off llama.cpp's own published decode speed even after the
    /// batched-MoE-dispatch and cache-bypass fixes, issue #134's own
    /// follow-up work) made "where does the time actually go" a real
    /// question worth measuring instead of guessing at. One category
    /// fewer than `qwen3.rs`'s own breakdown: no `Mlp::Dense` branch to
    /// consider (every gpt-oss layer is MoE) and no QK-Norm category
    /// (gpt-oss has none).
    pub fn forward_batch(&self, items: &mut [BatchItem]) -> Vec<Vec<f32>> {
        let d = self.cfg.d;
        let heads = self.cfg.heads;
        let kv_heads = self.cfg.kv_heads;
        let hd = self.cfg.head_dim;
        let q_dim = heads * hd;
        let kv_dim = kv_heads * hd;

        let tns: Vec<usize> = items.iter().map(|it| it.new_toks.len()).collect();
        let mut offsets = Vec::with_capacity(items.len());
        let mut total_tn = 0usize;
        for &tn in &tns {
            offsets.push(total_tn);
            total_tn += tn;
        }
        // Issue #134: one NVTX range per call, named by shape rather
        // than guessed from a fixed delay -- every item contributing
        // exactly one new token is this model's own decode shape
        // (`moe_single_token_batched_gpu`'s `rows == 1` contract); any
        // item with more than one is prefill (or a mixed batch, which
        // still belongs under "prefill" since it's never the steady-
        // state per-token case the decode numbers are about). A no-op
        // unless `QUERN_NVTX` is set -- see `gpu::nvtx_range`'s own doc
        // comment.
        let _nvtx_phase = gpu::nvtx_range(if tns.iter().all(|&tn| tn == 1) { "gpt_oss.decode" } else { "gpt_oss.prefill" });

        // Per-category cache-miss deltas (same "snapshot the cumulative
        // process-wide counters immediately before and after a narrow
        // region that only touches that category's own tensors" trick
        // as `qwen3.rs`'s own `cache_snapshot` -- see its doc comment).
        let cache_snapshot = |matmul: &gpu::Matmul, tensors: &ModelWeights| -> (u64, u64, u64, u64) {
            let (gm, gb) = matmul.gpu_cache_stats().map(|(_, m, b)| (m, b)).unwrap_or((0, 0));
            let (rm, rb) = tensors.ram_cache_stats().map(|(_, m, b)| (m, b)).unwrap_or((0, 0));
            (gm, gb, rm, rb)
        };

        let fwd_start = Instant::now();
        let embed_start = Instant::now();
        let (embed_gm0, embed_gb0, embed_rm0, embed_rb0) = cache_snapshot(&self.matmul, &self.tensors);
        let mut x = vec![0f32; total_tn * d];
        for (item, &off) in items.iter().zip(&offsets) {
            for (i, &tok) in item.new_toks.iter().enumerate() {
                let row = self.tensors.get_f32_row("model.embed_tokens.weight", tok, d).unwrap_or_else(|e| panic!("riga {tok} di 'model.embed_tokens.weight' risolta a load() ma non a forward(): {e}"));
                x[(off + i) * d..(off + i + 1) * d].copy_from_slice(&row);
            }
        }
        let embed_ms = embed_start.elapsed().as_secs_f64() * 1000.0;
        let (embed_gm1, embed_gb1, embed_rm1, embed_rb1) = cache_snapshot(&self.matmul, &self.tensors);
        let embed_gpu_miss = embed_gm1 - embed_gm0;
        let embed_gpu_miss_bytes = embed_gb1 - embed_gb0;
        let embed_ram_miss = embed_rm1 - embed_rm0;
        let embed_ram_miss_bytes = embed_rb1 - embed_rb0;

        let mut attn_ms = 0.0f64;
        let mut mlp_norm_ms = 0.0f64;
        let mut router_ms = 0.0f64;
        let mut experts_ms = 0.0f64;
        let (mut attn_gpu_miss, mut attn_gpu_miss_bytes, mut attn_ram_miss, mut attn_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut mlp_norm_gpu_miss, mut mlp_norm_gpu_miss_bytes, mut mlp_norm_ram_miss, mut mlp_norm_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut router_gpu_miss, mut router_gpu_miss_bytes, mut router_ram_miss, mut router_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);
        let (mut experts_gpu_miss, mut experts_gpu_miss_bytes, mut experts_ram_miss, mut experts_ram_miss_bytes) = (0u64, 0u64, 0u64, 0u64);

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let attn_start = Instant::now();
            let (attn_gm0, attn_gb0, attn_rm0, attn_rb0) = cache_snapshot(&self.matmul, &self.tensors);
            // Attention block (pre-norm + residual). Norm and q/k/v/bias
            // run once, over every item's rows concatenated -- see this
            // method's doc comment.
            let h = self.matmul.rmsnorm(&x, total_tn, d, &self.tensor(&layer.ln1_w), self.cfg.eps, false);

            let mut q = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.q_w, &|| self.tensor_int8_quantized(&layer.q_w), &|| self.tensor_bf16_bits(&layer.q_w), &|| self.tensor(&layer.q_w), total_tn, d, q_dim);
            add_bias(&mut q, &self.tensor(&layer.q_b), total_tn, q_dim);
            let mut k_new = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.k_w, &|| self.tensor_int8_quantized(&layer.k_w), &|| self.tensor_bf16_bits(&layer.k_w), &|| self.tensor(&layer.k_w), total_tn, d, kv_dim);
            add_bias(&mut k_new, &self.tensor(&layer.k_b), total_tn, kv_dim);
            let mut v_new = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.v_w, &|| self.tensor_int8_quantized(&layer.v_w), &|| self.tensor_bf16_bits(&layer.v_w), &|| self.tensor(&layer.v_w), total_tn, d, kv_dim);
            add_bias(&mut v_new, &self.tensor(&layer.v_b), total_tn, kv_dim);

            // RoPE and attention are per-item -- see this method's doc
            // comment. `q`/`k_new` need disjoint mutable slices per item
            // to rotate in place, built once with `split_at_mut` since
            // items aren't equal length; `v_new` only needs reading.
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

            let sinks = self.tensor(&layer.sinks_w);
            let att_parts: Vec<Vec<f32>> = items
                .par_iter_mut()
                .zip(q_chunks)
                .zip(k_chunks)
                .zip(&offsets)
                .map(|(((item, q_item), k_item), &off)| {
                    let tn = item.new_toks.len();
                    self.matmul.apply_rope(q_item, tn, heads, hd, item.start_pos, self.cfg.rope_theta, Some(&self.cfg.rope_scaling));
                    self.matmul.apply_rope(k_item, tn, kv_heads, hd, item.start_pos, self.cfg.rope_theta, Some(&self.cfg.rope_scaling));

                    let lc = &mut item.cache.layers[layer_idx];
                    lc.k.extend_from_slice(k_item);
                    lc.v.extend_from_slice(&v_new[off * kv_dim..(off + tn) * kv_dim]);

                    self.matmul.causal_gqa_attention(q_item, &lc.k, &lc.v, &mut lc.gpu_cache, tn, heads, kv_heads, hd, item.start_pos, layer.window, Some(&sinks))
                })
                .collect();
            drop(sinks);

            let mut att = vec![0f32; total_tn * q_dim];
            for ((part, &off), &tn) in att_parts.into_iter().zip(&offsets).zip(&tns) {
                att[off * q_dim..(off + tn) * q_dim].copy_from_slice(&part);
            }

            let mut proj = self.matmul.matmul_wt_cached_bf16_or_f32(&att, &layer.o_w, &|| self.tensor_int8_quantized(&layer.o_w), &|| self.tensor_bf16_bits(&layer.o_w), &|| self.tensor(&layer.o_w), total_tn, q_dim, d);
            add_bias(&mut proj, &self.tensor(&layer.o_b), total_tn, d);
            add_in_place(&mut x, &proj);
            attn_ms += attn_start.elapsed().as_secs_f64() * 1000.0;
            let (attn_gm1, attn_gb1, attn_rm1, attn_rb1) = cache_snapshot(&self.matmul, &self.tensors);
            attn_gpu_miss += attn_gm1 - attn_gm0;
            attn_gpu_miss_bytes += attn_gb1 - attn_gb0;
            attn_ram_miss += attn_rm1 - attn_rm0;
            attn_ram_miss_bytes += attn_rb1 - attn_rb0;

            // MLP block (pre-norm + residual): router, then every
            // token's own top-k experts. `total_tn == 1` (a lone decode
            // step, no concurrent/continuous-batched load) tries
            // `moe_single_token_batched_gpu` first -- see its own doc
            // comment for why grouping by expert has nothing to group in
            // that case. `total_tn > 1` (prefill, or several items
            // batched together) keeps the existing grouped dispatch,
            // since overlap *between different tokens* sharing an
            // expert is already issue #99's own territory -- concatenating
            // items helps that grouping too, more tokens in one batch
            // means more chances several of them share an expert.
            let mlp_norm_start = Instant::now();
            let (mlp_norm_gm0, mlp_norm_gb0, mlp_norm_rm0, mlp_norm_rb0) = cache_snapshot(&self.matmul, &self.tensors);
            let h = self.matmul.rmsnorm(&x, total_tn, d, &self.tensor(&layer.ln2_w), self.cfg.eps, false);
            mlp_norm_ms += mlp_norm_start.elapsed().as_secs_f64() * 1000.0;
            let (mlp_norm_gm1, mlp_norm_gb1, mlp_norm_rm1, mlp_norm_rb1) = cache_snapshot(&self.matmul, &self.tensors);
            mlp_norm_gpu_miss += mlp_norm_gm1 - mlp_norm_gm0;
            mlp_norm_gpu_miss_bytes += mlp_norm_gb1 - mlp_norm_gb0;
            mlp_norm_ram_miss += mlp_norm_rm1 - mlp_norm_rm0;
            mlp_norm_ram_miss_bytes += mlp_norm_rb1 - mlp_norm_rb0;

            let router_start = Instant::now();
            let (router_gm0, router_gb0, router_rm0, router_rb0) = cache_snapshot(&self.matmul, &self.tensors);
            let mut router_logits = self.matmul.matmul_wt_cached_bf16_or_f32(&h, &layer.router_w, &|| self.tensor_int8_quantized(&layer.router_w), &|| self.tensor_bf16_bits(&layer.router_w), &|| self.tensor(&layer.router_w), total_tn, d, self.cfg.num_local_experts);
            add_bias(&mut router_logits, &self.tensor(&layer.router_b), total_tn, self.cfg.num_local_experts);
            router_ms += router_start.elapsed().as_secs_f64() * 1000.0;
            let (router_gm1, router_gb1, router_rm1, router_rb1) = cache_snapshot(&self.matmul, &self.tensors);
            router_gpu_miss += router_gm1 - router_gm0;
            router_gpu_miss_bytes += router_gb1 - router_gb0;
            router_ram_miss += router_rm1 - router_rm0;
            router_ram_miss_bytes += router_rb1 - router_rb0;

            let experts_start = Instant::now();
            let (experts_gm0, experts_gb0, experts_rm0, experts_rb0) = cache_snapshot(&self.matmul, &self.tensors);
            let moe_out = if total_tn == 1 {
                match self.moe_single_token_batched_gpu(layer_idx, &h, &router_logits, layer) {
                    Some(out) => out,
                    None => moe_dispatch_grouped_by_expert(&h, total_tn, d, &router_logits, self.cfg.num_local_experts, self.cfg.num_experts_per_tok, true, |expert_idx, gathered, rows| self.expert_mlp(layer_idx, expert_idx, gathered, rows, layer)),
                }
            } else {
                moe_dispatch_grouped_by_expert(&h, total_tn, d, &router_logits, self.cfg.num_local_experts, self.cfg.num_experts_per_tok, true, |expert_idx, gathered, rows| self.expert_mlp(layer_idx, expert_idx, gathered, rows, layer))
            };
            experts_ms += experts_start.elapsed().as_secs_f64() * 1000.0;
            let (experts_gm1, experts_gb1, experts_rm1, experts_rb1) = cache_snapshot(&self.matmul, &self.tensors);
            experts_gpu_miss += experts_gm1 - experts_gm0;
            experts_gpu_miss_bytes += experts_gb1 - experts_gb0;
            experts_ram_miss += experts_rm1 - experts_rm0;
            experts_ram_miss_bytes += experts_rb1 - experts_rb0;
            add_in_place(&mut x, &moe_out);
        }

        let lm_head_start = Instant::now();
        let (lm_head_gm0, lm_head_gb0, lm_head_rm0, lm_head_rb0) = cache_snapshot(&self.matmul, &self.tensors);
        let x = self.matmul.rmsnorm(&x, total_tn, d, &self.tensor("model.norm.weight"), self.cfg.eps, false);

        // Only each item's *last* row ever needs its logits (same
        // contract as `forward`) -- concatenate just those (one per
        // item, not per token) and run `lm_head` once over that much
        // smaller batch, same reasoning as `qwen3.rs`'s own.
        let mut last_rows = vec![0f32; items.len() * d];
        for (i, &off) in offsets.iter().enumerate() {
            let tn = tns[i];
            last_rows[i * d..(i + 1) * d].copy_from_slice(&x[(off + tn - 1) * d..(off + tn) * d]);
        }
        let logits = self.matmul.matmul_wt_cached_bf16_or_f32(
            &last_rows,
            "lm_head.weight",
            &|| self.tensor_int8_quantized("lm_head.weight"),
            &|| self.tensor_bf16_bits("lm_head.weight"),
            &|| self.tensor("lm_head.weight"),
            items.len(),
            d,
            self.cfg.vocab,
        );
        let lm_head_ms = lm_head_start.elapsed().as_secs_f64() * 1000.0;
        let (lm_head_gm1, lm_head_gb1, lm_head_rm1, lm_head_rb1) = cache_snapshot(&self.matmul, &self.tensors);
        let lm_head_gpu_miss = lm_head_gm1 - lm_head_gm0;
        let lm_head_gpu_miss_bytes = lm_head_gb1 - lm_head_gb0;
        let lm_head_ram_miss = lm_head_rm1 - lm_head_rm0;
        let lm_head_ram_miss_bytes = lm_head_rb1 - lm_head_rb0;

        let fwd_ms = fwd_start.elapsed().as_secs_f64() * 1000.0;
        let (gh, gm, gb) = self.matmul.gpu_cache_stats().unwrap_or((0, 0, 0));
        let (rh, rm, rb) = self.tensors.ram_cache_stats().unwrap_or((0, 0, 0));
        let (upload_ns, gemm_ns, dtoh_ns, convert_ns, prep_ns) = self.matmul.gpu_timing_stats().unwrap_or((0, 0, 0, 0, 0));
        // Issue #134's direct-BF16 GEMM path (see `bf16_native_gemm`'s
        // own doc comment): `0` whenever that path is off, or on but
        // never actually taken (e.g. every batch fell through to the
        // existing widen-then-f32 dispatch). Its own accessor, not part
        // of `gpu_timing_stats`'s shared tuple -- see
        // `gpu_bf16_native_narrow_ns`'s own doc comment for why.
        let bf16_native_narrow_ns = self.matmul.gpu_bf16_native_narrow_ns().unwrap_or(0);
        let mxfp4_native_kernel_calls = self.matmul.gpu_mxfp4_native_kernel_calls().unwrap_or(0);
        let (decode_ns, lock_ns) = self.tensors.ram_timing_stats().unwrap_or((0, 0));
        // `(0, 0, 0, 0, 0, 0)` when `moe_key_diag` is off (the default)
        // -- see `MoeKeyDiag`'s own doc comment on why this is opt-in,
        // not always-on like every other field logged here.
        let (moe_cold_misses, moe_cold_miss_bytes, moe_cross_layout_misses, moe_cross_layout_miss_bytes, moe_eviction_misses, moe_eviction_miss_bytes) =
            self.moe_key_diag.as_ref().map_or((0, 0, 0, 0, 0, 0), |d| d.snapshot());
        let (moe_total_picks, moe_reused_from_prev_step, moe_distinct_experts_touched, moe_max_expert_picks) =
            self.moe_key_diag.as_ref().map_or((0, 0, 0, 0), |d| d.locality_snapshot());
        // String, not a numeric field: see `MoeKeyDiag::trace_delta_str`'s
        // own doc comment -- only this call's own new entries, for an
        // offline cache-policy simulation to concatenate across every
        // `forward_batch` call's own log line, in order, back into the
        // full trace. `gpu_cache_bf16_budget_bytes` is logged every
        // call too (cheap, a single lock+load), not just once, so the
        // simulation has it even if it only reads the very last line.
        let moe_trace_delta = self.moe_key_diag.as_ref().map_or_else(String::new, |d| d.trace_delta_str());
        let gpu_cache_bf16_budget_bytes = self.matmul.gpu_cache_bf16_budget_bytes().unwrap_or(0);
        let (cpu_moe_decode_ns, cpu_moe_matmul_ns, cpu_moe_decode_minflt, cpu_moe_decode_majflt) = self.cpu_moe_timing_stats();
        tracing::debug!(
            total_tn, batch_items = items.len(), fwd_ms,
            embed_ms, attn_ms, mlp_norm_ms, router_ms, experts_ms, lm_head_ms,
            gpu_cache_hits = gh, gpu_cache_misses = gm, gpu_cache_miss_bytes = gb,
            ram_cache_hits = rh, ram_cache_misses = rm, ram_cache_miss_bytes = rb,
            gpu_upload_ns = upload_ns, gpu_gemm_ns = gemm_ns, gpu_dtoh_ns = dtoh_ns, gpu_convert_ns = convert_ns, gpu_prep_ns = prep_ns,
            gpu_bf16_native_narrow_ns = bf16_native_narrow_ns,
            gpu_mxfp4_native_kernel_calls = mxfp4_native_kernel_calls,
            ram_decode_ns = decode_ns, ram_lock_ns = lock_ns,
            cpu_moe_decode_ns, cpu_moe_matmul_ns, cpu_moe_decode_minflt, cpu_moe_decode_majflt,
            embed_gpu_miss, embed_gpu_miss_bytes, embed_ram_miss, embed_ram_miss_bytes,
            attn_gpu_miss, attn_gpu_miss_bytes, attn_ram_miss, attn_ram_miss_bytes,
            mlp_norm_gpu_miss, mlp_norm_gpu_miss_bytes, mlp_norm_ram_miss, mlp_norm_ram_miss_bytes,
            router_gpu_miss, router_gpu_miss_bytes, router_ram_miss, router_ram_miss_bytes,
            experts_gpu_miss, experts_gpu_miss_bytes, experts_ram_miss, experts_ram_miss_bytes,
            lm_head_gpu_miss, lm_head_gpu_miss_bytes, lm_head_ram_miss, lm_head_ram_miss_bytes,
            moe_cold_misses, moe_cold_miss_bytes, moe_cross_layout_misses, moe_cross_layout_miss_bytes, moe_eviction_misses, moe_eviction_miss_bytes,
            moe_total_picks, moe_reused_from_prev_step, moe_distinct_experts_touched, moe_max_expert_picks,
            moe_trace_delta, gpu_cache_bf16_budget_bytes,
            "gpt-oss forward_batch breakdown"
        );

        logits.chunks(self.cfg.vocab).map(<[f32]>::to_vec).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Requires a BF16 mirror of `openai/gpt-oss-20b` at
    /// `models/gpt-oss-20b-BF16` (see this module's doc comment for which
    /// mirror; not committed to the repo, ~38GB), not fetched by
    /// `scripts/fetch_hf_model.py` automatically given its size -- skips
    /// with a clear message instead of failing when it's not present,
    /// same reasoning as `qwen3.rs`'s equivalent helper.
    fn load_real_model() -> Option<&'static (GptOssModel, Bpe)> {
        static MODEL: std::sync::OnceLock<Option<(GptOssModel, Bpe)>> = std::sync::OnceLock::new();
        MODEL
            .get_or_init(|| match GptOssModel::load("models/gpt-oss-20b-BF16", 1, false, false, gpu::DEFAULT_MAX_VRAM_PCT) {
                Ok(pair) => Some(pair),
                Err(_) => {
                    eprintln!("skipping: models/gpt-oss-20b-BF16 not present");
                    None
                }
            })
            .as_ref()
    }

    /// `moe_single_token_batched_gpu` must produce the same result as
    /// the sequential `expert_mlp`-per-pick path it stands in for, on
    /// real weights -- same verification shape as `qwen3.rs`'s own
    /// `moe_single_token_batched_gpu_matches_cpu`, adapted for gpt-oss's
    /// fused tensors (no `SwiGluWeights`/per-expert names to build; the
    /// real model's own layer/router data is used directly). Same
    /// skip/availability posture as every other GPU-gated test here --
    /// this dev machine has neither the real checkpoint nor a CUDA
    /// device, so it only actually runs on rented hardware (RunPod).
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    #[cfg(feature = "gpu")]
    fn moe_single_token_batched_gpu_matches_sequential_expert_mlp() {
        if !gpu::available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let Some((cpu_model, _bpe)) = load_real_model() else { return };
        let Ok((gpu_model, _bpe2)) = GptOssModel::load("models/gpt-oss-20b-BF16", 1, false, true, gpu::DEFAULT_MAX_VRAM_PCT) else {
            panic!("models/gpt-oss-20b-BF16 present (per load_real_model above) but failed to load with --gpu");
        };
        let d = cpu_model.cfg.d;
        let layer_idx = 0;
        let layer = &gpu_model.layers[layer_idx];
        let h_row: Vec<f32> = (0..d).map(|i| ((i % 17) as f32) * 0.21 - 1.5).collect();
        let router_logits: Vec<f32> = (0..gpu_model.cfg.num_local_experts).map(|i| ((i * 5 % 7) as f32) * 0.9 - 2.0).collect();

        let picks = moe_topk(&router_logits, gpu_model.cfg.num_experts_per_tok, true);
        let mut expected = vec![0f32; d];
        for &(e, weight) in &picks {
            let down = cpu_model.expert_mlp(layer_idx, e, &h_row, 1, &cpu_model.layers[layer_idx]);
            for j in 0..d {
                expected[j] += weight * down[j];
            }
        }

        let got = gpu_model
            .moe_single_token_batched_gpu(layer_idx, &h_row, &router_logits, layer)
            .expect("--gpu active and available() true above, so the batched GPU path must actually run");

        assert_eq!(expected.len(), got.len());
        for (e, g) in expected.iter().zip(got.iter()) {
            assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
        }
    }

    /// `expert_mlp`'s GPU branch for `rows > 1` (prefill: several
    /// tokens routed to the same expert at once, the shape
    /// `moe_single_token_batched_gpu`'s own test above never exercises)
    /// must match its own CPU-only fast path exactly -- issue #134's
    /// layout-unification follow-up switched this branch from the
    /// transposed layout + `matmul_wt_cached_bf16_or_f32` to the native
    /// layout + a single-item call through the *batched* dispatcher
    /// (`try_matmul_wt_batched_cached_bf16_or_f32` with `batch_size ==
    /// 1`), so this is the one real-hardware check that change didn't
    /// regress prefill's own numbers, not just decode's.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    #[cfg(feature = "gpu")]
    fn expert_mlp_gpu_multi_row_matches_cpu_only_path() {
        if !gpu::available() {
            eprintln!("skipping: no CUDA device available");
            return;
        }
        let Some((cpu_model, _bpe)) = load_real_model() else { return };
        let Ok((gpu_model, _bpe2)) = GptOssModel::load("models/gpt-oss-20b-BF16", 1, false, true, gpu::DEFAULT_MAX_VRAM_PCT) else {
            panic!("models/gpt-oss-20b-BF16 present (per load_real_model above) but failed to load with --gpu");
        };
        let d = cpu_model.cfg.d;
        let (layer_idx, expert_idx, rows) = (1, 3, 5);
        let gathered: Vec<f32> = (0..rows * d).map(|i| ((i % 23) as f32) * 0.17 - 1.9).collect();

        let expected = cpu_model.expert_mlp(layer_idx, expert_idx, &gathered, rows, &cpu_model.layers[layer_idx]);
        let got = gpu_model.expert_mlp(layer_idx, expert_idx, &gathered, rows, &gpu_model.layers[layer_idx]);

        assert_eq!(expected.len(), got.len());
        for (e, g) in expected.iter().zip(got.iter()) {
            assert!((e - g).abs() < 1e-3, "expected {e}, got {g}");
        }
    }

    /// `forward_batch` over several sequences must give each one exactly
    /// the same logits as running `forward` on it alone -- same property,
    /// same test shape (two differently-sized prompts, prefill then two
    /// decode steps, sequential vs. batched), as `qwen3.rs`'s own
    /// `batched_forward_matches_sequential_forward_per_item`. For
    /// gpt-oss this also exercises that attention bias/sinks/window and
    /// the fused-tensor MoE dispatch all stay correctly *per-item* (own
    /// `start_pos`, own KV cache) even though every item's rows are
    /// concatenated through the shared per-layer projections.
    ///
    /// `#[ignore]`d by default -- see `model.rs`'s equivalent test's own
    /// comment and README's "Testing" section.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn batched_forward_matches_sequential_forward_per_item() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks_a: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let toks_b: Vec<usize> = bpe.encode("A completely different, and noticeably longer, prompt about something else entirely").into_iter().map(|t| t as usize).collect();
        assert!(toks_a.len() > 2 && toks_b.len() > 2, "need more than one token each to exercise a multi-token prefill");
        assert_ne!(toks_a.len(), toks_b.len(), "need two differently-sized prompts to exercise concatenation with mismatched lengths");

        let mut cache_a = model.new_cache();
        let logits_a_prefill = model.forward(&toks_a, 0, &mut cache_a);
        let logits_a_decode1 = model.forward(&toks_a[0..1], toks_a.len(), &mut cache_a);
        let logits_a_decode2 = model.forward(&toks_a[1..2], toks_a.len() + 1, &mut cache_a);

        let mut cache_b = model.new_cache();
        let logits_b_prefill = model.forward(&toks_b, 0, &mut cache_b);
        let logits_b_decode1 = model.forward(&toks_b[0..1], toks_b.len(), &mut cache_b);
        let logits_b_decode2 = model.forward(&toks_b[1..2], toks_b.len() + 1, &mut cache_b);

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

    /// Same property every other family's equivalent test checks: running
    /// the forward pass token-by-token through the KV cache must give the
    /// same logits as a single forward pass over the whole sequence at
    /// once. For gpt-oss this also exercises the attention bias, sinks,
    /// the alternating sliding-window/full attention, YaRN RoPE, and the
    /// fused-tensor MoE dispatch all at once.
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
    /// (issue #159's pattern) -- the property the test above doesn't
    /// cover: it checks internal coherence (incremental matches
    /// single-pass) but never compares against a real model's own logits,
    /// so it wouldn't catch a systematic bug (wrong sink placement,
    /// swapped gate/up interleave, a mis-scaled YaRN frequency) that
    /// still produces coherent-looking, wrong output.
    ///
    /// Reference values are the top-8 next-token logits the real Hugging
    /// Face `transformers` library computes over
    /// `models/gpt-oss-20b-BF16`, fed the exact token ids `bpe.encode`
    /// below produces for "The quick brown fox" (see
    /// `scripts/reference_logits.py`; not derived from this crate's own
    /// implementation). `1e-2` tolerance matches the other real-weights
    /// tests in this project (e.g. `qwen3.rs`'s own identically-named
    /// test); actual drift measured when these values were generated
    /// was under `0.001` for every entry. `#[ignore]`d for the same
    /// reason as the test above.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn logits_match_real_transformers_reference() {
        let Some((model, bpe)) = load_real_model() else { return };
        let toks: Vec<usize> = bpe.encode("The quick brown fox").into_iter().map(|t| t as usize).collect();
        let mut cache = model.new_cache();
        let logits = model.forward(&toks, 0, &mut cache);

        let reference: &[(usize, f32)] =
            &[(65613, 17.6498), (48704, 14.9755), (1, 13.3652), (672, 13.1481), (198, 13.1041), (3692, 12.7426), (1092, 12.7333), (3392, 12.3374)];
        let argmax = (0..logits.len()).max_by(|&a, &b| logits[a].partial_cmp(&logits[b]).unwrap()).unwrap();
        assert_eq!(argmax, reference[0].0, "argmax token id differs from the real reference implementation's");
        for &(id, expected) in reference {
            assert!((logits[id] - expected).abs() < 1e-2, "token {id}: quern={} reference={expected}", logits[id]);
        }
    }
}
