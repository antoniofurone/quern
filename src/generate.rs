//! The executable's only mode: loads a model downloaded from Hugging Face
//! (see `scripts/fetch_hf_model.py`) and generates text autoregressively
//! starting from a prompt. Dispatches between model families (see
//! `LoadedModel`) by `config.json`'s `model_type` field, which every
//! family's config has.

use crate::text::bpe::Bpe;
use crate::serve::chat::{self, ChatTemplate};
use crate::arch::gemma::GemmaModel;
use crate::gpu;
use crate::hw;
use crate::json;
use crate::arch::gpt_oss::GptOssModel;
use crate::arch::llama::LlamaModel;
use crate::arch::model::Gpt2Model;
use crate::ops::softmax;
use crate::arch::qwen2::Qwen2Model;
use crate::arch::qwen3::Qwen3Model;
use crate::rng::Rng;
use crate::text::sp_bpe::SentencePieceBpe;
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::process;
use std::sync::mpsc;
use std::sync::Arc;
use std::thread;
use std::time::Instant;

/// One loaded model + its tokenizer, for whichever family `config.json`
/// named. Adding a family means adding one variant here and one match arm
/// per method -- not touching the generation loop in `run`, which only
/// ever calls through this enum.
pub(crate) enum LoadedModel {
    Gpt2(Gpt2Model, Bpe),
    Gemma(GemmaModel, SentencePieceBpe),
    Qwen2(Qwen2Model, Bpe),
    Llama(LlamaModel, Bpe),
    Qwen3(Qwen3Model, Bpe),
    GptOss(GptOssModel, Bpe),
}

/// The KV cache variant matching whichever `LoadedModel` variant created
/// it. `LoadedModel::forward` matches the two together; mismatching them
/// is a logic error in this file, not something a caller could trigger.
/// `Clone` (a plain deep copy, see each family's own `KvCache` doc
/// comment) is what lets `PrefixCache` hand out independent copies of a
/// reused cache (issue #21) instead of sharing one mutably across
/// requests.
#[derive(Clone)]
pub(crate) enum Cache {
    Gpt2(crate::arch::model::KvCache),
    Gemma(crate::arch::gemma::KvCache),
    Qwen2(crate::arch::qwen2::KvCache),
    Llama(crate::arch::llama::KvCache),
    Qwen3(crate::arch::qwen3::KvCache),
    GptOss(crate::arch::gpt_oss::KvCache),
}

impl LoadedModel {
    /// Reads `config.json`'s `model_type` field to pick which family's
    /// loader to run. Defaults to GPT-2 when absent, matching this
    /// project's behavior before any other family existed (and GPT-2's
    /// own HF checkpoints do always set it, so this only matters for a
    /// hand-written `config.json` missing the field entirely).
    /// `use_gpu`/`max_vram_pct` are threaded through to `Qwen2Model::load`,
    /// `LlamaModel::load` and `Qwen3Model::load` (issues #77/#85) --
    /// GPT-2 and Gemma 1 still ignore both: GPT-2 has no realistic
    /// production use at any size it ships, and Gemma 1 GPU support is
    /// deferred to whenever a newer Gemma generation (2/3/4) lands as its
    /// own model (see the README's GPU section). `use_gpu` is a request,
    /// not a guarantee: `gpu::Matmul::new` itself falls back to the CPU
    /// (logging why) when the `gpu` feature isn't built in, no CUDA device
    /// is available, or GPU init fails -- in which case `max_vram_pct` is
    /// simply unused.
    pub(crate) fn load(dir: &str, max_ram_pct: u8, quantize: bool, use_gpu: bool, max_vram_pct: u8) -> Result<LoadedModel, String> {
        let config_path = format!("{}/config.json", dir.trim_end_matches('/'));
        let config_src = fs::read_to_string(&config_path).map_err(|e| format!("{config_path}: {e}"))?;
        let config = json::parse(&config_src)?;
        let model_type = config.get("model_type").and_then(json::Value::as_str).unwrap_or("gpt2");
        match model_type {
            "gemma" => GemmaModel::load(dir, max_ram_pct, quantize).map(|(m, t)| LoadedModel::Gemma(m, t)),
            // Later Gemma generations each use their own `model_type` and
            // have a structurally different forward pass (sliding-window
            // local/global attention, logit soft-capping, extra norms,
            // multimodal inputs -- see gemma.rs's module docs and issue
            // #2's notes). Rejecting them explicitly here, rather than
            // falling through to the GPT-2 loader below, avoids a
            // confusing "config.json: field 'n_embd' missing" error for
            // what's actually an unsupported (but valid) Gemma config.
            // Verified against transformers' own configuration_*.py for
            // each generation, not guessed -- only the top-level
            // `model_type` a repo's own config.json would set is listed;
            // the nested `*_text`/`*_audio`/`*_vision` variants exist only
            // inside a multimodal config, never as a repo's own type.
            "gemma2" | "gemma3" | "gemma3_text" | "gemma3n" | "gemma4" | "gemma4_unified" => {
                Err(format!("model_type '{model_type}' non ancora supportato (solo Gemma 1, model_type 'gemma'; vedi issue #2)"))
            }
            "qwen2" => Qwen2Model::load(dir, max_ram_pct, quantize, use_gpu, max_vram_pct).map(|(m, t)| LoadedModel::Qwen2(m, t)),
            "llama" => LlamaModel::load(dir, max_ram_pct, quantize, use_gpu, max_vram_pct).map(|(m, t)| LoadedModel::Llama(m, t)),
            // Dense (`model_type: "qwen3"`) and MoE (`model_type:
            // "qwen3_moe"`) both load here -- confirmed by fetching
            // `Qwen3-30B-A3B`'s and `Qwen3-235B-A22B`'s real `config.json`
            // directly (issue #65), NOT the same `model_type` string as
            // first assumed when this comment was written: both real MoE
            // checkpoints report `"qwen3_moe"`, which this match arm
            // originally didn't list at all -- it would have silently
            // fallen through to the GPT-2 loader below and failed with a
            // confusing "config.json: campo 'n_embd' mancante" instead of
            // ever reaching `Qwen3Model::load`. `Qwen3Model::load` itself
            // still decides dense vs. MoE per layer from `num_experts`'s
            // presence in config.json (see qwen3.rs's module docs).
            "qwen3" | "qwen3_moe" => Qwen3Model::load(dir, max_ram_pct, quantize, use_gpu, max_vram_pct).map(|(m, t)| LoadedModel::Qwen3(m, t)),
            // Issue #134. `model_type: "gpt_oss"`, confirmed directly from
            // the real `openai/gpt-oss-20b` `config.json` -- see
            // `gpt_oss.rs`'s own module doc comment for why this loads a
            // BF16 mirror checkpoint, not the official MXFP4 one.
            "gpt_oss" => GptOssModel::load(dir, max_ram_pct, quantize, use_gpu, max_vram_pct).map(|(m, t)| LoadedModel::GptOss(m, t)),
            _ => Gpt2Model::load(dir, max_ram_pct, quantize).map(|(m, t)| LoadedModel::Gpt2(m, t)),
        }
    }

    fn encode(&self, text: &str) -> Vec<usize> {
        match self {
            LoadedModel::Gpt2(_, bpe) => bpe.encode(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Gemma(_, t) => t.encode(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Qwen2(_, bpe) => bpe.encode(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Llama(_, bpe) => bpe.encode(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Qwen3(_, bpe) => bpe.encode(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::GptOss(_, bpe) => bpe.encode(text).into_iter().map(|t| t as usize).collect(),
        }
    }

    /// Encodes an already chat-template-rendered prompt (see `--chat` in
    /// `run`): unlike `encode`, never auto-prepends a family's own bos
    /// token (`Bpe::encode_no_bos`), since a template that needs one (Llama
    /// 3's does) already put its literal text in the rendered string --
    /// `encode`'s unconditional prepend would double it. Identical to
    /// `encode` for every family that doesn't auto-prepend anything
    /// (Gpt2/Qwen2/Qwen3/Gemma all pass `text` straight through either way).
    pub(crate) fn encode_chat(&self, text: &str) -> Vec<usize> {
        match self {
            LoadedModel::Gpt2(_, bpe) => bpe.encode_no_bos(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Gemma(_, t) => t.encode(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Qwen2(_, bpe) => bpe.encode_no_bos(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Llama(_, bpe) => bpe.encode_no_bos(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::Qwen3(_, bpe) => bpe.encode_no_bos(text).into_iter().map(|t| t as usize).collect(),
            LoadedModel::GptOss(_, bpe) => bpe.encode_no_bos(text).into_iter().map(|t| t as usize).collect(),
        }
    }

    /// Resolves a literal token string (e.g. a chat template's `eos_token`,
    /// such as `<|im_end|>`/`<|eot_id|>`) to its id, for the generation
    /// loop's stop check in `--chat` mode. `None` for Gemma (its
    /// `SentencePieceBpe` has no equivalent lookup today -- out of scope
    /// for #54, which only covers Qwen2/Qwen3/Llama 3) and whenever the
    /// text isn't a token this model's vocabulary actually has.
    pub(crate) fn token_id_for(&self, text: &str) -> Option<u32> {
        match self {
            LoadedModel::Gpt2(_, bpe) => bpe.token_to_id(text),
            LoadedModel::Gemma(_, _) => None,
            LoadedModel::Qwen2(_, bpe) => bpe.token_to_id(text),
            LoadedModel::Llama(_, bpe) => bpe.token_to_id(text),
            LoadedModel::Qwen3(_, bpe) => bpe.token_to_id(text),
            LoadedModel::GptOss(_, bpe) => bpe.token_to_id(text),
        }
    }

    fn decode_token_streaming(&self, id: u32, pending: &mut Vec<u8>) -> String {
        match self {
            LoadedModel::Gpt2(_, bpe) => bpe.decode_token_streaming(id, pending),
            LoadedModel::Gemma(_, t) => t.decode_token_streaming(id, pending),
            LoadedModel::Qwen2(_, bpe) => bpe.decode_token_streaming(id, pending),
            LoadedModel::Llama(_, bpe) => bpe.decode_token_streaming(id, pending),
            LoadedModel::Qwen3(_, bpe) => bpe.decode_token_streaming(id, pending),
            LoadedModel::GptOss(_, bpe) => bpe.decode_token_streaming(id, pending),
        }
    }

    fn ctx(&self) -> usize {
        match self {
            LoadedModel::Gpt2(m, _) => m.cfg.ctx,
            LoadedModel::Gemma(m, _) => m.cfg.ctx,
            LoadedModel::Qwen2(m, _) => m.cfg.ctx,
            LoadedModel::Llama(m, _) => m.cfg.ctx,
            LoadedModel::Qwen3(m, _) => m.cfg.ctx,
            LoadedModel::GptOss(m, _) => m.cfg.ctx,
        }
    }

    pub(crate) fn eos_token_id(&self) -> u32 {
        match self {
            LoadedModel::Gpt2(m, _) => m.cfg.eos_token_id,
            LoadedModel::Gemma(m, _) => m.cfg.eos_token_id,
            LoadedModel::Qwen2(m, _) => m.cfg.eos_token_id,
            LoadedModel::Llama(m, _) => m.cfg.eos_token_id,
            LoadedModel::Qwen3(m, _) => m.cfg.eos_token_id,
            LoadedModel::GptOss(m, _) => m.cfg.eos_token_id,
        }
    }

    /// Issue #161 diagnostic: only `Qwen3` (the only family with an MoE
    /// path today) has anything to report -- a no-op for every other
    /// variant, not an error, since `generate`'s own call site below
    /// doesn't know or care which family it's holding.
    fn log_expert_pick_diagnostic(&self) {
        if let LoadedModel::Qwen3(m, _) = self {
            m.log_expert_pick_diagnostic();
        }
    }

    fn new_cache(&self) -> Cache {
        match self {
            LoadedModel::Gpt2(m, _) => Cache::Gpt2(m.new_cache()),
            LoadedModel::Gemma(m, _) => Cache::Gemma(m.new_cache()),
            LoadedModel::Qwen2(m, _) => Cache::Qwen2(m.new_cache()),
            LoadedModel::Llama(m, _) => Cache::Llama(m.new_cache()),
            LoadedModel::Qwen3(m, _) => Cache::Qwen3(m.new_cache()),
            LoadedModel::GptOss(m, _) => Cache::GptOss(m.new_cache()),
        }
    }

    /// Panics if `cache` is the wrong variant for this model -- can only
    /// happen if `run` mixed a cache from one `LoadedModel` with a
    /// different one, which it never does (one cache, created once per
    /// generation, reused for every `forward` call in that same run).
    fn forward(&self, new_toks: &[usize], start_pos: usize, cache: &mut Cache) -> Vec<f32> {
        match (self, cache) {
            (LoadedModel::Gpt2(m, _), Cache::Gpt2(c)) => m.forward(new_toks, start_pos, c),
            (LoadedModel::Gemma(m, _), Cache::Gemma(c)) => m.forward(new_toks, start_pos, c),
            (LoadedModel::Qwen2(m, _), Cache::Qwen2(c)) => m.forward(new_toks, start_pos, c),
            (LoadedModel::Llama(m, _), Cache::Llama(c)) => m.forward(new_toks, start_pos, c),
            (LoadedModel::Qwen3(m, _), Cache::Qwen3(c)) => m.forward(new_toks, start_pos, c),
            (LoadedModel::GptOss(m, _), Cache::GptOss(c)) => m.forward(new_toks, start_pos, c),
            _ => unreachable!("cache/model family mismatch"),
        }
    }

    /// Batched version of `forward` (issue #64): runs every item's step
    /// together when this model family actually supports it (Qwen3 only
    /// today, both dense and MoE -- see `qwen3::Qwen3Model::forward_batch`'s
    /// own doc comment for the "merge into one matmul" design), falling
    /// back to one plain `forward` call per item, in order, for every
    /// other family. Either way the *results* are identical to calling
    /// `forward` once per item separately -- this only changes whether
    /// that happens as one bigger call or several small ones.
    fn forward_batch(&self, items: &mut [ForwardItem]) -> Vec<Vec<f32>> {
        match self {
            LoadedModel::Qwen3(m, _) => {
                let mut qitems: Vec<crate::arch::qwen3::BatchItem> = items
                    .iter_mut()
                    .map(|it| {
                        let Cache::Qwen3(c) = it.cache else { unreachable!("cache/model family mismatch") };
                        crate::arch::qwen3::BatchItem { new_toks: it.new_toks, start_pos: it.start_pos, cache: c }
                    })
                    .collect();
                m.forward_batch(&mut qitems)
            }
            LoadedModel::GptOss(m, _) => {
                let mut gitems: Vec<crate::arch::gpt_oss::BatchItem> = items
                    .iter_mut()
                    .map(|it| {
                        let Cache::GptOss(c) = it.cache else { unreachable!("cache/model family mismatch") };
                        crate::arch::gpt_oss::BatchItem { new_toks: it.new_toks, start_pos: it.start_pos, cache: c }
                    })
                    .collect();
                m.forward_batch(&mut gitems)
            }
            _ => items.iter_mut().map(|it| self.forward(it.new_toks, it.start_pos, it.cache)).collect(),
        }
    }

    pub(crate) fn log_loaded(&self) {
        match self {
            LoadedModel::Gpt2(m, _) => {
                tracing::info!(family = "gpt2", layers = m.cfg.layers, d = m.cfg.d, heads = m.cfg.heads, vocab = m.cfg.vocab, ctx = m.cfg.ctx, "model loaded")
            }
            LoadedModel::Gemma(m, _) => tracing::info!(
                family = "gemma",
                layers = m.cfg.layers,
                d = m.cfg.d,
                heads = m.cfg.heads,
                kv_heads = m.cfg.kv_heads,
                vocab = m.cfg.vocab,
                ctx = m.cfg.ctx,
                "model loaded"
            ),
            LoadedModel::Qwen2(m, _) => tracing::info!(
                family = "qwen2",
                layers = m.cfg.layers,
                d = m.cfg.d,
                heads = m.cfg.heads,
                kv_heads = m.cfg.kv_heads,
                vocab = m.cfg.vocab,
                ctx = m.cfg.ctx,
                "model loaded"
            ),
            LoadedModel::Llama(m, _) => tracing::info!(
                family = "llama",
                layers = m.cfg.layers,
                d = m.cfg.d,
                heads = m.cfg.heads,
                kv_heads = m.cfg.kv_heads,
                vocab = m.cfg.vocab,
                ctx = m.cfg.ctx,
                "model loaded"
            ),
            LoadedModel::Qwen3(m, _) => tracing::info!(
                family = "qwen3",
                layers = m.cfg.layers,
                d = m.cfg.d,
                heads = m.cfg.heads,
                kv_heads = m.cfg.kv_heads,
                vocab = m.cfg.vocab,
                ctx = m.cfg.ctx,
                "model loaded"
            ),
            LoadedModel::GptOss(m, _) => tracing::info!(
                family = "gpt_oss",
                layers = m.cfg.layers,
                d = m.cfg.d,
                heads = m.cfg.heads,
                kv_heads = m.cfg.kv_heads,
                vocab = m.cfg.vocab,
                ctx = m.cfg.ctx,
                num_local_experts = m.cfg.num_local_experts,
                num_experts_per_tok = m.cfg.num_experts_per_tok,
                "model loaded"
            ),
        }
    }
}

/// One prompt this process has already prefilled, kept by `PrefixCache`
/// for a later request to reuse (see its own doc comment).
struct PrefixEntry {
    toks: Vec<usize>,
    cache: Cache,
    last_used: Instant,
}

/// Cross-request KV-cache reuse for a shared prompt prefix (issue #21):
/// when a new request's prompt starts with the exact tokens of a prompt
/// this process already prefilled, `lookup` hands back that earlier KV
/// cache -- cloned, so the caller gets its own independent copy to
/// extend (see `Cache`'s own doc comment on why cloning a plain
/// `Vec<f32>`-backed cache is so much cheaper than recomputing it) --
/// so `complete` only has to run the forward pass on the tokens past
/// that point, not the whole prompt again. The common case this helps
/// is an ordinary multi-turn chat: each new request resends the whole
/// conversation so far (issue #60), and that whole prefix was already
/// cached by the previous turn's own request.
///
/// Only ever stores state from this process's own prefills, taken right
/// after the prompt is processed and before any token is generated from
/// it (see `complete`'s call to `insert`) -- never a request's generated
/// answer, whose retokenized form (if a caller feeds it back as the next
/// turn's conversation history) is not guaranteed to match the literal
/// token ids this process generated it as. That's never a correctness
/// risk either way: a hit requires the stored tokens to match the new
/// request's own tokens exactly (`lookup`), so anything that doesn't
/// retokenize identically just misses -- falling back to the
/// always-correct, always-available behavior of recomputing everything,
/// never to a wrong answer.
///
/// Deliberately a plain in-process, in-memory LRU, not a shared store:
/// `quern serve` scales horizontally by running more independent
/// processes behind a load balancer, each with its own cache and no
/// coordination between them (see `server.rs`). A request that lands on
/// a process that hasn't seen its prefix before is just a miss, not a
/// correctness issue -- so there is nothing to keep synchronized across
/// processes, and no shared cache server to add as a dependency or a
/// bottleneck. Sizing `capacity` (one entry per distinct prompt prefix
/// this process has prefilled, each holding a full KV cache -- real
/// additional RAM, same as an extra concurrent `KvCache` would cost, see
/// `quern serve --help`'s note on `--max-concurrent`) is on whoever
/// deploys this process, same as `--max-concurrent` already is.
pub(crate) struct PrefixCache {
    entries: std::sync::Mutex<Vec<PrefixEntry>>,
    capacity: usize,
}

/// The index of the longest entry in `candidates` that is a *strict*
/// prefix of `toks` (shorter than `toks`, every token equal) -- `None` if
/// none qualifies. A free function, not a `PrefixCache` method, so it can
/// be unit tested directly on plain token vectors, without a real `Cache`
/// (which only a loaded model can create).
fn longest_strict_prefix_match(candidates: &[&[usize]], toks: &[usize]) -> Option<usize> {
    candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| c.len() < toks.len() && **c == &toks[..c.len()])
        .max_by_key(|(_, c)| c.len())
        .map(|(i, _)| i)
}

impl PrefixCache {
    pub(crate) fn new(capacity: usize) -> PrefixCache {
        PrefixCache { entries: std::sync::Mutex::new(Vec::new()), capacity }
    }

    /// The longest stored entry whose tokens are a *strict* prefix of
    /// `toks` -- never the full length, since `complete` always needs at
    /// least one fresh token to forward to get logits for sampling the
    /// first generated token (a cache has no stored logits, only K/V).
    /// Returns how many of `toks` that entry already covers, plus a
    /// clone of its cache for the caller to extend; `None` when
    /// `capacity` is 0 (prefix caching disabled) or nothing matches.
    fn lookup(&self, toks: &[usize]) -> Option<(usize, Cache)> {
        if self.capacity == 0 {
            return None;
        }
        let mut entries = self.entries.lock().unwrap();
        let candidates: Vec<&[usize]> = entries.iter().map(|e| e.toks.as_slice()).collect();
        let i = longest_strict_prefix_match(&candidates, toks)?;
        entries[i].last_used = Instant::now();
        Some((entries[i].toks.len(), entries[i].cache.clone()))
    }

    /// Records `toks`'s cache state for a future request to reuse. A
    /// no-op when `capacity` is 0, or when an entry for these exact
    /// tokens already exists (same tokens -> the same deterministic
    /// cache content, nothing to update but how recently it was used).
    /// Evicts the least-recently-used entry first when already at
    /// `capacity`.
    fn insert(&self, toks: Vec<usize>, cache: Cache) {
        if self.capacity == 0 {
            return;
        }
        let mut entries = self.entries.lock().unwrap();
        if let Some(e) = entries.iter_mut().find(|e| e.toks == toks) {
            e.last_used = Instant::now();
            return;
        }
        if entries.len() >= self.capacity {
            if let Some((i, _)) = entries.iter().enumerate().min_by_key(|(_, e)| e.last_used) {
                entries.remove(i);
            }
        }
        entries.push(PrefixEntry { toks, cache, last_used: Instant::now() });
    }
}

/// One sequence's forward-pass step, passed to `LoadedModel::forward_batch`
/// -- same three pieces `forward` itself takes, bundled as a struct so
/// several can be passed together. A separate type from
/// `qwen3::BatchItem` since this one wraps the family-dispatching `Cache`
/// enum, not a single family's own KV cache type.
struct ForwardItem<'a> {
    new_toks: &'a [usize],
    start_pos: usize,
    cache: &'a mut Cache,
}

/// One pending forward-pass step submitted to `Batcher` (see its own doc
/// comment): owns `cache` outright (moved here, not borrowed) because
/// `Batcher::forward` may run it on a different thread than the one that
/// submitted it, and hands it back through `reply` once the step runs.
struct BatchSubmission {
    new_toks: Vec<usize>,
    start_pos: usize,
    cache: Cache,
    reply: mpsc::Sender<(Vec<f32>, Cache)>,
}

/// Coordinates batching several in-flight requests' forward-pass steps
/// into one call, when the loaded model family actually supports it
/// (issue #64: "true continuous/dynamic batching") -- spawned once per
/// `quern serve` process when `--continuous-batching` is passed (see
/// `server.rs`), with every worker thread holding its own `Clone` of
/// this (see below for why a `Clone` per thread, not one shared `&self`
/// behind an `Arc`). Not used by the CLI at all (`generate::run` always
/// calls `complete` with `batcher: None`): there is only ever one
/// request in flight there, so there is never anything to batch with.
///
/// `Batcher` is `Clone` because `mpsc::Sender` is `Send` but not `Sync`:
/// several worker threads must each have their own producer handle onto
/// the same channel (exactly what cloning a `Sender` is for), rather
/// than sharing one `Sender` behind a reference the way `Arc<LoadedModel>`
/// shares read-only model weights elsewhere in this module.
#[derive(Clone)]
pub(crate) struct Batcher {
    sender: mpsc::Sender<BatchSubmission>,
}

impl Batcher {
    /// Spawns the dedicated coordinator thread that owns `model` for as
    /// long as any clone of the returned `Batcher` (and so the sender
    /// side of its channel) is still alive, and runs every batched
    /// forward pass -- see `run_batcher` for the batching loop itself.
    /// `max_batch` caps how many submissions one `forward_batch` call
    /// covers (in practice `--max-concurrent`: at most that many
    /// requests can ever be in flight at once, so there's never more to
    /// collect); `window` bounds how long the *first* submission in a
    /// new batch waits for others to join it before running alone, so a
    /// single in-flight request is never slowed down waiting for company
    /// that was never coming.
    pub(crate) fn spawn(model: Arc<LoadedModel>, max_batch: usize, window: std::time::Duration) -> Batcher {
        let (sender, receiver) = mpsc::channel::<BatchSubmission>();
        thread::spawn(move || run_batcher(&model, receiver, max_batch, window));
        Batcher { sender }
    }

    /// Submits one forward-pass step and blocks until its result (and
    /// `cache`, handed back) is ready. Same contract as
    /// `LoadedModel::forward`, except `cache` is consumed and returned
    /// rather than taken by `&mut` -- see `BatchSubmission`'s doc comment
    /// for why.
    pub(crate) fn forward(&self, new_toks: Vec<usize>, start_pos: usize, cache: Cache) -> (Vec<f32>, Cache) {
        let (reply, reply_rx) = mpsc::channel();
        self.sender.send(BatchSubmission { new_toks, start_pos, cache, reply }).expect("batcher coordinator thread exited unexpectedly");
        reply_rx.recv().expect("batcher coordinator dropped a submission without answering it")
    }
}

/// The batching loop `Batcher::spawn` runs on its own dedicated thread:
/// blocks for the next submission, then -- rather than running it alone
/// right away -- waits up to `window` for more submissions to arrive
/// (capped at `max_batch` total), so that concurrent requests landing
/// close together in time get merged into one `forward_batch` call
/// instead of each paying for its own. Loops until every `Batcher` clone
/// (and so every sender) is dropped, at which point `receiver.recv()`
/// starts returning `Err` and this thread exits -- the normal way this
/// ends when `quern serve` shuts down, not an error condition.
fn run_batcher(model: &LoadedModel, receiver: mpsc::Receiver<BatchSubmission>, max_batch: usize, window: std::time::Duration) {
    loop {
        let collect_start = Instant::now();
        let first = match receiver.recv() {
            Ok(s) => s,
            Err(_) => return,
        };
        let mut batch = vec![first];
        let deadline = Instant::now() + window;
        while batch.len() < max_batch {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            match receiver.recv_timeout(remaining) {
                Ok(s) => batch.push(s),
                Err(_) => break, // window elapsed, or every sender dropped
            }
        }
        // `collect_ms` includes the first `receiver.recv()` above, which
        // blocks on however long it takes the *next* request to even
        // submit a step (e.g. idle time between generations) -- not
        // itself a batching cost, but kept in rather than split out
        // since issue #90 cares about where *wall-clock* goes overall,
        // and a near-zero value here (the common case under real
        // concurrent load, where requests queue up quickly) still shows
        // that collection isn't where the time is going.
        let collect_ms = collect_start.elapsed().as_secs_f64() * 1000.0;

        // Worth knowing on its own, separate from any one request's own
        // prefill/decode timing: how often, and how many requests at a
        // time, this coordinator actually found something to batch, not
        // just whether it's running at all.
        let batch_size = batch.len();
        let forward_start = Instant::now();
        let results = {
            let mut items: Vec<ForwardItem> = batch.iter_mut().map(|s| ForwardItem { new_toks: &s.new_toks, start_pos: s.start_pos, cache: &mut s.cache }).collect();
            model.forward_batch(&mut items)
        };
        let forward_ms = forward_start.elapsed().as_secs_f64() * 1000.0;

        let reply_start = Instant::now();
        for (submission, logits) in batch.into_iter().zip(results) {
            let BatchSubmission { cache, reply, .. } = submission;
            // Ignoring a send error: it would only mean the requester's
            // thread gave up waiting, which never happens today (no
            // request cancellation exists yet) -- not worth a panic if
            // it ever did.
            let _ = reply.send((logits, cache));
        }
        let reply_ms = reply_start.elapsed().as_secs_f64() * 1000.0;
        tracing::debug!(batch_size, collect_ms, forward_ms, reply_ms, "forward pass batch");
    }
}

/// Sampling controls beyond plain temperature, named after their
/// OpenAI-API counterparts (`frequency_penalty`, `presence_penalty`,
/// `top_p`) since an OpenAI-compatible HTTP server is the eventual goal
/// (issue #6) -- matching those names now means no parameter translation
/// layer needed later. Each field's "disabled" value matches what that API
/// uses as its own default, so passing none of these behaves exactly like
/// before this feature existed.
pub(crate) struct SamplingParams {
    pub(crate) temp: f32,
    pub(crate) top_k: usize,             // 0 = disabled (no restriction)
    pub(crate) top_p: f32,                // 1.0 = disabled
    pub(crate) frequency_penalty: f32,    // 0.0 = disabled
    pub(crate) presence_penalty: f32,     // 0.0 = disabled
}

/// Samples the next token from the logits.
///
/// `counts` holds how many times each token id has already appeared in the
/// sequence so far (prompt included): `frequency_penalty` subtracts
/// `frequency_penalty * count` from a token's logit, `presence_penalty`
/// subtracts a flat amount for any token that appeared at all (count > 0).
/// Both are applied *before* temperature/top-k/top-p, and apply even in
/// greedy mode (`temp <= 0`) -- unlike top-k/top-p, which only affect which
/// token is *sampled* among several candidates, a penalty changes which
/// token is the single best one, which is exactly what breaks a
/// deterministic repetition loop.
///
/// temp <= 0 => greedy (argmax, deterministic); otherwise softmax with
/// temperature, then top-k/top-p filtering (see `apply_top_k_top_p`), then
/// cumulative-sum sampling.
fn sample(logits: &[f32], params: &SamplingParams, counts: &HashMap<usize, u32>, rng: &mut Rng) -> usize {
    let mut adjusted: Vec<f32> = logits.to_vec();
    if params.frequency_penalty != 0.0 || params.presence_penalty != 0.0 {
        for (&tok, &count) in counts {
            adjusted[tok] -= params.presence_penalty + params.frequency_penalty * count as f32;
        }
    }

    if params.temp <= 0.0 {
        return adjusted.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
    }

    let mut p: Vec<f32> = adjusted.iter().map(|l| l / params.temp).collect();
    softmax(&mut p);
    apply_top_k_top_p(&mut p, params.top_k, params.top_p);

    let mut r = rng.uniform() * p.iter().sum::<f32>();
    for (i, w) in p.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    p.len() - 1 // fallback for floating-point rounding
}

/// Restricts a probability distribution to the top-k highest-probability
/// tokens and/or the smallest nucleus whose cumulative probability reaches
/// `top_p`, zeroing everything else out (not renormalized here: `sample`'s
/// cumulative-sum loop already scales its random draw by the remaining
/// sum, which is equivalent and avoids a second pass over `p`).
///
/// With `--top-k` set, only the kept `k` indices ever need to end up
/// ordered (top-p's cumulative-sum scan below needs them sorted
/// descending, but only among themselves — the eventual cutoff is always
/// `min(k, p_cutoff)`, so nothing past position `k` could ever matter):
/// `select_nth_unstable_by` partitions the k highest to the front in
/// O(n), then only that k-sized prefix gets sorted, instead of sorting
/// the whole vocabulary just to keep a handful of tokens (measured: 5-8x
/// faster for `--top-k 40` across GPT-2/Qwen2/Gemma's vocab sizes — see
/// [issue #44](https://github.com/antoniofurone/quern/issues/44)).
/// Without `--top-k` (pure `--top-p`), there's no such bound — in the
/// worst case every token could be needed to reach the cumulative
/// threshold, so this falls back to a full sort exactly as before.
fn apply_top_k_top_p(p: &mut [f32], top_k: usize, top_p: f32) {
    if (top_k == 0 || top_k >= p.len()) && top_p >= 1.0 {
        return;
    }
    let mut idx: Vec<usize> = (0..p.len()).collect();
    let by_desc_prob = |&a: &usize, &b: &usize| p[b].partial_cmp(&p[a]).unwrap();

    let k_cutoff = if top_k > 0 { top_k.min(p.len()) } else { p.len() };
    if k_cutoff < idx.len() {
        idx.select_nth_unstable_by(k_cutoff - 1, by_desc_prob);
    }
    idx[..k_cutoff].sort_unstable_by(by_desc_prob);

    let mut p_cutoff = k_cutoff;
    if top_p < 1.0 {
        let mut cum = 0.0;
        for (rank, &i) in idx[..k_cutoff].iter().enumerate() {
            cum += p[i];
            if cum >= top_p {
                p_cutoff = rank + 1;
                break;
            }
        }
    }

    let cutoff = k_cutoff.min(p_cutoff).max(1); // always keep at least 1 token
    for &i in &idx[cutoff..] {
        p[i] = 0.0;
    }
}

fn usage() -> ! {
    eprintln!(
        "uso: quern --model-dir DIR [--seed N] [--temp X] [--max N] [--max-ram-pct N]\n\
         [--quantize] [--gpu] [--max-vram-pct N] [--threads N] [--top-k N] [--top-p X]\n\
         [--frequency-penalty X] [--presence-penalty X]\n\
         [--chat [--system TEXT] [--no-think] [--tools FILE]]\n\
         \"prompt\"\n\n\
         DIR deve contenere config.json, vocab.json, merges.txt, model.safetensors\n\
         (vedi scripts/fetch_hf_model.py per scaricarli da Hugging Face).\n\n\
         --chat: applica il chat template reale del repo (letto da\n\
         tokenizer_config.json's 'chat_template', eseguito con un vero motore\n\
         Jinja2 -- vedi chat.rs, issue #54) invece di trattare \"prompt\" come\n\
         completamento di testo grezzo; \"prompt\" diventa il turno utente.\n\
         Fallisce con un errore chiaro se il repo non pubblica un chat_template\n\
         (es. una variante base/non-instruct). Ferma la generazione sul vero\n\
         token di fine turno (tokenizer_config.json's 'eos_token'), non\n\
         necessariamente lo stesso id di config.json's 'eos_token_id'.\n\n\
         --system TEXT: messaggio di sistema, solo insieme a --chat.\n\n\
         --no-think: per i modelli reasoning che lo supportano (es. Qwen3, via la\n\
         variabile 'enable_thinking' del chat template), salta il blocco di\n\
         ragionamento <think>...</think> e va dritto alla risposta finale. Solo\n\
         insieme a --chat; nessun effetto su un template che non controlla\n\
         'enable_thinking' (es. Llama 3).\n\n\
         --tools FILE: array JSON di definizioni di tool (name/description/\n\
         parameters) iniettato come variabile 'tools' nel chat template --\n\
         issue #56. Solo insieme a --chat. Se il modello genera una chiamata\n\
         a tool riconoscibile (ChatML: <tool_call>...</tool_call>; Llama 3:\n\
         l'intero turno e' un oggetto JSON nudo), nome e argomenti vengono\n\
         loggati come evento 'tool call rilevata...' -- quern non esegue il\n\
         tool ne' prosegue la conversazione da solo, vedi issue #56.\n\n\
         --max-ram-pct N: percentuale (1-100) della RAM disponibile usabile per i pesi\n\
         del modello; oltre quella soglia model.safetensors viene mappato in memoria\n\
         (mmap) invece che letto per intero. Default 50.\n\n\
         --quantize: converte ogni matrice di pesi (rank >= 2) in int8 simmetrico\n\
         per riga dopo il caricamento, liberando i byte F32/BF16 originali (~1/4\n\
         della RAM in F32, ~1/2 in BF16). Vettori piccoli (bias, gain di\n\
         LayerNorm/RMSNorm) restano sempre a piena precisione. Non velocizza il\n\
         matmul (dequantizza a f32 ad ogni accesso); vedi README per l'impatto\n\
         sull'accuratezza. Default disattivato.\n\n\
         --gpu: prova a eseguire i matmul su GPU (cuBLAS) invece che su CPU --\n\
         supportato solo per Qwen2, Llama 3.2 e Qwen3 per ora (issue\n\
         #77/#85), non per GPT-2 o Gemma 1. Richiede il binario compilato con\n\
         'cargo build --features gpu' e un device CUDA reale; altrimenti\n\
         ricade sulla CPU con un avviso nei log, non un errore. Default\n\
         disattivato.\n\n\
         --max-vram-pct N: percentuale (1-100) della VRAM libera, misurata al\n\
         momento dell'inizializzazione, usabile per la cache dei pesi caricati\n\
         sulla GPU (issue #96); oltre quella soglia i tensori usati meno di\n\
         recente vengono evinti per fare spazio ai nuovi. Nessun effetto senza\n\
         --gpu. Default 80.\n\n\
         --threads N: thread usati per parallelizzare matmul. Default 0 (auto:\n\
         min(core rilevati, 4) -- oltre 4-6 thread le prestazioni peggiorano sui\n\
         modelli piccoli, vedi README; con modelli piu' grandi puo' convenire un\n\
         valore piu' alto).\n\n\
         --top-k N: limita il campionamento ai primi N token per probabilita'.\n\
         Default 0 (disattivato). Ignorato con --temp 0 (greedy).\n\n\
         --top-p X: nucleus sampling, limita al piu' piccolo insieme di token la\n\
         cui probabilita' cumulata raggiunge X. Default 1.0 (disattivato).\n\
         Ignorato con --temp 0.\n\n\
         --frequency-penalty X: penalizza i token gia' generati proporzionalmente\n\
         a quante volte sono gia' apparsi. Default 0.0 (disattivato). Si applica\n\
         anche con --temp 0.\n\n\
         --presence-penalty X: penalizza i token gia' apparsi almeno una volta,\n\
         indipendentemente da quante volte. Default 0.0 (disattivato). Si applica\n\
         anche con --temp 0."
    );
    process::exit(1);
}

pub fn run(mut args: impl Iterator<Item = String>) {
    let mut seed = 42u64;
    let mut temp = 0.8f32;
    let mut max_new = 64usize;
    let mut max_ram_pct = 50u8;
    let mut quantize = false;
    let mut use_gpu = false;
    let mut max_vram_pct = gpu::DEFAULT_MAX_VRAM_PCT;
    let mut threads = 0usize;
    let mut top_k = 0usize;
    let mut top_p = 1.0f32;
    let mut frequency_penalty = 0.0f32;
    let mut presence_penalty = 0.0f32;
    let mut model_dir: Option<String> = None;
    let mut prompt: Option<String> = None;
    let mut chat = false;
    let mut system: Option<String> = None;
    let mut no_think = false;
    let mut tools_path: Option<String> = None;

    while let Some(a) = args.next() {
        match a.as_str() {
            "--seed" => seed = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--temp" => temp = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max" => max_new = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--max-ram-pct" => max_ram_pct = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--quantize" => quantize = true,
            "--gpu" => use_gpu = true,
            "--max-vram-pct" => max_vram_pct = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--threads" => threads = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--top-k" => top_k = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--top-p" => top_p = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--frequency-penalty" => frequency_penalty = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--presence-penalty" => presence_penalty = args.next().and_then(|s| s.parse().ok()).unwrap_or_else(|| usage()),
            "--model-dir" => model_dir = args.next(),
            "--chat" => chat = true,
            "--system" => system = Some(args.next().unwrap_or_else(|| usage())),
            "--no-think" => no_think = true,
            "--tools" => tools_path = Some(args.next().unwrap_or_else(|| usage())),
            _ => prompt = Some(a),
        }
    }
    let model_dir = model_dir.unwrap_or_else(|| usage());
    let prompt = prompt.unwrap_or_else(|| usage());
    if (system.is_some() || no_think || tools_path.is_some()) && !chat {
        usage();
    }
    // Parsed once here (not inside the `chat` branch below) so a malformed
    // --tools file fails fast, before paying for a model load.
    let tools: Option<json::Value> = tools_path.map(|path| {
        let src = fs::read_to_string(&path).unwrap_or_else(|e| {
            tracing::error!(path, error = %e, "lettura --tools fallita");
            process::exit(1);
        });
        let parsed = json::parse(&src).unwrap_or_else(|e| {
            tracing::error!(path, error = %e, "--tools non e' JSON valido");
            process::exit(1);
        });
        if parsed.as_arr().is_none() {
            tracing::error!(path, "--tools deve essere un array JSON di definizioni di tool");
            process::exit(1);
        }
        parsed
    });
    if max_ram_pct == 0 || max_ram_pct > 100 {
        usage();
    }
    if max_vram_pct == 0 || max_vram_pct > 100 {
        usage();
    }
    let sampling = SamplingParams { temp, top_k, top_p, frequency_penalty, presence_penalty };

    // Auto default is capped, not simply "use every detected core": measured
    // on distilgpt2, matmul throughput peaks around 2-4 threads and then
    // *drops* (13s instead of 9s at 14 threads on a 14-core machine) once
    // per-call parallel dispatch overhead outweighs the actual work. Bigger
    // models may well benefit from more; override with --threads to try.
    let threads = if threads == 0 { hw::cpu_threads().min(4) } else { threads };
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
    tracing::info!(threads, "using thread(s) for matmul");
    tracing::info!(simd = hw::simd_tier(), gpu = hw::gpu_summary(), "hardware");

    let load_start = Instant::now();
    let model = LoadedModel::load(&model_dir, max_ram_pct, quantize, use_gpu, max_vram_pct).unwrap_or_else(|e| {
        tracing::error!(error = %e, "errore caricamento modello");
        process::exit(1);
    });
    // Separate from prefill/decode timing below: on a large model (e.g.
    // Qwen3-30B-A3B's ~57GB of weights, issue #65's own qualification)
    // this can dominate wall-clock time for a single short generation,
    // and was invisible before this line existed -- worth knowing
    // whether a slow run is slow to *load* or slow to *generate*.
    let load_ms = (load_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    tracing::info!(load_ms, "model weights loaded");
    model.log_loaded();

    // In --chat mode, `prompt` is the user turn's text, not the literal
    // text to tokenize: render it through the repo's real chat template
    // first (see chat.rs), then tokenize *that* with `encode_chat` (no
    // auto-prepended bos: the template already put one where its family
    // needs it). `stop_id` overrides `model.eos_token_id()` in the decode
    // loop below with the template's own `eos_token` resolved to an id --
    // not necessarily the same token (see chat.rs's `eos_token` doc
    // comment), and falls back to `model.eos_token_id()` if that string
    // isn't resolvable (no `eos_token` set, or not in this vocabulary).
    let (toks_text, stop_id, tool_stop_id) = if chat {
        let template = ChatTemplate::load(&model_dir).unwrap_or_else(|| {
            tracing::error!(model_dir, "--chat richiesto ma nessun 'chat_template' in tokenizer_config.json per questo repo (serve una variante instruct/chat, non base)");
            process::exit(1);
        });
        let mut messages = Vec::new();
        if let Some(s) = &system {
            messages.push(chat::ChatMessage::System(s.clone()));
        }
        messages.push(chat::ChatMessage::User(prompt.clone()));
        let rendered = template.render(&messages, no_think, tools.as_ref()).unwrap_or_else(|e| {
            tracing::error!(error = %e, "rendering del chat template fallito");
            process::exit(1);
        });
        let stop_id = model.token_id_for(template.eos_token()).unwrap_or_else(|| model.eos_token_id());
        // Llama 3's real "builtin tool calling" ends a tool-call turn with
        // `<|eom_id|>` ("end of message") instead of `eos_token`'s own
        // `<|eot_id|>` ("end of turn") -- confirmed directly from a real
        // `--chat --tools` generation against `Llama-3.2-1B-Instruct`,
        // which otherwise never stops on its own and degenerates into
        // repeating/hallucinating further tool calls (see issue #56).
        // `token_id_for` resolves to `None` for a family without this
        // literal token (Qwen2/Qwen3), making this a no-op there.
        let tool_stop_id = if tools.is_some() { model.token_id_for("<|eom_id|>") } else { None };
        (rendered, stop_id, tool_stop_id)
    } else {
        (prompt.clone(), model.eos_token_id(), None)
    };

    let mut toks = if chat { model.encode_chat(&toks_text) } else { model.encode(&toks_text) };
    if toks.is_empty() {
        toks = model.encode(" ");
    }

    let stdout = std::io::stdout();
    let req = CompletionRequest { toks, stop_id, tool_stop_id, seed, max_new, sampling: &sampling, detect_tools: tools.is_some() };
    let result = complete(&model, req, None, None, |chunk| {
        print!("{chunk}");
        stdout.lock().flush().ok();
    });
    println!();
    // Issue #150: the CLI has no response object to attach
    // `context_truncated` to (unlike the server, see `completion_response`),
    // so a visible stderr warning is this path's only way to surface it.
    if result.context_truncated {
        eprintln!("warning: context window filled up during generation; the oldest context (possibly including the system prompt) was dropped to keep generating");
    }
}

/// The result of one autoregressive run: `text` is the full decoded
/// generation (not including the prompt), `finish_reason` mirrors the
/// OpenAI API's own values (`"stop"`: hit the real stop token; `"length"`:
/// hit `max_new` first; `"tool_calls"`: hit the family's tool-call-turn
/// stop token, see `tool_stop_id` below) so the HTTP server (issue #6) can
/// report it without a translation layer, and `tool_call` is whatever
/// `chat::detect_tool_call` found in `text`, if `detect_tools` was set.
/// `context_truncated` is issue #150's fix for a silent failure mode: once
/// the sliding context window filled up during decoding, `complete` had to
/// drop the oldest half of it (possibly including the system prompt, which
/// starts there) to keep generating -- `true` here is the caller's only
/// signal that happened, since the generated text itself still reads as a
/// perfectly coherent response.
pub(crate) struct CompletionResult {
    pub(crate) text: String,
    pub(crate) finish_reason: &'static str,
    pub(crate) tool_call: Option<chat::ToolCall>,
    pub(crate) prompt_tokens: usize,
    pub(crate) completion_tokens: usize,
    pub(crate) context_truncated: bool,
}

/// Everything `complete` needs besides the model itself and the streaming
/// callback -- bundled into one struct (rather than passed as several
/// arguments) mainly to keep `complete`'s signature from growing every
/// time a new control knob is added; the CLI and the HTTP server
/// (`server.rs`, issue #6) each build one of these from their own input
/// (argv vs. a JSON request body) and otherwise call `complete` the same
/// way.
pub(crate) struct CompletionRequest<'a> {
    pub(crate) toks: Vec<usize>,
    pub(crate) stop_id: u32,
    pub(crate) tool_stop_id: Option<u32>,
    pub(crate) seed: u64,
    pub(crate) max_new: usize,
    pub(crate) sampling: &'a SamplingParams,
    pub(crate) detect_tools: bool,
}

/// Runs one forward-pass step either directly (`batcher: None` --
/// identical to calling `model.forward` in place, the only behavior the
/// CLI or a server without `--continuous-batching` ever sees) or through
/// `batcher` (issue #64). `cache` is an `Option` rather than a plain
/// `Cache` so it can be taken out of `complete`'s local variable for the
/// batched path, which moves it to a different thread for the call's
/// duration (see `BatchSubmission`'s doc comment) -- always put back,
/// updated, before this returns.
fn forward_step(model: &LoadedModel, batcher: Option<&Batcher>, toks: &[usize], pos: usize, cache: &mut Option<Cache>) -> Vec<f32> {
    // Issue #90: times the *caller's* view of one step, directly
    // comparable between the two paths -- `direct` calls `forward` in
    // this same thread, `batched` additionally pays for the channel
    // round trip to `run_batcher` and back (which logs its own
    // `collect_ms`/`forward_ms`/`reply_ms` breakdown separately), so
    // any gap between this `step_ms` and that `forward_ms` alone is
    // overhead `run_batcher`'s own instrumentation doesn't already
    // account for (e.g. the caller thread's own wake-up latency after
    // the reply is sent).
    let start = Instant::now();
    match batcher {
        None => {
            let logits = model.forward(toks, pos, cache.as_mut().expect("cache is only ever None mid-call, never across calls"));
            tracing::debug!(path = "direct", step_ms = start.elapsed().as_secs_f64() * 1000.0, "forward pass step");
            logits
        }
        Some(b) => {
            let (logits, new_cache) = b.forward(toks.to_vec(), pos, cache.take().expect("cache is only ever None mid-call, never across calls"));
            tracing::debug!(path = "batched", step_ms = start.elapsed().as_secs_f64() * 1000.0, "forward pass step");
            *cache = Some(new_cache);
            logits
        }
    }
}

/// The shared autoregressive decode loop: both the CLI (`run`, above) and
/// the HTTP server (`server.rs`, issue #6) call this with an already
/// tokenized prompt (chat-template-rendered or raw, truncated to `ctx` here
/// if too long) and get back the generated text plus why it stopped. `seed`
/// and `sampling` are per-call (not global state) since the server needs a
/// fresh, independent run per request. `on_text` is called with each
/// decoded chunk as it's produced -- the CLI prints it immediately
/// (streaming to the terminal); the server passes a no-op closure and reads
/// `CompletionResult::text` once generation finishes instead, since its
/// response is not streamed in this first version. `batcher` is `Some`
/// only when `quern serve --continuous-batching` is running and `model`
/// is a family `LoadedModel::forward_batch` actually batches (issue #64);
/// the CLI always passes `None` (see `forward_step`). `prefix_cache` is
/// `Some` only when the server has one configured (issue #21); the CLI
/// always passes `None` -- there is only ever one request per process
/// invocation there, so there is never a later request to reuse anything
/// for.
pub(crate) fn complete(
    model: &LoadedModel,
    req: CompletionRequest,
    batcher: Option<&Batcher>,
    prefix_cache: Option<&PrefixCache>,
    mut on_text: impl FnMut(&str),
) -> CompletionResult {
    let CompletionRequest { mut toks, stop_id, tool_stop_id, seed, max_new, sampling, detect_tools } = req;
    if toks.len() > model.ctx() {
        toks = toks[toks.len() - model.ctx()..].to_vec();
    }
    let start = toks.len(); // from here on these are generated tokens, not the prompt
    let mut rng = Rng::new(seed);

    // Issue #134's A/B validation between gpt-oss's widen-based and
    // direct-BF16 GEMM paths needed a numeric comparison of the actual
    // logits `sample()` below is called with -- not just the sampled
    // token id/text, which a rare argmax tie (or one just outside
    // BF16's narrowing precision) could flip without the generated
    // text ever diverging on a particular prompt, and wouldn't catch a
    // real but small-magnitude drift at all. `QUERN_DUMP_LOGITS=<path>`
    // writes one record per generated token -- a 4-byte little-endian
    // step index, a 4-byte little-endian vocab length, then that many
    // little-endian `f32`s -- covering both the prefill-derived logits
    // (the first generated token, step 0) and every decode step after
    // it, exactly the two phases this check needs to cover. One file
    // per process, truncated on open: meant for the CLI's one-
    // completion-per-process usage these benchmarking scripts already
    // rely on, not `quern serve`, where a second request would
    // silently overwrite the first's dump.
    let mut logits_dump = std::env::var_os("QUERN_DUMP_LOGITS").map(|path| std::io::BufWriter::new(fs::File::create(&path).unwrap_or_else(|e| panic!("QUERN_DUMP_LOGITS: cannot create {path:?}: {e}"))));

    // Issue #21: reuse an earlier prefill's KV cache when this prompt
    // starts with its exact tokens, so only the tokens past that point
    // (`prefix_hit_tokens..`) need a real forward pass below.
    // `prefix_hit_tokens` is 0, and `cache` a fresh one, on a miss
    // (including `prefix_cache` being `None`) -- `forward_step` below
    // then runs on the whole prompt, exactly as before this issue.
    let (prefix_hit_tokens, mut cache) = match prefix_cache.and_then(|pc| pc.lookup(&toks)) {
        Some((hit_len, cached)) => (hit_len, Some(cached)),
        None => (0, Some(model.new_cache())),
    };

    // Seeded from the prompt, then updated as each token is generated: how
    // many times each token id has appeared in the sequence so far, for
    // --frequency-penalty/--presence-penalty (see `sample`).
    let mut counts: HashMap<usize, u32> = HashMap::new();
    for &t in &toks {
        *counts.entry(t).or_insert(0) += 1;
    }

    // `window` mirrors exactly what's in `cache`: cache position i holds the
    // K/V of window[i]. `toks` instead is the full output (prompt +
    // generated), never truncated, used only to decode the final text.
    let mut window = toks.clone();
    let prefill_start = Instant::now();
    let mut logits = forward_step(model, batcher, &window[prefix_hit_tokens..], prefix_hit_tokens, &mut cache); // prefill (or its tail, on a prefix-cache hit)
    let prefill_ms = (prefill_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let prefill_tokens = window.len() - prefix_hit_tokens;

    // Right after the prompt is processed, before any token is generated
    // from it: the one point `PrefixCache::insert`'s own doc comment
    // promises is all this ever stores (see there for why).
    if let Some(pc) = prefix_cache {
        pc.insert(window.clone(), cache.as_ref().expect("cache is only ever None mid-call, never across calls").clone());
    }

    // Autoregressive generation with a sliding KV cache: most steps run the
    // forward pass on just the token that was just generated, reusing the
    // cached K/V. GPT-2's positions are a learned table of `n_positions`
    // rows, so once `window` is full we can't just keep appending — instead
    // we drop its oldest half and recompute the cache for what's kept,
    // rebasing positions to start again at 0. That recompute is O(window),
    // but it only happens once every ~ctx/2 tokens, so the amortized
    // per-token cost stays low; the trade-off is that the model gradually
    // loses visibility into the oldest half of the discarded context.
    // `pending_bytes` holds back the tail of a multi-byte UTF-8 character
    // until the token that completes it arrives (see
    // `Bpe::decode_token_streaming`); `generated_text` accumulates every
    // chunk `on_text` also sees, so a caller that only wants the final
    // string (the server) doesn't have to re-decode the tokens itself.
    let mut pending_bytes = Vec::new();
    let mut generated_text = String::new();
    let mut finish_reason = "length";
    // Issue #150: set the first time the sliding window below has to drop
    // the oldest half of context to keep decoding -- surfaced in
    // `CompletionResult` so a caller finds out, instead of silently
    // continuing under context the model can no longer see.
    let mut context_truncated = false;
    let decode_start = Instant::now();
    for i in 0..max_new {
        if let Some(w) = logits_dump.as_mut() {
            w.write_all(&(i as u32).to_le_bytes()).expect("QUERN_DUMP_LOGITS write");
            w.write_all(&(logits.len() as u32).to_le_bytes()).expect("QUERN_DUMP_LOGITS write");
            for &v in &logits {
                w.write_all(&v.to_le_bytes()).expect("QUERN_DUMP_LOGITS write");
            }
        }
        let next = sample(&logits, sampling, &counts, &mut rng);
        if tool_stop_id == Some(next as u32) {
            finish_reason = "tool_calls";
            break;
        }
        if next as u32 == stop_id {
            finish_reason = "stop";
            break;
        }
        toks.push(next);
        *counts.entry(next).or_insert(0) += 1;
        let chunk = model.decode_token_streaming(next as u32, &mut pending_bytes);
        on_text(&chunk);
        generated_text.push_str(&chunk);
        if i + 1 == max_new {
            break; // finish_reason stays "length"
        }

        if window.len() >= model.ctx() {
            let drop_n = (window.len() / 2).max(1);
            // Issue #150: this unconditionally drops the oldest half,
            // including the system prompt if it's still in `window` (it
            // starts there, via the chat template) -- surfaced below
            // rather than left silent, but not otherwise special-cased:
            // see the issue for why preserving it specifically was left
            // for a follow-up instead of done here.
            if !context_truncated {
                tracing::warn!(
                    window_len = window.len(),
                    ctx = model.ctx(),
                    dropped_tokens = drop_n,
                    "context window full: dropping the oldest half of context (may include the system prompt) and rebuilding the KV cache"
                );
            }
            context_truncated = true;
            window.drain(0..drop_n);
            cache = Some(model.new_cache());
            forward_step(model, batcher, &window, 0, &mut cache);
        }
        let pos = window.len();
        window.push(next);
        logits = forward_step(model, batcher, &[next], pos, &mut cache);
    }
    if let Some(w) = logits_dump.as_mut() {
        w.flush().expect("QUERN_DUMP_LOGITS flush");
    }
    // Whatever's left in `pending_bytes` is a UTF-8 sequence that never
    // got completed (generation stopped mid-character -- unusual, but
    // possible right at --max or EOS); flush it lossily rather than drop
    // it silently.
    if !pending_bytes.is_empty() {
        let tail = String::from_utf8_lossy(&pending_bytes).into_owned();
        on_text(&tail);
        generated_text.push_str(&tail);
    }
    // decode_ms also includes any sliding-window cache rebuild that happened
    // during the loop (see above) -- a deliberate approximation, not kept
    // separate, to keep this one metrics log rather than several.
    let decode_ms = (decode_start.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
    let decode_tokens = toks.len() - start;
    tracing::info!(
        prefill_tokens,
        prefix_cache_hit_tokens = prefix_hit_tokens,
        prefill_ms,
        prefill_tokens_per_sec = ((prefill_tokens as f64 / (prefill_ms / 1000.0).max(1e-6)) * 100.0).round() / 100.0,
        decode_tokens,
        decode_ms,
        decode_tokens_per_sec = ((decode_tokens as f64 / (decode_ms / 1000.0).max(1e-6)) * 100.0).round() / 100.0,
        context_len = window.len(),
        finish_reason,
        context_truncated,
        "generation complete"
    );

    // Issue #161 diagnostic, opt-in via env var rather than always-on:
    // this dumps *cumulative* counts (every decode step this process has
    // run, not just this one generation), so logging it after every
    // single generation under normal/production use would be noisy and
    // redundant -- a caller that wants it (today, only
    // `cloud/runpod/remote/qwen3_moe_expert_pick_diagnostic.sh`) opts in
    // explicitly instead of this becoming default behavior for every
    // `quern`/`quern serve` run.
    if std::env::var_os("QUERN_LOG_EXPERT_PICKS").is_some() {
        model.log_expert_pick_diagnostic();
    }

    // Issue #56: only attempted when the caller actually passed tools
    // (CLI: --tools; server: a request's "tools" field), since without it
    // an ordinary JSON-shaped answer (this project's own JSON-extraction
    // manual-verification prompts, for one) would otherwise risk being
    // misread as a tool call -- Llama 3's format for one is a bare JSON
    // object with no delimiter, indistinguishable from any other on the
    // surface (see `chat::detect_tool_call`'s doc comment).
    let tool_call = if detect_tools { chat::detect_tool_call(&generated_text) } else { None };
    if let Some(call) = &tool_call {
        tracing::info!(tool_name = %call.name, tool_arguments = %json::to_string(&call.arguments), "tool call rilevata nella risposta del modello");
    }

    CompletionResult { text: generated_text, finish_reason, tool_call, prompt_tokens: start, completion_tokens: decode_tokens, context_truncated }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn default_params(temp: f32) -> SamplingParams {
        SamplingParams { temp, top_k: 0, top_p: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0 }
    }

    // `longest_strict_prefix_match` is `PrefixCache::lookup`'s whole matching
    // algorithm (issue #21), factored out so it's testable on plain token
    // vectors without a real `Cache` (only a loaded model can create one).

    #[test]
    fn prefix_match_picks_the_longest_qualifying_candidate() {
        let short: &[usize] = &[1, 2];
        let long: &[usize] = &[1, 2, 3, 4];
        let unrelated: &[usize] = &[9, 9];
        let i = longest_strict_prefix_match(&[short, long, unrelated], &[1, 2, 3, 4, 5]).unwrap();
        assert_eq!(i, 1, "expected the longer of the two real prefixes to win");
    }

    #[test]
    fn prefix_match_rejects_a_candidate_equal_in_length_to_the_query() {
        // `complete` always needs at least one fresh token to forward for
        // logits -- a full-length match must never be returned.
        let exact: &[usize] = &[1, 2, 3];
        assert_eq!(longest_strict_prefix_match(&[exact], &[1, 2, 3]), None);
    }

    #[test]
    fn prefix_match_rejects_a_candidate_longer_than_the_query() {
        let longer: &[usize] = &[1, 2, 3, 4];
        assert_eq!(longest_strict_prefix_match(&[longer], &[1, 2, 3]), None);
    }

    #[test]
    fn prefix_match_rejects_a_candidate_that_diverges_partway_through() {
        let diverges: &[usize] = &[1, 2, 9];
        assert_eq!(longest_strict_prefix_match(&[diverges], &[1, 2, 3, 4]), None);
    }

    #[test]
    fn prefix_match_on_no_candidates_is_none() {
        assert_eq!(longest_strict_prefix_match(&[], &[1, 2, 3]), None);
    }

    /// Regression test for a real dispatch bug found by fetching
    /// `Qwen3-30B-A3B`'s and `Qwen3-235B-A22B`'s actual `config.json`
    /// directly (issue #65): both report `model_type: "qwen3_moe"`, not
    /// `"qwen3"` -- a value nothing in this project had ever actually
    /// checked against a real MoE checkpoint before. Before the fix, this
    /// match arm only listed `"qwen3"`, so a real MoE checkpoint would
    /// silently fall through to the GPT-2 loader below and fail with a
    /// confusing `"config.json: campo 'n_embd' mancante"` instead of ever
    /// reaching `Qwen3Model::load`. Doesn't need real weights to catch
    /// this: the error message itself tells the two paths apart --
    /// `Qwen3Model::load` fails later, on the missing `model.safetensors`
    /// (its config parsing and per-layer MoE/dense tensor-name resolution
    /// all succeed first, confirmed exhaustively against both real
    /// checkpoints' `model.safetensors.index.json` -- every tensor name
    /// this loader would generate for either checkpoint is present in the
    /// real weight_map, and vice versa, zero missing on either side).
    #[test]
    fn qwen3_moe_model_type_dispatches_to_the_qwen3_loader_not_gpt2() {
        let dir = std::env::temp_dir().join(format!("quern-test-qwen3-moe-dispatch-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        // Minimal but real-shaped: every field `Qwen3Model::load` reads
        // unconditionally, taken from `Qwen3-30B-A3B`'s real config.json
        // (see docs/models/qwen3.md) -- no actual weight files, since the
        // point here is which loader gets *reached*, not whether it can
        // finish.
        fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "qwen3_moe",
                "hidden_size": 2048,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_hidden_layers": 48,
                "intermediate_size": 6144,
                "vocab_size": 151936,
                "max_position_embeddings": 40960,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 768
            }"#,
        )
        .unwrap();

        let err = match LoadedModel::load(dir.to_str().unwrap(), 50, false, false, gpu::DEFAULT_MAX_VRAM_PCT) {
            Err(e) => e,
            Ok(_) => panic!("expected an error (no model.safetensors exists in the fixture dir)"),
        };
        assert!(err.contains("model.safetensors"), "expected the Qwen3 loader's own missing-weights error, got: {err}");
        assert!(!err.contains("n_embd"), "fell through to the GPT-2 loader instead of Qwen3Model::load: {err}");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn top_k_top_p_disabled_is_a_no_op() {
        let mut p = vec![0.5, 0.3, 0.2];
        apply_top_k_top_p(&mut p, 0, 1.0);
        assert_eq!(p, vec![0.5, 0.3, 0.2]);
    }

    #[test]
    fn top_k_keeps_only_the_k_highest() {
        let mut p = vec![0.1, 0.4, 0.2, 0.3];
        apply_top_k_top_p(&mut p, 2, 1.0);
        // Indices 1 (0.4) and 3 (0.3) are the two highest; the rest zeroed.
        assert_eq!(p, vec![0.0, 0.4, 0.0, 0.3]);
    }

    #[test]
    fn top_p_keeps_smallest_prefix_reaching_the_cumulative_threshold() {
        let mut p = vec![0.5, 0.3, 0.15, 0.05];
        // 0.5 alone is below 0.6; 0.5+0.3=0.8 clears it, so only those two survive.
        apply_top_k_top_p(&mut p, 0, 0.6);
        assert_eq!(p, vec![0.5, 0.3, 0.0, 0.0]);
    }

    #[test]
    fn top_k_and_top_p_combine_to_the_stricter_cutoff() {
        let mut p = vec![0.4, 0.3, 0.2, 0.1];
        // top_k=3 alone would keep 3 entries; top_p=0.5 alone would keep 2
        // (0.4+0.3=0.7 >= 0.5 already after the first two). The stricter
        // (smaller) cutoff wins: only the top 2 survive.
        apply_top_k_top_p(&mut p, 3, 0.5);
        assert_eq!(p, vec![0.4, 0.3, 0.0, 0.0]);
    }

    #[test]
    fn top_k_top_p_always_keeps_at_least_one_token() {
        let mut p = vec![0.6, 0.4];
        // An unreasonably small top_p shouldn't zero out everything.
        apply_top_k_top_p(&mut p, 0, 0.01);
        assert_eq!(p, vec![0.6, 0.0]);
    }

    #[test]
    fn top_k_top_p_matches_a_naive_full_sort_reference_on_large_random_inputs() {
        // The naive version `apply_top_k_top_p` used before #44's partial
        // selection: sort everything, then apply the same two cutoffs.
        // Kept here only as an independent reference to check the faster
        // version against, across sizes/top_k/top_p combinations large
        // random hand-picked examples wouldn't exercise.
        fn naive_reference(p: &mut [f32], top_k: usize, top_p: f32) {
            if (top_k == 0 || top_k >= p.len()) && top_p >= 1.0 {
                return;
            }
            let mut idx: Vec<usize> = (0..p.len()).collect();
            idx.sort_unstable_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap());
            let k_cutoff = if top_k > 0 { top_k.min(p.len()) } else { p.len() };
            let mut p_cutoff = p.len();
            if top_p < 1.0 {
                let mut cum = 0.0;
                for (rank, &i) in idx.iter().enumerate() {
                    cum += p[i];
                    if cum >= top_p {
                        p_cutoff = rank + 1;
                        break;
                    }
                }
            }
            let cutoff = k_cutoff.min(p_cutoff).max(1);
            for &i in &idx[cutoff..] {
                p[i] = 0.0;
            }
        }

        let mut rng = Rng::new(7);
        for &n in &[1usize, 2, 50, 1000, 50257] {
            let mut base: Vec<f32> = (0..n).map(|_| rng.uniform()).collect();
            let sum: f32 = base.iter().sum();
            for v in &mut base {
                *v /= sum; // a valid probability distribution, like softmax's output
            }
            for &top_k in &[0usize, 1, 2, 40, n / 2] {
                for &top_p in &[1.0f32, 0.9, 0.5, 0.1] {
                    let mut got = base.clone();
                    apply_top_k_top_p(&mut got, top_k, top_p);
                    let mut want = base.clone();
                    naive_reference(&mut want, top_k, top_p);
                    assert_eq!(got, want, "n={n} top_k={top_k} top_p={top_p}");
                }
            }
        }
    }

    #[test]
    fn frequency_penalty_can_flip_the_greedy_choice() {
        // Token 0 has the highest logit, but has already appeared 10 times;
        // a strong enough frequency_penalty should make token 1 win instead.
        let logits = vec![10.0, 9.0, 0.0];
        let mut counts = HashMap::new();
        counts.insert(0usize, 10u32);
        let mut params = default_params(0.0);
        params.frequency_penalty = 0.5; // 10 * 0.5 = 5.0 penalty, enough to flip
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, &params, &counts, &mut rng), 1);
    }

    #[test]
    fn presence_penalty_is_flat_regardless_of_count() {
        // Token 0 is ahead by only 0.5; presence_penalty is a flat
        // deduction for having appeared at all, independent of how many
        // times -- a count of 1 and a count of 100 should flip it the same.
        let logits = vec![10.0, 9.5];
        let mut params = default_params(0.0);
        params.presence_penalty = 1.0;
        let mut rng = Rng::new(1);

        let mut counts_once = HashMap::new();
        counts_once.insert(0usize, 1u32);
        assert_eq!(sample(&logits, &params, &counts_once, &mut rng), 1);

        let mut counts_many = HashMap::new();
        counts_many.insert(0usize, 100u32);
        assert_eq!(sample(&logits, &params, &counts_many, &mut rng), 1);
    }

    #[test]
    fn no_penalty_configured_does_not_touch_logits() {
        let logits = vec![1.0, 5.0, 2.0];
        let counts = HashMap::new();
        let params = default_params(0.0);
        let mut rng = Rng::new(1);
        assert_eq!(sample(&logits, &params, &counts, &mut rng), 1);
    }

    /// Requires `models/distilgpt2` (see `scripts/fetch_hf_model.py`), same
    /// as `model.rs`'s own `incremental_forward_matches_single_pass_forward`
    /// (whose property this issue #21 feature relies on, extended here from
    /// one-token steps to an arbitrary prefix/suffix split): a request whose
    /// prompt extends one already recorded in a `PrefixCache` must produce
    /// byte-for-byte the same generation as the same request against a cold
    /// cache, same seed -- the whole point of reusing cached K/V instead of
    /// recomputing it is that it changes nothing about the result.
    ///
    /// `#[ignore]`d by default along with every other family's equivalent
    /// real-model test (see README's "Testing" section) -- run explicitly
    /// via `cargo test -- --ignored --test-threads=1`.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn prefix_cache_hit_matches_a_cold_cache_generation() {
        let model = LoadedModel::load("models/distilgpt2", 100, false, false, gpu::DEFAULT_MAX_VRAM_PCT).unwrap();
        let prefix_toks = model.encode("The quick brown fox jumps over");
        let full_toks = model.encode("The quick brown fox jumps over the lazy dog, then");
        assert!(prefix_toks.len() < full_toks.len(), "fixture prompts must actually share a strict prefix");
        assert_eq!(full_toks[..prefix_toks.len()], prefix_toks[..], "fixture prompts must actually share a strict prefix");

        let params = default_params(0.8);
        let make_req = |toks: Vec<usize>| CompletionRequest { toks, stop_id: model.eos_token_id(), tool_stop_id: None, seed: 7, max_new: 8, sampling: &params, detect_tools: false };

        // Cold run: primes the cache with `prefix_toks`'s prefill, as an
        // ordinary earlier request would have.
        let pc = PrefixCache::new(4);
        let _ = complete(&model, make_req(prefix_toks), None, Some(&pc), |_| {});

        // Warm run: `full_toks` starts with `prefix_toks`, so this should
        // hit the entry just inserted above and skip forwarding those
        // tokens again.
        let warm = complete(&model, make_req(full_toks.clone()), None, Some(&pc), |_| {});

        // Reference: the same request against a cache that was never
        // primed (`None`) -- forces every token through a real forward
        // pass, exactly as before this issue existed.
        let cold = complete(&model, make_req(full_toks), None, None, |_| {});

        assert_eq!(warm.text, cold.text);
        assert_eq!(warm.finish_reason, cold.finish_reason);
    }

    /// Issue #150: once the sliding window fills `model.ctx()` and the
    /// decode loop has to drop the oldest half of it, `complete` must say
    /// so (`context_truncated: true`) instead of continuing silently.
    ///
    /// Pads the prompt to just under `distilgpt2`'s `ctx` (1024) with a
    /// repeated valid token id, rather than generating ~1000 real tokens
    /// one at a time to reach that length: this test cares only about the
    /// eviction bookkeeping around the real forward pass, not about
    /// realistic content, so a single padded prefill (one forward call)
    /// reaching the same `window.len()` is the same test at a fraction of
    /// the wall-clock cost. `stop_id: u32::MAX` (no real token can ever
    /// match it) forces every one of `max_new`'s steps to actually run,
    /// since a real model given a degenerate repeated-token prompt tends
    /// to predict its own real `eos`/stop token almost immediately
    /// otherwise, which would end the generation before the window ever
    /// fills.
    ///
    /// `#[ignore]`d for the same reason as the test above.
    #[test]
    #[ignore = "loads a full real model -- run via `cargo test -- --ignored --test-threads=1`, see README's Testing section"]
    fn complete_reports_context_truncated_once_the_window_fills() {
        let model = LoadedModel::load("models/distilgpt2", 100, false, false, gpu::DEFAULT_MAX_VRAM_PCT).unwrap();
        let mut toks = model.encode("The quick brown fox");
        let pad_id = toks[0];
        while toks.len() < model.ctx() - 6 {
            toks.push(pad_id);
        }

        let params = default_params(0.0);
        let req = CompletionRequest { toks, stop_id: u32::MAX, tool_stop_id: None, seed: 1, max_new: 12, sampling: &params, detect_tools: false };
        let result = complete(&model, req, None, None, |_| {});

        assert!(result.context_truncated, "window should have filled and triggered an eviction within these 12 steps");
        assert_eq!(result.finish_reason, "length");
    }
}


