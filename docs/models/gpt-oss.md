# gpt-oss-20b

`quern` implements `GptOssForCausalLM`, read at runtime from `config.json`
the same way as every other family: dimensions are never hardcoded.
Architecture reference: Hugging Face transformers' own
`modeling_gpt_oss.py`/`configuration_gpt_oss.py` (fetched directly), the
real `openai/gpt-oss-20b` `config.json`, and a BF16 mirror checkpoint's
`model.safetensors.index.json`/safetensors headers (see "Weights format"
below) — not assumed by analogy with any other family.
([Issue #134](https://github.com/antoniofurone/quern/issues/134).)

Of the families `quern` already supported, gpt-oss is closest to
[Qwen3's](qwen3.md): both use RoPE, grouped-query attention, plain
RMSNorm, and an MoE FFN block with a top-k router. What's genuinely
different is covered below.

## Weights format: a BF16 mirror, not the official checkpoint

The official `openai/gpt-oss-20b` repo ships its expert weights
quantized to MXFP4 (`quantization_config.quant_method: "mxfp4"`, raw
`*_blocks`/`*_scales` tensors) — a 4.25-bit scheme `quern`'s loader
doesn't decode. Real BF16 mirrors of the same checkpoint exist on the
Hub with identical tensor names/shapes, just unpacked back to `bfloat16`
(confirmed directly from one such mirror's own
`model.safetensors.index.json` and safetensors headers): e.g.
`unsloth/gpt-oss-20b-BF16`. Point `--model-dir` at one of these instead
of the official repo. Real MXFP4 decode — letting `quern` load the
official checkpoint directly — is tracked as a separate future issue,
not implemented here.

Same decode/caching behavior as every other BF16 family (Qwen2/Qwen3/
Llama 3.2): decoded into an owned `f32` buffer on access via
`ModelWeights::get_f32_view`, cached once at load if it fits the RAM
budget — **except** the MoE expert tensors (see "MoE" below), which
bypass that cache entirely by design.

## Config parameters

These are the fields `quern` reads from `config.json`, also printed at
startup (e.g. `family="gpt_oss" layers=24 d=2880 heads=64 kv_heads=8
vocab=201088 ctx=131072 num_local_experts=32 num_experts_per_tok=4`):

| Name (HF `config.json`) | Startup log | Meaning |
| --- | --- | --- |
| `num_hidden_layers` | `layers` | Number of stacked transformer blocks (`24`). |
| `hidden_size` | `d` | Hidden size (`2880`). |
| `num_attention_heads` | `heads` | Number of query heads (`64`). |
| `num_key_value_heads` | `kv_heads` | Number of key/value heads, grouped-query attention (`8` — 8 query heads share each K/V head). |
| `head_dim` | (used internally) | Dimension of each attention head (`64`). |
| `vocab_size` | `vocab` | Size of the byte-level BPE vocabulary (`201088`). |
| `max_position_embeddings` | `ctx` | Maximum context window (`131072`). |
| `intermediate_size` | (used internally) | Each expert's own FFN width (`2880`) — gpt-oss has no separate dense FFN width at all, since every layer is MoE (see "MoE" below). |
| `rms_norm_eps` | (used internally) | Epsilon before every RMSNorm's reciprocal square root, `1e-5`. |
| `rope_theta` | (used internally) | Base for RoPE's frequency geometric sequence, `150000.0` — unusually high, paired with YaRN scaling (see below). |
| `rope_scaling` | (used internally) | YaRN scaling parameters (`rope_type: "yarn"`, `factor: 32`, `beta_fast: 32`, `beta_slow: 1`, `original_max_position_embeddings: 4096`, `truncate: false`) — see "YaRN RoPE scaling" below. |
| `attention_bias` | (used internally) | `true` — q/k/v/o each carry a `.bias` tensor, unlike Qwen3. |
| `sliding_window` | (used internally) | Lookback window for `"sliding_attention"` layers (`128`) — see "Alternating sliding-window/full attention" below. |
| `layer_types` | (used internally) | Per-layer attention kind, `"sliding_attention"` or `"full_attention"` — read directly per layer, not assumed to alternate (though it does on the real checkpoint: even layers sliding, odd layers full). |
| `num_local_experts` | `num_local_experts` | Total experts per MoE layer (`32`) — every layer is MoE (see "MoE" below). |
| `num_experts_per_tok` (or `experts_per_token`, both present with the same value on the real config) | `num_experts_per_tok` | How many experts each token routes to (`4`). |
| `swiglu_limit` | (used internally) | Clamp applied to the expert MLP's gate/up activations before gating (`7.0`). |
| `swiglu_alpha` | (used internally) | Slope of the sigmoid gate (absent from every real config seen so far — `configuration_gpt_oss.py`'s own class default, `1.702`, is used whenever it's absent). |

## Forward pass

```mermaid
flowchart TD
    A["prompt (string)"] --> B["byte-level BPE (bpe.rs), gpt-oss's own<br/>o200k-style pre-tokenizer regex (fancy_regex,<br/>needs a negative lookahead)"]
    B --> C["embedding(token), unscaled -> x: t x D"]

    subgraph L["transformer block x num_hidden_layers"]
        direction TB
        C1["RMSNorm(x) [input_layernorm, plain]"] --> C2["q/k/v = h · {q,k,v}_proj.weight^T + bias<br/>(GQA: kv_heads &lt; heads)"]
        C2 --> C3["YaRN RoPE on q and k<br/>(rotate-half, rescaled frequency table<br/>+ attention_factor output scale)"]
        C3 --> C4["causal grouped-query attention, windowed on<br/>'sliding_attention' layers (last sliding_window<br/>positions only), with a per-head learned<br/>attention sink folded into the softmax denominator"]
        C4 --> C5["o_proj projection + bias"]
        C5 --> C6(("x += attn_out (residual)"))
        C6 --> C7["RMSNorm(x) [post_attention_layernorm]"]
        C7 --> C8["router: h · router.weight^T + router.bias<br/>-> top-k (ops::moe_topk, norm_topk_prob=true)"]
        C8 --> C9["each selected expert's own clamped-SwiGLU MLP<br/>(fused, un-transposed gate_up_proj/down_proj<br/>tensors, sliced per expert on demand -- CPU decodes<br/>BF16 to f32 inline during the matmul itself, never<br/>materializing a separate buffer), weighted-summed<br/>by router probability"]
        C9 --> C10(("x += mlp_out (residual)"))
    end

    C --> L
    L --> D["final RMSNorm (model.norm)"]
    D --> E["logit = last_token · lm_head.weight^T<br/>(always its own tensor, never tied)"]
    E --> F["sample(logit, temp)<br/>greedy if temp=0, otherwise softmax+sampling"]
    F --> G["append token"]
    G -- "repeat until --max or eos_token_id" --> C
    G --> H["BPE decode -> output string"]
```

## Differences from Qwen3

All read from the real checkpoint and transformers' own reference source
(`modeling_gpt_oss.py`), not assumed by analogy with Qwen3:

- **Attention bias**: every one of q/k/v/o carries a `.bias` tensor
  (`attention_bias: true`) — Qwen2's bias pattern (`ops::add_bias`), not
  Qwen3's "no bias anywhere".
- **Attention sinks**: a per-layer, per-head learned scalar
  (`self_attn.sinks`, `[heads]`) appended as one extra, valueless logit
  before softmax. Confirmed from the real `eager_attention_forward`:
  `combined_logits = cat([attn_weights, sinks]); probs =
  softmax(combined_logits); scores = probs[..., :-1]` — the sink's own
  resulting probability mass is computed (it affects the normalizer) but
  then dropped, never multiplied into a value row. `ops::causal_gqa_attention`
  gained an optional `sinks: Option<&[f32]>` parameter for this (every
  other family passes `None`).
- **Alternating sliding-window/full attention**: `layer_types[l]`
  resolved once per layer at load — on the real checkpoint, every even
  layer index is `"sliding_attention"` (window `128`) and every odd one
  `"full_attention"`, but `quern` reads the real per-layer list rather
  than assuming that alternation holds. `ops::causal_gqa_attention`
  gained an optional `window: Option<usize>` parameter for this; the
  boundary (`kv_idx > q_idx - sliding_window`, i.e. the last
  `sliding_window` positions including the query's own) was confirmed
  directly against `transformers`' `masking_utils.sliding_window_overlay`,
  not assumed.
- **YaRN RoPE scaling**, not Llama 3.2's own scheme: YaRN blends a plain
  ("extrapolation") and a `factor`-divided ("interpolation") RoPE
  frequency per dimension index via a linear ramp
  (`beta_fast`/`beta_slow` define the ramp's boundary), and additionally
  rescales the rotated output itself by an `attention_factor` ("mscale")
  — `0.1 * ln(factor) + 1.0` here (`yarn_get_mscale`'s default case,
  since gpt-oss's own config never sets `mscale`/`mscale_all_dim`
  explicitly), resolved once at load time, not recomputed per call.
  `ops::RopeScaling` became an enum (`Llama3`/`Yarn`) to hold this
  alongside Llama 3.2's existing scheme without disturbing it.
- **No QK-Norm**: unlike Qwen3, Q/K go straight from their linear
  projection into RoPE — confirmed no `q_norm`/`k_norm` tensor in the
  real checkpoint.
- **`lm_head.weight` is its own tensor, never tied**:
  `tie_word_embeddings: false`, and a real, separate `lm_head.weight`
  tensor confirmed in the checkpoint — `quern` always resolves it
  directly and fails loudly at load if it's ever missing, unlike Qwen3's
  defensive tied-embedding fallback.
- **No `forward_batch`**: continuous/dynamic batching (Qwen3's own
  addition, see [its doc page](qwen3.md)) is optional per family — this
  one only implements the base single-sequence `forward` contract every
  family satisfies; `generate.rs` falls back to one sequential `forward`
  call per request for it, same as Gemma/GPT-2.

## MoE (Mixture-of-Experts)

Unlike Qwen3 — where only *some* checkpoints (the `-A3B`/`-A22B` ones)
are MoE, and even those can in principle mix dense and sparse layers —
gpt-oss has exactly one choice: **every** layer is MoE, unconditionally.
There is no dense FFN code path in `arch/gpt_oss.rs` at all.

**Fused, "un-transposed" expert tensors** — the one genuinely new piece
of work this family needed, confirmed directly from the real checkpoint:

- Every other family's MoE tensors are per-expert (Qwen3's
  `mlp.experts.{e}.{gate,up,down}_proj.weight`, one tensor per expert).
  gpt-oss fuses all of a layer's experts into two tensors instead:
  `mlp.experts.gate_up_proj` (`[num_experts, hidden_size,
  2*intermediate_size]`) and `mlp.experts.down_proj` (`[num_experts,
  intermediate_size, hidden_size]`), each with its own per-expert bias
  (`gate_up_proj_bias`/`down_proj_bias`).
- Both are stored **"un-transposed"**: `[in, out]`, not the `[out, in]`
  convention every other weight tensor in this project (and `nn.Linear`
  generally) uses — confirmed from the real `GptOssExperts.forward`'s
  plain, non-transposed `current_state @ self.gate_up_proj[expert_idx]`.
  `GptOssModel::transpose_expert_slice` transposes just the one selected
  expert's own slice on demand (sliced out via `tensor_row`/`get_f32_row`,
  never `tensor`/`get_f32_view` — the fused tensor is never decoded or
  cached whole: doing that eagerly for all 32 experts × 24 layers would
  roughly double this model's already-large MoE weight footprint for no
  benefit, since any one token only ever needs `num_experts_per_tok` of
  them). Under `--gpu`, each unique (layer, expert) pair's transpose is
  paid once and then cached like any other weight (same per-key cache
  every family's matmul dispatch already has); on the CPU-only path,
  which has no such cache for this tensor shape, it's recomputed on every
  call — an accepted v1 tradeoff, not a bug.
- **Clamped SwiGLU with an even/odd-interleaved gate/up split**, not
  first-half/second-half: `gate, up = gate_up[..., ::2], gate_up[...,
  1::2]`; `gate = min(gate, swiglu_limit)`; `up = clamp(up,
  -swiglu_limit, swiglu_limit)`; `glu = gate * sigmoid(gate *
  swiglu_alpha)`; `out = (up + 1) * glu`.
- **Router has a bias too** (`mlp.router.weight`/`mlp.router.bias`).
  Routing itself — `topk(router_logits, top_k)` then `softmax` over just
  those top-k values — is mathematically identical to
  `ops::moe_topk(logits, top_k, norm_topk_prob=true)` (softmax over *all*
  experts, truncate to the top `k`, renormalize): the common softmax
  denominator cancels between the two orderings, so no new routing math
  was needed, just a plain reuse of `moe_topk`, and
  `ops::moe_dispatch_grouped_by_expert` for grouping a batch's tokens by
  selected expert (moved out of `qwen3.rs` into `ops.rs` once this family
  needed the exact same grouping).

## Tokenizer: gpt-oss's own `o200k`-style pattern

Confirmed from the real `openai/gpt-oss-20b` `tokenizer.json`: byte-level
BPE with embedded vocab/merges in a single file, like Llama 3.2's own
format — but two real differences caught before they became bugs:

- `model.merges` is an array of `["left", "right"]` *pairs*, not Llama
  3.2's array of `"left right"` single strings — `Bpe::load_gpt_oss`
  parses this format directly rather than reusing `load_llama3`'s.
- The real pre-tokenizer regex needs a negative lookahead (`\s+(?!\S)`)
  that Rust's standard, non-backtracking `regex` crate can't express at
  all — `fancy_regex` is used for this one family's pre-tokenizer only
  (every other family's pre-tokenizer hand-walks `char`s instead). The
  pattern itself splits a word by *case run* (an uppercase run then a
  lowercase run, e.g. `"HelloWorld"` → `["Hello", "World"]`) and folds a
  trailing contraction suffix into the same token as the word before it
  (`"don't"` → one token, `["don't"]`, not GPT-2/Qwen2/Llama 3.2's two,
  `["don", "'t"]`) — both confirmed with unit tests
  (`text::bpe::tests::pretokenize_gpt_oss_*`) against the regex's real,
  verbatim-quoted pattern, not a hand-derived approximation.
- No token is ever auto-prepended (`post_processor.type: "ByteLevel"`,
  not Llama 3.2's `TemplateProcessing`) — same as Qwen2/Qwen3.

## Chat template: a separate `chat_template.jinja` file

gpt-oss's real `tokenizer_config.json` has no `chat_template` field at
all — the template lives in its own sibling `chat_template.jinja` file
instead. `ChatTemplate::load` (`src/serve/chat.rs`) falls back to reading
that file when the inline field is absent — a small, generic fix (not
gpt-oss-specific), since this is a shipping convention more repos on the
Hub are moving to, not unique to this one family.

## What's verified so far, and what's still open

Everything above the real `config.json`, the real BF16 mirror's
`model.safetensors.index.json`/safetensors headers, and
`modeling_gpt_oss.py`/`configuration_gpt_oss.py` was fetched and read
directly, not assumed. The new primitives this family needed — windowed
+ sinks attention, YaRN's frequency ramp, the grouped MoE dispatch move —
are unit-tested locally (`ops::tests::causal_gqa_attention_window_*`,
`ops::tests::causal_gqa_attention_large_sink_*`,
`ops::tests::yarn_freqs_blend_*`, `ops::tests::moe_dispatch_grouped_by_expert_*`),
same style as every other family's primitive-level tests, no real
checkpoint needed. The tokenizer is unit-tested directly against the
real regex (see above) and, when a real checkpoint is present at
`models/gpt-oss-20b-BF16`, round-trips encode/decode against it too
(`text::bpe::tests::encode_roundtrips_with_real_gpt_oss_tokenizer_and_prepends_no_bos`).

**RunPod qualification (2026-12-29, RTX 4090, `unsloth/gpt-oss-20b-BF16`):
passed.** Both a plain CPU run and a `--gpu` run produced the real
expected completion (`"The capital of France is" -> " Paris."`), with
`--gpu` confirmed to genuinely activate (`"GPU active for matmul
(cuBLAS)"` in its log, not a silent fallback) and byte-identical output
to the CPU run. `scripts/qualify.py`'s quality battery ran clean on both
configs after the chat-template fix below. Full logs:
`docs/benchmarks/raw/gpt-oss-check-runpod-gpt-oss-20b-BF16-20261229T010614Z.txt`.

Two real bugs were caught and fixed by this run, neither gpt-oss-specific:

- **`ChatTemplate::render` was missing `strftime_now`.** gpt-oss's real
  `chat_template.jinja` (Harmony format) calls
  `strftime_now("%Y-%m-%d")` for its "Current date:" line — a function
  `transformers`' own `apply_chat_template` injects
  (`lambda fmt: datetime.now().strftime(fmt)`) that minijinja doesn't
  expose by default, same class of gap as the already-handled
  `raise_exception`. Every `/v1/chat/completions` request failed
  rendering with `"value of type undefined is not callable"`, which the
  server correctly turned into an HTTP 400 — but the *qualify.py* bug
  below hid the real message, so this first surfaced as an opaque wall
  of `None (0.0s)` results. Fixed with a small, dependency-free
  `strftime_now`/`civil_from_days` implementation in `src/serve/chat.rs`
  (no `chrono`/`time` crate for a single date stamp), covered by a real
  test against the actual downloaded template
  (`chat::tests::renders_the_real_gpt_oss_template_without_error`).
- **`scripts/qualify.py`'s `post_json` silently swallowed structured
  HTTP error bodies.** On an HTTP error status, it tried `json.loads` on
  the body and returned it as `parsed_body` with `error=None` whenever
  that succeeded — but this server's own error responses are themselves
  valid JSON (`{"error": {"message": ..., "type": ...}}`), so a real
  failure always looked like an empty, undiagnosable result
  (`content=None`, `error=None`), never a reported error. Fixed to
  always treat an HTTP error status as an error and extract its real
  `message`, restoring the function's own documented contract ("exactly
  one of parsed_body/error is set").

**Still open**: `arch/gpt_oss.rs`'s `logits_match_real_transformers_reference`
test still needs its reference logits filled in from a real
`transformers` run (issue #159's established pattern) — not yet done.
Real MXFP4 decode of the official (non-mirror) checkpoint remains a
separate, not-yet-opened follow-up.

## Performance: still far short of the real target, work ongoing in #134

The initial v1 above decoded at ~0.08 tok/s on both CPU and `--gpu`
(RTX 4090), with `--gpu`'s own GPU utilization stuck at 12–15% — clear
evidence the GPU matmuls themselves weren't the bottleneck. The real
targets this work is measured against are published third-party
numbers, not just this project's own before/after deltas: llama.cpp
decodes gpt-oss-20b (native MXFP4) at **~222–225 tok/s on an RTX 4090**,
and vLLM reaches **~310 tok/s/user on an H100**. Four root-cause fixes
have landed on top of the v1 above, each verified on real RunPod
hardware (same branch, same `unsloth/gpt-oss-20b-BF16` checkpoint,
`"The capital of France is"` / 16 tokens / seed 42 / temp 0 unless noted):

1. **Parallel CPU transpose** (`rayon`, `transpose_expert_slice`): the
   CPU-only path's per-expert transpose was single-threaded; parallelizing
   it took CPU decode from 0.08 → 0.19 tok/s on a 128-core RTX 4090 pod.
2. **GPU weight cache was f32-only for MoE experts.** `--gpu` was
   *slower* than CPU after fix 1 (0.12 tok/s) despite low GPU
   utilization — root cause: expert weight slices were cached only as
   f32 (never bf16), so with up to 768 distinct (layer, expert) pairs
   possible and a cache budget well under the full f32 corpus, the cache
   thrashed continuously for the whole generation. Added a bf16 cache
   path for expert slices (halves the per-entry footprint).
3. **Batched MoE GPU dispatch** (`moe_single_token_batched_gpu`,
   mirroring Qwen3's own issue #101 pattern): single-token decode was
   issuing one cuBLAS call per selected expert (up to 8 per layer per
   step) instead of one batched call for all of them. On RTX 4090: GPU
   decode 0.12 → 0.37 tok/s (3×).
4. **Two dispatch bugs, found by reading the code, not just applying
   suggested fixes blindly**: (a) the top-level GPU cache dispatcher
   (`matmul_wt_cached_bf16_or_f32` and its batched sibling, `gpu.rs`)
   called the caller's closure that decides *whether* a tensor has a
   BF16 form **unconditionally on every call, even cache hits** — cheap
   for every other family (a zero-copy view) but a real ~47.5MiB CPU
   transpose for gpt-oss's fused expert tensors, paid every single
   decode step regardless of cache warmth; fixed with a cache-peek that
   skips the closure entirely on a hit. (b) gpt-oss's fused expert
   tensors are stored on disk already in the layout `ops::matmul` (not
   `ops::matmul_wt`) expects — the CPU-only path was transposing them
   anyway, with no cache to amortize that cost against; fixed with a
   CPU-only fast path that skips the transpose. Combined result on an
   H100 80GB pod: GPU decode 0.37 → **1.52 tok/s** (another ~4×); same
   code on a 24GB RTX 4090 pod: **1.16 tok/s**.

**VRAM-capacity hypothesis tested and refuted as the dominant cause**:
some RunPod RTX 4090 pods have only 24GB VRAM against this model's
~40GB BF16 footprint, raising the question of whether cache eviction
from insufficient VRAM — not the dispatch bugs above — was the real
limit. Tested directly: fix 4's code on an 80GB H100 (the full model
fits with room to spare) gave only ~1.3× over the same code on a 24GB
RTX 4090 (1.52 vs. 1.16 tok/s) — far short of the 5–10×+ a
VRAM-shortage-dominant explanation would predict. This confirms the
dispatch bugs, not VRAM capacity, were the dominant cause; VRAM capacity
still matters at the margin but isn't the main story.

**Where this leaves things**: even after all four fixes, decode is
still roughly 150–200× off llama.cpp's real RTX 4090 number — a gap this
large won't close from a handful of targeted bug fixes alone (llama.cpp
also benefits from native 4-bit MXFP4 weights, far less data to move,
and dedicated batched-MoE CUDA kernels). Also worth noting: quern's
realistic deployment target includes plain **16GB, GPU-less machines**,
so CPU-only throughput matters as much as `--gpu` throughput going
forward, not just as a fallback path.

None of the four fixes above apply to any other family today — checked
explicitly both directions. Qwen3 (the only other MoE family) stores
each expert as its own individually-named tensor, never fused/transposed,
so its own weight-access closures are always cheap zero-copy views;
neither bug's precondition exists there. The *pattern* each fix
addresses (a cache dispatcher assuming a closure is free regardless of
hit/miss; an unnecessary transpose for a layout a plain matmul already
supports) is documented in the relevant code (`peek_bf16`'s doc comment
in `gpu.rs`) for the next family that might share gpt-oss's fused-tensor
layout.

## Per-category profiling, round 1 (2026-12-29, RTX 4090 24GB / 251GB host)

Per-category profiling instrumentation (embed/attn/mlp_norm/router/
experts/lm_head cache-miss and timing breakdown, mirroring Qwen3's own
issues #103/#107 pattern, plus a new `prep_ns` GPU timer -- see below)
was added to `forward_batch`'s `tracing::debug!` output and run for real
(`cloud/runpod/run_gpt_oss_profile_single_token_decode_qualification.sh`,
20 decode tokens, same pod for both CPU and `--gpu`, deterministic
prompt/seed/temp). Two genuinely new findings, independent of the four
fixes above:

**Finding 1: the CPU path's RAM decode cache was thrashing at a
confirmed 0% hit rate.** `experts` still dominates CPU decode time
(57.8% of the 0.12 tok/s run) and, as already documented above,
intentionally bypasses this cache by design -- but `attn`/`lm_head`
(19.7%/22.4%) should *not* have, since the same weights repeat
identically on every decode step. They did anyway: every single
attention/router/norm/`lm_head` tensor access across the whole
generation was a cache miss (`ram_cache_stats` showed 0 hits, 5966+
misses). Root cause, read directly from the run's own trace: the pod's
*cgroup* RAM limit was only 7.58GB (`cgroup_available_mb` in the log),
far below its 251GB host total -- an unpredictable-per-pod RunPod trait
this project has already hit once before (`qwen3_moe_check.sh`'s own
comment). `--max-ram-pct`'s default (50%) therefore produced a **3.79GB**
decode-cache budget, smaller than one single forward pass's own combined
attention (~2.55GB across 24 layers) + `lm_head.weight` (~2.32GB, always
its own separate tensor here) working set of ~4.9GB -- guaranteeing the
cache fully evicts and refills every step. `hw::warn_if_ram_budget_thrashes`
already exists for exactly this scenario, but stayed silent: its
working-set estimate counted attention only, never `lm_head` (true of
`qwen3.rs`'s own estimate too -- fixed in both, see `hw::lm_head_f32_bytes`).
Fixing the warning's accuracy doesn't by itself fix the thrashing (that
still needs either a pod with a less restrictive cgroup limit, or a
higher `--max-ram-pct`, weighed against how much RAM the rest of the
process -- buffers, mmap'd pages, the OS -- genuinely needs, not a blanket
"raise it to 100%" rule); the warning now at least fires accurately so
this isn't silently invisible again.

**Finding 2: a `--gpu` decode's own measured GPU timers
(`upload_ns`/`gemm_ns`/`dtoh_ns`/`convert_ns`) only accounted for a
fraction of `experts_ms`'s own wall-clock time.** On this same RTX 4090
run, steady-state `experts_ms` averaged ~2187ms/step, but the four GPU
timers summed to only ~455ms/step (~21%) -- leaving ~79% of that
category's own measured time with no attributed cause at all. The
likely explanation, confirmed by reading the code rather than assumed:
`try_matmul_wt_batched_cached_bf16_or_f32`'s per-index loop calls the
caller's `bf16_w_batch[i]()` closure directly on a genuine cache miss,
and for gpt-oss that closure does real CPU work (fetch the raw BF16
bits, then transpose up to ~47.5MiB) -- entirely before any of the four
timed GPU phases begin, so none of them ever counted it. Added a fifth
counter, `prep_ns`, timing exactly this closure call at both the
single-call and batched dispatchers (`gpu.rs`) -- near-zero for every
other family's own zero-copy closures, real for gpt-oss's. Not yet
re-run on real hardware to confirm `prep_ns` actually closes that ~79%
gap; that's the next profiling pass, not assumed from this reasoning
alone.

GPU `experts` time is still real eviction, separately from the above:
`gpu_cache` hit rate was 75.2% (1474 misses across 19 decode steps),
and the measured upload/gemm/convert/dtoh split skews heavily toward
`upload` -- but that split is a share of those four timers' own sum,
*not* a share of `experts_ms`'s real wall-clock time (a framing error
caught during review of this round's own results, now fixed in both
`analyze_gpt_oss_breakdown.py` and `analyze_breakdown.py`'s printed
output).

## Per-category profiling, rounds 2-4 (2026-12-29, same model, RTX 4090 24GB)

Three further RunPod passes, each a single targeted re-run after one
scoped fix, following this project's own "one test, stop if the result
isn't significant" pacing:

**Round 2 confirmed `prep_ns` fully.** Steady-state `experts_ms` was
1494.0ms/step; the five measured GPU timers summed to 1479.9ms/step
(99% of it, up from 21% in round 1), with `prep_ns` alone at
1201.9ms/step -- 81.2% of that sum and 80.4% of `experts_ms` itself.
Confirmed the round-1 hypothesis exactly: gpt-oss's own CPU-side
expert-weight transpose, not the upload or the GEMM call, was the real
bottleneck on `--gpu` decode.

**Round 3: eliminated the transpose entirely via a native-layout
cuBLAS GEMM.** gpt-oss's fused expert tensors are stored on disk as
`[in_features, out_features]` row-major -- bit-identical to an
`(out_features, in_features)` *column-major* matrix with
`lda=out_features`, the exact shape `CUBLAS_OP_N` expects directly,
with zero transpose. `GpuMatmul::run_batched_sgemm` and
`matmul_wt_batched_cached_bf16_or_f32` gained a `native_layout: bool`
threaded through to the GEMM call's own `transa`/`lda` choice; every
pre-existing caller (every other family, plus gpt-oss's own
`expert_mlp` prefill path) passes `false`, unchanged.
`moe_single_token_batched_gpu`'s two batched decode calls pass `true`,
with their closures now handing back raw, untransposed bytes directly.
Cache keys get a `.native` suffix so prefill (still transposed, via
`expert_mlp`) and the decode calls that follow it in the same
generation can never collide under the same key with incompatible
byte layouts. Result: decode went from 1.16 to **2.74 tok/s** on the
same RTX 4090 class (2.36x), `experts_ms`/step from 1494.0 to 305.9ms
(4.9x), `prep_ns`/step from 1201.9 to 185.3ms (-85%, the residual being
the still-necessary `Cow`-to-`Vec` copy addressed next).

**Round 4: skipped the remaining `Cow`-to-`Vec` copy.**
`tensor_bf16_bits_row` already returns `Cow::Borrowed` -- a zero-copy
slice straight into the backing mmap/bytes -- on the common
little-endian-aligned path; round 3's own closures still forced this
into an owned `Vec<u16>` via `.map(Cow::into_owned)` before handing it
to the batched dispatcher, paying a real ~33MiB/~16MiB memcpy on every
cache miss for nothing (`Cow<[u16]>` already satisfies the dispatcher's
own `Wb: Deref<Target = [u16]>` bound directly). Caught by a Copilot
review of round 3's own numbers. Result: decode went from 2.74 to
**5.4 tok/s** (1.97x further), `experts_ms`/step from 305.9 to
149.25ms (2.05x), `prep_ns`/step from 185.3ms down to essentially zero
(0.07ms, 0.0% share). **Session total: 0.37 -> 5.4 tok/s, ~14.6x, on
the same RTX 4090 class.** GPU `experts` time is now dominated by
`upload` (74.4% of the five measured timers) -- the same 73.7%
GPU-cache hit rate as before (1064 misses/16 steady-state steps, 26.5GB
of miss bytes), unchanged by either round-3 or round-4's fix: a genuine
VRAM-budget question, not a dispatch-overhead one.

**Open question, not yet measured:** the aggregate 73.7% hit rate
doesn't distinguish a cold miss (this expert's first touch ever in the
run, unavoidable regardless of cache policy) from a cross-layout miss
(this expert was already loaded, just under the *other* layout's own
key -- `expert_mlp`'s prefill-time transposed key vs
`moe_single_token_batched_gpu`'s own `.native` decode-time key, the
"two copies of the same expert" cost a future layout-unification fix
would address) from a genuine eviction (this exact key was loaded
before and has since been pushed out of the cache's own budget). Added
`MoeKeyDiag` (`gpt_oss.rs`), an opt-in (env var
`QUERN_GPT_OSS_MOE_KEY_DIAG`, off by default -- an extra GPU-cache-lock
peek per expert lookup, real enough overhead that it isn't left
always-on like this module's other timing counters) classifier that
tells the three apart, logged as three new cumulative fields on the
existing `forward_batch` debug line. Measuring with it is the next
profiling pass, not yet run on real hardware as of this writing.

## Round 5: GPU miss classified, a CPU cache tried and reverted, then a direct BF16 kernel (the real CPU win)

**The round-4 "open question" answered.** `MoeKeyDiag` ran for real on
an RTX 4090: of the GPU cache's classified misses, `cross_layout` was
already **0%** (round 3's layout-unification fix already shares one key
between prefill and decode, as designed), and **84.1%** were genuine
`eviction` -- confirming the 73.7% hit rate's shortfall is a real
VRAM-budget question, not a dispatch-overhead one, same conclusion
round 4 already reached by a different path. Locality was also measured
directly: 46.1% of each decode step's expert picks were also picked by
that same layer's immediately preceding step, across 415 distinct
`(layer, expert)` pairs touched (of 768 possible). A trace-based replay
of the exact same access sequence under LRU vs. LFU, same budget, found
LFU ahead by only ~1 percentage point (61.5% vs. 60.5%) -- real
locality, but not strong enough for a smarter eviction policy alone to
be worth implementing; the eviction rate stays dominated by budget size
against the MoE corpus, not by LRU being a poor policy choice here.

**A CPU-side bounded cache of decoded expert rows was tried, and
reverted.** The CPU-only path's per-call BF16->f32 decode (next
paragraph covers its replacement) looked like an obvious target for a
`BoundedCache<String, Arc<Vec<f32>>>` keyed per `(layer, expert,
gate_up|down)`, with the RAM budget explicitly partitioned between it
and the existing attention/lm_head decode cache. It measured a real
62-81% hit rate depending on the run -- and was still a net *regression*
on a same-pod A/B test (the only trustworthy kind, per the cross-pod
variance problem noted throughout this file): minor page faults went
from 0/step (no cache) to hundreds of thousands to millions/step (cache
warm), from the allocator/mmap churn of keeping hundreds of large
(63.3MiB/31.6MiB) `f32` buffers alive simultaneously instead of freeing
each immediately after use -- an overhead that ate into, and on these
short runs roughly canceled out, the benefit of the hits themselves.
Worse, prefill (where every expert touch is by definition a first-ever
cold miss, with no hits to offset the cache's own fill-in cost) got
**3x slower** (1.15-1.16 -> 0.38-0.39 tok/s). Reverted in full,
including the RAM-budget partition it introduced.

**A direct BF16 matmul kernel instead -- no buffer, no cache, and a
real win.** The actual problem the cache was trying to amortize wasn't
decode happening *at all*, it was decoding into a full `f32` buffer
*at all* -- so remove that buffer instead of caching it.
`ops::matmul_bf16_native` (with its own `axpy_bf16`, mirroring
`axpy`'s existing AVX2/NEON/scalar SIMD dispatch) decodes each BF16
element to `f32` only as its own SIMD lanes consume it, one row at a
time, during the same accumulation loop `ops::matmul` already runs --
never materializing a separate decoded buffer, cached or not. Since
BF16->f32 widening is exact and both walk the same `k` values into the
same FMA chain, the two are provably bit-identical (unit-tested across
SIMD-lane-boundary dimensions, both in row count and column count).
Same-pod A/B on an H100 (CPU-only both sides, `--threads 4`,
`--max-ram-pct 50`, run order before/after/after/before to control for
page-cache warmup bias):

| run | decode tok/s | prefill tok/s | peak RSS |
| --- | --- | --- | --- |
| before_1 | 0.47 | 0.82 | 48.19 GB |
| after_1 | **2.82** | **2.90** | 48.19 GB |
| after_2 | **2.13** | **2.74** | 48.19 GB |
| before_2 | 0.56 | 0.97 | 48.19 GB |

Decode **~4.3-6x faster**, prefill **~2.8-3.5x faster** -- beyond the
~2.5x ceiling a simpler "just remove the conversion time" estimate
predicted, plausibly because the fused kernel also reads half the bytes
from memory (BF16, not a separate f32 copy) per element, not just one
fewer pass over them. Peak RSS **unchanged** across all four runs
(confirms no buffer is being materialized at all, the a cleaner signal
than the reverted cache's own inflated RSS), and all four runs'
generated text matched byte-for-byte. Not propagated to Qwen3: its
experts are per-expert *named* tensors, not gpt-oss's fused layout, so
they already go through the existing whole-tensor RAM decode cache
(decoded once, not every call) -- the problem this kernel solves for
gpt-oss a different way (never materializing at all) doesn't exist
there.

**Where CPU decode stands now**: ~2.1-2.8 tok/s on CPU, up from the
original v1's 0.08 tok/s (~30x across this file's whole session) --
`experts` is still the dominant cost (~60-65% of per-token time, now
almost entirely the matmul's own FMA work rather than conversion
overhead), with attention/`lm_head`/the rest making up the remaining
~150ms/step. Still nowhere near llama.cpp's native-MXFP4 numbers (see
above), and CPU-vs-GPU throughput is no longer as lopsided as the
round-4 numbers suggested (GPU `experts` time is still dominated by
`upload` for cache misses, per the eviction-rate finding above) -- the
next profiling pass goes back to the GPU side with that in mind, not a
CPU-only story anymore.
