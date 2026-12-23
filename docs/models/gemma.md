# Gemma (1st generation)

`quern` implements the `GemmaForCausalLM` architecture (1st generation only —
Gemma 2, 3, 3n and 4 use structurally different configs and are explicitly rejected
with a clear error for now, see [issue #2](https://github.com/antoniofurone/quern/issues/2)),
read at runtime from `config.json` the same way as GPT-2: dimensions are
never hardcoded. Architecture reference: Google's open-source
[`gemma_pytorch`](https://github.com/google/gemma_pytorch) (Apache 2.0).

Repo tested: `google/gemma-2b` (18 layers, gated — see
[Downloading a model](../../README.md#downloading-a-model)).

## Config parameters

These are the fields `quern` reads from `config.json`, also printed at
startup (e.g. `family="gemma" layers=18 d=2048 heads=8 kv_heads=1
vocab=256000 ctx=8192` for `gemma-2b`):

| Name (HF `config.json`) | Startup log | Meaning |
| --- | --- | --- |
| `num_hidden_layers` | `layers` | Number of stacked transformer blocks. |
| `hidden_size` | `d` | Hidden size: length of the vector representing each token. |
| `num_attention_heads` | `heads` | Number of query heads. |
| `num_key_value_heads` | `kv_heads` | Number of key/value heads — can be smaller than `heads` (grouped-query / multi-query attention); `gemma-2b` uses `1`, i.e. true MQA: every query head shares the same single K/V head. |
| `head_dim` | (used internally) | Dimension of each attention head; not derived from `hidden_size / heads` as in GPT-2, read directly since Gemma's heads don't evenly divide `hidden_size` that way. |
| `vocab_size` | `vocab` | Size of the SentencePiece-style vocabulary. |
| `max_position_embeddings` | `ctx` | Maximum context window (same sliding-KV-cache behavior as GPT-2 past this limit). |
| `intermediate_size` | (used internally) | Hidden size of the GeGLU MLP's gate/up projections. |
| `rms_norm_eps` | (used internally) | Epsilon added before the RMSNorm reciprocal square root, default `1e-6`. |
| `rope_theta` | (used internally) | Base for RoPE's frequency geometric sequence, default `10000.0`. |

## Forward pass

```mermaid
flowchart TD
    A["prompt (string)"] --> B["SentencePiece-style BPE (sp_bpe.rs)<br/>vocab 256000, byte-fallback, metaspace '▁'"]
    B --> C["embedding(token) * sqrt(d)<br/>-> x: t x D"]

    subgraph L["transformer block x num_hidden_layers"]
        direction TB
        C1["RMSNorm(x) [input_layernorm, 1+weight]"] --> C2["q/k/v = h · {q,k,v}_proj.weight^T<br/>(separate projections, GQA/MQA: kv_heads ≤ heads)"]
        C2 --> C3["RoPE on q and k<br/>(rotate-half pairing, position-dependent angle)"]
        C3 --> C4["causal grouped-query attention<br/>softmax(Q·Kᵀ / √head_dim), each query head's K/V shared within its group"]
        C4 --> C5["o_proj projection"]
        C5 --> C6(("x += attn_out<br/>(residual)"))
        C6 --> C7["RMSNorm(x) [post_attention_layernorm, 1+weight]"]
        C7 --> C8["GeGLU MLP: down_proj(gelu_tanh(gate_proj(x)) * up_proj(x))"]
        C8 --> C9(("x += mlp_out<br/>(residual)"))
    end

    C --> L
    L --> D["final RMSNorm (model.norm)"]
    D --> E["logit = last_token · embedᵀ (unscaled)<br/>(weight tying: no separate lm_head)"]
    E --> F["sample(logit, temp)<br/>greedy if temp=0, otherwise softmax+sampling"]
    F --> G["append token"]
    G -- "repeat until --max or eos_token_id" --> C
    G --> H["BPE decode -> output string"]
```

## Differences from GPT-2

All read from the actual weights and Google's reference implementation:

- **RoPE, not learned positions**: each query/key pair at dimension `k` and
  `k + head_dim/2` is rotated by an angle that depends on the token's
  position and a per-dimension frequency (`theta^(-2k/head_dim)`) — so
  there's no `wpe` table and no hard limit baked into the weights (the
  practical limit is still `max_position_embeddings`/the KV cache, same
  sliding behavior as GPT-2 once the window fills up).
- **RMSNorm with Gemma's "+1" convention**: `norm(x) * (1 + weight)`, not
  `norm(x) * weight` as in plain LLaMA-style RMSNorm, and no bias term, no
  mean-centering (just root-mean-square, cheaper than GPT-2's LayerNorm).
- **Grouped/multi-query attention**: `gemma-2b` has 8 query heads but only 1
  K/V head (true MQA) — every query head attends against the same single K/V
  head, instead of each having its own as in GPT-2. `num_queries_per_kv =
  heads / kv_heads` determines the grouping for configs where `kv_heads > 1`.
- **GeGLU MLP**: three separate weight matrices (`gate_proj`, `up_proj`,
  `down_proj`) instead of GPT-2's two (`c_fc`, `c_proj`); the gating
  nonlinearity is the same tanh-approximation GELU ("gelu_new") GPT-2 already
  uses, verified against the reference implementation — `ops::gelu` is
  reused as-is, not reimplemented.
- **Embedding scaling**: the input embedding lookup is multiplied by
  `sqrt(hidden_size)` before entering the first layer. The final
  weight-tied output projection reuses the *same, unscaled* embedding
  table — scaling only applies on the input side.
- **No bias anywhere**: every linear projection (`q/k/v/o_proj`,
  `gate/up/down_proj`) has no bias tensor at all (`attention_bias: false` in
  the reference config), unlike GPT-2's `c_attn`/`c_proj`/`c_fc` biases.
- **`nn.Linear` weight layout**: HF checkpoints store Gemma's projections as
  `[out_features, in_features]` (standard PyTorch `nn.Linear`), the opposite
  convention from GPT-2's `Conv1D` — this is why `ops::matmul_wt` exists
  alongside `ops::matmul` (same math, transposed access pattern).
- **Weight tying**: same idea as GPT-2 — no separate `lm_head.weight`, the
  final logits reuse the input embedding table transposed.

## Weights format: sharded, BF16 `model.safetensors`

Gemma checkpoints are published only in `bfloat16` (`torch_dtype:
"bfloat16"` in `config.json`), not `f32`, and `gemma-2b`'s ~5GB of weights
are split across two files indexed by `model.safetensors.index.json`
(`{"weight_map": {tensor_name: shard_filename}}`). `safetensors.rs`'s
`ModelWeights` enum handles both: a `Single` file (GPT-2's case) or
`Sharded` (loads every shard listed in the index, resolves each tensor name
to its shard). BF16 tensors are decoded into an owned `f32` buffer on access
(`f32::from_bits((bf16_bits as u32) << 16)` — bf16 is simply f32 truncated to
its top 16 bits, so widening back just means padding the mantissa with
zeros); this is never zero-copy, unlike F32 tensors which can still be
viewed directly from the mapped bytes when aligned.

## Tokenizer: SentencePiece-style BPE with byte-fallback

`sp_bpe.rs` reads the plain-JSON `tokenizer.json` that Hugging Face's "fast
tokenizer" conversion produces from Gemma's underlying SentencePiece model —
not the raw SentencePiece protobuf (`tokenizer.model`), which `quern` doesn't
need to parse. Differences from GPT-2's byte-level BPE (`bpe.rs`):

- **Metaspace, not byte-remapping**: spaces are replaced with `▁` (U+2581)
  before tokenization, instead of GPT-2's "every byte becomes a printable
  unicode character" scheme.
- **No pre-tokenizer**: the whole normalized string is merged as a single
  BPE sequence — no splitting into GPT-2-style word/punctuation chunks
  first.
- **Byte-fallback**: a character with no direct single-character vocab entry
  (e.g. most CJK/emoji code points, by design) decomposes into raw UTF-8
  bytes, each looked up as a literal `<0xHH>` vocab entry (uppercase hex).
- **Explicit `<bos>`**: every encoded sequence is prepended with the
  beginning-of-sequence token id, matching the reference tokenizer's default
  (`add_special_tokens=True` equivalent) — there's no such requirement for
  GPT-2.
