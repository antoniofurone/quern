# Qwen2 / Qwen2.5

`quern` implements the `Qwen2ForCausalLM` architecture, read at runtime
from `config.json` the same way as GPT-2/Gemma: dimensions are never
hardcoded. Architecture reference: Hugging Face transformers' own
`modeling_qwen2.py`/`configuration_qwen2.py`.

Repo tested: `Qwen/Qwen2.5-0.5B` (24 layers, ungated — no HF token needed,
unlike Gemma).

Of the two families `quern` already supported, Qwen2 is closest to
[Gemma's](gemma.md): both use RoPE and grouped-query attention, and
`quern` reuses the exact same code for those two pieces
(`ops::apply_rope`, `ops::causal_gqa_attention`). What's genuinely
different is covered below.

## Config parameters

These are the fields `quern` reads from `config.json`, also printed at
startup (e.g. `family="qwen2" layers=24 d=896 heads=14 kv_heads=2
vocab=151936 ctx=32768` for `Qwen2.5-0.5B`):

| Name (HF `config.json`) | Startup log | Meaning |
| --- | --- | --- |
| `num_hidden_layers` | `layers` | Number of stacked transformer blocks. |
| `hidden_size` | `d` | Hidden size: length of the vector representing each token. |
| `num_attention_heads` | `heads` | Number of query heads. |
| `num_key_value_heads` | `kv_heads` | Number of key/value heads (grouped-query attention); `Qwen2.5-0.5B` uses `2` for `14` query heads, i.e. 7 query heads share each K/V head. |
| `head_dim` | (used internally) | Dimension of each attention head. **Not always present** in `config.json` — when absent, `quern` computes it as `hidden_size / num_attention_heads`, matching the reference's own `getattr(config, "head_dim", hidden_size // num_attention_heads)` fallback (verified against source, not assumed). |
| `vocab_size` | `vocab` | Size of the byte-level BPE vocabulary. |
| `max_position_embeddings` | `ctx` | Maximum context window (same sliding-KV-cache behavior as GPT-2/Gemma past this limit). |
| `intermediate_size` | (used internally) | Hidden size of the SwiGLU MLP's gate/up projections. |
| `rms_norm_eps` | (used internally) | Epsilon added before the RMSNorm reciprocal square root, default `1e-6`. |
| `rope_theta` | (used internally) | Base for RoPE's frequency geometric sequence; `1000000.0` for `Qwen2.5-0.5B`, much larger than GPT-2-family defaults, to support its longer context window. |

## Forward pass

```mermaid
flowchart TD
    A["prompt (string)"] --> B["byte-level BPE (bpe.rs), Qwen2's own<br/>pre-tokenizer regex -- not GPT-2's"]
    B --> C["embedding(token), unscaled<br/>-> x: t x D"]

    subgraph L["transformer block x num_hidden_layers"]
        direction TB
        C1["RMSNorm(x) [input_layernorm, plain: norm(x)*weight]"] --> C2["q/k/v = h · {q,k,v}_proj.weight^T + bias<br/>(separate projections + bias, GQA: kv_heads ≤ heads)"]
        C2 --> C3["RoPE on q and k<br/>(same rotate-half pairing as Gemma)"]
        C3 --> C4["causal grouped-query attention<br/>softmax(Q·Kᵀ / √head_dim), each query head's K/V shared within its group"]
        C4 --> C5["o_proj projection (no bias)"]
        C5 --> C6(("x += attn_out<br/>(residual)"))
        C6 --> C7["RMSNorm(x) [post_attention_layernorm]"]
        C7 --> C8["SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x)), no bias anywhere here"]
        C8 --> C9(("x += mlp_out<br/>(residual)"))
    end

    C --> L
    L --> D["final RMSNorm (model.norm)"]
    D --> E["logit = last_token · embedᵀ<br/>(weight tying: no separate lm_head)"]
    E --> F["sample(logit, temp)<br/>greedy if temp=0, otherwise softmax+sampling"]
    F --> G["append token"]
    G -- "repeat until --max or eos_token_id" --> C
    G --> H["BPE decode -> output string"]
```

## Differences from Gemma 1

All read from the actual weights and transformers' own reference source
(`modeling_qwen2.py`), not assumed by analogy with Gemma:

- **Plain RMSNorm**, not Gemma's "+1" convention: `norm(x) * weight`, not
  `norm(x) * (1 + weight)`. `ops::rmsnorm`'s `unit_offset` flag — added
  for Gemma but written generically on purpose — is simply called with
  `false` here.
- **q/k/v projection bias, but nowhere else**: `q_proj`/`k_proj`/`v_proj`
  each carry a bias vector (`ops::add_bias`); `o_proj` and every MLP
  projection (`gate_proj`/`up_proj`/`down_proj`) have none. This is a
  documented Qwen2 quirk (the QKV biases were kept from Qwen1 for
  length-extrapolation reasons) and the one structural attention
  difference from Gemma 1's "no bias anywhere". Confirmed both from the
  reference's `nn.Linear(..., bias=True/False)` calls and directly from
  the real checkpoint's tensor names (`*.q_proj.bias` etc. present,
  `*.o_proj`/`*.mlp.*` don't have one).
- **SwiGLU MLP**: same three-matrix gate/up/down shape as Gemma's GeGLU,
  but the gating nonlinearity is SiLU (`ops::silu`, `x * sigmoid(x)`)
  instead of GELU (`hidden_act: "silu"` in the reference config) — a
  different curve, not just a different name, hence its own function.
- **No embedding scaling**: the input embedding lookup is used as-is;
  Gemma's `sqrt(hidden_size)` multiply on the input side doesn't apply
  here (confirmed: `inputs_embeds = self.embed_tokens(input_ids)` in the
  reference, nothing scales it afterward).
- **`nn.Linear` weight layout**, same as Gemma: `ops::matmul_wt`, not
  GPT-2's `ops::matmul`.
- **Weight tying**, same idea as GPT-2/Gemma: `Qwen2.5-0.5B`'s
  `config.json` sets `tie_word_embeddings: true`, so there's no separate
  `lm_head.weight` tensor (confirmed: 290 total tensors in the real
  checkpoint = exactly `2 + num_hidden_layers * 12`, no extra one left
  over for a separate output head).

## Weights format: BF16 `model.safetensors`

Same as Gemma: published only in `bfloat16`, decoded into an owned `f32`
buffer on access via `ModelWeights::get_f32_view` (never zero-copy, unlike
aligned F32 tensors). Unlike `gemma-2b`, `Qwen2.5-0.5B`'s ~1GB of weights
fit in a single `model.safetensors` file — no sharding needed for this
particular checkpoint, though `ModelWeights` would handle it the same way
as Gemma's if a larger Qwen2 checkpoint did ship sharded.

## Tokenizer: GPT-2's byte-level BPE scheme, Qwen2's own pre-tokenizer

Qwen2 publishes the same `vocab.json` + `merges.txt` byte-to-unicode BPE
scheme GPT-2 uses — confirmed directly from the real `vocab.json` (it maps
space to `Ġ` exactly like GPT-2's). `bpe.rs`'s byte<->unicode table, merge
loop, encoder/decoder and `decode_token_streaming` are shared verbatim
(`Bpe::load_qwen2`); what's genuinely different, and lives in its own
function (`pretokenize_qwen2`), is how the text gets split into words
*before* merging — verified against Qwen2.5's real `tokenizer.json`
pre-tokenizer regex, which is not GPT-2's:

- A single leading punctuation character (not only a literal space) can
  fuse into a following run of letters: `"co-worker"` pre-tokenizes as
  `["co", "-worker"]`, not GPT-2's `["co", "-", "worker"]`.
- Digits are split one character at a time (`"2024"` → four separate
  pre-tokens), not grouped into a run the way GPT-2 groups `" ?\p{N}+"`.
- Runs of whitespace ending in a newline get their own explicit handling
  (`\s*[\r\n]+`), ahead of the generic whitespace branches GPT-2 and
  Qwen2 otherwise share.
- No `<bos>` is prepended (confirmed: the real `tokenizer.json`'s
  `post_processor` is plain `ByteLevel`, not a `TemplateProcessing` like
  Gemma's), unlike Gemma which always prepends one.

Implementing this pre-tokenizer surfaced a real, pre-existing bug in
GPT-2's own `pretokenize` too (both functions shared the same trailing-
whitespace logic): a run of whitespace reaching the very end of the input
text was incorrectly split, holding back its last character as if more
text followed. Fixed in both, with a regression test added for each.
