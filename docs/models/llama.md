# Llama 3.2

`quern` implements the `LlamaForCausalLM` architecture, read at runtime
from `config.json` the same way as GPT-2/Gemma/Qwen2: dimensions are never
hardcoded. Architecture reference: Hugging Face transformers' own
`modeling_llama.py`/`modeling_rope_utils.py`.

Repo tested: `meta-llama/Llama-3.2-1B` (16 layers, **gated** — accept the
license at `huggingface.co/meta-llama/Llama-3.2-1B` and provide a token,
see the README's model-download section).

Of the three families `quern` already supported, Llama 3.2 is closest to
[Qwen2's](qwen2.md): both use RoPE, grouped-query attention, plain
RMSNorm and SwiGLU, and `quern` reuses the exact same code for the shared
pieces (`ops::causal_gqa_attention`, `ops::silu`, `ops::rmsnorm` with
`unit_offset: false`). What's genuinely different is covered below.

## Config parameters

These are the fields `quern` reads from `config.json`, also printed at
startup (e.g. `family="llama" layers=16 d=2048 heads=32 kv_heads=8
vocab=128256 ctx=131072` for `Llama-3.2-1B`):

| Name (HF `config.json`) | Startup log | Meaning |
| --- | --- | --- |
| `num_hidden_layers` | `layers` | Number of stacked transformer blocks. |
| `hidden_size` | `d` | Hidden size: length of the vector representing each token. |
| `num_attention_heads` | `heads` | Number of query heads. |
| `num_key_value_heads` | `kv_heads` | Number of key/value heads (grouped-query attention); `Llama-3.2-1B` uses `8` for `32` query heads, i.e. 4 query heads share each K/V head. |
| `head_dim` | (used internally) | Dimension of each attention head; `64` for `Llama-3.2-1B`, present explicitly in `config.json` (same fallback-if-absent logic as Qwen2's loader, reused defensively). |
| `vocab_size` | `vocab` | Size of the byte-level BPE vocabulary — `128256`, much larger than GPT-2/Gemma/Qwen2's, to cover more languages/scripts. |
| `max_position_embeddings` | `ctx` | Maximum context window (same sliding-KV-cache behavior as the other families past this limit) — `131072` here, 16x the `8192` it was actually pretrained on (see `rope_scaling` below for how that extrapolation works). |
| `intermediate_size` | (used internally) | Hidden size of the SwiGLU MLP's gate/up projections. |
| `rms_norm_eps` | (used internally) | Epsilon added before the RMSNorm reciprocal square root, default `1e-5`. |
| `rope_theta` | (used internally) | Base for RoPE's frequency geometric sequence; `500000.0` for `Llama-3.2-1B`. |
| `rope_scaling` | (used internally) | A nested object (`factor`, `low_freq_factor`, `high_freq_factor`, `original_max_position_embeddings`) describing the "llama3" frequency rescaling — see below. Absent for GPT-2/Gemma 1/Qwen2 (`ops::RopeScaling` is `None` for those, a no-op). |

## Forward pass

```mermaid
flowchart TD
    A["prompt (string)"] --> B["byte-level BPE (bpe.rs), Llama 3's own<br/>pre-tokenizer regex, vocab+merges from tokenizer.json"]
    B --> B2["prepend &lt;|begin_of_text|&gt;"]
    B2 --> C["embedding(token), unscaled<br/>-> x: t x D"]

    subgraph L["transformer block x num_hidden_layers"]
        direction TB
        C1["RMSNorm(x) [input_layernorm, plain: norm(x)*weight]"] --> C2["q/k/v = h · {q,k,v}_proj.weight^T<br/>(no bias, GQA: kv_heads ≤ heads)"]
        C2 --> C3["RoPE on q and k, with llama3<br/>frequency rescaling (see below)"]
        C3 --> C4["causal grouped-query attention<br/>softmax(Q·Kᵀ / √head_dim), each query head's K/V shared within its group"]
        C4 --> C5["o_proj projection (no bias)"]
        C5 --> C6(("x += attn_out<br/>(residual)"))
        C6 --> C7["RMSNorm(x) [post_attention_layernorm]"]
        C7 --> C8["SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x)), no bias anywhere"]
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

## Differences from Qwen2

All read from the actual weights and transformers' own reference source
(`modeling_llama.py`/`modeling_rope_utils.py`), not assumed by analogy
with Qwen2:

- **No bias anywhere**: `attention_bias: false` and `mlp_bias: false` in
  the real config — unlike Qwen2's q/k/v bias, every projection is bare
  `ops::matmul_wt`, like Gemma 1. Confirmed directly from the checkpoint
  too: no `*.bias` tensor exists at all among its 146 tensors.
- **RoPE frequency rescaling** (`ops::RopeScaling`, extending
  `ops::apply_rope` with an optional `scaling` parameter that GPT-2/Gemma/
  Qwen2 all pass as `None`): the base frequency for each dimension pair is
  rescaled once, before ever being combined with a position, so that a
  model pretrained on a short context
  (`original_max_position_embeddings`, `8192` here) can be used at a much
  longer one (`max_position_embeddings`, `131072`) without retraining.
  Verified against transformers' real `_compute_llama3_parameters`:
  - Low frequencies (long wavelength — more than
    `original_max_position_embeddings / low_freq_factor`) are divided by
    `factor` (`32.0`): these correspond to slowly-varying position
    information that would otherwise repeat too soon at longer contexts.
  - High frequencies (short wavelength — less than
    `original_max_position_embeddings / high_freq_factor`) are left
    unchanged: these already vary fast enough not to need adjustment.
  - Frequencies in between are linearly blended between the two.
- **Weight tying**: `Llama-3.2-1B`'s `config.json` sets
  `tie_word_embeddings: true` — one of the few Llama 3 sizes that still
  does (most larger ones don't) — so there's no separate `lm_head.weight`
  tensor, same idea as GPT-2/Gemma/Qwen2's output head.
- **Tokenizer**: GPT-2's byte-level BPE scheme (`bpe.rs`), but with its
  own pre-tokenizer regex and its own loading path — see below.

## Weights format: BF16 `model.safetensors`

Same as Gemma/Qwen2: published only in `bfloat16`, decoded into an owned
`f32` buffer on access via `ModelWeights::get_f32_view` (never zero-copy,
unlike aligned F32 tensors). `Llama-3.2-1B`'s ~2.3GB of weights fit in a
single `model.safetensors` file — no sharding needed for this particular
checkpoint, though `ModelWeights` handles sharded repos the same way as
Gemma's does when one ships that way.

## Tokenizer: GPT-2's byte-level BPE scheme, embedded in `tokenizer.json`

Llama 3 uses the same byte-to-unicode BPE scheme as GPT-2/Qwen2 (confirmed
directly: `tokenizer.json`'s `model.type` is `"BPE"`, and its `merges` are
the same `"a b"` string-pair format as `merges.txt`'s lines) — but with
two differences from how Qwen2 publishes it:

- **No separate `vocab.json`/`merges.txt` files** (confirmed absent: both
  404 on download). The vocab (128000 entries) and merges (280147 entries)
  are embedded directly in `tokenizer.json`'s `model.vocab`/`model.merges`
  fields, so `Bpe::load_llama3` parses that one file instead of two.
- **256 more tokens live outside `model.vocab` entirely**: special tokens
  like `<|begin_of_text|>` (128000), `<|end_of_text|>` (128001, this
  checkpoint's `eos_token_id`) and reserved slots fill ids 128000..128255,
  found in `tokenizer.json`'s top-level `added_tokens` array, not
  `model.vocab` — `load_llama3` merges them into the same encoder/decoder
  maps so `vocab_size` (128256) is fully covered.
- **`<|begin_of_text|>` is always prepended** on `encode` (confirmed: a
  `TemplateProcessing` post-processor inserts it, not the plain
  `ByteLevel` Qwen2 has) — same idea as Gemma's `<bos>` handling in
  `sp_bpe.rs`, just a different token and a different underlying BPE
  scheme.

`pretokenize_llama3`'s own splitting regex is otherwise identical to
Qwen2's in every branch except digits: Qwen2 splits every digit into its
own pre-token (`\p{N}`), Llama 3 greedily groups up to 3 consecutive
digits per pre-token (`\p{N}{1,3}`, e.g. `"12345"` → `["123", "45"]`) —
verified against Python's `regex` module on the exact pattern, since a
`{1,3}` quantifier's greediness isn't obvious without checking.

## Manual verification: same prompts as Qwen3-0.6B

`Llama-3.2-1B` (16 layers, ~1.24B params) is not instruction-tuned and has
no "thinking"/reasoning post-training, unlike `Qwen3-0.6B` (28 layers,
~0.6B params) — and like Qwen3, `quern` runs it here as plain-text
completion, no chat template. The five prompts below are byte-identical to
[Qwen3's manual-verification section](qwen3.md#manual-verification-reasoninginstruction-tasks),
same seed/`--temp`/`--frequency-penalty`/`--max` per prompt, run only to
compare outputs between the two families already supported — not a formal
benchmark (single seed, no retries, two models of different size).

**JSON extraction** (`--seed 5 --temp 0.1 --frequency-penalty 0.3 --max 80`)
— correct, same as Qwen3:

Output: `{"name":"Jane Doe","email":"jane.doe@example.com","amount":420.50}`
— then, once the requested JSON is done, drifts into an unrelated
`Solution:` block of plausible-looking JavaScript reconstructing the same
object, rather than Qwen3's behavior of looping the same JSON text
verbatim. Both are "filler" once `--max` runs out; Llama's filler just
happens to look like a different, coherent continuation instead of a loop.

**PII substitution** (`--seed 2 --temp 0.1 --frequency-penalty 0.3
--max 220`) — reaches the correct sentence immediately, unlike Qwen3:

Output starts with `Contact Jane Doe at [EMAIL] for details.` on the first
line — right the first time, no visible reasoning trace needed (expected:
this model has no RL reasoning post-training to produce one). It then
fills the rest of `--max` with a repeating `## Explanation` block that
restates the same two sentences about the `[EMAIL]` token's syntax,
instead of stopping — the same underlying problem as Qwen3 (nothing tells
either model to stop after a clean answer), but Llama's correct answer is
usable immediately, while Qwen3's only became reachable (not guaranteed to
be emitted first) after a long reasoning trace.

**Multi-item JSON array extraction** (`--seed 7 --temp 0.1
--frequency-penalty 0.3 --max 250`) — right structure, different
interpretation than Qwen3:

Output: `[{"item":"Wireless Mouse","qty":2,"price_usd":19.99}, {"item":"USB-C Hub","qty":1,"price_usd":34.50}, {"item":"Notebook","qty":3,"price_usd":4.25}]`
— right keys on every element, but `price_usd` is left as the unit price
(no multiplication by `qty`), the opposite reading from Qwen3's, which
computed `qty * unit_price`. The prompt never disambiguates unit vs. line
total, so neither reading is wrong. Then repeats the same array verbatim
under a `Expected Output:` heading instead of stopping, once `--max` runs
out.

**Logic-deduction riddle** (`--seed 11 --temp 0.1 --frequency-penalty 0.3
--max 180`) — correct first word, unlike Qwen3:

Output starts `The answer is "dog."` — right immediately (Qwen3's first
emitted word was the wrong `fish`, only later corrected inside its
reasoning trace). Past that, Llama's continuation degenerates into
repetitive, partly self-contradictory "explanation" sentences (at one
point asserting Alice has a dog while also saying Bob has one) rather than
a clean stop — a different failure mode from Qwen3's (which stayed
internally consistent throughout its longer reasoning trace), but it
happens after the correct answer is already on the page, where Qwen3's
confusion came before it.

**Multi-type PII listing** (`--seed 4 --temp 0.1 --frequency-penalty 0.3
--max 180`) — failed outright, same as Qwen3:

Output is eleven repeated lines of the literal placeholder `TYPE: VALUE`,
never substituting an actual extracted value — the same failure mode as
Qwen3 on this exact prompt (which also looped the unfilled placeholder,
though Qwen3 additionally degenerated into fragmented sub-word pieces
where Llama's repetition stayed token-stable).

**Overall pattern**: on these five prompts, `Llama-3.2-1B` reaches the
*correct answer sooner* on three of them (JSON extraction, PII
substitution, the riddle) because it has no reasoning trace to work
through first — useful when `--max` is tight, at the cost of no visible
work to check. Both models fail identically on the hardest prompt
(multi-type PII listing) and diverge on a genuinely ambiguous one (the
line-item JSON array) rather than one model being simply more "correct."
Neither model stops cleanly once it has produced a right answer — expected
from both, since neither is driven through a chat template or has any
signal telling it the task is done. None of this isolates general model
quality: `Llama-3.2-1B` has roughly double `Qwen3-0.6B`'s parameters, is
not a reasoning model, and `quern` runs both through the same
raw-completion limitation described in Qwen3's own manual-verification
section above.
