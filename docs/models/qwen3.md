# Qwen3 (dense sizes)

`quern` implements the `Qwen3ForCausalLM` architecture, read at runtime
from `config.json` the same way as every other family: dimensions are
never hardcoded. Architecture reference: Hugging Face transformers' own
`modeling_qwen3.py`/`configuration_qwen3.py`. Scoped to the *dense*
checkpoints only (0.6B/1.7B/4B/8B/14B/32B) — the larger Qwen3-MoE variants
are out of scope, same reasoning as excluding other families' MoE-sized
siblings. See [issue #50](https://github.com/antoniofurone/quern/issues/50).

Repo tested: `Qwen/Qwen3-0.6B` (28 layers, ungated — no HF token needed,
unlike Gemma/Llama 3.2).

Of the families `quern` already supported, Qwen3 is closest to
[Qwen2/Qwen2.5's](qwen2.md): both use RoPE, grouped-query attention, plain
RMSNorm, SwiGLU, and `quern` reuses the exact same code for RoPE and
attention (`ops::apply_rope`, `ops::causal_gqa_attention`). What's
genuinely different is covered below.

## Config parameters

These are the fields `quern` reads from `config.json`, also printed at
startup (e.g. `family="qwen3" layers=28 d=1024 heads=16 kv_heads=8
vocab=151936 ctx=40960` for `Qwen3-0.6B`):

| Name (HF `config.json`) | Startup log | Meaning |
| --- | --- | --- |
| `num_hidden_layers` | `layers` | Number of stacked transformer blocks. |
| `hidden_size` | `d` | Hidden size: length of the vector representing each token. |
| `num_attention_heads` | `heads` | Number of query heads. |
| `num_key_value_heads` | `kv_heads` | Number of key/value heads (grouped-query attention); `Qwen3-0.6B` uses `8` for `16` query heads, i.e. 2 query heads share each K/V head. |
| `head_dim` | (used internally) | Dimension of each attention head. **Not always present** in `config.json` — when absent, `quern` computes it as `hidden_size / num_attention_heads`, same fallback as Qwen2/Gemma. |
| `vocab_size` | `vocab` | Size of the byte-level BPE vocabulary. |
| `max_position_embeddings` | `ctx` | Maximum context window (same sliding-KV-cache behavior as every other family past this limit). |
| `intermediate_size` | (used internally) | Hidden size of the SwiGLU MLP's gate/up projections. |
| `rms_norm_eps` | (used internally) | Epsilon added before every RMSNorm's reciprocal square root (including QK-Norm's), default `1e-6`. |
| `rope_theta` | (used internally) | Base for RoPE's frequency geometric sequence; `1000000.0` for `Qwen3-0.6B`. |

No dense Qwen3 size sets `use_sliding_window`/`sliding_window` (confirmed
`false`/`null` from 0.6B through 14B's real `config.json`), unlike some
other families — so there's no local/global attention split to handle
here.

## Forward pass

```mermaid
flowchart TD
    A["prompt (string)"] --> B["byte-level BPE (bpe.rs), Qwen2's own<br/>pre-tokenizer regex -- byte-identical to Qwen2.5's"]
    B --> C["embedding(token), unscaled<br/>-> x: t x D"]

    subgraph L["transformer block x num_hidden_layers"]
        direction TB
        C1["RMSNorm(x) [input_layernorm, plain: norm(x)*weight]"] --> C2["q/k/v = h · {q,k,v}_proj.weight^T<br/>(no bias, unlike Qwen2; GQA: kv_heads ≤ heads)"]
        C2 --> C3["QK-Norm: RMSNorm over head_dim,<br/>applied per head to q and k (q_norm/k_norm)"]
        C3 --> C4["RoPE on q and k<br/>(same rotate-half pairing as Qwen2/Gemma)"]
        C4 --> C5["causal grouped-query attention<br/>softmax(Q·Kᵀ / √head_dim), each query head's K/V shared within its group"]
        C5 --> C6["o_proj projection (no bias)"]
        C6 --> C7(("x += attn_out<br/>(residual)"))
        C7 --> C8["RMSNorm(x) [post_attention_layernorm]"]
        C8 --> C9["SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x)), no bias anywhere here"]
        C9 --> C10(("x += mlp_out<br/>(residual)"))
    end

    C --> L
    L --> D["final RMSNorm (model.norm)"]
    D --> E["logit = last_token · lm_head^T<br/>(lm_head.weight if present, else the tied embedding)"]
    E --> F["sample(logit, temp)<br/>greedy if temp=0, otherwise softmax+sampling"]
    F --> G["append token"]
    G -- "repeat until --max or eos_token_id" --> C
    G --> H["BPE decode -> output string"]
```

## Differences from Qwen2

All read from the actual weights and transformers' own reference source
(`modeling_qwen3.py`), not assumed by analogy with Qwen2:

- **QK-Norm** (the one real architectural addition): `q_norm.weight`/
  `k_norm.weight`, each shaped `[head_dim]` and shared across every head
  and position — an RMSNorm applied per head to Q and K right after their
  linear projection and *before* RoPE rotates them. Confirmed from the
  reference `Qwen3Attention.forward` (`self.q_norm(self.q_proj(...)
  .view(...))`, same for k, both ahead of `apply_rotary_pos_emb`) and from
  the real checkpoint's tensor shapes. In `quern`, since Q/K are laid out
  position-major-then-head-then-dim, this is just `ops::rmsnorm` called
  with `t = tn * heads` (or `tn * kv_heads` for K) and `d = head_dim` —
  the same function used for every other RMSNorm in this model, no new
  primitive needed.
- **No attention bias at all**: `attention_bias: false` in every dense
  Qwen3 config — unlike Qwen2's `q_proj`/`k_proj`/`v_proj` bias. Confirmed
  absent from the real checkpoint (no `*_proj.bias` tensor anywhere under
  `self_attn`).
- **Output head may or may not be tied, and a tied checkpoint can still
  ship a separate tensor**: `tie_word_embeddings` is `true` for the
  smaller dense sizes (0.6B/1.7B/4B) and `false` for the larger ones
  (8B/14B/32B) — but, confirmed directly from `Qwen3-0.6B`'s real
  safetensors header, a checkpoint with `tie_word_embeddings: true` can
  still save a separate `lm_head.weight` tensor at its own byte offset
  (a duplicate of `model.embed_tokens.weight`, not aliased storage).
  `quern` resolves this once at load time by checking whether
  `lm_head.weight` exists in the checkpoint at all, rather than trusting
  the config flag: if it's there, it's used directly; only a checkpoint
  that genuinely omits it falls back to the tied embedding.
- Everything else — plain RMSNorm's `unit_offset: false`, SwiGLU with
  `ops::silu`, no embedding scaling, `nn.Linear` weight layout
  (`ops::matmul_wt`), GQA and RoPE — is identical to Qwen2 and reused
  without modification.

## Weights format: BF16 `model.safetensors`

Same as Qwen2/Gemma: published only in `bfloat16`, decoded into an owned
`f32` buffer on access via `ModelWeights::get_f32_view` (never zero-copy,
unlike aligned F32 tensors), and cached once at load if it fits the RAM
budget (issue #43). `Qwen3-0.6B`'s ~1.4GB of weights fit in a single
`model.safetensors` file — no sharding needed for this particular
checkpoint, though `ModelWeights` would handle it the same way as
Gemma's/larger Qwen2's if a bigger dense Qwen3 size shipped sharded.

## Tokenizer: identical to Qwen2's

Confirmed byte-for-byte identical `pre_tokenizer`/`post_processor`/
`decoder` sections between `Qwen2.5-0.5B`'s and `Qwen3-0.6B`'s real
`tokenizer.json` — same byte-level BPE scheme, same pre-tokenizer regex
(leading punctuation fuses into a following word, digits split one at a
time, no `<bos>` prepended). `quern` reuses `Bpe::load_qwen2`/
`pretokenize_qwen2` as-is (see [Qwen2's doc page](qwen2.md) for the full
explanation of that regex's behavior); nothing new was needed in `bpe.rs`
for this family.

## Manual verification: reasoning/instruction tasks

`quern` doesn't implement a chat template (ChatML's `<|im_start|>`/
`<|im_end|>` aren't even in `vocab.json`, so a templated prompt wouldn't
tokenize correctly today anyway) — every prompt below is plain-text
completion, not how Qwen3 is meant to be served. Results reflect that
limitation, not just the model.

**Structured JSON extraction** — worked correctly on the first try:

```bash
./target/release/quern --model-dir models/Qwen3-0.6B --seed 5 --temp 0.1 --frequency-penalty 0.3 --max 80 'Extract the name, email and amount from the text below and output them as JSON with keys "name", "email", "amount".

Text: Invoice sent to Jane Doe (jane.doe@example.com) for a total of $420.50.

JSON:'
```

Output: `{"name": "Jane Doe", "email": "jane.doe@example.com", "amount": 420.50}` — right keys, right values, valid JSON, then the model loops repeating itself once `--max` runs out (expected: nothing told it to stop).

**PII substitution** — the model is a genuine "thinking" model (chain-of-
thought via RL post-training): with a modest `--max` it doesn't reach a
clean final line at all. Raising it reveals *why*, not a different
answer:

```bash
./target/release/quern --model-dir models/Qwen3-0.6B --seed 2 --temp 0.1 --frequency-penalty 0.3 --max 220 'Replace the email address in the sentence below with [EMAIL]. Output only the resulting sentence.

Sentence: Contact Jane Doe at jane.doe@example.com for details.

Result:'
```

The visible reasoning trace correctly works out `"Contact Jane Doe at
[EMAIL] for details."` partway through, but keeps elaborating past it
rather than stopping there — it needs either a much larger `--max` or (not
implemented here) a chat template with thinking-mode control to get a
terse final answer efficiently. The underlying reasoning is correct; only
getting a short, clean answer out of it isn't, without those two pieces.

Three more, deliberately harder, real results — not cherry-picked, no
retries on failure:

**Multi-item JSON array extraction** — right structure, but an ambiguous
instruction got a defensible-if-unintended interpretation:

```bash
./target/release/quern --model-dir models/Qwen3-0.6B --seed 7 --temp 0.1 --frequency-penalty 0.3 --max 250 'Extract every line item from the order below into a JSON array. Each element must have keys "item", "qty" and "price_usd" (a number).

Order:
2x Wireless Mouse @ $19.99 each
1x USB-C Hub @ $34.50
3x Notebook @ $4.25 each

JSON:'
```

Output: `[{"item": "Wireless Mouse", "qty": 2, "price_usd": 39.98}, {"item": "USB-C Hub", "qty": 1, "price_usd": 34.50}, {"item": "Notebook", "qty": 3, "price_usd": 12.75}]`
— right keys on every element, and it did real arithmetic (`qty *
unit_price`, e.g. `2 * 19.99 = 39.98`) rather than copying the unit price
verbatim. The prompt never said whether `price_usd` meant unit price or
line total, so this isn't clearly wrong — just not what was intended.
Loops repeating the same JSON as filler once `--max` runs out, same as
the JSON test above.

**Logic-deduction riddle** (Alice/Bob/Carol, one pet each: cat, dog, fish;
Alice doesn't have the fish; Bob has neither cat nor fish) — a genuinely
mixed result:

```bash
./target/release/quern --model-dir models/Qwen3-0.6B --seed 11 --temp 0.1 --frequency-penalty 0.3 --max 180 'Answer the riddle with a single word, then stop.

Three friends, Alice, Bob and Carol, each have a different pet: a cat, a dog, and a fish. Alice does not have the fish. Bob does not have the cat or the fish. What pet does Bob have?

Answer:'
```

The very first word printed is `fish` — **wrong** (Bob is explicitly
ruled out from having the fish by the riddle itself). But the reasoning
trace that follows immediately second-guesses that answer and correctly
derives, step by step, that Bob's only remaining option is the dog. The
right answer is reachable in the model's own reasoning; nothing in
`quern`'s raw completion mode makes the first token it emits match where
that reasoning ends up.

**Multi-type PII listing** (name, email, phone, a patient ID, one line
each) — failed outright:

```bash
./target/release/quern --model-dir models/Qwen3-0.6B --seed 4 --temp 0.1 --frequency-penalty 0.3 --max 180 'Read the text, then list every piece of personal data found, one per line, as "TYPE: VALUE".

Text: Please send the contract to Dr. Elena Varga at elena.varga@medclinic.it or call her at +39 06 1234567. Her patient file number is PT-88213.

List:'
```

Never fills in a real value — just repeats the literal placeholder
`[TYPE: VALUE]`, then degenerates into fragmented word pieces
(`[ TYPE : VALU E ]`), likely `--frequency-penalty` pushing away from
repeating whole tokens and into splitting them instead once it has
nothing new to say.

**Overall pattern**: single-field or single-structure extraction tends to
work; tasks needing several distinct extracted items, or a clean final
answer *after* a long reasoning trace, often don't converge cleanly
without a chat template and thinking-mode control — neither implemented
here. This is a limitation of testing an instruction-tuned reasoning model
through raw completion, not evidence the forward pass itself is wrong
(see the KV-cache consistency test above, which is exact-numerics-exact,
not fuzzy like these).
