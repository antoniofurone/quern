# Qwen3 (dense and MoE)

`quern` implements both `Qwen3ForCausalLM` (dense) and `Qwen3MoeForCausalLM`
(Mixture-of-Experts) in the same file, read at runtime from `config.json`
the same way as every other family: dimensions are never hardcoded.
Architecture reference: Hugging Face transformers' own `modeling_qwen3.py`/
`configuration_qwen3.py` for the dense sizes (0.6B/1.7B/4B/8B/14B/32B, see
[issue #50](https://github.com/antoniofurone/quern/issues/50)) and
`modeling_qwen3_moe.py`/`configuration_qwen3_moe.py` for the MoE ones
(`Qwen3-30B-A3B`/`Qwen3-235B-A22B`, see
[issue #65](https://github.com/antoniofurone/quern/issues/65)). Attention,
RoPE and QK-Norm are identical between the two; only the per-layer FFN
block differs — see "MoE (Mixture-of-Experts)" below.

Repo tested against real weights: `Qwen/Qwen3-0.6B` (28 layers, ungated —
no HF token needed, unlike Gemma/Llama 3.2) for the dense path, locally.
Neither MoE checkpoint fits this project's own dev machine (30B+ total
params), so that path was verified in two separate stages instead: the
config/tensor-name handling was verified locally first, against
`Qwen3-30B-A3B`'s and `Qwen3-235B-A22B`'s real `config.json`/
`model.safetensors.index.json` (fetched directly, not assumed) — every
tensor name `Qwen3Model::load` would generate for either checkpoint's
full layer/expert layout is present in that checkpoint's real
`weight_map`, and every tensor in that real `weight_map` is accounted
for, zero missing on either side, checked exhaustively, not spot-checked
(18867 tensors for `Qwen3-30B-A3B`, 36945 for `Qwen3-235B-A22B`). The
forward pass itself was then qualified against real `Qwen3-30B-A3B`
weight data on rented hardware (RunPod) — see "MoE
(Mixture-of-Experts)" below for that result; `Qwen3-235B-A22B` has only
had the tensor-name check, not a real end-to-end run.

**A real bug this exact check caught**: both real MoE checkpoints report
`config.json`'s `model_type` as `"qwen3_moe"`, not `"qwen3"` — contrary
to what an earlier version of this very paragraph claimed ("dense and
MoE both share this `model_type`"), which had never actually been
checked against a real MoE `config.json` until this verification pass.
`generate.rs`'s own family dispatcher only matched `"qwen3"`, so a real
MoE checkpoint would have silently fallen through to the GPT-2 loader
and failed with a confusing `"config.json: campo 'n_embd' mancante"`
instead of ever reaching `Qwen3Model::load`. Fixed by adding
`"qwen3_moe"` to that match arm, with a regression test
(`generate::tests::qwen3_moe_model_type_dispatches_to_the_qwen3_loader_not_gpt2`)
that needs no real weights to catch this: it checks which loader's
error message comes back from a config-only fixture, not whether
loading actually succeeds.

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

MoE-only fields (absent from every dense checkpoint — this is the field
`quern` actually checks to decide dense vs. MoE, not the model name):

| Name (HF `config.json`) | Meaning |
| --- | --- |
| `num_experts` | Total experts per MoE layer (`128` on both `Qwen3-30B-A3B` and `Qwen3-235B-A22B`). Absence of this field (not a value of `0`) is what `quern` treats as "this is a dense checkpoint." |
| `num_experts_per_tok` | How many experts each token actually routes to (`8` on both real targets) — the "active" part of "30B total, ~3B active." |
| `moe_intermediate_size` | Each expert's own SwiGLU MLP width — much narrower than a dense model's `intermediate_size` at the same `hidden_size` (`768` vs. dense-equivalent scale on `Qwen3-30B-A3B`), since there are many of them. |
| `norm_topk_prob` | Whether the selected experts' router weights get renormalized to sum to 1 (`true` on both real targets). |
| `decoder_sparse_step` / `mlp_only_layers` | Per-layer dense-vs-MoE selection (see "MoE" below) — `1` / `[]` on both real targets, meaning every layer is MoE; implemented generally anyway, in case a future checkpoint mixes the two. |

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
        C8 --> C9{"this layer MoE?<br/>(see 'MoE' below)"}
        C9 -- "dense" --> C9D["SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x)), no bias anywhere here"]
        C9 -- "MoE, per token" --> C9M["router top-k (ops::moe_topk) -><br/>each selected expert's own SwiGLU MLP,<br/>weighted-summed by router probability"]
        C9D --> C10(("x += mlp_out<br/>(residual)"))
        C9M --> C10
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

## MoE (Mixture-of-Experts)

`Qwen3-30B-A3B` (30B total params, ~3B active per token) and
`Qwen3-235B-A22B` (235B total, ~22B active) replace each MoE layer's
single dense SwiGLU MLP with a router plus many smaller SwiGLU experts.
Confirmed directly from both checkpoints' real `config.json`/
`model.safetensors.index.json` — not assumed from MoE routing in general:

- **Tensors per MoE layer**: `mlp.gate.weight` (the router, `[num_experts,
  hidden_size]`) and, for each expert `e` in `0..num_experts`,
  `mlp.experts.{e}.gate_proj.weight`/`up_proj.weight`/`down_proj.weight` —
  same three projections as the dense MLP, just `moe_intermediate_size`
  wide instead of `intermediate_size`. **No shared expert** on either real
  target (unlike Qwen1.5-MoE/Qwen2-MoE's `shared_expert*` tensors) — no
  such tensor appears in either checkpoint's weight map.
- **Per-layer dense-vs-MoE selection**: copied verbatim from HF's
  `Qwen3MoeDecoderLayer.__init__`, not reconstructed from the shape both
  real targets happen to have: a layer is MoE when `layer_idx not in
  mlp_only_layers` AND `num_experts > 0` AND `(layer_idx + 1) %
  decoder_sparse_step == 0`. Both real targets have `mlp_only_layers: []`
  and `decoder_sparse_step: 1`, so every layer is MoE regardless of the
  exact off-by-one in that formula — implemented for forward
  compatibility with a future checkpoint that actually mixes dense and
  sparse layers, not something either real target exercises today.
- **Routing** (`ops::moe_topk`): softmax the router's logits over *all*
  experts first, then pick the `num_experts_per_tok` largest resulting
  probabilities — softmax-then-topk, not topk-then-softmax, confirmed
  from the reference `Qwen3MoeSparseMoeBlock.forward`
  (`routing_weights = softmax(router_logits)`, *then*
  `torch.topk(routing_weights, top_k)`). When `norm_topk_prob` is set
  (`true` on both real targets), just the selected `top_k` weights are
  renormalized to sum to 1 afterward.
- **Per-token, not per-batch**: unlike the dense MLP, which runs one
  matmul over all `tn` tokens in the batch at once, each token in an MoE
  layer routes to its own subset of experts — there's no single weight
  matrix shared across the whole batch to multiply against in one call.
  `qwen3.rs`'s `forward` loops per token for the MoE branch, running each
  selected expert's SwiGLU MLP (the same `swiglu` helper the dense path
  uses, just called with `rows = 1`) and summing its output scaled by the
  router weight.
- **RAM**: total RAM scales with *total* params, not active params —
  `Qwen3-30B-A3B` is still ~30B params on disk/in RAM (plus every
  expert's weights get resolved at load time, e.g. 128 experts × 3
  tensors × 48 layers for `Qwen3-30B-A3B`, so a checkpoint missing even
  one expert's weights fails at load, not partway through a generation
  once that expert happens to get routed to).

**What's actually tested**: the routing math itself
(`ops::tests::moe_topk_*`, including a test shaped exactly like both real
targets' config — 128 experts, top-8) is unit-tested against known
inputs, locally. The MoE forward pass end-to-end was qualified against
real `Qwen3-30B-A3B` weight data on rented hardware (RunPod, neither
checkpoint fits this project's own dev machine) — **confirmed working**:
the real bf16 weights load and the forward pass produces a correct,
coherent completion, reproduced across three independent runs, plus a
same-pod CPU-vs-`--gpu` comparison where `--gpu` won on load time,
prefill *and* decode. See `docs/benchmarks/qwen3-moe-qualification.md`
for the full run-by-run results, including the real (slow — ~0.1-0.3
decode tok/s) throughput numbers and the two real bugs this process
found and fixed. The `qualify.py` quality battery against this same
checkpoint has since passed too (issue #86, all 6 steps, over `--gpu`
once later MoE GPU-GEMM work made it fast enough to run in one
sitting) — see that file's own "`qualify.py` quality battery" section.
`Qwen3-235B-A22B` has only had the tensor-name check above, not a real
end-to-end run.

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
