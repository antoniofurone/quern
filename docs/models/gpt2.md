# GPT-2 family

`quern` implements exactly the `GPT2LMHeadModel` architecture from Hugging Face,
read at runtime from `config.json` — so dimensions are never hardcoded: the
same code runs on `distilgpt2` as well as `gpt2` or `gpt2-medium`. This is the
first model family `quern` supports; other architectures will need their own
forward pass (see [issue #2](https://github.com/antoniofurone/quern/issues/2)).

Repos tested: `distilgpt2` (82M parameters, 6 layers — the lightest) and `gpt2`
(124M, 12 layers). Any HF repo with a `GPT2LMHeadModel` architecture and a
`model.safetensors` file should work the same way.

## Config parameters

These are the fields `quern` reads from `config.json`, also printed at startup
(e.g. `[quern: 6 layer, d=768, 12 head, vocab=50257, ctx=1024]` for
`distilgpt2`):

| Name (HF `config.json`) | Startup log | Meaning |
| --- | --- | --- |
| `n_layer` | `N layer` | Number of stacked transformer blocks (attention + MLP). |
| `n_embd` | `d=N` | Hidden size: length of the vector representing each token throughout the network. |
| `n_head` | `N head` | Number of parallel attention heads; each works on a slice of `n_embd` (`head_dim = n_embd / n_head`). |
| `vocab_size` | `vocab=N` | Size of the BPE vocabulary (distinct token ids the tokenizer knows). |
| `n_positions` | `ctx=N` | Maximum context window: how many tokens the model can attend to at once (see the sliding KV cache below for what happens past this limit). |

## Forward pass

```mermaid
flowchart TD
    A["prompt (string)"] --> B["byte-level BPE (bpe.rs)<br/>vocab 50257, learned merges"]
    B --> C["embedding(token) + positional(pos)<br/>-> x: t x D"]

    subgraph L["transformer block x n_layer"]
        direction TB
        C1["layernorm(x) [ln_1: gain+bias]"] --> C2["qkv = h · c_attn.weight + c_attn.bias<br/>(single projection D -> 3D)"]
        C2 --> C3["causal multi-head attention<br/>softmax(Q·Kᵀ / √head_dim), token i only sees j ≤ i"]
        C3 --> C4["c_proj projection (+ bias)"]
        C4 --> C5(("x += attn_out<br/>(residual)"))
        C5 --> C6["layernorm(x) [ln_2: gain+bias]"]
        C6 --> C7["MLP: c_fc (+bias) -> GELU ('gelu_new') -> c_proj (+bias)"]
        C7 --> C8(("x += mlp_out<br/>(residual)"))
    end

    C --> L
    L --> D["final layernorm (ln_f)"]
    D --> E["logit = last_token · wte_embᵀ<br/>(weight tying: no separate lm_head)"]
    E --> F["sample(logit, temp)<br/>greedy if temp=0, otherwise softmax+sampling"]
    F --> G["append token"]
    G -- "repeat until --max or <|endoftext|>" --> C
    G --> H["BPE decode -> output string"]
```

## Differences from a generic "textbook" transformer

All read from the actual weights:

- **LayerNorm with gain+bias** (not RMSNorm): per-row mean and variance, then
  scale/shift.
- **Learned positions** (`wpe`), not sinusoidal: one row per position up to
  `n_positions`.
- **Scaled attention** by `1/sqrt(head_dim)`, as in the original GPT-2.
- **`Conv1D` weights**: in HF checkpoints the linear weights are stored already as
  `[in, out]` (not `[out, in]` as in `nn.Linear`), which is exactly the convention used
  by `ops::matmul`: no transposition needed at load time.
- **Sliding KV cache**: `generate.rs` processes the prompt once (prefill), then
  each new token only runs the forward pass on itself, reusing the K/V cached in
  `model.rs`. Since GPT-2's positions are a learned table of `n_positions` rows,
  once the window fills up the oldest half is dropped and the cache is rebuilt
  for what's kept, with positions rebased to 0 — an O(window) recompute, but
  amortized over ~`n_positions`/2 tokens, so the per-token cost stays low. This
  trades long-range memory (the oldest context is forgotten on each shift) for
  unbounded generation length.
- **Weight tying**: there is no separate `lm_head.weight` tensor in the weights; the
  final logits are obtained by multiplying the last hidden state by the transposed
  `wte` (the same idea this project has used from the start).

## Weights format: `model.safetensors`

`safetensors.rs` reads the format Hugging Face uses to publish weights in a way
that is safe and fast to read: 8 bytes (length, little-endian u64) + JSON
header (tensor name -> `{dtype, shape, data_offsets}`) + raw data blob. Only
`dtype F32` is needed here. `Gpt2Model` doesn't decode tensors into owned
copies up front: `forward` resolves each weight into a `&[f32]` view right
before using it, zero-copy in the common case (a direct cast of the
little-endian bytes at the declared offset, whether they come from a `Vec<u8>`
or a memory-mapped file). This is what lets a model bigger than the configured
RAM budget run at all: the OS pages in only the bytes a forward pass actually
touches, instead of this process holding every tensor resident as a separate
decoded copy. Some checkpoints only publish `pytorch_model.bin` (PyTorch's
pickle+zip format): that is **not** supported — a repo that also publishes
`model.safetensors` is required (most recent repos do; the download script
checks for this).

## Tokenizer: GPT-2 byte-level BPE

`bpe.rs` implements the same `vocab.json` + `merges.txt` scheme used by
GPT-2/DistilGPT-2/GPT-Neo: each byte is first remapped to a printable unicode
character (so even control bytes become "normal" characters the BPE can work
with), then the text is pre-tokenized (English contractions, words, numbers,
punctuation, whitespace — the same split as GPT-2's reference regex, here
rewritten by hand using the unicode classifications already present in std's
`char`), and finally each pre-token is repeatedly merged according to the
priority order in `merges.txt` until only symbols already present in
`vocab.json` remain. `bpe.rs`'s byte<->unicode table, merge loop and
encode/decode machinery are also reused as-is by Qwen2 (see
[qwen2.md](qwen2.md)), which publishes this same `vocab.json` +
`merges.txt` scheme but needs its own, different pre-tokenizer.
