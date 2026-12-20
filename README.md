# quern

A pure inference engine, with no external dependencies, for models of the GPT-2
family downloaded from Hugging Face (`gpt2`, `distilgpt2`, `gpt2-medium`, ...). No
training: it loads already-trained weights (`model.safetensors`) and generates text.
Designed to stay readable and to run even on low-powered machines (CPU, no ML
framework, no GPU required) — at the cost, for now, of being slow on long contexts
(see "Limitations and next steps").

The name comes from the hand quern: a simple mechanism that still grinds the grain
all the way through.

## Project structure

```
Cargo.toml
src/
  main.rs         entry point: dispatches immediately to generate::run
  json.rs         minimal JSON parser (config.json, vocab.json, safetensors header)
  safetensors.rs  reader for the model.safetensors format (header + f32 blob)
  bpe.rs          GPT-2 byte-level BPE tokenizer (vocab.json + merges.txt)
  model.rs        Gpt2Model struct: weight loading and inference forward pass
  ops.rs          numeric operations: matmul, layernorm, softmax, gelu
  rng.rs          pseudo-random generator (xorshift64*) for sampling
  generate.rs     CLI: arg parsing, autoregressive loop, sampling
scripts/
  fetch_hf_model.py   downloads config/vocab/merges/weights of an HF repo into a folder
```

Modules are split by responsibility: `json.rs`/`safetensors.rs` only know how to read
bytes and know nothing about the model; `bpe.rs` only knows how to convert text<->id;
`model.rs` only knows how to run the forward pass; `generate.rs` orchestrates
everything for the CLI.

## Architecture (standard GPT-2)

`quern` implements exactly the `GPT2LMHeadModel` architecture from Hugging Face, read
at runtime from `config.json` (so dimensions — number of layers, D, heads — are not
hardcoded: the same code runs on `distilgpt2` as well as `gpt2` or `gpt2-medium`).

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
        C6 --> C7["MLP: c_fc (+bias) -> GELU (&quot;gelu_new&quot;) -> c_proj (+bias)"]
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

Differences from a generic "textbook" transformer, all read from the actual weights:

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

`safetensors.rs` reads the format Hugging Face uses to publish weights in a way that
is safe and fast to read: 8 bytes (length, little-endian u64) + JSON header (tensor
name -> `{dtype, shape, data_offsets}`) + raw data blob. Only `dtype F32` is needed
here; tensors are reinterpreted as little-endian `f32` starting from the declared
offsets, with no unnecessary copies. Some checkpoints only publish
`pytorch_model.bin` (PyTorch's pickle+zip format): that is **not** supported — a repo
that also publishes `model.safetensors` is required (most recent repos do; the
download script checks for this).

## Tokenizer: GPT-2 byte-level BPE

`bpe.rs` implements the same `vocab.json` + `merges.txt` scheme used by
GPT-2/DistilGPT-2/GPT-Neo: each byte is first remapped to a printable unicode
character (so even control bytes become "normal" characters the BPE can work with),
then the text is pre-tokenized (English contractions, words, numbers, punctuation,
whitespace — the same split as GPT-2's reference regex, here rewritten by hand using
the unicode classifications already present in std's `char`, without a regex crate),
and finally each pre-token is repeatedly merged according to the priority order in
`merges.txt` until only symbols already present in `vocab.json` remain.

## Build

Only the standard Rust toolchain is needed (no external dependencies in
`Cargo.toml`).

```bash
cargo build --release
```

The binary is created at `target/release/quern`.

## Downloading a model

```bash
python3 scripts/fetch_hf_model.py --repo distilgpt2 --out models/distilgpt2
```

Downloads `config.json`, `vocab.json`, `merges.txt`, `model.safetensors` (~330MB for
`distilgpt2`, ~500MB for `gpt2`) using only `urllib` (no Python dependency to
install). The `models/` folder is not tracked in git (see `.gitignore`).

Repos tested: `distilgpt2` (82M parameters, 6 layers — the lightest) and `gpt2`
(124M, 12 layers). Any HF repo with a `GPT2LMHeadModel` architecture and a
`model.safetensors` file should work the same way, since dimensions are read from
`config.json` at runtime.

## Generating text

```bash
./target/release/quern --model-dir models/distilgpt2 "Once upon a time"
```

### Options

```bash
quern --model-dir DIR [--seed N] [--temp X] [--max N] "prompt"
```

- `--model-dir DIR`: folder with `config.json`, `vocab.json`, `merges.txt`,
  `model.safetensors` (required).
- `--seed N`: seed for sampling. Default `42`.
- `--temp X`: sampling temperature. `0` = greedy (always picks the most likely
  token, deterministic). Default `0.8`.
- `--max N`: maximum number of new tokens to generate (stops earlier if the model
  emits `<|endoftext|>`). Default `64`.

Example:

```bash
./target/release/quern --model-dir models/distilgpt2 --seed 7 --temp 0.7 --max 40 "The weather today is"
```

## Limitations and next steps

- **Fully loaded into RAM**: `distilgpt2` takes about 330MB of RAM for the weights
  alone. Memory-mapped loading is the natural next step for larger models or
  weaker machines.
- **GPT-2 family only**: no RoPE, no GQA, no local attention — other families
  (LLaMA-style, GPT-Neo-style) would require a different forward pass.
- **`model.safetensors` only**: repos that only publish `pytorch_model.bin` are not
  supported (would need a pickle+zip parser, out of scope for now).
- **Quantization (F32 only)**: the model folders we download today (`gpt2`,
  `distilgpt2`, `gpt2-medium`) only publish `model.safetensors` in F32 — quern
  doesn't read any other dtype (see `SafeTensors::get_f32`). Lower-precision repos
  aren't available for these models, so quantization (f16/int8) isn't something we
  get "for free" from the download: it would have to be an engine feature we build
  ourselves (e.g. converting weights at load time with a chosen scale/zero-point
  scheme, or quantized matmul kernels), trading some accuracy for less RAM and
  faster CPU matmuls — worth a dedicated design pass rather than bundling it here.
- **No hardware self-tuning**: today the run configuration (threading, batch size,
  precision, ...) is fixed rather than adapted to the machine it runs on. A future
  step is to inspect the available hardware at startup (CPU core count, available
  RAM, SIMD features, GPU if any) and then decide the
  configuration to run with automatically — including, for the less mechanical
  trade-offs, by delegating the decision to an LLM (a general-purpose model should
  be enough for this) rather than hand-written heuristics.
- **No standard API server** (deliberately last): today `quern` is only a CLI.
  Exposing an OpenAI-compatible HTTP API (`/v1/completions` /
  `/v1/chat/completions`) would let it be used as a drop-in backend by agent
  frameworks and SDKs (e.g. Google ADK, LangChain, OpenAI SDK clients, ...)
  without each one needing a custom integration — but it makes more sense once
  the engine itself (context handling, hardware tuning) is in better shape.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
