<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="quern" src="assets/logo-light.svg" width="360">
  </picture>
</p>

A pure inference engine for LLMs in `model.safetensors` format. No training: it
loads already-trained weights and generates text. The weights can come from
anywhere (Hugging Face, a private registry, your own fine-tune, ...) — all
that matters is that they match a supported architecture and file format; the
bundled download script just happens to target Hugging Face today. Designed
to stay readable and to run even on low-powered machines (CPU, no ML
framework, no GPU required).
GPT-2 (`gpt2`, `distilgpt2`, `gpt2-medium`, ...) is the first model family it
supports, not the only one planned — see
[issue #2](https://github.com/antoniofurone/quern/issues/2) for extending the
forward pass to other architectures.

The name comes from the hand quern: a simple mechanism that still grinds the grain
all the way through.

## Design philosophy: depth over breadth

Frameworks like [candle](https://github.com/huggingface/candle),
[burn](https://github.com/tracel-ai/burn) or
[mistral.rs](https://github.com/EricLBuehler/mistral.rs) aim to run many
architectures on many backends (CPU/CUDA/Metal/WASM) through a shared
generic `Tensor` abstraction. That's the right design for a reusable
library — but it means understanding what actually happens for one specific
model on one specific backend requires tracing through that abstraction's
dispatch.

`quern` makes the opposite trade: one architecture at a time (GPT-2 today),
implemented as directly as possible. `ops::matmul`/`layernorm`/`softmax`/`gelu`
operate on plain `Vec<f32>` with explicit shapes, no generic tensor type, no
trait dispatch. `model.rs`'s forward pass reads top to bottom as the literal
sequence of operations on the real weights — nothing is hidden behind an
abstraction that also has to support every other architecture this engine
doesn't implement.

This isn't just aesthetics: it's why the CPU-thread dispatch bug (rayon
re-entered once per row instead of once per call, see the matmul history)
was easy to find and fix — `matmul` is ~30 literal lines, not a generic
tensor-ops layer with backend dispatch to unwind first. The cost is real:
no out-of-the-box support for new architectures (each one is bespoke work,
tracked in [issue #2](https://github.com/antoniofurone/quern/issues/2)), no
reuse as a dependency by other projects, no inherited quantization/GGUF
ecosystem. The roadmap reflects the same priority — maturing the one
existing path (lazy weight loading, hardware self-tuning) before widening it
to more architectures, and the HTTP API server deliberately last.

## Project structure

```
Cargo.toml
src/
  main.rs         entry point: dispatches to models::run ("models" subcommand) or generate::run
  json.rs         minimal JSON parser (config.json, vocab.json, safetensors header)
  safetensors.rs  reader for the model.safetensors format (header + f32 blob)
  bpe.rs          GPT-2 byte-level BPE tokenizer (vocab.json + merges.txt)
  model.rs        Gpt2Model struct: weight loading and inference forward pass
  models.rs       CLI: `quern models list|rm`, local model folder management
  ops.rs          numeric operations: matmul, layernorm, softmax, gelu
  rng.rs          pseudo-random generator (xorshift64*) for sampling
  generate.rs     CLI: arg parsing, autoregressive loop, sampling
scripts/
  fetch_hf_model.py   downloads config/vocab/merges/weights from a Hugging Face repo into a folder
```

Modules are split by responsibility: `json.rs`/`safetensors.rs` only know how to read
bytes and know nothing about the model; `bpe.rs` only knows how to convert text<->id;
`model.rs` only knows how to run the forward pass; `generate.rs` orchestrates
everything for the CLI.

## Supported model families

Each model family `quern` can run has its own doc page under `docs/models/`,
with its full forward-pass diagram, config parameters, and weight/tokenizer
format:

- [GPT-2](docs/models/gpt2.md) (`gpt2`, `distilgpt2`, `gpt2-medium`, ...) — the
  first and, for now, only supported family. See
  [issue #2](https://github.com/antoniofurone/quern/issues/2) for extending
  the forward pass to other architectures (e.g. Gemma).

## Build

```bash
cargo build --release
```

The binary is created at `target/release/quern`.

## Testing

```bash
cargo test --release
```

Most tests are pure unit tests (parsing, numeric ops, the RNG, the BPE
pre-tokenizer, safetensors loading in both the eager and memory-mapped
paths) and need nothing beyond the repo itself. A couple of tests exercise
real model weights — the BPE encoder against known GPT-2 token ids, and the
KV cache by checking that running the forward pass token-by-token gives the
same logits as a single pass over the whole sequence — and require
`models/distilgpt2` to already be downloaded (see below); if it's missing,
those two tests fail with a plain I/O error rather than being silently
skipped.

## Downloading a model

`quern` itself doesn't care where a model directory comes from — it only needs
`config.json`, `vocab.json`, `merges.txt` and `model.safetensors` in a
supported architecture (see [Supported model families](#supported-model-families)).
A helper script is included for the common case of pulling one from Hugging
Face:

```bash
python3 scripts/fetch_hf_model.py --repo distilgpt2 --out models/distilgpt2
```

Downloads `config.json`, `vocab.json`, `merges.txt`, `model.safetensors` (~330MB for
`distilgpt2`, ~500MB for `gpt2`) using only `urllib` (no Python dependency to
install). The `models/` folder is not tracked in git (see `.gitignore`).

Repos tested: `distilgpt2` (82M parameters, 6 layers — the lightest) and `gpt2`
(124M, 12 layers). Any Hugging Face repo with a `GPT2LMHeadModel` architecture
and a `model.safetensors` file should work the same way, since dimensions are
read from `config.json` at runtime — and so should any other source of
weights in that same format, HF or not.

## Managing downloaded models

There's no separate registry file to keep in sync — a downloaded model is
just a folder under `models/`, so `quern models` reads the filesystem (and
each model's `config.json`) fresh every time:

```bash
quern models list [--models-dir DIR]
quern models rm NAME [--models-dir DIR] [--yes]
```

```
$ quern models list
distilgpt2             337.9 MB   6 layer, d=768, 12 head, vocab=50257, ctx=1024
```

- `list` shows, per model folder: disk space used, and — if `config.json` is
  readable — the same architecture summary (layers, embedding size, heads,
  vocab size, context length) printed at startup when that model is loaded
  (see "model loaded" in [Logging](#logging)). A folder with no readable
  `config.json` (e.g. an interrupted download) is flagged as such instead of
  failing the whole listing.
- `rm NAME` deletes `models/NAME` entirely. Asks for confirmation unless
  `--yes` is passed, since it's not reversible.
- `--models-dir DIR` points both subcommands at a different root than the
  default `models/` (e.g. if models are kept outside the repo).

Integrity checking / re-downloading a corrupted model is deliberately out of
scope for now (would need storing expected checksums somewhere quern doesn't
today) — see [issue #22](https://github.com/antoniofurone/quern/issues/22) if
that becomes worth doing.

## Generating text

```bash
./target/release/quern --model-dir models/distilgpt2 "Once upon a time"
```

Generated text streams to stdout token by token as it's produced, rather than
all at once at the end — useful for longer generations, and the shape a
future HTTP API ([#6](https://github.com/antoniofurone/quern/issues/6)) would
need anyway. A token's raw bytes can land across more than one BPE token when
decoding multi-byte UTF-8 characters; `quern` holds those bytes back until
they form a complete character before printing, so streaming never corrupts
non-ASCII output (see `Bpe::decode_token_streaming` in `src/bpe.rs`).

### Options

```bash
quern --model-dir DIR [--seed N] [--temp X] [--max N] [--max-ram-pct N] [--threads N]
      [--top-k N] [--top-p X] [--frequency-penalty X] [--presence-penalty X] "prompt"
```

- `--model-dir DIR`: folder with `config.json`, `vocab.json`, `merges.txt`,
  `model.safetensors` (required).
- `--seed N`: seed for sampling. Default `42`.
- `--temp X`: sampling temperature. `0` = greedy (always picks the most likely
  token, deterministic). Default `0.8`.
- `--max N`: maximum number of new tokens to generate (stops earlier if the model
  emits `<|endoftext|>`). Default `64`.
- `--max-ram-pct N`: percentage (1-100) of the currently available RAM that the
  model weights may use (see `hw.rs`). Above that budget, `model.safetensors` is
  memory-mapped instead of read whole into memory. Default `50`. On Linux,
  "available RAM" accounts for a cgroup memory limit (Docker, Kubernetes,
  Cloud Run and similar all enforce these) when one is actually set, not just
  the host's own memory — otherwise `--max-ram-pct` could compute a budget
  bigger than what a container is really allowed to use.
- `--threads N`: threads used to parallelize `ops::matmul` (see `hw.rs`). Default
  `0` (auto: `min(detected cores, 4)` — measured on `distilgpt2`, throughput
  peaks around 2-4 threads and then *drops* with more, once per-call dispatch
  overhead outweighs the actual work; bigger models may benefit from a higher
  value, worth trying explicitly).
- `--top-k N`: restricts sampling to the `N` highest-probability tokens.
  Default `0` (disabled). Has no effect with `--temp 0` (greedy already
  picks the single best token, which is always inside any top-k).
- `--top-p X`: nucleus sampling — restricts sampling to the smallest set of
  tokens whose cumulative probability reaches `X`. Default `1.0` (disabled).
  Also has no effect with `--temp 0`. Combinable with `--top-k`: whichever
  of the two ends up stricter (keeps fewer tokens) wins.
- `--frequency-penalty X`: subtracts `X * (times already generated)` from a
  token's logit, discouraging tokens proportionally to how often they've
  already appeared (prompt included). Default `0.0` (disabled). Named after
  and with the same sign convention as OpenAI's API parameter of the same
  name, since that's the eventual HTTP API shape (see
  [issue #6](https://github.com/antoniofurone/quern/issues/6)). Unlike
  top-k/top-p, this applies even with `--temp 0`, since it can change which
  token is the single best one — useful to break a deterministic repetition
  loop.
- `--presence-penalty X`: subtracts a flat `X` from a token's logit if it
  has appeared at all (regardless of how many times). Default `0.0`
  (disabled). Also applies with `--temp 0`, same reasoning as above.

Example:

```bash
./target/release/quern --model-dir models/distilgpt2 --seed 7 --temp 0.7 --max 40 "The weather today is"
```

## Logging

Diagnostics (startup banner, RAM-budget/mmap decisions, generation
throughput) are structured logs via [`tracing`](https://docs.rs/tracing),
always written to stderr — stdout is reserved for the generated text itself,
so piping `quern`'s output (e.g. from a container/job) never mixes the two.
`quern` never writes logs to a file itself: that's deliberate, not a
missing feature — inside a container, a self-managed log file is lost when
the container is destroyed and isn't what log aggregators watch anyway;
they tail the container runtime's own stdout/stderr capture (`docker logs`,
`kubectl logs`, Cloud Run logging, `journald` for a systemd service). If you
want logs on disk when running directly in a terminal, redirect stderr
yourself: `quern ... 2> quern.log`.

- Level: controlled by the standard `RUST_LOG` env var (e.g. `RUST_LOG=warn`
  to silence the informational startup/throughput lines). Default `info`.
- Format: human-readable by default; set `QUERN_LOG_FORMAT=json` for
  line-delimited JSON, which is what a log aggregator running alongside a
  container (Docker/Kubernetes log drivers, Cloud Run logging, etc.) wants to
  index, instead of text meant for a human at a terminal.

Each generation logs a `generation complete` event with a few throughput
metrics: `prefill_tokens_per_sec`, `decode_tokens_per_sec`, and
`context_len` — the groundwork for exposing the same numbers over an HTTP
endpoint once there's a server (see
[issue #6](https://github.com/antoniofurone/quern/issues/6)).

## Known limitations and roadmap

Tracked as [GitHub issues](https://github.com/antoniofurone/quern/issues) rather
than here, so they can be prioritized and closed independently: support for
model families beyond GPT-2, `pytorch_model.bin` support, weight
quantization, hardware self-tuning beyond CPU/RAM (SIMD, GPU, container/cloud
resource limits), and (deliberately last) a standard OpenAI-compatible HTTP
API server.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
