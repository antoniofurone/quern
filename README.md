<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg">
    <img alt="quern" src="assets/logo-light.svg" width="360">
  </picture>
</p>

A pure inference engine for LLMs in `model.safetensors` format. No training: it
loads already-trained weights and generates text, from anywhere the weights
come from (Hugging Face, a private registry, your own fine-tune) as long as
they match a supported architecture and file format.

`quern` started small — a readable, CPU-only engine, no ML framework, no
GPU, built to run on ordinary hardware. That's still true for the sizes it
supports today (GPT-2, Gemma 1, Qwen2/Qwen2.5, Llama 3.2, Qwen3's dense
sizes — see [issue #2](https://github.com/antoniofurone/quern/issues/2)
for more architectures), and it's still the right way to develop against
and to actually learn how inference works end to end.

The target now is bigger: an **internally-hosted alternative to vLLM, TGI
or llama.cpp built with CUDA** — real GPU acceleration, Mixture-of-Experts
models ([issue #65](https://github.com/antoniofurone/quern/issues/65)),
continuous batching
([issue #64](https://github.com/antoniofurone/quern/issues/64)), prefix
caching ([issue #21](https://github.com/antoniofurone/quern/issues/21)) —
for hardware a company already controls, never as a public-facing API. See
"Goals and non-goals" below.

The name comes from the hand quern: a simple mechanism that still grinds the grain
all the way through.

## Design philosophy: depth over breadth

Frameworks like [candle](https://github.com/huggingface/candle),
[burn](https://github.com/tracel-ai/burn) or
[mistral.rs](https://github.com/EricLBuehler/mistral.rs) run many
architectures on many backends through one shared, generic `Tensor`
abstraction — the right design for a reusable library, but understanding
one specific model on one specific backend means tracing through that
abstraction's dispatch first. Production serving engines (vLLM, TGI,
llama.cpp) solve a different problem — many requests, fast — by optimizing
the whole system, which buries any one model's forward pass under a
scheduler, a batching engine, kernel dispatch.

`quern` takes the opposite trade on both fronts: each architecture gets its
own direct forward pass (`arch/model.rs` for GPT-2, `arch/gemma.rs` for Gemma, ...),
plain `Vec<f32>` with explicit shapes, no generic tensor type, no trait
dispatch. Each forward pass reads top to bottom as the literal sequence of
operations on its real weights. This isn't just aesthetics: it's why the
CPU-thread dispatch bug (rayon re-entered once per row instead of once per
call) was easy to find and fix — `matmul` is ~30 literal lines, not a
generic tensor-ops layer to unwind first. The cost is real — no
out-of-the-box support for new architectures, no reuse as a library
dependency, no inherited GGUF/quantization ecosystem — and it's the trade
`quern` keeps making even while chasing GPU offload, MoE and batching:
those get built the same way, one readable piece at a time, not by
dropping someone else's opaque engine underneath.

## Goals and non-goals

Internal use only, never a public-facing API. The target deployment is
hardware a company already controls — a workstation, on-prem servers, or
its own cloud landing zone — so no multi-tenant auth, rate limiting, or
public-internet hardening is planned: that isn't the problem this project
solves.

Within that boundary: become a real alternative to
[vLLM](https://github.com/vllm-project/vllm),
[TGI](https://github.com/huggingface/text-generation-inference) or
[llama.cpp](https://github.com/ggml-org/llama.cpp) built with CUDA, able
to host modern models — Mixture-of-Experts included — on capable hardware.
For two audiences equally: teams who need to actually run those models
internally, and anyone who wants to read a serious inference engine end to
end instead of treating one as a black box.

The concrete steps: a real GPU offload path, not just hardware *detection*
([issue #61](https://github.com/antoniofurone/quern/issues/61)), MoE
support starting from Qwen3's own MoE variants
([issue #65](https://github.com/antoniofurone/quern/issues/65)), true
continuous/dynamic batching
([issue #64](https://github.com/antoniofurone/quern/issues/64)), and
prefix/prompt caching across requests
([issue #21](https://github.com/antoniofurone/quern/issues/21)). None of
it is testable on the small machine `quern` is developed on day to day —
day-to-day work (small models, 0.5B–1B, unit tests, `--chat` smoke tests)
stays local; qualifying anything bigger moves to rented or company cloud
hardware, run unattended via a scripted test battery
([issue #66](https://github.com/antoniofurone/quern/issues/66)) rather
than the one-off manual runs used so far, so billed time goes to the model
actually running, not to deciding the next command.

## Project structure

```
Cargo.toml
src/
  main.rs         entry point: dispatches to cli::models::run ("models" subcommand),
                   serve::server::run ("serve") or generate::run
  json.rs         minimal JSON parser (config.json, vocab.json, safetensors header)
  ops.rs          numeric operations: matmul, layernorm, softmax, gelu, rmsnorm, RoPE
                   (+ llama3 frequency rescaling), causal_gqa_attention, silu
  gpu.rs          optional `gpu` feature (issue #61): cudarc/cuBLAS matmul,
                   wired into qwen2/llama/qwen3's forward passes behind --gpu
                   (issues #77/#85)
  rng.rs          pseudo-random generator (xorshift64*) for sampling
  generate.rs     CLI: arg parsing, autoregressive loop, sampling, LoadedModel dispatch
  arch/           model-architecture forward passes, one file per family (issue #85)
    model.rs        Gpt2Model struct: weight loading and inference forward pass
    gemma.rs        GemmaModel struct: weight loading and inference forward pass
    qwen2.rs        Qwen2Model struct: weight loading and inference forward pass
    llama.rs        LlamaModel struct: weight loading and inference forward pass
    qwen3.rs        Qwen3Model struct: weight loading and inference forward pass (dense + MoE)
  weights/        tensor loading and the RAM/BF16 decode caching layer
    safetensors.rs  reader for model.safetensors, single-file or sharded, F32/BF16
    cache.rs        BoundedCache: generic budget-bounded, LRU-evicting cache
                     (issue #96) -- used by gpu.rs's weight-upload cache and the
                     host-RAM decoded-weight cache
  serve/          HTTP server and chat-template rendering
    server.rs       CLI: `quern serve`, minimal OpenAI-compatible HTTP server (issue #6)
    chat.rs         chat-template rendering for --chat/serve (issue #54), real Jinja2
                     via minijinja, not reimplemented by hand per family
  text/           tokenizers
    bpe.rs          byte-level BPE tokenizer shared by GPT-2, Qwen2 (vocab.json +
                     merges.txt) and Llama 3 (same scheme, embedded in tokenizer.json),
                     each with its own pre-tokenizer regex
    sp_bpe.rs       Gemma's SentencePiece-style BPE tokenizer (tokenizer.json, byte-fallback)
  cli/            non-generation CLI subcommands
    models.rs       `quern models list|rm`, local model folder management
scripts/
  fetch_hf_model.py   downloads config/tokenizer/weights from a (possibly gated,
                       possibly sharded) Hugging Face repo into a folder
  bench.py            repeatable prefill/decode throughput benchmark (see
                       Benchmarking below)
  qualify.py          scripted correctness/behavior battery against `quern serve`
                       (see Qualification below)
```

Modules are split by responsibility, grouped into directories once there was more
than one file per concern: `json.rs`/`weights/safetensors.rs` only know how to read
bytes and know nothing about the model; `text/bpe.rs`/`text/sp_bpe.rs` only know how
to convert text<->id for their own family; `arch/model.rs`/`arch/gemma.rs`/
`arch/qwen2.rs`/`arch/llama.rs`/`arch/qwen3.rs` only know how to run their forward
pass; `generate.rs` orchestrates everything for the CLI, dispatching to whichever
family a given `config.json` declares. A piece of math genuinely identical across
families (e.g. `ops::causal_gqa_attention`, shared by Gemma, Qwen2 and Llama 3) lives
once in `ops.rs` rather than being copied into each model's own file. `main.rs`,
`generate.rs`, `gpu.rs`, `ops.rs`, `hw.rs`, `rng.rs` and `json.rs` stay at the `src/`
root: either the entry point, or genuinely cross-cutting leaf code every group above
depends on.

## Supported model families

Each model family `quern` can run has its own doc page under `docs/models/`,
with its full forward-pass diagram, config parameters, and weight/tokenizer
format:

- [GPT-2](docs/models/gpt2.md) (`gpt2`, `distilgpt2`, `gpt2-medium`, ...) — the
  first supported family. **No `--gpu` support** and none planned: this
  family tops out around 1.5B params (`gpt2-xl`), with no realistic
  production use at any size it ships, so GPU dispatch isn't worth wiring
  in (see issue #85).
- [Gemma](docs/models/gemma.md) (1st generation, e.g. `google/gemma-2b`) —
  the first non-GPT-2 architecture: RoPE, RMSNorm, grouped/multi-query
  attention, GeGLU. Gemma 2, 3, 3n and 4 use different config shapes and are rejected
  with an explicit error rather than silently mishandled. **No `--gpu`
  support yet**: deferred (issue #85) to whenever a newer Gemma
  generation lands as its own model here, rather than wiring it into a
  1st-generation architecture Google itself has moved past.
- [Qwen2/Qwen2.5](docs/models/qwen2.md) (e.g. `Qwen/Qwen2.5-0.5B`, ungated) —
  closest to Gemma's architecture (RoPE, GQA reuse the same code), but plain
  RMSNorm, SwiGLU, and q/k/v projection biases that Gemma 1 doesn't have.
  **`--gpu` supported** (issue #85): scales to 72B and is actively deployed
  in production today, unlike GPT-2/Gemma 1 above.
- [Llama 3.2](docs/models/llama.md) (e.g. `meta-llama/Llama-3.2-1B`,
  **gated**) — closest to Qwen2's architecture (RoPE, GQA, RMSNorm, SwiGLU
  all reuse the same code), but no bias anywhere (like Gemma 1) and a RoPE
  frequency rescaling (`ops::RopeScaling`) none of the other three families
  need, letting it run at a much longer context than it was pretrained on.
  **`--gpu` supported** (issue #85): the same reasoning as Qwen2/2.5 above
  — Llama 3's wider family scales to 70B+ and is probably the single most
  deployed open-weight LLM family today.
- [Qwen3](docs/models/qwen3.md) (e.g. `Qwen/Qwen3-0.6B`, ungated) —
  closest to Qwen2's architecture; the one real addition is QK-Norm (a
  per-head RMSNorm on Q and K before RoPE), plus no attention bias and an
  output head that may be a separate `lm_head.weight` tensor even on a
  "tied" checkpoint. A reasoning model (chain-of-thought via RL
  post-training): an architecture-level detail only in how the config is
  read, not in the forward pass itself. Also covers Qwen3's MoE variants
  (`Qwen3-30B-A3B`/`Qwen3-235B-A22B`, [issue
  #65](https://github.com/antoniofurone/quern/issues/65)) — same file,
  same attention code; only the FFN block differs per layer (a per-token
  router picks a top-k subset of expert MLPs instead of running one dense
  one, see `src/arch/qwen3.rs`'s own doc comment). Correctness of the routing
  math (`ops::moe_topk`) is unit-tested locally; neither MoE checkpoint
  fits this project's own dev machine (30B+ total params), so the
  forward pass itself was qualified on rented hardware instead (see
  [Qualification](#qualification)) — **confirmed working** against real
  `Qwen3-30B-A3B` weight data, including a same-pod CPU-vs-`--gpu`
  comparison; see `docs/benchmarks/qwen3-moe-qualification.md` for the
  full results (and the real, still-slow throughput numbers). **`--gpu`
  supported** (issue #77), both dense and MoE paths — the first family
  this was wired into.

`--gpu` support is per model family, not global (see
[Build](#build) below for the `--features gpu` build flag it also
needs): wired into `arch/qwen2.rs`, `arch/llama.rs` and `arch/qwen3.rs`
(dense + MoE) as of issue #85, specifically because all three still scale
to a production-realistic size and are actively used/maintained upstream
— not into `arch/model.rs` (GPT-2) or `arch/gemma.rs` (Gemma 1), for the
reasons given next to each above.

See [issue #2](https://github.com/antoniofurone/quern/issues/2) for
extending the forward pass to further architectures.

## Build

```bash
cargo build --release
```

The binary is created at `target/release/quern` — run it as
`./target/release/quern ...`, or `cargo install --path .` to put a plain
`quern` on your `PATH` (typically `~/.cargo/bin`, already there if Rust
was installed via `rustup`). Concrete, directly copy-pasteable example
commands below (the ones with a `$` prompt or a real model path) spell
out `./target/release/quern` so they work whether or not you've
installed it; abstract usage lines (e.g. `quern --model-dir DIR [...]`)
use the bare `quern` form since they're a signature to read, not a
command to run as-is — substitute `./target/release/quern` or your
installed `quern` for those too.

Builds and runs on Windows too (plain `cargo build --release`, needs the
MSVC linker — Rust's own `rustup` installer offers to install it;
binary at `target\release\quern.exe`): CI (`.github/workflows/ci.yml`)
builds and runs the default test suite on `windows-latest` on every PR.
The `--features gpu` build below is Linux/CUDA-only and untested on
Windows — plain CPU inference against a local model is the supported
Windows path (see `examples/agents/README.md`'s "Windows" section for
running the Python agent examples against it).

GPU offload (`--gpu`, see [Generating text](#generating-text) below) is
an opt-in **build-time** feature, not just a runtime flag — the default
build above does not include it:

```bash
cargo build --release --features gpu
```

This links `cudarc`'s CUDA/cuBLAS bindings (loaded at *runtime* via
`dlopen`, so no CUDA toolkit needs to be installed just to build — see
`Cargo.toml`'s `[features]` section) and is required for `--gpu`/
`--max-vram-pct` to have any effect on `arch/qwen2.rs`, `arch/llama.rs`
and `arch/qwen3.rs` (dense and MoE) — GPT-2 and Gemma 1 don't read either
flag (see their own sections under
[Supported model families](#supported-model-families) for why). Passing
`--gpu` to a binary built *without* this feature, or running it where no
real CUDA device is available, logs a warning and falls back to the CPU
path rather than failing — see issues #61/#77/#85 and
`docs/benchmarks/gpu-offload-cuda.md` for how that's confirmed on real
hardware.

## Testing

```bash
cargo test --release
```

Most tests are pure unit tests (parsing, numeric ops, the RNG, all four
pre-tokenizers, safetensors loading across the eager/memory-mapped/sharded/BF16
paths) and need nothing beyond the repo itself. A few tests exercise real
model weights — each tokenizer against known token ids, and each family's
KV cache by checking that running the forward pass token-by-token gives the
same logits as a single pass over the whole sequence:

- GPT-2's three such tests need `models/distilgpt2` (see below).
- Qwen2's two such tests need `models/Qwen2.5-0.5B`, ungated, same as
  `distilgpt2` — no token required, just a download.
- Qwen3's three such tests need `models/Qwen3-0.6B`, ungated, same as
  `Qwen2.5-0.5B` (dense checkpoint only — see
  [Supported model families](#supported-model-families) for why the MoE
  variants aren't covered by a real-weights test here).
- Gemma's and Llama 3.2's tests need `models/gemma-2b`/`models/Llama-3.2-1B`,
  which are gated (require an HF account that has accepted the license, and
  a token — see [Downloading a model](#downloading-a-model)).

Every one of these (GPT-2/Qwen2 included, since issue #158) skips itself
with a message rather than failing if its model folder isn't present —
CI (`.github/workflows/ci.yml`) doesn't download any of them, so this is
what keeps `cargo test` green there without a network dependency.

The seven `#[ignore]`d tests above (one `incremental_forward_matches_single_pass_forward`
each for `arch/model.rs`/`arch/gemma.rs`/`arch/qwen2.rs`/`arch/llama.rs`, plus
`arch/qwen3.rs`'s three: the same test, `batched_forward_matches_sequential_forward_per_item`
and `moe_single_token_matches_grouped_dispatch_at_batch_size_one`) are skipped
by `cargo test` alone, which finishes in seconds rather than minutes since
every other test is a cheap pure-unit one. Each loads a full real model and
runs at least two forward passes, which `cargo test`'s default parallelism
runs concurrently with everything else, several heavy loads competing for
RAM at once (seen directly, running `cargo test` for the MoE work in #65:
~7GB peak RSS with all five families-worth in parallel, back when there were
five of these tests, one per family). Running them serially instead doesn't
make them faster — same total CPU-bound work either way, confirmed: 1103s in
parallel vs. 1107s serial on this project's own dev machine at the time — but
it caps peak RAM to roughly one model's worth instead of five's, which
matters more on a constrained machine than wall-clock time does. Run them
explicitly, before a PR that touches a forward pass:

```bash
cargo test -- --ignored --test-threads=1
```

`arch/qwen3.rs`'s three tests used to each call its `load_real_model()` test
helper independently — three separate disk loads of `Qwen3-0.6B` in one
`cargo test` run. Issue #85 made that helper cache the load in a
`static OnceLock` instead, so every test after the first just borrows the
same loaded model: measured directly on this project's current dev machine,
the full `--ignored --test-threads=1` run (all seven tests) went from ~51s to
~43s.

When a change only touches one family's forward pass, running all seven is
wasted time: filter by the module path `cargo test` prints for each
(`arch::qwen2::tests::...` etc.) to run just that family's real-weights
test(s), e.g. after a `qwen2.rs`/`llama.rs` change:

```bash
cargo test --release -- --ignored --test-threads=1 arch::qwen2
cargo test --release -- --ignored --test-threads=1 arch::llama
```

## Benchmarking

```bash
python3 scripts/bench.py
```

Measures prefill and decode throughput (tokens/sec) across every model
under `models/`, at a few thread counts, with and without `--quantize` —
the same measurements behind the numbers quoted elsewhere in this README
(the thread-count tuning in the `--threads` section, the SIMD speedup in
the `--quantize` section), now repeatable by anyone instead of one-off
`time ...` runs in a shell
([issue #42](https://github.com/antoniofurone/quern/issues/42)). Adds no
new instrumentation: it runs the already-built binary with
`QUERN_LOG_FORMAT=json` (see [Logging](#logging)) and reads the
`prefill_tokens_per_sec`/`decode_tokens_per_sec` fields straight out of
the existing `"generation complete"` log line, deterministically
(`--temp 0`, a fixed seed and prompt), so results are comparable run to
run and commit to commit. Narrow it down with `--models NAME [NAME...]`,
`--threads N [N...]` or `--quantize on|off`; `--csv PATH` appends a row
per result for tracking over time. Run `python3 scripts/bench.py --help`
for the full list of options.

## Qualification

```bash
python3 scripts/qualify.py --model-dir models/Qwen3-0.6B
```

Distinct from benchmarking above: this measures *behavior*, not
throughput ([issue #66](https://github.com/antoniofurone/quern/issues/66)).
Starts its own `quern serve` against `--model-dir`, then sends it the same
five prompts used by hand, repeatedly, to compare model behavior across
`docs/models/` (JSON extraction, PII substitution, a multi-item JSON
array, a logic riddle, a multi-type PII listing), plus a full tool-call
round trip (the model calls a stub `get_weather` tool, the result is fed
back, a second request asks it to continue — issue #60's multi-turn
support). Every raw response is saved to a JSON report file, not graded
pass/fail: these are open-ended generations a human still has to read,
the same way every manual model comparison in this project has been read
so far. Exists so that qualifying a model on rented or company cloud
hardware (issue #61's GPU work, issue #65's MoE models) is one command
producing one file to read afterward, not a string of one-off manual
`curl`/CLI calls that waste billed time deciding what to run next. Each
request has its own timeout (`--timeout`, default 180s) so one stuck
generation can't strand the server running forever; the server this
script starts is always stopped again on exit, success or failure. Pass
`--no-think` to send `enable_thinking: false` on every request (Qwen3-style
reasoning models only); `--quantize`/`--threads` are forwarded to
`quern serve` unchanged. Run `python3 scripts/qualify.py --help` for the
full list of options.

Provisioning and tearing down that rented hardware itself is scripted
too, not done by hand against a cloud console under time pressure:
**`cloud/runpod/` is the default platform for this**. It's the default
because it's the one that actually worked: AWS and GCP were both tried
first and both blocked on the same cause, a new/low-usage account's GPU
quota defaulting to `0` (AWS: manual review with no fixed turnaround;
GCP: denied outright, same underlying wall surfacing differently).
`cloud/aws/` and `cloud/gcp/` are kept, not deleted — ready for whenever
a reason to use a hyperscaler specifically comes up (a GPU model RunPod
doesn't offer, a company landing zone requirement, etc.) — but RunPod is
where to start unless something concrete calls for one of the other two.

Each qualification run is a single script, invoked manually (provision →
run → download result → always tear down, whether it passed or not), not
left running unattended:

```bash
cloud/runpod/run_gpu_qualification.sh             # issue #61: bare cuBLAS kernel correctness
cloud/runpod/run_forward_pass_qualification.sh    # issue #77: Qwen3-0.6B, CPU vs --gpu + qualify.py
cloud/runpod/run_qwen3_moe_qualification.sh       # issue #65: Qwen3-30B-A3B MoE forward pass
```

See `cloud/runpod/README.md`'s own "Usage" section for the full current
list (several more MoE-specific variants exist for the GPU
weight-cache/batched-GEMM work under `docs/benchmarks/`) and for cost
and safety notes — every script accepts an optional branch/commit
argument (defaults to the current one) and tears its pod down on exit
either way. Results land in `docs/benchmarks/raw/`, written up in
`docs/benchmarks/*.md`.

## Downloading a model

`quern` itself doesn't care where a model directory comes from — it only needs
a `config.json` plus a tokenizer and weight files matching a supported
architecture (see [Supported model families](#supported-model-families) for
exactly which files each family needs). A helper script is included for the
common case of pulling one from Hugging Face:

```bash
python3 scripts/fetch_hf_model.py --repo distilgpt2 --out models/distilgpt2
python3 scripts/fetch_hf_model.py --repo google/gemma-2b --out models/gemma-2b
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen2.5-0.5B --out models/Qwen2.5-0.5B
python3 scripts/fetch_hf_model.py --repo meta-llama/Llama-3.2-1B --out models/Llama-3.2-1B
python3 scripts/fetch_hf_model.py --repo Qwen/Qwen3-0.6B --out models/Qwen3-0.6B
```

It fetches whichever of `config.json`, `vocab.json`, `merges.txt`,
`tokenizer.json`, `tokenizer_config.json`, `model.safetensors` and
`model.safetensors.index.json` actually exist in the repo (a 404 for one
that doesn't apply to that family is not an error), and — if an index file
is present — every shard it lists, using only `urllib` (no Python
dependency to install). The `models/` folder is not tracked in git (see
`.gitignore`). `tokenizer_config.json` is present on instruct/chat-tuned
repos (it carries the `chat_template` `--chat` needs, see
[Generating text](#generating-text)) and absent on base ones, e.g.
`meta-llama/Llama-3.2-1B` — a 404 for it there is expected, not a sign
something went wrong; download the `-Instruct` repo instead if you need
`--chat` with that family.

**Gated repos** (Gemma's and Llama 3.2's included) require accepting the
license on the model's Hugging Face page while logged in, then a read-only
access token
([huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)).
Save it to `~/.cache/huggingface/token` (the script's default, also the path
the official `huggingface-cli login` uses) or export it as `HF_TOKEN` —
**never** pass it with `--token` on the command line, since that would leak
into shell history and `ps` output.

Repos tested: `distilgpt2` (82M parameters, 6 layers), `gpt2` (124M, 12
layers), `google/gemma-2b` (2.5B, 18 layers, gated, ~5GB of sharded BF16
weights), `Qwen/Qwen2.5-0.5B` (0.5B, 24 layers, ungated, ~1GB BF16),
`meta-llama/Llama-3.2-1B` (1B, 16 layers, gated, ~2.3GB BF16),
`Qwen/Qwen3-0.6B` (0.6B, 28 layers, ungated, ~1.4GB BF16). Any
Hugging Face repo matching a supported architecture should
work the same way, since dimensions are read from `config.json` at
runtime — and so should any other source of weights in that same format,
HF or not.

## Managing downloaded models

There's no separate registry file to keep in sync — a downloaded model is
just a folder under `models/`, so `quern models` reads the filesystem (and
each model's `config.json`) fresh every time:

```bash
quern models list [--models-dir DIR]
quern models rm NAME [--models-dir DIR] [--yes]
```

```
$ ./target/release/quern models list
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
quern --model-dir DIR [--seed N] [--temp X] [--max N] [--max-ram-pct N] [--quantize]
      [--gpu] [--max-vram-pct N] [--threads N] [--top-k N] [--top-p X] [--frequency-penalty X]
      [--presence-penalty X]
      [--chat [--system TEXT] [--no-think] [--tools FILE]] "prompt"
```

- `--model-dir DIR`: folder with `config.json`, a tokenizer and weight files
  for a supported family — see
  [Supported model families](#supported-model-families) (required).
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
  bigger than what a container is really allowed to use. Also governs a
  second decision, not its own flag: Gemma/Qwen2/Llama 3.2 checkpoints
  ship as BF16, whose two-byte elements can never be viewed in place as
  `f32` the way F32 can — every access would otherwise re-decode the
  *entire* tensor from scratch, every forward pass, every generated
  token. If the decoded size fits `--max-ram-pct`'s budget, every BF16
  tensor is decoded to `f32` **once**, at load, and cached for the rest
  of the run instead
  ([issue #43](https://github.com/antoniofurone/quern/issues/43)) —
  logged at startup as `"BF16 weights decoded once and cached as f32"`.
  Measured on real checkpoints (`--threads 1`, to isolate it from thread
  scheduling): decode throughput improved ~3x on `Qwen2.5-0.5B` and ~4.4x
  on `Llama-3.2-1B`. If it doesn't fit the budget, weights stay decoded
  lazily on every access, same as before this existed — exactly the
  `--max-ram-pct` trade-off `SafeTensors::load`'s own eager-vs-mmap choice
  already makes for F32, just one level up. Skipped entirely under
  `--quantize` (see below): that flag already asks explicitly to minimize
  RAM, which caching back to full `f32` size would quietly undo.
- `--quantize`: converts every weight matrix (attention/MLP projections,
  embeddings — rank ≥ 2 tensors, the ones that actually dominate a model's
  parameter count) to symmetric per-row int8 right after loading, freeing
  the original F32/BF16 backing (see `safetensors::ModelWeights::quantize`,
  [issue #4](https://github.com/antoniofurone/quern/issues/4)). Default off.
  Small vectors (biases, LayerNorm/RMSNorm gains — rank < 2) are always left
  at full precision regardless of this flag: they're a negligible fraction
  of total parameters, and quantizing them risks visible accuracy loss for
  essentially no RAM saved. Cuts weight RAM to about a quarter of F32 (half
  of BF16) — logged at startup as `before_mb`/`after_mb` — but doesn't speed
  up matmul itself: each quantized tensor is dequantized back to `f32` on
  every access, every forward pass (unlike the BF16 caching described
  below, deliberately *not* applied here — `--quantize` is an explicit
  request to minimize RAM, which caching every tensor back to full `f32`
  size would quietly undo), not multiplied in int8 directly.
  [Issue #121](https://github.com/antoniofurone/quern/issues/121)
  SIMD-vectorized the dequantize-to-`f32` conversion itself (AVX2/NEON,
  exact output match with the scalar fallback), but a real-hardware,
  controlled before/after measurement found **no measurable decode
  speedup** from it: the dominant cost on this path isn't the
  per-element arithmetic, it's re-decoding the *whole* tensor from
  scratch every single token (unavoidable given the no-caching design
  above) — a constant-factor speedup on arithmetic can't close a gap
  that's structurally "redo full work every token." True int8×int8
  GEMM (skip the `f32` conversion and its cost entirely) remains
  unimplemented, a much larger undertaking tracked separately in
  [issue #11](https://github.com/antoniofurone/quern/issues/11).
  Accuracy
  impact in practice (checked against the same prompt without `--quantize`):
  negligible with sampling (`--temp` > `0`) or on a model with more layers to
  average errors out over (`Qwen2.5-0.5B`'s greedy output is byte-for-byte
  identical for the first 20-odd tokens, one word apart further in); more
  visible with greedy decoding (`--temp 0`) on a small model like
  `distilgpt2`, where a single flipped argmax from quantization noise can
  tip it into the same kind of degenerate repetition loop greedy decoding
  is already prone to even unquantized — `--frequency-penalty`/
  `--presence-penalty` are the fix either way. Note this is still a RAM
  optimization, not a speed one: see the SIMD note below for why matmul
  itself isn't any faster with `--quantize` on.
- `--threads N`: threads used to parallelize `ops::matmul` (see `hw.rs`). Default
  `0` (auto: `min(detected cores, 4)` — measured on `distilgpt2`, throughput
  peaks around 2-4 threads and then *drops* with more, once per-call dispatch
  overhead outweighs the actual work; bigger models may benefit from a higher
  value, worth trying explicitly). Independently of thread count, `matmul`'s
  innermost loop (`ops::dot`/`ops::axpy`) dispatches to an AVX2+FMA kernel on
  `x86_64` (checked at runtime via `is_x86_feature_detected!`, falling back
  to a plain scalar loop on an older CPU) or a NEON kernel on `aarch64`
  (always present on that architecture, no runtime check needed) — logged at
  startup as `simd=avx2+fma|neon|scalar`
  ([issue #11](https://github.com/antoniofurone/quern/issues/11)). Measured
  on real checkpoints with `--threads 1` to isolate the effect from thread
  scheduling: ~1.3x on `distilgpt2` prefill, ~2.8x on the larger
  `Qwen2.5-0.5B`'s prefill (bigger matmuls, so a larger share of the runtime
  is the part SIMD actually speeds up). This is a `f32` kernel only — it
  speeds up every model regardless of `--quantize`, but doesn't by itself
  make quantized weights multiply any faster (that would need a genuine
  int8×int8 kernel, not attempted here). A GPU, if present, is detected and
  logged (`none detected`, or one of three `nvidia (...)` messages
  distinguishing "no `gpu` feature compiled in," "compiled in but device
  init failed" and "compiled in, device available" — see `hw::gpu_summary`)
  but never used unless asked for explicitly: the optional `gpu` Cargo
  feature ([issue #61](https://github.com/antoniofurone/quern/issues/61))
  adds a `cudarc`/cuBLAS matmul (`src/gpu.rs`), buildable and unit-tested
  without any CUDA toolkit or driver installed (`cudarc`'s
  `dynamic-loading` linking mode).
- `--gpu`: routes every `matmul_wt` call through that cuBLAS kernel
  instead of the CPU path — **Qwen3 only so far**
  ([issue #77](https://github.com/antoniofurone/quern/issues/77); the
  other families still call `ops::matmul`/`matmul_wt` directly). Default
  off, and not automatic even when a GPU is detected: the per-call
  host↔device transfer cost is a real tradeoff, not a guaranteed win.
  Measured on a real RTX 4090 (`Qwen3-0.6B`, see
  `docs/benchmarks/gpu-wired-forward-pass.md`): output is
  byte-identical to the CPU path (correctness confirmed, not just
  type-checked), but throughput is mixed — prefill ~1.4x *faster*
  (37.97 → 52.28 tok/s, one batched matmul over the whole prompt
  amortizes the transfer cost), decode ~1.7x *slower* (11.21 → 6.47
  tok/s, one tiny matmul per generated token pays that fixed cost over
  and over for very little real work). Likely to look different on a
  bigger model, where each matmul does more work relative to that fixed
  cost — not yet measured. Requires a binary built with `cargo build
  --features gpu`; without that feature, or without a real CUDA device,
  `--gpu` logs a warning and falls back to the CPU rather than failing
  — see `gpu::Matmul::new`. Each distinct weight tensor's device upload is
  cached by name rather than repeated on every call
  ([issue #84](https://github.com/antoniofurone/quern/issues/84)), bounded
  by `--max-vram-pct` so the cache can't silently exhaust the device's VRAM
  (issue #96 — see that flag's own entry below).
- `--max-vram-pct N`: percentage (1-100) of the GPU's *free* VRAM, measured
  once at startup via `cudarc`'s `mem_get_info`, that `--gpu`'s weight-upload
  cache may use (see `cache::BoundedCache`,
  [issue #96](https://github.com/antoniofurone/quern/issues/96)). Above that
  budget, the least-recently-used cached tensor is evicted to make room —
  preferring one no other thread is actively mid-call on under
  `--continuous-batching`/`--max-concurrent`, though that preference narrows
  rather than eliminates a real bookkeeping gap between this budget and the
  VRAM genuinely still resident at a given instant (see `weights/cache.rs`'s own doc
  comment). Default `80` — deliberately higher than `--max-ram-pct`'s `50`,
  since a GPU's VRAM isn't normally shared with an entire host OS the way
  RAM is; the remaining headroom is for the per-call activation buffers
  that are never cached. No effect without `--gpu`. Motivated by a real
  measurement, not a hypothetical: an earlier, unbounded version of this
  cache saturated an RTX 4090's 24GB VRAM in roughly 9 seconds against
  `Qwen3-30B-A3B`'s MoE experts (see
  `docs/benchmarks/gpu-weight-cache.md`) — handled gracefully even then
  (the existing per-call GPU→CPU fallback caught every resulting
  `CUDA_ERROR_OUT_OF_MEMORY`), but at a real throughput cost from the point
  of saturation on.
- `--top-k N`: restricts sampling to the `N` highest-probability tokens.
  Default `0` (disabled). Has no effect with `--temp 0` (greedy already
  picks the single best token, which is always inside any top-k).
- `--top-p X`: nucleus sampling — restricts sampling to the smallest set of
  tokens whose cumulative probability reaches `X`. Default `1.0` (disabled).
  Also has no effect with `--temp 0`. Combinable with `--top-k`: whichever
  of the two ends up stricter (keeps fewer tokens) wins. With `--top-k`
  set, finding the kept tokens only needs to partition them to the front
  (`select_nth_unstable_by`, O(n)) and sort that small prefix, instead of
  sorting the entire vocabulary just to keep a handful of tokens —
  measured 5-8x faster for `--top-k 40` across GPT-2/Qwen2/Gemma's vocab
  sizes ([issue #44](https://github.com/antoniofurone/quern/issues/44)).
  Pure `--top-p` (no `--top-k`) still sorts everything: in the worst case
  any number of tokens could be needed to reach the cumulative threshold,
  so there's no such bound to exploit there.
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
- `--chat`: applies the repo's real chat template (read from
  `tokenizer_config.json`'s `chat_template`, a Jinja2 template string
  executed with an actual Jinja engine -- `minijinja` plus
  `minijinja-contrib`'s `pycompat` for the Python string methods these
  templates lean on -- not reimplemented by hand per family; see `serve/chat.rs`,
  [issue #54](https://github.com/antoniofurone/quern/issues/54)) instead of
  treating `"prompt"` as raw-text completion: `"prompt"` becomes the user
  turn. Fails with a clear error if the repo doesn't publish a
  `chat_template` at all (e.g. a base, non-instruct checkpoint like
  `Llama-3.2-1B` -- confirmed absent from its real `tokenizer_config.json`;
  use the `-Instruct` repo instead). Stops generation on the template's own
  `eos_token` (e.g. `<|im_end|>`, `<|eot_id|>`) resolved to a token id, which
  isn't always the same id as `config.json`'s `eos_token_id`. Measured
  directly: without `--chat`, neither `Qwen3-0.6B` nor `Llama-3.2-1B` ever
  stops before `--max` on a prompt like "replace the email address with
  [EMAIL]" -- the model keeps producing filler once the real answer is
  already on the page, because raw completion never puts it in the
  distribution where it learned to emit its turn-end token. With `--chat`,
  `Llama-3.2-1B-Instruct` answers correctly and stops after 10 tokens; with
  `--chat --no-think` (see below), so does `Qwen3-0.6B`, after 9.
- `--system TEXT`: a system turn, rendered ahead of the user turn. Only
  valid with `--chat`.
- `--no-think`: for reasoning models whose chat template checks it (Qwen3's
  does, confirmed from its real `chat_template`: `enable_thinking is
  defined and enable_thinking is false`), skips the `<think>...</think>`
  reasoning block and goes straight to a final answer -- the same thing the
  real `enable_thinking=False` keyword argument does in `transformers`'
  `apply_chat_template`. Only valid with `--chat`; no effect on a template
  that never checks `enable_thinking` (Llama 3's doesn't). Trades some
  accuracy for a much shorter, bounded response: useful when `--max` is
  tight, since an unbounded reasoning trace can otherwise consume the whole
  budget before ever reaching an answer (measured: `Qwen3-0.6B` without
  `--no-think` can still be mid-`<think>` at 400 generated tokens on a
  prompt this short).
- `--tools FILE`: a JSON array of tool definitions (`name`/`description`/
  `parameters`, the JSON-Schema-ish shape both families' real templates
  expect), injected as the `tools` template variable
  ([issue #56](https://github.com/antoniofurone/quern/issues/56)) -- the
  tool-calling branches already present (and otherwise dormant) in
  Qwen2/Qwen3's and Llama 3's real `chat_template`s activate on their own,
  same reasoning as `--chat` itself: nothing family-specific to write for
  *rendering* with tools in scope. Only valid with `--chat`. If the model's
  response looks like a tool call, `quern` parses it out and logs it (as
  `tool_name`/`tool_arguments`) instead of guessing a structured response
  format for every family by hand -- confirmed two genuinely different
  real formats: ChatML (Qwen2/Qwen3) wraps it in `<tool_call>...
  </tool_call>` tags; Llama 3 prefixes a bare JSON object with the literal
  `<|python_tag|>` token (confirmed from a real generation, not documented
  in its own `chat_template` source) and, when making a tool call rather
  than a final answer, ends the turn on `<|eom_id|>` instead of its usual
  `eos_token` (`<|eot_id|>`) -- both resolved and checked so generation
  still stops cleanly either way, instead of looping/hallucinating further
  calls past the first one (confirmed this actually happens without the
  fix: the same prompt looped into two more, increasingly made-up, tool
  calls before `--max`). `quern` does not execute the tool itself, and a
  full multi-turn loop (execute it, feed the result back, continue) isn't
  implemented here -- deliberately left for the future API server
  ([issue #6](https://github.com/antoniofurone/quern/issues/6)), which is
  where conversation state across requests would actually live.

Example:

```bash
./target/release/quern --model-dir models/distilgpt2 --seed 7 --temp 0.7 --max 40 "The weather today is"
```

## HTTP API server

```bash
./target/release/quern serve --model-dir models/Qwen3-0.6B --port 8100
```

Starts a minimal OpenAI-compatible HTTP server (issue #6), so agent
frameworks and SDKs built against that API (the OpenAI SDK pointed at a
custom `base_url`, LangChain/LangGraph, Google ADK, ...) can use `quern` as
a drop-in backend without a custom integration. One model is loaded once
at startup from `--model-dir` (not per-request, not several models in one
process); `DIR` must publish a real `chat_template` (an instruct/chat
repo, not a base one — same requirement as `--chat` above), or the server
refuses to start with a clear error.

- `GET /health` — `200 {"status": "ok"}` once the model is loaded.
- `POST /v1/chat/completions` — the usual shape: `messages` (a full
  multi-turn conversation — `system`/`user`/`assistant`/`tool` turns, in
  any number and order a real chat template actually supports, issue #60
  — with one restriction inherited from every template tested: a
  `system` message is only recognized as the very first message, and at
  most once, not searched for anywhere in the list), `max_tokens`,
  `temperature`, `top_p`, `top_k` (not an OpenAI field, but
  accepted the same way `--top-k` is), `frequency_penalty`,
  `presence_penalty`, `seed`, `enable_thinking` (mirrors `--no-think`:
  only an explicit `false` disables it), and `tools` (same meaning as
  `--tools`, issue #56 — accepts either the flat shape Hugging Face's own
  chat templates expect, or the `{"type": "function", "function": {...}}`
  wrapper every real OpenAI-style client actually sends; the latter is
  unwrapped automatically, confirmed necessary by testing against a real
  agent framework — feeding the wrapped shape straight into the template
  renders fine but makes the model echo the wrapper back instead of
  calling the tool). Response: `choices[0].message` (`content`, or `null`
  content + a `tool_calls` array if a tool call was detected),
  `finish_reason` (`stop`/`length`/`tool_calls`), and
  `usage.{prompt,completion,total}_tokens`.

Deliberately minimal, matching this project's own pace (see "Known
limitations and roadmap" below). Up to `--max-concurrent` requests (default
4) run genuinely in parallel, each on its own thread, sharing the one
loaded model (issue #20) — not per-process RAM-budget-unaware concurrency
(see the `--threads` flag, orthogonal: that one bounds the rayon threads
*one* forward pass uses, this one bounds how many forward passes run at
once). `--continuous-batching` (issue #64, Qwen3 only, dense and MoE
alike) goes further: in-flight requests' decode steps landing close
together in time get merged into one batched `forward_batch` call
instead of each running its own separate forward pass — confirmed to
produce byte-identical output either way (see
`docs/benchmarks/continuous-batching.md`), but **measured slower than
plain `--max-concurrent` on CPU**, not faster, for a small dense model.
Issue #88 parallelized the first concretely-identified inefficiency
(`rmsnorm`/residual/bias adds weren't rayon-parallel the way matmul
is) and confirmed it wasn't the real cause: the gap barely moved.
Issue #90 then instrumented the actual code (`collect_ms`/`forward_ms`/
`reply_ms` per batch) instead of guessing again, and found it: a
pre-existing dispatch-heuristic mismatch in `ops.rs`'s `matmul`/
`matmul_wt` (predates #64/#88) that batching's `t == batch_size` calls
expose — when `--threads` exceeds the batch size, every matmul call
pays for `t` separate rayon dispatches instead of one, which measured
as *catastrophically* slower (`--threads 12`: 58–62s vs. 25s at
`--threads 6`, same 6-way load). Issue #92 fixed it (`matmul`/
`matmul_wt` now branch on `t > 1` instead of `t >= threads`) and
re-measured, not assumed, that it worked: `--threads 12` improved from
~60s to 36.19s, roughly 1.6–1.7x faster. But the overall conclusion
didn't flip — `--continuous-batching` is still slower than plain
`--max-concurrent` at every `--threads` value tested, just no longer
*catastrophically* so at any of them (see
`docs/benchmarks/continuous-batching.md`'s "Follow-up: issue #92" for
every number). `--continuous-batching` stays opt-in, default off, and
this README isn't recommending it. Without it, measured directly on
`Qwen3-0.6B`/`--threads 2`: 3 requests one at a time
(`--max-concurrent 1`) took ~14.2s total (~4.3–5.4s each, full CPU share);
the same 3 requests with `--max-concurrent 3` all finished within ~10.9s
wall-clock (each individually slower, ~10.7–10.9s, from sharing 2 threads
three ways) — lower latency per request isn't the win here, *total*
throughput under concurrent load is. `--prefix-cache-entries` (issue #21,
default 16, `0` disables it) reuses an earlier request's KV cache when a
new request's prompt starts with the exact same tokens — the common case
being an ordinary multi-turn chat resending its whole history each call
(issue #60), so only the newly added turns need a real forward pass. A
plain per-process, in-memory LRU, not a shared store: see `quern serve
--help` for why that's also what keeps it compatible with running `quern`
as a horizontally-scaled, stateless-per-instance service (a request
landing on an instance that hasn't seen its prefix before just misses,
never a wrong answer). No streaming response either (`generate::complete`'s per-chunk callback already supports it
internally; the HTTP layer doesn't expose it in this first version). A
real multi-turn tool-execution loop — the model calls
a tool, the caller runs it, the result is fed back as a new turn, a
second request asks the model to continue — now works end to end (issue
#60; see `examples/agents/lc/langchain_tool_loop.py`, actually run against a
live server, not just curl). One caveat found while testing it: an
open-ended agent-executor loop (letting a framework decide on its own
when to stop calling tools, rather than bounding it to one round like
that example does) can run forever against a small model that never
settles on a final answer instead of calling the tool again — that's a
model-quality limit of the specific checkpoint, not something the server
enforces or needs to guard against.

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
[issue #6](https://github.com/antoniofurone/quern/issues/6)). A separate
`model weights loaded` event, logged once at startup just before `model
loaded`, carries `load_ms` — how long reading/mapping the weight files
themselves took, distinct from any single generation's prefill/decode
time. Negligible for a small model (a couple of seconds for
`Qwen3-0.6B`) but worth knowing on its own for a large one: on
`Qwen3-30B-A3B`'s ~57GB of weights
([issue #65](https://github.com/antoniofurone/quern/issues/65)'s own
qualification), this is no longer assumed small either.

## Known limitations and roadmap

Tracked as [GitHub issues](https://github.com/antoniofurone/quern/issues) rather
than here, so they can be prioritized and closed independently. Chat
template execution (`--chat`/`--system`/`--no-think`),
tool/function-call rendering+detection (`--tools`), a minimal
OpenAI-compatible HTTP API server (`quern serve`), that server's full
multi-turn conversation support (issue #60), and concurrent request
serving (issue #20 — multiple requests now genuinely run in parallel,
each on its own thread; see "HTTP API server" above for the measured
throughput/latency tradeoff) have all landed, in that order, as the
successive prerequisites for actually using `quern` as an
agent-framework backend — `quern` itself still never executes a tool on
its own, only renders/detects one.

What's next is now driven by the "Goals and non-goals" section above
(becoming a real alternative to vLLM/TGI/llama.cpp-with-CUDA for
internal/educational use, not a public API). Two pieces of that have
landed and been qualified on real hardware, not just written: a real
GPU offload path (issue #61, closed — a `GpuMatmul` cuBLAS kernel
confirmed correct on real hardware, see
`docs/benchmarks/gpu-offload-cuda.md`; issue #77, closed — wires it
into `arch/qwen3.rs`'s forward pass behind `--gpu`, confirmed correct
end-to-end on a real RTX 4090 for both the dense and MoE paths, see
`docs/benchmarks/gpu-wired-forward-pass.md`: on `Qwen3-0.6B`, `--gpu`
decode is actually *slower* than CPU, prefill faster; on the much
larger `Qwen3-30B-A3B` MoE checkpoint it won on load, prefill *and*
decode — the bigger-model question that paragraph left open, now
answered), and MoE architecture support starting from Qwen3's own MoE
variants (issue #65 — the forward pass is qualified against real
`Qwen3-30B-A3B` weight data on rented hardware, see
`docs/benchmarks/qwen3-moe-qualification.md`: it produces a correct,
coherent completion, reproduced across three independent runs, but
real decode throughput is slow, ~0.1-0.3 tok/s; still open there: the
`qualify.py` quality battery against this checkpoint, and a real
end-to-end run of the much larger `Qwen3-235B-A22B`, which has only
had its config/tensor names checked so far). True continuous/dynamic
batching (issue #64, split off from #20's own "ideally" — merging
several sequences' forward-pass steps into one, Qwen3 only so far,
dense and MoE alike) has also landed and been measured, with a genuine,
useful negative result: it's *correct* (byte-identical output to
running each sequence unbatched, see
`docs/benchmarks/continuous-batching.md`) but currently *slower* than
plain concurrent-but-unbatched serving on CPU for a small dense model.
The first identified suspect — `ops.rs`'s elementwise kernels
(`rmsnorm`, residual/bias adds) not being parallel the way
`matmul`/`matmul_wt` already are — was fixed in issue #88, and
confirmed, by re-measuring rather than assuming, *not* to be the real
cause: the gap barely moved. Issue #90 then found the actual cause by
instrumenting the code instead of guessing again: a pre-existing
dispatch-heuristic mismatch in `matmul`/`matmul_wt` themselves, exposed
by batching's `t == batch_size` calls landing in a regime that
heuristic was never exercised against before. Issue #92 fixed it and
re-measured the fix rather than assuming it worked: the worst-case
configuration improved ~1.6–1.7x, but `--continuous-batching` is still
slower than plain `--max-concurrent` at every `--threads` value tested
— a genuine, fixed bug, not the whole explanation for why batching
doesn't pay off here yet. The GPU weight-upload cache that issue #84
added (caching each tensor's device upload by name instead of
re-uploading it every call) turned out to have its own real, measured
problem once run against a large enough model: unbounded growth
genuinely saturates an RTX 4090's 24GB VRAM in roughly 9 seconds
against `Qwen3-30B-A3B`'s MoE experts (see
`docs/benchmarks/gpu-weight-cache.md`) — handled gracefully by the
existing per-call GPU→CPU fallback, but at a real throughput cost from
that point on. Issue #96's GPU-side fix (a generic, budget-bounded,
least-recently-used-evicting `BoundedCache`, new `--max-vram-pct` flag)
has landed and been verified locally (build, unit tests, the full
real-model battery, clippy — see
`docs/benchmarks/gpu-weight-cache-lru-eviction.md`), including a real
concurrency hazard raised and addressed mid-implementation rather than
found after the fact (a cache hit under `--continuous-batching`/
`--max-concurrent` can be evicted while another thread is still using
it — memory-safe either way, but it narrows rather than eliminates a
budget-bookkeeping gap); not yet re-verified on real GPU hardware. The
same host-RAM weight cache in `weights/safetensors.rs` has an even cruder
all-or-nothing caching scheme than the GPU one did, discovered while
investigating this — split off into its own issue (#98), a
deliberately larger, separate follow-up (it touches `get_f32_view`'s
signature across all 5 model families), not yet started. Prefix/prompt
caching across requests (issue #21) has also landed: `quern serve
--prefix-cache-entries` keeps a per-process, in-memory LRU of recently
prefilled prompts, keyed by their exact tokens, so a new request whose
prompt starts with one of those only pays for a forward pass on the
tokens past that point — verified byte-identical to a cold cache on a
real model (see
`generate::tests::prefix_cache_hit_matches_a_cold_cache_generation`,
distilgpt2). The GPU offload path (#61/#77) only ever covered matmul,
leaving attention, RoPE and RMSNorm running on the CPU even under
`--gpu` — a gap closed in two separately verifiable steps. Issue #153
(closed) added a real custom CUDA kernel for causal GQA/MQA attention
plus a device-resident KV cache (so the growing cache isn't
re-uploaded wholesale every decode step), wired into `llama.rs`,
`qwen2.rs` and `qwen3.rs` (Gemma and GPT-2 stay CPU-only here too —
neither holds a `gpu::Matmul` at all); measured on real hardware
across three checkpoints: ~18.6x/~4.5x faster prefill/decode on dense
`Qwen3-0.6B`, ~11.1x/~2.0x on `Llama-3.1-8B`, ~1.75x/~1.27x on the MoE
`Qwen3-30B-A3B` (the smaller win there is expected — per-expert
routing/SwiGLU matmuls, already GPU-bound in both cases, dominate
per-token cost far more at that scale) — see
`docs/benchmarks/gpu-attention-kernel.md`. Issue #163 (closed)
followed up with RoPE and RMSNorm kernels, completing the set the
original profiling had flagged; measured ~1.23x faster prefill on
`Qwen3-0.6B`, with decode essentially flat within noise (expected:
each decode step is a tiny per-token elementwise kernel launch, where
host↔device transfer overhead competes with the compute win at this
model size) — see `docs/benchmarks/gpu-rope-rmsnorm-kernel.md`. Both
kernels still do their own independent host↔device round trip, not
fused with the attention kernel or with each other; fusing them is
left as possible future work if a bigger model's profile ever shows
it matters. What's still genuinely ahead: a scripted
correctness/behavior test battery for qualifying any of this on real
checkpoints and rented/company hardware, not just one-off manual runs, is
tracked separately (issue #66; distinct from issue #42's throughput-only
benchmark, already done) — `cloud/runpod/` is the default platform for
actually running it (see [Qualification](#qualification)), since it's
the one that didn't block on cloud GPU quota the way AWS/GCP did. Once a
benchmark run on that hardware involves a model actually generating
text, not just a bare correctness check, its write-up needs both
throughput *and* a qualitative read of the responses (`scripts/qualify.py`),
not throughput alone — the same way `docs/models/` already keeps
behavior notes; no separate issue for this, just a standing habit to
apply from here on. Also still open, independent of the above:
support for dense model families beyond GPT-2/Gemma 1/Qwen2/Llama
3.2/Qwen3 (Gemma 2, 3, 3n and 4 included — see issue #2),
`pytorch_model.bin` support, an int8×int8 matmul kernel (f32 SIMD and
int8 weight-only quantization have landed, see the `--threads`/`--quantize`
notes above), and deploying `quern` itself as a stateless, horizontally
scalable service (a container image, running behind a load balancer) —
not yet its own tracked issue, mentioned here so the gap isn't lost.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option.
