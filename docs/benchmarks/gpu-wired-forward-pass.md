# GPU-wired forward pass: correctness + throughput tradeoff (issue #77)

**Status: RUN, on real hardware, 2026-12-25 — but see the "Superseded,
2026-12-26" note at the end of "Result" before trusting the `Qwen3-0.6B`
decode number below.** Correctness: **pass** (byte-identical output,
CPU vs. `--gpu`, across the raw-completion prompt and all 6
`qualify.py` prompts). Throughput, *as measured on 2026-12-25, before
issue #84's weight cache*: `--gpu` prefill faster, `--gpu` decode
slower, on `Qwen3-0.6B`. Issue #84 changed that outcome for decode; see
below. Issue #61 already confirmed the underlying
`GpuMatmul::matmul_wt` kernel's cuBLAS math is correct in isolation
(`docs/benchmarks/gpu-offload-cuda.md`); this answers the separate,
larger question of the whole wired forward
pass.

## Question being answered

1. **Correctness end-to-end, not just the kernel in isolation.** Does
   `quern --model-dir <dir> --gpu ...` produce the *same* tokens as the
   CPU path (`--seed` fixed, greedy decode) for a real Qwen3 checkpoint?
   `Matmul::matmul_wt`'s own unit test
   (`matmul_dispatches_correctly_regardless_of_use_gpu`) only checks a
   single small random matmul in isolation — not a whole forward pass's
   worth of accumulated floating-point differences across many layers.
2. **Is the per-call host↔device transfer actually worth it?** This is
   the open question flagged in issue #77's own body, not assumed
   either way: every `matmul_wt` call here re-uploads its inputs and
   downloads its output, once per layer per token. On a small dense
   model (`Qwen3-0.6B`) the transfer overhead may well dominate and make
   `--gpu` *slower* than CPU — that's a real, useful, negative result if
   so, not a failure of the implementation.
3. **Does throughput improve on a bigger model, where it should matter
   more?** The transfer cost is roughly fixed per call while the matmul
   itself grows with model size — so the crossover point (if any) is
   itself worth measuring, not assumed from the small-model result
   alone.

## How to run this

Same platform as issues #61/#65 (`cloud/runpod/`, the default
qualification platform — see its README):

```bash
cargo build --release --features gpu
./target/release/quern --model-dir models/Qwen3-0.6B --seed 42 --temp 0 --max 64 "prompt" > cpu.out
./target/release/quern --model-dir models/Qwen3-0.6B --seed 42 --temp 0 --max 64 --gpu "prompt" > gpu.out
diff cpu.out gpu.out   # exact token-for-token match expected at --temp 0
```

Per the standing benchmark-quality convention (root README's "Known
limitations and roadmap" section): a throughput number alone isn't
enough even here, even though this is primarily a plumbing/speed
question — run `scripts/qualify.py` against both the `--gpu` and
non-`--gpu` server configurations and confirm they agree, not just that
the server stays up.

This is now scripted, not a by-hand sequence: `cloud/runpod/
run_forward_pass_qualification.sh [branch]` provisions a pod, runs
`remote/gpu_forward_pass_check.sh` (which does exactly the CPU-vs-`--gpu`
comparison above, plus both `qualify.py` runs), downloads the result log
and both JSON reports to `docs/benchmarks/raw/`, and always tears the
pod down on exit — same shape as issue #61's `run_gpu_qualification.sh`,
kept as a separate script because it answers a different, larger
question (a whole model, not one matmul in isolation) and needs a model
download + release build + two `qualify.py` runs on top.

## Result

- Date: 2026-12-25
- Pod: RTX 4090, Secure Cloud, `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`
  image, via `cloud/runpod/run_forward_pass_qualification.sh`
- Branch/commit tested: `gpu-wired-forward-pass-qualification` @
  `f86c3b21da627cc52700e729db86de9779804113` (PR #79's `--gpu` wiring,
  already merged to `main`, plus this branch's own qualification
  tooling — including a `--gpu` passthrough flag added to
  `scripts/qualify.py` itself, see that commit)
- Checkpoint tested: `Qwen3-0.6B`
- **Token-for-token match at `--temp 0` (CPU vs. `--gpu`): PASS** —
  byte-identical on the raw-completion prompt ("Explain in one sentence
  why the sky is blue.", 64 tokens greedy), and on all 6 `qualify.py`
  prompts (5 correctness prompts + the tool-call round trip) when
  diffed programmatically field-by-field. The "may legitimately diverge
  on a late token" caveat the check script itself prints turned out not
  to matter in practice here — a small model, short generations, and
  cuBLAS/CPU floating-point differences apparently never flipped an
  argmax on this run. Worth re-checking on a bigger model/longer
  generation, where more accumulated floating-point difference makes a
  flip more likely.
- Throughput, same prompt (11-token prefill, 64-token greedy decode):

  | | prefill tok/s | decode tok/s |
  |---|---|---|
  | CPU | 37.97 | 11.21 |
  | `--gpu` | 52.28 | **6.47** |

  **Prefill is faster on GPU (~1.4x); decode is slower (~0.58x, i.e.
  ~1.7x slower than CPU).** This matches the question's own hypothesis:
  prefill processes all 11 tokens in one batched matmul, so the
  per-call host↔device transfer cost is amortized across real work;
  decode calls the same matmul once per generated token, one row at a
  time, so the fixed transfer cost dominates a tiny amount of actual
  compute. A real, useful negative result for decode on a model this
  small — not a bug in the wiring.
- Quality: `qualify.py`'s 6-prompt battery ran clean on both configs
  (all `finish_reason: "stop"`, no errors) — raw reports in
  `raw/gpu-forward-pass-qualify-{cpu,gpu}-runpod-20261225T084711Z.json`.
  Per-prompt wall-clock was mixed, not uniformly worse on `--gpu`
  (`json_extraction` 5.13s→10.43s and `json_array_extraction`
  13.6s→21.61s got slower; `logic_riddle` 2.19s→1.34s and
  `tool_call_round_trip` 8.9s→7.76s got *faster*) — consistent with the
  decode-dominates-small-model finding above: a prompt whose answer
  needs fewer decode steps pays less of the per-token transfer tax.
- Raw logs: `raw/gpu-forward-pass-check-runpod-20261225T084711Z.txt`,
  `raw/gpu-forward-pass-qualify-cpu-runpod-20261225T084711Z.json`,
  `raw/gpu-forward-pass-qualify-gpu-runpod-20261225T084711Z.json`
- A real bug found and fixed during this run, not just the measurement
  itself: the first attempt (same branch, `main`) failed because
  `scripts/qualify.py`'s `--gpu` passthrough flag only existed in the
  local working tree, never pushed — the remote script clones the
  public GitHub repo fresh, so it ran against a `qualify.py` that didn't
  know the flag yet. Fixed by committing it before rerunning, this time
  against the feature branch instead of `main`.
- Cost: two pod runs (one failed fast on the bug above, ~1 minute; one
  full successful run, ~2.5 minutes) at $0.89/hr (≈$0.05 total),
  terminated immediately after each run via the orchestrator script's
  own teardown trap.
- **Follow-up, answered 2026-12-25**: the open question here was
  whether a **bigger** model (where each matmul does more real work
  relative to the fixed transfer cost) moves the crossover point.
  `Qwen3Model` already shares its `gpu::Matmul` dispatcher across both
  the dense and MoE paths (no extra wiring was needed — an earlier
  note in `docs/benchmarks/qwen3-moe-qualification.md` wrongly assumed
  otherwise, fixed there), so this was measured directly on real
  `Qwen3-30B-A3B` weights on RunPod: `--gpu` won on *every* measure
  this time — load (~54s vs ~63s), prefill (0.29 vs 0.2 tok/s), *and*
  decode (0.14 vs 0.12 tok/s) — unlike `Qwen3-0.6B` above, where `--gpu`
  only won on prefill and lost on decode. See that file's own "CPU vs
  GPU" section for the full numbers and the crossover-point theory
  this supports (MoE's several per-expert matmuls per decode step do
  enough real work per call to outweigh the fixed transfer cost, where
  the dense 0.6B model's single tiny per-token matmul didn't). Issue
  #64's batching work remains the other lever that changes this
  tradeoff further, for either model family.
- **Superseded, 2026-12-26**: issue #84 (`docs/benchmarks/gpu-weight-cache.md`)
  caches each weight's device upload instead of repeating it every
  call -- on `Qwen3-0.6B`, the exact model/decode-is-slower-on-GPU
  finding this file's own table above reports, that one change flips
  it: `--gpu` now wins on decode too (not just prefill), by ~4.4x on
  the pod it was measured on. The per-call transfer cost *was* the
  dominant cost for this model's decode step, not some other inherent
  GPU-dispatch overhead -- removing one of its three transfers (the
  `w` upload) was enough on its own. This file's own numbers above are
  kept as the honest record of what was true before that fix, not
  deleted, but they no longer describe `qwen3.rs`'s current behavior:
  see `gpu-weight-cache.md` for the current numbers.
