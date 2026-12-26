# Continuous batching: correctness + CPU throughput (issue #64)

**Status: measured, on this project's own dev machine, 2026-12-26.**
Correctness: **pass** — identical output, batched vs. unbatched, across
18 total requests (3-way and 6-way concurrent, each run twice). CPU
throughput: **regression, reproducible, not noise** — `--continuous-
batching` makes concurrent decode *slower* than plain unbatched
concurrency (issue #20) for `Qwen3-0.6B` under this load. Root cause
identified; fixing it is out of scope here, tracked separately (issue
#88).

## Question being answered

1. **Correctness.** Does batching several in-flight sequences' forward-
   pass steps into one `Qwen3Model::forward_batch` call (concatenating
   rows for every row-independent operation — the q/k/v/o projections,
   the dense MLP, both RMSNorms, the final `lm_head` — while keeping
   RoPE/attention/MoE routing per-item, see that method's own doc
   comment) produce *exactly* the same tokens as running each sequence
   through `forward` on its own? No padding/masking is used, so this
   also has to hold for sequences of different lengths sharing a batch.
2. **Does it actually help throughput**, the way issue #64 itself asks
   ("worth picking up only once there's real concurrent load to measure
   batching's actual benefit against")? #20's own concurrent-but-
   unbatched serving already gives real parallelism across requests;
   batching's entire value proposition is doing *less total work* (fewer,
   bigger matmul calls) than that already provides — not a given, and
   worth measuring rather than assuming.

## How to run this

Locally, no cloud needed for this one (small model, no GPU involved):

```bash
cargo build --release
./target/release/quern serve --model-dir models/Qwen3-0.6B --max-concurrent 8 --continuous-batching --threads 2 &
# N identical, deterministic (temp=0, fixed seed) requests at once:
for i in $(seq 1 6); do
  curl -s -X POST http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
    --data-raw '{"messages":[{"role":"user","content":"Tell me a short fact about the planet Mars."}],"max_tokens":40,"temperature":0,"seed":42}' \
    > "out_$i.json" &
done
wait
# every out_$i.json's choices[0].message.content must be byte-identical
```
Repeat with `--continuous-batching` dropped for the unbatched baseline,
`time` around the `wait` to compare wall-clock. `RUST_LOG=debug` makes
`generate::run_batcher` log `batch_size` for every batch it actually ran,
to confirm batching is happening at all, not just that the flag was
accepted.

## Result

- Date: 2026-12-26, this project's own dev machine (14 logical cores,
  no GPU) — `cargo test --release -- --ignored --test-threads=1` also
  confirms `qwen3::tests::batched_forward_matches_sequential_forward_
  per_item` (two differently-sized prompts, prefill + 2 decode steps
  each, batched together at every step) passes against real
  `Qwen3-0.6B` weights.
- **Correctness: PASS.** Across four separate runs (3-way concurrent
  ×1, 6-way concurrent ×3) every batched response and every unbatched
  response, for the same fixed prompt/seed/`temperature: 0`, was
  byte-identical — including between batched and unbatched runs
  themselves, not just within each.
- **Batching actually happened**, not just technically accepted:
  `RUST_LOG=debug` on a 6-concurrent run showed 39 of 41
  `forward_batch` calls covering the full `batch_size: 6`, confirming
  the 2ms collection window (`server.rs`'s `CONTINUOUS_BATCHING_WINDOW`)
  is wide enough for this load, not the bottleneck below.
- **Throughput: a reproducible regression**, wall-clock for every
  request in the group to finish (`--threads 2`, `--max-ram-pct 80` so
  weights are cached as f32 rather than decoded per access):

  | concurrent requests | unbatched (issue #20) | `--continuous-batching` |
  |---|---|---|
  | 1 (baseline, no concurrency) | 6.85s | — |
  | 3 | 19.00s | 25.78s |
  | 6 | 33.4s–34.7s (two runs) | 37.6s–38.6s (two runs) |

  Batching is consistently **~10–35% slower**, not faster, at both
  concurrency levels tested.
- **Root cause, found by reading `ops.rs`, not guessed:** only
  `matmul`/`matmul_wt` dispatch work across `rayon`'s thread pool there.
  Every other per-layer operation in `Qwen3Model::forward`/
  `forward_batch` — `rmsnorm` (~4 calls/layer: `ln1`, `ln2`, Q-norm,
  K-norm), the residual-add loops, bias adds, the SwiGLU `silu(gate) *
  up` elementwise fuse — runs single-threaded. Running N *separate*
  `forward()` calls (today's `--max-concurrent`, issue #20) gets all of
  that elementwise work "for free" in genuine parallel across N OS
  threads/cores, since each request owns its own thread. Concatenating
  those N sequences into one `forward_batch` call centralizes *all* of
  it onto one coordinator thread (`generate::run_batcher`) — the matmul
  calls themselves do get cheaper (fewer, bigger calls, same rayon
  pool), but every single-threaded elementwise op now does N times the
  work with no added parallelism, and that cost outweighed the matmul
  savings in every configuration tested here.
- **Already tried, as part of this same change, not left for later:**
  parallelizing the one piece of per-item work that's naturally split
  per sequence anyway — RoPE application and `causal_gqa_attention` —
  across items with `rayon::par_iter_mut` (disjoint mutable slices of
  `q`/`k_new` built once via `split_at_mut`, since items aren't equal
  length). This is still the mathematically correct way to compute
  independent sequences' attention and was kept, but it did **not**
  meaningfully close the gap on its own: 38.58s → 37.62s/38.01s (two
  reruns) on the 6-concurrent case — within measurement noise, not a
  real improvement. This confirms the bottleneck is mainly the
  *remaining* single-threaded elementwise kernels (`rmsnorm`/bias-add/
  residual-add), not attention specifically — tracked as its own
  follow-up, issue #88, since fixing it means making `ops.rs`'s shared
  elementwise kernels themselves rayon-parallel, a correctness-sensitive
  change touching every model family, not something to rush inside this
  change.
- **Not tested here, a real gap, not an oversight:** this project's own
  dev machine has no GPU, so `--gpu --continuous-batching` together is
  untested. The theory behind #64 helping GPU throughput specifically
  (fewer host↔device transfers per decode step, the bottleneck
  `docs/benchmarks/gpu-wired-forward-pass.md` found for `Qwen3-0.6B`'s
  `--gpu` decode) is a different, and plausibly *more* favorable,
  tradeoff than the CPU case measured above — `gpu::Matmul` only
  offloads the matmul calls, so the same elementwise-ops-not-batched
  issue (#88) would still apply there too, but the matmul-side savings
  from fewer, bigger GPU calls could matter more given how expensive
  each individual host↔device round trip already is. Worth a real
  RunPod run before drawing any conclusion either way, not assumed from
  this CPU result.

## Why `--continuous-batching` stays opt-in, default off

Given the measured regression above, enabling it is a real tradeoff, not
a free win, on this project's only tested hardware so far (CPU, a small
dense model) — the same posture `--gpu` already has for the same reason
(see `docs/benchmarks/gpu-wired-forward-pass.md`'s `Qwen3-0.6B` decode
result). Scoped to Qwen3 only for now (dense and MoE), matching issue
#77/#85's own precedent for a new per-family capability landing on one
family first.
