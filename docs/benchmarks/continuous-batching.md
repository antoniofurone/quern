# Continuous batching: correctness + CPU throughput (issue #64)

**Status: measured, on this project's own dev machine, 2026-12-26,
updated the same day after issues #88, #90 and #92 all landed.**
Correctness: **pass** — identical output, batched vs. unbatched,
across every request in every run below, at every `--threads` value
tested. CPU throughput: **still a regression at every `--threads`
tested, but no longer a catastrophic one** — `--continuous-batching`
is slower than plain unbatched concurrency (issue #20) for
`Qwen3-0.6B` under this load in every configuration measured, but #92
fixed a real bug (see "Follow-up: issue #90"/"#92" below) that had been
making one specific configuration (`--threads` set higher than the
batch size) far worse than the rest, for no good reason. #88
parallelized the elementwise kernels this doc's original root-cause
analysis pointed at, correctly, but that did **not** meaningfully close
the gap. #90 then instrumented the actual code instead of guessing a
third time, and found the real cause: a pre-existing dispatch-heuristic
mismatch in `ops.rs`'s `matmul`/`matmul_wt` that continuous batching's
`t == batch_size` calls expose in a way nothing before this routinely
triggered. #92 fixed it, and re-measured, not assumed, that the fix
actually works.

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

  **Not comparable to `performance-summary.md`'s per-model numbers:**
  these are wall-clock times for a *group* of concurrent requests
  contending for the same resources (the rayon pool, in
  `--continuous-batching`'s case one coordinator thread), not one
  request's own steady-state ("cache-warm") decode speed. A single
  request here is slower than its solo baseline because it's sharing
  the machine with five others, not because anything changed about how
  fast this model can decode in isolation — the two numbers answer
  different questions and neither supersedes the other.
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
- **Now measured, issue #154 — the opposite result.** This project's
  own dev machine has no GPU, so `--gpu --continuous-batching` together
  was untested when this doc was first written. #154 ran it on real
  RunPod hardware: `--continuous-batching` is **faster**, not slower,
  than plain `--max-concurrent` once `--gpu` is added to both sides
  (~1.7x at 3 concurrent requests, ~3.4x at 6) — see
  `continuous-batching-gpu.md` for the full result. The theory that
  motivated running this (fewer host↔device transfers per decode step,
  the bottleneck `gpu-wired-forward-pass.md` found for `Qwen3-0.6B`'s
  `--gpu` decode, plausibly outweighing the coordinator-thread
  elementwise cost root-caused above) matches what was actually
  measured, though that specific mechanism wasn't isolated separately
  — see that doc's own "What this doesn't show".

## Follow-up: issue #88 (parallelizing `ops.rs`'s elementwise kernels)

**What changed:** `ops::rmsnorm`/`layernorm`/`add_bias` now split `t`
rows across the current rayon thread pool the same way `matmul`/
`matmul_wt` already do (new private `rows_per_chunk` helper), and a new
`ops::add_in_place(dst, src)` replaced every model family's identical
hand-rolled residual-add loop (`model.rs`, `gemma.rs`, `qwen2.rs`,
`llama.rs`, `qwen3.rs` — ten call sites, two per family), parallelized
across the whole flat buffer rather than by row (nothing here reduces
across rows the way rmsnorm's mean/RMS does, so there's no row boundary
to respect).

**A real regression found and fixed before this ever reached a
benchmark run:** a single row (`t == 1`, the shape of every plain,
unbatched decode step) always collapses to exactly one chunk under this
split — dispatching that single chunk through rayon's parallel-iterator
machinery is pure scheduling overhead for zero actual parallelism, paid
on *every* decode step regardless of batching. Caught by re-measuring
the plain `--max-concurrent` (unbatched) baseline after the first pass
of this change and finding the 6-way case had drifted to ~37.3s from
the ~33.4–34.7s in the "Result" section above — not what #88 was
supposed to touch at all. Root-caused to two places making the same
mistake: `rmsnorm`/`layernorm`/`add_bias` now take an explicit
sequential fast path whenever `t < 2`, and `add_in_place` takes one
whenever its chunk size would already cover its whole buffer (its
floor, `MIN_ADD_CHUNK = 16384`, is deliberately much higher than
matmul's own `MIN_MATMUL_CHUNK = 256` — a plain add costs O(1) per
element, not O(n) like a dot product, so a chunk sized for matmul's
dispatch overhead to pay off is nowhere near big enough to pay off for
a trivial add). After both fixes, the unbatched baseline measured back
in its original range — confirmed below, not assumed.

**Result, same machine, same methodology as above, re-measured after
both fixes** (`--threads 2 --max-ram-pct 80`, deterministic
`temperature: 0, seed: 42`, `qwen3::tests::batched_forward_matches_
sequential_forward_per_item` plus every family's own
`incremental_forward_matches_single_pass_forward` real-model test
re-run and still passing, confirming zero correctness regression):

  | concurrent requests | unbatched (issue #20) | `--continuous-batching` |
  |---|---|---|
  | 3 | 19.92s | 27.02s |
  | 6 | 34.26s / 35.48s (two runs) | 38.37s / 38.93s (two runs) |

  Unbatched is back in its original range (19.00s / 33.4–34.7s) — the
  fast-path fixes above genuinely undid the regression #88 would
  otherwise have introduced. But `--continuous-batching` is still
  **~11–36% slower** than unbatched, essentially unchanged from before
  #88 (was ~10–35% slower). Batching itself was confirmed still
  working at full strength throughout — `RUST_LOG=debug` on the 6-way
  run showed *every one* of 40 `forward_batch` calls hit the full
  `batch_size: 6` (even cleaner than this doc's original 39-of-41) — so
  this isn't an artifact of the batching window failing to collect a
  full batch.

**Honest conclusion:** the elementwise kernels were a real, verified
inefficiency (single-threaded while matmul wasn't) and are now
correctly parallelized — but they were not, in fact, the dominant cost
behind `--continuous-batching`'s CPU regression. Something else is. No
new hypothesis is asserted here without profiling to back it up — a
plausible candidate, *not confirmed*, is the fixed per-step cost of
`generate::run_batcher`'s cross-thread channel round trip (one
`mpsc` send + receive pair per in-flight request per decode step,
something unbatched concurrency's direct-call path never pays), but
this needs actual instrumentation (`Instant::now()` spans around the
collection window, the channel round trip, and `forward_batch` itself,
or a profiler) to confirm rather than another guess-and-measure pass.
Tracked as a new, separate issue rather than reopening #88 (whose own,
correctly-scoped fix is done and verified) or further scope-creeping
this PR.

## Follow-up: issue #90 (found the real cause)

**Instrumented first, not another guess.** Added per-step timing to
`generate::run_batcher` (`collect_ms`/`forward_ms`/`reply_ms` per batch,
logged via `tracing::debug!`) and to `forward_step`'s caller side
(`step_ms`, both paths), then re-ran the same `--threads 2` 6-way
batched load with `RUST_LOG=debug`. Result: **`forward_ms` alone summed
to 37.3s out of a 40.4s wall-clock run** — `collect_ms` (minus the one
unavoidable startup wait for the very first request) and `reply_ms`
(8ms total, across 41 batches) were negligible. So neither the
collection window nor the channel round trip is the bottleneck: the
actual compute inside `forward_batch` itself is. That ruled out this
doc's own prior "plausible but unconfirmed" guess (channel overhead)
before writing any more code to address it.

**The real cause: `--threads` and batch size interact in a way nothing
before this was testing for.** `matmul`/`matmul_wt` (`ops.rs`, predates
#64/#88 entirely) branch on `t >= threads`: when true, every row is
split into chunks and handled in *one* rayon dispatch; when false, the
function loops `t` times, each iteration issuing its *own* separate
rayon dispatch (splitting that one row's output columns instead). This
was written with two regimes in mind — `t == 1` (every unbatched decode
step, where looping "once" and column-splitting is the only option
worth parallelizing at all) and `t` large (prefill). Continuous batching
introduces a third regime this heuristic was never exercised against:
`t == batch_size`, a small-but-not-1 number that can land on *either*
side of `t >= threads` depending on `--threads` alone. Re-measured the
same 6-way load at three `--threads` values, both batched and
unbatched, to confirm:

  | `--threads` | unbatched (6-way) | `--continuous-batching` (6-way) |
  |---|---|---|
  | 2 | 34.26s / 35.48s | 38.37s / 38.93s / 40.36s |
  | 6 (`t >= threads` holds, `t == 6`) | 20.45s | 24.62s / 25.61s |
  | 12 (`t < threads`, `t == 6`) | 23.90s | **57.95s / 62.20s** |

  Unbatched stays roughly flat-to-mildly-worse past its own sweet spot
  (it's always `t == 1`, so it never crosses this particular boundary —
  the mild `--threads 12` cost there is ordinary oversubscription, 12
  rayon threads plus 6 concurrent request threads on a 14-core machine,
  not this bug). `--continuous-batching` is dramatically worse at
  `--threads 12` specifically: every single `matmul_wt` call in every
  layer (q/k/v/o, gate/up/down — several per layer, every layer, every
  decode step, for the whole generation) pays for *6 separate* rayon
  dispatches instead of 1, because `t == 6 < threads == 12` takes the
  per-row branch. At `--threads 6`, `t >= threads` holds exactly
  (`6 >= 6`), so every call gets the single-dispatch path instead —
  explaining why that specific value was the measured sweet spot, not
  a coincidence.

**Correctness, re-confirmed at every `--threads` value tested:** every
batched and unbatched response, across all three configurations above,
was byte-identical to the others for the same fixed prompt/seed.

**This is a pre-existing inefficiency in shared code, not something
#64/#88 introduced** — `matmul`/`matmul_wt` have looked like this since
before continuous batching existed; it simply never had a caller that
routinely produced `t` in the narrow, awkward `1 < t < threads` band
before. Fixing the heuristic itself (e.g. always taking the row-chunked,
single-dispatch path once `t > 1`, keeping the per-row column-split
only for the genuine `t == 1` case it was actually designed for) would
affect every `matmul`/`matmul_wt` call in every model family, not just
batched Qwen3 — a correctness-sensitive change to the most
central code in this project, not appropriate to make inside this
issue. Tracked as its own follow-up, issue #92.

**Until #92 lands, the practical guidance stays the same as before, now
with a reason attached**: `--continuous-batching`'s performance is
highly sensitive to `--threads` in a way plain `--max-concurrent` is
not, and there is no single `--threads` value shown here to make it
reliably faster than staying unbatched — `--threads` exactly matching
(or just above) the expected batch size was the best case measured
(still slower than unbatched), and anything higher was measured
dramatically worse, not better.

## Follow-up: issue #92 (the actual fix, re-measured)

**The fix:** `matmul`/`matmul_wt` (`ops.rs`) now branch on `t > 1`
instead of `t >= threads`. `rows_per_chunk = (t / threads).max(1)`
already degrades correctly when `t < threads` (`rows_per_chunk == 1`,
i.e. `t` one-row chunks handled by rayon's own work-stealing in a
*single* dispatch) — the bug was only ever in the *condition*, not in
the row-chunked branch's own math, so this is a one-line change per
function plus doc comments explaining why (matching the same `t < 2`
reasoning issue #88 already applied to `rmsnorm`/`add_bias`/
`add_in_place`/`layernorm`, just for `matmul`/`matmul_wt` themselves
this time).

**Correctness, re-confirmed:** every family's
`incremental_forward_matches_single_pass_forward` real-model test and
`qwen3::tests::batched_forward_matches_sequential_forward_per_item`
still pass. Every response at every `--threads` value re-measured
below was still byte-identical for the same fixed prompt/seed.

**Re-measured the exact same table from #90's finding, same machine,
same methodology, after the fix:**

  | `--threads` | unbatched | `--continuous-batching`, before #92 | `--continuous-batching`, after #92 |
  |---|---|---|---|
  | 2 | 34.26s / 35.48s | 38.37s / 38.93s / 40.36s | 39.83s (unaffected — `t >= threads` already held here before the fix too, so this is the same code path, re-measured only to confirm nothing else moved) |
  | 6 (`t >= threads` held even before the fix) | 20.45s | 24.62s / 25.61s | 24.86s (unaffected, for the same reason) |
  | 12 (`t < threads` — the bug's exact trigger) | 21.78s / 23.90s | **57.95s / 62.20s** | **36.19s** |

  `--threads 12` — the configuration #90 found catastrophically broken
  — improved from ~60s to 36.19s, roughly **1.6–1.7x faster**, exactly
  where the fix predicts it should matter and nowhere else (both other
  values were already on the correct branch beforehand, and measured
  unchanged within normal noise, confirming the fix didn't disturb
  anything it wasn't meant to touch).

**Honest bottom line, unchanged in conclusion, much better in
degree:** `--continuous-batching` is *still* slower than plain
unbatched concurrency at every `--threads` value tested, even after
this fix — #92 removed a real, avoidable, and sometimes severe penalty
(a genuine bug, now fixed, worth fixing on its own merits since it
could have affected *any* future caller landing in the `1 < t <
threads` band, not just this one), but it does not, by itself, make
`--continuous-batching` faster than the alternative on this hardware
for this model. The closest case remains `--threads` set to roughly
the batch size (`--threads 6` here: 24.86s batched vs. 20.45s
unbatched, ~22% slower) — better than this doc's original ~10–35%
finding reported at the one `--threads` value tested back then, but
not a reversal. Nothing left unidentified or unexplained here now; any
further improvement would need a genuinely different approach (e.g. a
dedicated, appropriately-sized thread pool for `forward_batch` instead
of sharing the single global one with everything else), not another
round of profiling the same mechanism.

## Why `--continuous-batching` stays opt-in, default off

Given the measured regression above, enabling it is a real tradeoff, not
a free win, on this project's only tested hardware so far (CPU, a small
dense model) — the same posture `--gpu` already has for the same reason
(see `docs/benchmarks/gpu-wired-forward-pass.md`'s `Qwen3-0.6B` decode
result). Scoped to Qwen3 only for now (dense and MoE), matching issue
#77/#85's own precedent for a new per-family capability landing on one
family first.
