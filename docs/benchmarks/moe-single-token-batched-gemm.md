# Batching one token's own selected experts via `cublasSgemmBatched`: does it help the single-request case? (issue #101)

**Status: measured on real GPU hardware (RunPod, RTX 4090), 2026-12-26.**
Issue #101 targeted the case #99 doesn't touch: a single, unbatched decode
step (`total_tn == 1`), where one token's 8 selected experts (out of 128)
each run their own small `swiglu` matmul call with nothing else in the same
`forward_batch` call to group against. The fix is correct — verified on real
hardware, not just the synthetic CPU test — but on this hardware, for this
model, it is **not a measurable win**: 1.05 vs. 1.06 decode `step_ms`-average
tokens/sec, well within run-to-run noise.

## Question being answered

#99 groups tokens that land on the same expert *within one batch call*. A
lone request decoding by itself (`batch_size=1`, the common single-user
case) has nothing to group with — it still issues 8 separate small matmul
calls per layer for its own selected experts, each paying its own cuBLAS
dispatch overhead. Issue #101 proposed batching those 8 calls into one
`cublasSgemmBatched` call (the pointer-array batched GEMM, not the
strided-batched variant the issue originally suggested — see the issue
itself and the PR for why: the existing per-expert weight cache from
#96/#97 stores each expert's weight as an independent device allocation,
with no guaranteed contiguity a strided-batched call would require; the
pointer-array variant takes independent device pointers directly, so no
gather step is needed at all).

Two things needed real hardware to answer:

1. Does `cublasSgemmBatched`, called via `cudarc`'s raw FFI binding (not
   wrapped by its safe `Gemm` trait), produce the same numbers as the
   sequential per-expert path on a real device?
2. Does batching 8 small matmul calls into 1 actually move the needle on
   wall-clock decode time, or does the overhead of building and uploading
   the pointer arrays themselves cancel out whatever dispatch-overhead
   savings exist at this scale?

## How this was run

`cloud/runpod/run_qwen3_moe_single_token_batched_qualification.sh main
gpu-batched-single-token-moe-gemm` — builds both refs from separate clones,
downloads the small `Qwen3-0.6B` checkpoint to run the real-hardware
correctness test, then shares one ~57GB `Qwen3-30B-A3B` download between
both builds for the throughput comparison: a single unbatched `quern --gpu`
generation (`"Tell me a short fact about the planet Mars."`, `seed=42`,
`temp=0`, `--max 20`) under each binary, comparing `forward_step`'s own
`step_ms` field (`path="direct"`, `RUST_LOG=debug`) across every decode
step — not wall-clock, so process startup/model load doesn't dilute it.
Raw logs:
`docs/benchmarks/raw/qwen3-moe-single-token-batched-{before,after}-runpod-Qwen3-30B-A3B-20261226T091051Z.log`.

Both runs used `--max-ram-pct 20` (not the 50% default) — see "A real
problem found and fixed along the way" below for why, and why that doesn't
bias the comparison (applied identically to both builds).

## Result

**Correctness: confirmed on real GPU hardware.** `cargo test --release
--features gpu -- --ignored moe_single_token_batched_gpu_matches_cpu`
passed against the small `Qwen3-0.6B` checkpoint on this pod's RTX 4090
(`test result: ok. 1 passed`, 7.45s) — the raw FFI `cublasSgemmBatched` call
produces the same numbers (within `1e-3` tolerance, for the same
floating-point-reordering reason already documented for #99) as the
sequential per-expert path it replaces.

**Throughput: a wash, not a win.**

| | BEFORE (#101 not applied) | AFTER (#101 applied) |
|---|---|---|
| avg decode `step_ms` (19 steps, prefill excluded) | 1,005.12 ms | 995.73 ms |
| decode tokens/sec (server's own figure) | 1.05 | 1.06 |
| generated text | identical for both | identical for both |
| GPU activated | confirmed (`GPU active for matmul (cuBLAS)`) | confirmed |

A ~1% difference, indistinguishable from run-to-run noise on a single
prompt/seed. #101 is correct, but it does not move the needle here.

**Why it likely doesn't help, as far as the data supports**: at 8 experts
per token with `moe_intermediate_size=768`/`hidden_size=2048` (real
`Qwen3-30B-A3B` config, not assumed), each individual `swiglu` matmul call
is not so small that cuBLAS dispatch overhead dominates it — unlike, say,
a case with many more, much smaller experts. #101's own implementation
also adds cost of its own (building and uploading three `Vec<u64>` pointer
arrays — one per gate/up/down call — plus fresh per-expert output buffer
allocations) that a sequential call doesn't pay; at this scale, that added
cost plausibly offsets most of whatever dispatch-overhead savings exist.
Separately, and probably more fundamentally: a decode step here costs
~1 second, while the theoretical compute-bound cost of ~3B active
parameters on an RTX 4090 is on the order of 73 *microseconds* — a ~13,700x
gap. Reducing matmul *call count* by ~3x (24 calls → ~6-8 per layer) was
never going to close a gap that large; the real bottleneck for this case
is elsewhere in the pipeline (weight-cache lock/miss behavior, per-call
host↔device bookkeeping outside the GEMM itself, or something not yet
profiled for this specific code path), not the GEMM call count #101
targeted.

## A real problem found and fixed along the way

Two separate, unrelated things surfaced during this run, neither caused by
#101's own code:

1. **A misleading startup log line, not a real detection bug.** `quern`
   logs `"gpu":"none detected"` at startup based on a hardcoded check for
   `/dev/nvidia0`'s existence (`hw::gpu_summary`, documented in its own
   comment as "for the startup log only — this never changes behavior").
   This pod's GPU was exposed as `/dev/nvidia4` (a RunPod multi-tenant
   allocation detail), so that check was always wrong here — while the
   actual GPU-activation logic (`gpu::Matmul::new`, which calls
   `gpu::available()` independently and correctly) worked the whole time,
   confirmed by the very next log line each run: `"GPU active for matmul
   (cuBLAS)"`. Cosmetic, but genuinely confusing mid-investigation; not
   fixed here (out of scope for #101), left as a candidate for a small
   follow-up.
2. **A real, reproducible OOM (`exit=137`) loading this checkpoint under
   the default `--max-ram-pct` (50%).** This pod's cgroup memory limit
   (observed varying 82–100GB across otherwise-identical runs, far tighter
   than its ~500GB nominal host RAM) left too little headroom once the
   ~57GB on-disk checkpoint's mmap'd pages and its lazily-decoded f32
   cache both needed to be resident at once. Reproduced 3 times in a row
   at the default budget; resolved by dropping to `--max-ram-pct 20` (now
   the script's default for this specific checkpoint — see its own
   comment). Unrelated to #101: the crash happened during weight loading,
   before the process even reaches the point where `Matmul::new` — let
   alone anything #101 added — runs.

Also fixed in the script itself (caught before any cloud spend on the
large checkpoint, since it's part 1's own correctness check): the small
model's download directory didn't match the relative path
(`models/Qwen3-0.6B`) the test checks for from the crate root, so the test
silently skipped (`skipping: models/Qwen3-0.6B not present`) instead of
running — and the script's own skip-guard only checked for one specific
skip message (`"no CUDA device available"`), not skips in general, so it
treated that skip as a pass. Fixed: `SMALL_MODEL_DIR` now points at the
path the test actually checks, and the guard now rejects *any* `skipping:`
line, not just that one string.

## Open follow-up

The ~13,700x gap between this model's measured decode speed and its
theoretical GPU compute-bound cost is real and still unexplained in detail
for this specific code path (single-request GPU decode). #90 already
showed, for a different case (`--continuous-batching`), that guessing at
this kind of gap is unreliable — profiling found the real cause only after
two wrong guesses. The same approach (instrument, don't guess) applied to
this single-request GPU decode path specifically would be the natural next
step, rather than assuming further matmul-call-count reductions will help
here.
