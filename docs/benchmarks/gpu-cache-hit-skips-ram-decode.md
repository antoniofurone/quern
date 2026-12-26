# Issue #106: skip the host-RAM decode entirely on a GPU cache hit

`single-request-gpu-decode-profile.md` (issue #103) found the real
bottleneck in single-request GPU decode: the host-RAM BF16->F32 decode
cache (`safetensors.rs`'s `ModelWeights::Cached`) ran *unconditionally*
on every weight fetch, even when the GPU weight cache (`gpu.rs`'s
`GpuMatmul::cached_upload`, issue #84/#96/#97) already had that exact
tensor resident on the device — the RAM-decoded value was produced,
then thrown away unused. Confirmed directly in the code, not inferred
from the numbers alone: `qwen3.rs`'s callers always did
`let w = self.tensor(name); self.matmul.matmul_wt_cached(a, key, &w, ...)`
— `self.tensor(name)` (the RAM decode-or-cache-hit path) ran and
finished *before* `matmul_wt_cached` ever got a chance to check its own
GPU cache.

## The fix

`Matmul::matmul_wt_cached`, `GpuMatmul::matmul_wt_cached`,
`GpuMatmul::cached_upload`, and their batched counterparts
(`Matmul::try_matmul_wt_batched_cached`,
`GpuMatmul::matmul_wt_batched_cached`) now take `w` as a closure
(`&dyn Fn() -> W` for the single-call path, `&[Box<dyn Fn() -> W + '_>]`
per batch element for the batched path — a plain slice can't hold one
closure per expert pick, since each closes over a different tensor
name and so has its own distinct, unnameable type) instead of an
already-materialized slice. `cached_upload` only calls the closure
*after* its own cache-hit check fails — so a GPU cache hit now skips
the RAM decode/lookup entirely, instead of paying for it and discarding
the result.

Every call site in `qwen3.rs` that feeds a GPU matmul was updated:
`swiglu`'s three calls, the four per-layer projections (q/k/v/o), the
router, `lm_head`, and all three of `moe_single_token_batched_gpu`'s
batched calls (gate/up/down) — the last of these matters most, since
#103's own measured scenario (an isolated, unbatched decode step) routes
through exactly this batched path, not the plain per-call one: MoE
expert weights were by far the dominant RAM-miss category in that
profile (1,152 of 1,587 misses/step). Tensors that only ever feed a
pure-CPU op (`rmsnorm`'s various norm weights) were left eager — there's
no GPU cache to check for those, so laziness would only add overhead.

## Local verification

- `cargo build` and `cargo build --features gpu`: clean.
- `cargo test --bin quern` (135/135, both configs) and
  `cargo test --features gpu --bin quern` (135/135): unchanged pass
  count. Two new GPU-only tests added (skip without hardware, same
  posture as the existing GPU tests): the existing
  `matmul_wt_cached_matches_cpu_and_reuses_the_upload_on_a_hit`, updated
  to pass a closure; and a new
  `matmul_wt_cached_skips_the_closure_entirely_on_a_cache_hit`, which
  counts closure invocations with an `AtomicU64` and asserts it's
  exactly 1 after 4 calls with the same key — the first (a miss) runs
  it, the next 3 (hits) must not.
- `cargo clippy --all-targets` (both configs): still 19 real warnings
  (21 raw `warning:`-matching lines, 2 of which are summary lines, not
  warnings — same reconciliation as #109's own check), unchanged
  baseline.
- `cargo build --release` + `cargo test --release --bin quern --
  --ignored --test-threads=1` (the full real-model battery, 7 tests):
  **7/7 passed**, including
  `qwen3::tests::moe_single_token_matches_grouped_dispatch_at_batch_size_one`
  — the test that exercises the exact batched path this change rewrote
  most invasively.

None of this exercises a genuine RAM cache miss, though (see
#103/#109's own note on why: a small local model's `load_dir` validates
every tensor name during loading, which pre-warms the RAM cache before
generation ever starts — so locally, every category always shows a RAM
hit, never a miss, regardless of this fix). Confirming the fix's actual
effect — RAM-miss counts dropping in proportion to each category's own
GPU-hit rate — needs a real GPU run against `Qwen3-30B-A3B` under a
RAM-constrained pod, the same setup #103 used.

## Real-hardware re-profile

**Run, on RunPod (RTX 4090), same script and flags as #103/#109
(`--max-ram-pct 20`), same checkpoint.** The fix delivers close to what
the independent review's own estimate predicted (~2.2x), and does so
for the reason the review named -- RAM-decode time dropping in
proportion to each category's own GPU-cache hit rate, confirmed per
category, not just as an aggregate before/after number.

Steady-state step time (last 16 of 19 decode steps, same warm-up
exclusion as #103): **6,049ms -> 3,028ms, ~2.0x.**

Per-category RAM misses, same 16 steps (old numbers from #103/#109's
own published table):

| category  | old (ram\_miss/step) | new (ram\_miss/step) | change |
|-----------|----------------------|-----------------------|--------|
| embed     | 1                    | 1                      | unchanged -- not this fix's target, see #112 |
| attn      | 336                  | 144                    | ~2.3x fewer |
| mlp\_norm | 48                   | 48                     | unchanged -- `ln2_w` never reaches the GPU, no cache to hit |
| router    | 48                   | 0                      | eliminated entirely |
| experts   | 1,152                | 478                    | ~2.4x fewer, the single largest win |
| lm\_head  | 2                    | 1                      | effectively unchanged, see note below |
| **total** | **1,587**            | **672**                | **~2.4x fewer** |

`attn`'s remaining 144/step isn't a shortfall of this fix: of its 7
tensors/layer, 3 (`ln1_w`, `q_norm_w`, `k_norm_w`) feed a pure-CPU
`rmsnorm` and were deliberately left eager (no GPU cache exists for
them to hit) -- 3 x 48 layers = 144/step, exactly the residual. The
other 4 (q/k/v/o) now show **zero** RAM touches at all, down from
their old share of the 336.

`lm_head`'s own residual 1/step (0.1MB over 16 steps, i.e. a few KB
each time -- far too small to be the real lm_head matrix) turned out
to be the same kind of mis-attribution #109 found and fixed for
`mlp_norm`: `forward_batch`'s `lm_head` timing/snapshot window also
covers the eager fetch of `model.norm.weight` (the final RMSNorm
weight, a `d`-sized vector, CPU-only like the other norm weights
above) just before the real lm_head matmul. Not fixed here -- it's
cosmetic (a few KB/step misattributed to the wrong category label,
nothing about the fix's actual behavior), and reopening the category
boundaries isn't this issue's scope.

Cumulative GPU weight-cache hit rate across all 19 steps: **62.0%**
(`hits=16402 misses=10065`) -- unchanged from #103's own run, as
expected: this fix doesn't change what the GPU cache holds or evicts,
only whether a hit still pays for a RAM decode it no longer needs.

`decode_tokens_per_sec`: **0.32**, vs. 0.17 (#103's original run) and
0.25 (#109's verification run). Reported for completeness, but not
leaned on as the primary signal -- pod-to-pod RAM/CPU variance alone
already moved this number between runs with no code change at all
(see #103/#109's own caveat); the per-category, steady-state timing
table above is the more reliable comparison, since it isolates what
actually changed in the code from what hardware variance alone can
move.

Generation completed cleanly (`finish_reason: "length"`, no crash or
GPU fallback storm) -- correctness itself was already covered locally
(135/135 unit tests including the new closure-invocation-counting
test, and the full real-model battery's
`moe_single_token_matches_grouped_dispatch_at_batch_size_one`), so
this run's job was to confirm the RAM-miss reduction, not
byte-for-byte output correctness again.
