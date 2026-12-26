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

**Not yet run.** Pending: re-run `cloud/runpod/run_qwen3_moe_profile_single_token_decode_qualification.sh`
(the same script #103/#109 used) on this branch, same flags
(`--max-ram-pct 20`), and compare the per-category `*_ram_miss` counts
against #103/#109's own published numbers — not just overall
`decode_tokens_per_sec` (pod-to-pod RAM variance alone moved that
number between the #103 and #109-verification runs, with no code
change at all).

An independent review's estimate, recorded for context, not as a
measured prediction: if every category's RAM-decode time dropped in
proportion to its own GPU-cache hit rate (62% cumulative, per #103's
own numbers), the step time would drop from ~6,049ms to roughly
~2,800ms/step — around 2.2x. The same review was explicit that this
kind of arithmetic estimate should be re-checked by actually running
the profile again, not trusted on its own — which is exactly why this
section is still open.
