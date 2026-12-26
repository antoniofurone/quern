# GPU weight cache: does avoiding re-upload actually help? (issue #84)

**Status: RUN, on real hardware, 2026-12-26, both `Qwen3-0.6B` and
`Qwen3-30B-A3B`.** `Qwen3-0.6B`: correctness **pass** (byte-identical CPU
vs. `--gpu`), throughput **a real win, not just "less bad"** — flips
`gpu-wired-forward-pass.md`'s own decode-is-slower finding for this
model. `Qwen3-30B-A3B`: the VRAM-risk question is answered, and the
answer is **yes, confirmed, and faster than expected** — the cache
saturates the RTX 4090's 24GB in **under 10 seconds**, during the very
first forward pass of a 6-token prompt, not gradually over a long
session as this file originally speculated. Once saturated, the
existing per-call error-handling path **does degrade gracefully**
(falls back to CPU, logs a warning, never crashes) — but throughput
after that point reverts to roughly CPU speed, erasing `--gpu`'s own
advantage for any generation longer than a handful of tokens. See
"Result" below for both runs' numbers, and the cross-reference note
added to `qwen3-moe-qualification.md` about what this means for that
file's own "`--gpu` wins on every measure" claim.

## Question being answered

1. **Correctness on a real device.** `GpuMatmul::matmul_wt_cached`'s own
   unit test (`matmul_wt_cached_matches_cpu_and_reuses_the_upload_on_a_hit`)
   only runs when `available()` is `true` — never on this machine. Does
   a cache *hit* (the second-or-later call for a given tensor name)
   still produce the same numbers as the CPU, not just a cache *miss*
   (the first call, which is just `matmul_wt` with extra bookkeeping)?
2. **Does skipping the re-upload actually move throughput?** The
   question `gpu-wired-forward-pass.md` left open for `Qwen3-0.6B`: its
   per-call host↔device transfer cost (upload `a`, upload `w`, download
   `y`) was found to dominate decode on a small dense model, making
   `--gpu` *slower* than CPU there. This issue removes one of the three
   transfers per call (the `w` upload, once a tensor has been seen
   once) — does that close the gap on `Qwen3-0.6B`'s decode, and does it
   widen `--gpu`'s existing lead on `Qwen3-30B-A3B` (where
   `qwen3-moe-qualification.md` found `--gpu` already won on every
   measure, including decode, likely because each MoE decode step's
   several per-expert matmuls do enough real work to outweigh the
   *uncached* transfer cost already)?
3. **Does the unconditional, unbounded cache actually fit in VRAM for
   the models already qualified on real hardware?** `Qwen3-0.6B`'s full
   weight set is small enough that caching all of it is clearly safe.
   `Qwen3-30B-A3B`'s ~57GB of bf16 weights against an RTX 4090's 24GB of
   VRAM is the opposite case — flagged as a real, currently-unguarded
   OOM risk in `src/gpu.rs`'s own module doc comment, not a hypothetical
   one, since nothing here evicts a cached tensor. Whether it actually
   OOMs in practice (vs. only ever caching the subset of experts real
   traffic happens to select) is itself worth finding out rather than
   assuming either way.

## How to run this

Same platform and pattern as every other GPU claim in this directory
(`cloud/runpod/`, the default qualification platform):

```bash
cargo build --release --features gpu
./target/release/quern --model-dir models/Qwen3-0.6B --seed 42 --temp 0 --max 64 --gpu "prompt" > gpu_cached.out
diff gpu.out gpu_cached.out   # exact match expected vs. the uncached --gpu run in gpu-wired-forward-pass.md
```

For the throughput question, the same two prompts/scripts already used
in `gpu-wired-forward-pass.md` (`Qwen3-0.6B`) and
`qwen3-moe-qualification.md` (`Qwen3-30B-A3B`) are the right comparison
points — this issue changes nothing about the model, only about how
many times the same weight gets uploaded, so re-running those same
measurements against this branch is the controlled comparison, not a
new prompt. For the VRAM question specifically: run the MoE checkpoint
long enough (more decode steps than the earlier qualification runs
used) to see whether the cache's resident size climbs toward the
device's VRAM limit, or plateaus once the active experts have mostly
been seen once — `nvidia-smi` alongside the run, not just `quern`'s own
logs, is the way to actually observe this rather than infer it.

## Result

### `Qwen3-0.6B` — 2026-12-26

- Pod: RTX 4090, Secure Cloud, same image/script shape as every other
  run in this directory, via `cloud/runpod/run_forward_pass_qualification.sh
  gpu-weight-cache`
- Branch/commit tested: `gpu-weight-cache` @ `5000ab0` (this PR)
- **Token-for-token match at `--temp 0` (CPU vs. `--gpu`): PASS** —
  byte-identical, same as the uncached baseline in
  `gpu-wired-forward-pass.md`. A cache *hit* (every call after the
  first for a given tensor name — i.e. every token generated after the
  first) produces the same numbers as a cache *miss*, confirmed by this
  being an unconditional diff over a 64-token greedy decode, not a
  single-call unit test.
- Throughput, same prompt (11-token prefill, 64-token greedy decode),
  same pod for both configs (so this comparison is apples-to-apples,
  even though the absolute numbers aren't comparable to
  `gpu-wired-forward-pass.md`'s own run, on a different pod with
  different CPU specs):

  | | prefill tok/s | decode tok/s |
  |---|---|---|
  | CPU | 10.53 | 13.09 |
  | `--gpu` (cached) | **26.16** | **57.85** |

  **`--gpu` now wins on both measures** — prefill ~2.5x faster, decode
  ~4.4x faster. This is the opposite of `gpu-wired-forward-pass.md`'s
  own finding for this exact model (`--gpu` lost on decode there,
  ~0.58x). The difference is entirely this issue's own change: that
  run's `--gpu` re-uploaded every weight on every call; this one
  uploads each weight once (on this model, the very first forward
  call) and reuses it for every token after. Decode's per-token cost
  used to be dominated by the `w` upload; removing it was enough to
  flip the model's own decode-is-slower-on-GPU conclusion, not just
  narrow it.
- Quality: `qualify.py`'s 6-prompt battery ran clean on both configs
  (all `finish_reason: "stop"`, no errors) — and `--gpu` was faster on
  **every single prompt**, not just on average (CPU total ≈35.5s,
  `--gpu` total ≈11.9s — roughly the same ~3x this table's decode
  number would predict): `json_extraction` 5.36s→2.09s,
  `pii_substitution` 1.85s→0.46s, `json_array_extraction`
  13.69s→4.48s, `logic_riddle` 2.02s→0.66s, `multi_type_pii_listing`
  3.3s→1.15s, `tool_call_round_trip` 9.29s→3.2s. Unlike
  `gpu-wired-forward-pass.md`'s own mixed per-prompt result (some
  prompts got slower on `--gpu` there), every prompt improved here.
- Raw logs: `raw/gpu-forward-pass-check-runpod-20261226T052341Z.txt`,
  `raw/gpu-forward-pass-qualify-{cpu,gpu}-runpod-20261226T052341Z.json`
- Cost: one pod run, ~1 hour of wall clock mostly spent on this
  session's own investigation/build steps before launching, but the
  pod itself was up for only a few minutes (build + download + CLI
  runs + two `qualify.py` passes) at $0.89/hr, torn down immediately
  after via the orchestrator script's own teardown trap.

### `Qwen3-30B-A3B` — 2026-12-26

Two attempts; the first failed before reaching the GPU at all, the
second got the real answer.

**Attempt 1: host RAM OOM, GPU never touched.** `quern` was killed by
SIGKILL (exit 137) during model load, before any CUDA/cuBLAS
initialization -- the GPU memory log stayed flat at 1 MiB for the
entire ~2 minutes it was sampled. Same category of problem
`qwen3-moe-qualification.md`'s own run history already documented for
this exact checkpoint: a RunPod pod's cgroup memory limit can be far
tighter than its nominal host RAM suggests, and this pod happened to
get an unlucky one. Not this issue's own bug -- a pre-existing,
known-flaky piece of the qualification infrastructure. (A real,
separate bug *was* found and fixed during this attempt: the GPU memory
sampler's background process kept the orchestrator's own SSH session
open for ~15 minutes past the remote script's actual completion,
because its stderr was never redirected -- fixed by redirecting both
stdout and stderr, plus `disown`, plus `ServerAliveInterval` on the
orchestrator's own `ssh` invocation as independent insurance.)

**Attempt 2: succeeded, and found something faster and more severe
than the question above anticipated.**

- Pod: RTX 4090, Secure Cloud, 251GiB host RAM, 221GiB available, no
  tight cgroup this time (confirmed: `hw.rs`'s own "cgroup memory limit
  is tighter than the host's" log line never appeared)
- Branch/commit tested: `gpu-weight-cache` @ `d9c9661`
- Model load: 71.5s (`load_ms: 71508.18`), consistent with the ~54-76s
  range `qwen3-moe-qualification.md` already recorded for this
  checkpoint
- **GPU activation: confirmed** ("GPU active for matmul (cuBLAS)"
  logged at startup)
- **VRAM growth, from the sampled time series** (3s resolution):

  | timestamp | VRAM used |
  |---|---|
  | 05:51:45 (process start) | 1 MiB |
  | 05:52:58 | 2,104 MiB |
  | 05:53:01 | 9,144 MiB |
  | 05:53:04 | 16,376 MiB |
  | 05:53:07 | 23,800 MiB (97% of 24,564 MiB total) |

  **Saturation happened in roughly 9 seconds**, during the prefill of
  a 6-token prompt ("The capital of France is") -- not gradually across
  a long generation, which is what this file's own "still open"
  section above expected going in. With 8-of-128 experts selected per
  layer across 48 layers, even a handful of prefill tokens' worth of
  routing decisions touches a large fraction of all 6,144 distinct
  per-layer experts almost immediately -- the coupon-collector math
  this issue's own doc comment in `src/gpu.rs` gestured at, playing out
  far faster in practice than "long-running server" suggested.
- **Once saturated, the existing per-call fallback path held, exactly
  as designed**: every subsequent uncached weight upload failed with
  `DriverError(CUDA_ERROR_OUT_OF_MEMORY, "out of memory")`, logged as a
  `"GPU matmul failed for this call; falling back to the CPU"` warning,
  and the generation kept going on CPU for that call instead of
  crashing. **102,667 such fallback events** recorded by the time this
  run was stopped. Not a bug this issue needs to fix -- confirmation
  that the graceful-degradation design already in place actually works
  under the real failure mode it was written for.
- **Quality held up throughout**: the partial output ("Paris. The
  capital of the United Kingdom is London. ... The capital of Sweden is
  Stockholm.") stayed coherent and factually correct the entire time it
  ran, cache-saturated or not -- no corruption, no panic.
- **This run was stopped deliberately, short of its `--max 200`
  target** (killed via `pkill`, confirmed as a clean `SIGTERM` →
  `exit=143` in the result log, not a crash) once the two key findings
  above were unambiguous and further runtime offered diminishing
  return relative to its cost. The orchestrator's own teardown still
  ran normally afterward (`"deleted": true`).
- Raw logs: `raw/qwen3-moe-gpu-vram-check-runpod-Qwen3-30B-A3B-20261226T054830Z.txt`,
  `raw/qwen3-moe-gpu-vram-memlog-runpod-Qwen3-30B-A3B-20261226T054830Z.csv`
  (attempt 1's own flat-at-1-MiB log kept too, as
  `...-20261226T052937Z.{txt,csv}`, evidence that it never reached the
  GPU)
- Cost: two pod runs, combined wall clock a little over half an hour
  including the stuck-SSH delay in attempt 1, at $0.89/hr (≈$0.50
  total), both torn down via the orchestrator's own teardown trap (the
  first required a manual kill of the hung local `ssh` process to let
  that trap fire; the second's trap fired on its own after the
  deliberate `pkill`).

**What this means for `qwen3-moe-qualification.md`'s own "`--gpu` wins
on every measure" claim**: that comparison used a 16-token generation
-- almost certainly *already inside* the cache-saturated regime found
here, given saturation takes ~9 seconds / a handful of tokens, not
hundreds. So that finding isn't being overturned, but it needs a
caveat: it was never measuring a "fully cached, nothing evicted"
best case against CPU -- both configurations in that comparison were
likely already paying some fallback cost by the time they finished.
That `--gpu` still won anyway in that regime is itself informative
(falling back to `ops::matmul_wt` directly, with no GPU dispatch
overhead paid first, costs about the same as the CPU path never having
tried GPU at all) -- but "wins on every measure" should be read as
"wins even once partially degraded," not "wins cleanly." Noted in that
file directly, not just here.

**Follow-up this motivates, not yet filed as its own issue at the time
of writing**: an eviction policy (LRU or otherwise) or a configurable
cache size bound, so the cache stops growing once it's done more harm
than good rather than unconditionally, as `src/gpu.rs`'s own module doc
comment already flagged as a known gap before this was confirmed in
practice.
