# Benchmarks and qualification results

Where results from running `quern` get written up, once there's an
actual result to write — usually on hardware this project's own dev
machine doesn't have, but not exclusively: a result measured locally
(e.g. `continuous-batching.md`'s CPU throughput numbers) belongs here
too, when it's a real finding worth keeping rather than a one-off check.
Not a running log of every benchmark ever run (that's what `raw/` and
the commit history are for) — one file per distinct question, kept
short, updated in place as new runs supersede old ones rather than
appended to forever.

This directory exists because of a standing piece of feedback: a GitHub
issue is for a discrete, closeable piece of work, not for "remember to
write results down later" — that belongs here instead, as a memory-note
habit, not as its own issue (issue #68 was opened, then closed, over
exactly this distinction).

**[`performance-summary.md`](performance-summary.md)** is the one-table
answer to "what's the current throughput for model X, and on what
hardware" — one row per model, updated in place as new runs supersede
old ones, maintained as new models get `--gpu` support or get
re-measured. Start there for a cross-model comparison; the files below
are each one question's full story.

## Files

- [`performance-summary.md`](performance-summary.md) — the maintained cross-model
  table (see above) — not a per-issue write-up, kept separate from the
  list below.
- [`gpu-wired-forward-pass-qwen2-llama.md`](gpu-wired-forward-pass-qwen2-llama.md) — issue #85's end-to-end GPU
  wiring for `arch/qwen2.rs` and `arch/llama.rs` (mirroring #77's own
  `qwen3.rs` wiring, reusing #84's weight cache from the start — no
  separate uncached measurement needed here). **Run, on RunPod** —
  correctness: byte-identical CPU vs. `--gpu` on all three checkpoints
  tested (`Qwen2.5-0.5B`, `Llama-3.2-1B`, and a larger, out-of-scope
  cut, `Llama-3.1-8B`). Throughput: `--gpu` wins on both prefill and
  decode at every size tested, decode speedup growing with model size
  (1.19x → 1.26x → 1.73x). Also answers a second question on the same
  hardware: `--quantize` combined with `--gpu` is ~3.3-3.7x **slower**
  than the default BF16 cache combined with `--gpu` — confirms, not
  contradicts, the README's own "`--quantize` is a RAM optimization,
  not a speed one" note.
- [`gpu-offload-cuda.md`](gpu-offload-cuda.md) — issue #61's real-GPU correctness check: does
  `gpu::GpuMatmul::matmul_wt`'s cuBLAS call produce correct numbers on an
  actual CUDA device? **Passed**, on RunPod — see that file.
- [`qwen3-moe-qualification.md`](qwen3-moe-qualification.md) — issue #65's MoE forward pass, against a
  real `Qwen3-30B-A3B`/`Qwen3-235B-A22B` checkpoint: does it load, run,
  and generate coherent text, does the "~3B active of 30B total"
  throughput claim hold up, and (issue #77) does `--gpu` help? **Load+run
  passed**, on RunPod, confirmed three independent times, including a
  real `load_ms` measurement (~76s for 57GB of weights); the "~3B
  active" throughput claim does **not** hold up as fast as hoped
  (~0.1-0.3 decode tok/s, slower than a similarly-active-param dense
  model). A controlled same-pod CPU-vs-`--gpu` comparison found `--gpu`
  wins on load, prefill, *and* decode here — unlike the dense
  `Qwen3-0.6B` case, where it lost on decode. The quality battery
  (`qualify.py`, issue #86) has since passed against this checkpoint
  too, all 6 steps, once #99/#101/#111/#116's GPU MoE throughput work
  made it practical in one sitting — see that file's own
  "`qualify.py` quality battery" section. Two of six earlier runs got
  OOM-killed on a too-tight per-pod cgroup memory limit, which also
  surfaced and fixed two real bugs in this qualification's own
  scripts — see that file for all six runs.
- [`gpu-wired-forward-pass.md`](gpu-wired-forward-pass.md) — issue #77's end-to-end GPU wiring
  (`src/qwen3.rs` only, via `gpu::Matmul`): does `--gpu` produce the
  same tokens as the CPU path, and is the per-call host↔device transfer
  cost actually worth paying? **Run, on RunPod** — correctness passed
  (byte-identical output); throughput, *as measured before issue #84's
  weight cache*, was mixed on `Qwen3-0.6B` (`--gpu` prefill faster,
  `--gpu` decode slower). **Superseded for decode by #84** (see
  `gpu-weight-cache.md`) — kept as the honest record of what was true
  before that fix, not deleted, but no longer describes `qwen3.rs`'s
  current behavior.
- [`continuous-batching.md`](continuous-batching.md) — issue #64's `forward_batch` (Qwen3 only):
  does batching several in-flight requests' decode steps into one call
  produce the same tokens as running them unbatched, and does it
  actually help throughput over #20's own concurrent-but-unbatched
  serving? **Correctness: pass.** Throughput, measured locally (no
  cloud needed, small model, no GPU involved): a reproducible
  **regression** on CPU. Issue #88 parallelized the first identified
  suspect (`ops.rs`'s elementwise kernels — `rmsnorm`, residual/bias
  adds — weren't rayon-parallel the way `matmul`/`matmul_wt` are) and
  confirmed, by re-measuring, that it wasn't the real cause: the gap
  barely moved. Issue #90 then instrumented `run_batcher` itself
  (per-batch and per-step timing) instead of guessing a third time,
  and found the real cause: a pre-existing dispatch-heuristic mismatch
  in `matmul`/`matmul_wt` (predates #64/#88) that batching's
  `t == batch_size` calls expose when `--threads` exceeds the batch
  size — measured as catastrophically worse (not just somewhat worse)
  in that specific configuration. Issue #92 fixed it and re-measured
  the same table to confirm, not assume, it worked: the worst case
  improved ~1.6–1.7x, but **the overall conclusion didn't flip** —
  `--continuous-batching` is still slower than plain `--max-concurrent`
  at every `--threads` value tested, just no longer catastrophically
  so at any of them. The GPU case (plausibly more favorable, per
  `gpu-wired-forward-pass.md`'s own finding about per-call transfer
  cost) is untested, a real gap, not assumed either way.
- [`gpu-weight-cache.md`](gpu-weight-cache.md) — issue #84's device-side weight cache
  (`src/gpu.rs`'s `GpuMatmul::matmul_wt_cached`, `qwen3.rs`'s only entry
  point into the GPU path as of this change): does a cache hit still
  match the CPU, does skipping the repeated `w` upload actually move
  throughput, and does the cache's unbounded growth actually threaten
  VRAM on the MoE checkpoint? **`Qwen3-0.6B`: run, on RunPod** —
  correctness passed, and throughput is a real win, not just "less
  bad": `--gpu` now wins on *both* prefill (~2.5x) and decode (~4.4x,
  same pod/comparison), flipping `gpu-wired-forward-pass.md`'s own
  decode-is-slower finding for this model. **`Qwen3-30B-A3B`: run, on
  RunPod — the VRAM risk is real, and faster than expected**: the cache
  saturates the RTX 4090's 24GB in ~9 seconds, during the prefill of a
  6-token prompt — not gradually over a long session. The existing
  per-call fallback path degrades gracefully once that happens (102,667
  CPU fallbacks logged, no crash), but throughput reverts to roughly
  CPU speed past that point. Motivated issue #96 (a shared, bounded
  LRU cache for both this and the host-RAM weight cache) — see that
  file for the full numbers.
- [`gpu-weight-cache-lru-eviction.md`](gpu-weight-cache-lru-eviction.md) — issue #96's GPU-side fix (PR #97;
  the host-RAM side is split off into #98): a
  generic `BoundedCache` (new `src/cache.rs`, not an `lru`-crate
  dependency — see its own doc comment for why) replacing the
  unconditional growth `gpu-weight-cache.md` found above, sized to
  `--max-vram-pct` percent of the device's free VRAM via `cudarc`'s
  `mem_get_info`. Also documents a real concurrency hazard raised and
  addressed mid-implementation (not found after the fact): a cache hit
  hands a caller a cloned `Arc`, so a second thread can legally evict
  that same entry while the first is still mid-call on it under
  `--continuous-batching`/`--max-concurrent` — memory-safe either way
  (the `Arc` itself keeps the device buffer alive), but it can make
  this cache's own budget bookkeeping undercount what's genuinely
  resident. `insert_if_idle`'s `Arc::strong_count`-based eviction
  preference narrows, not eliminates, that gap. **Built and
  locally verified (unit tests, the full real-model battery, clippy)
  and confirmed on real GPU hardware (RunPod, RTX 4090)**: VRAM
  plateaus at 21,304 MiB (the configured budget plus uncached
  activation buffers/context overhead) instead of saturating, and the
  fallback storm is gone entirely (0 events vs. #84's 102,667) across
  a full 200-token run.
- [`host-ram-weight-cache.md`](host-ram-weight-cache.md) — issue #98's host-RAM-side fix (the other
  half of #96's split): the same `BoundedCache` shape, now
  `Arc<Vec<f32>>`-valued and behind a `Mutex`, replacing
  `safetensors.rs`'s old all-or-nothing BF16 decode cache. **Correctness
  verified locally** (new unit tests, full real-model battery across all
  5 families, clippy) — no cloud hardware needed, this is CPU/RAM-only.
  The `Mutex`'s own cost was measured two ways: a real `quern serve`
  before/after comparison came back inconclusive (this machine's
  background noise swamped the signal, sign flipped across 3 runs); an
  isolated microbenchmark of just the lock showed a real, large slowdown
  under heavy contention (up to 87x at 14 threads) but also why that
  doesn't apply here — it only shows up at a call rate several orders of
  magnitude above what a real forward pass ever reaches, since each real
  call is followed by milliseconds of matmul, not another lock
  acquisition microseconds later.
- [`moe-grouped-expert-matmul.md`](moe-grouped-expert-matmul.md) — issue #99's grouping of MoE expert
  matmuls by selected expert *within one batch call*: does it speed up
  real `Qwen3-30B-A3B` decoding, and does real top-8-of-128 routing
  produce enough same-expert overlap for it to matter? **Run, on RunPod —
  2.62x faster** per batched decode step at `batch_size=4`, identical
  output before and after. Caveat: measured with 4 identical
  prompt/seed/temp requests (100% same-expert overlap, the best case);
  real mixed traffic would likely see a smaller but still real win.
  Opened issue #101 for the case this doesn't touch: a single, unbatched
  request's own decode step, with no other token to group against.
- [`moe-single-token-batched-gemm.md`](moe-single-token-batched-gemm.md) — issue #101's answer to that: batch
  one token's own 8 selected experts via `cublasSgemmBatched` (pointer-
  array batched GEMM, called via raw FFI since `cudarc` doesn't safely
  wrap it) instead of 8 separate small matmul calls. **Correctness: run,
  on RunPod — passed** (`moe_single_token_batched_gpu_matches_cpu` against
  real GPU hardware). **Throughput: a wash, not a win** — 1.05 vs. 1.06
  decode tokens/sec, within run-to-run noise. The ~13,700x gap between
  this model's measured decode speed and its theoretical GPU compute-
  bound cost is real and still unexplained for this specific code path —
  reducing matmul call count by ~3x was never going to close a gap that
  large; the real bottleneck is elsewhere, not yet profiled.
- [`single-request-gpu-decode-profile.md`](single-request-gpu-decode-profile.md) — issue #103's answer to that:
  instrument (per-step, per-category, GPU upload/gemm/dtoh split, RAM
  decode/lock split) and profile that same single-request decode step
  on real GPU hardware instead of guessing a third time. **Found it: the
  host-RAM BF16->F32 decode cache, not the GPU.** `ram_cache_hits=0` for
  the entire run — every one of ~1,587 weight tensors per token was a
  full decode, none ever reused, accounting for ~87% of a step's wall
  time (GPU upload+GEMM+copy-back together: under 5%). Confirmed directly
  in the code why a GPU cache hit doesn't help: the RAM-side decode runs
  *unconditionally*, before the GPU cache is even checked. Caveat: the
  0% hit rate itself is specific to this run's unusually RAM-constrained
  pod (62GB nominal, vs. ~500GB nominal on earlier runs against the same
  checkpoint) — RunPod's own provisioning doesn't guarantee a fixed RAM
  size for a given GPU type. (Issue #109: the first published version of
  this per-category table summed to 1,539, 48/step short — fixed and
  reconfirmed on real hardware.) Opened issues #106 (skip the RAM decode on
  a GPU cache hit) and #107 (size the RAM budget against the model's
  real working set instead of a flat percentage).
- [`gpu-cache-hit-skips-ram-decode.md`](gpu-cache-hit-skips-ram-decode.md) — issue #106's fix: `gpu.rs`'s
  cached-matmul functions (single-call and batched) now take `w` as a
  closure, only invoked on an actual GPU cache miss, instead of an
  already-materialized slice the RAM decode had to produce
  unconditionally on every call. **Run, on RunPod, same setup as
  #103/#109 — confirmed, not just estimated**: steady-state step time
  dropped from ~6,049ms to ~3,028ms (~2.0x), and per-category RAM
  misses dropped roughly in proportion to each category's own GPU
  hit rate — `router` eliminated entirely (48→0/step), `experts` (the
  dominant category) roughly halved (1,152→478/step), `attn` down
  ~2.3x for its GPU-dispatched tensors specifically, while categories
  with no GPU path at all (`embed`, `mlp_norm`) were correctly
  unaffected. Total RAM misses/step: 1,587→672, ~2.4x fewer.
- [`embed-row-only-decode.md`](embed-row-only-decode.md) — issue #112's fix: the embedding lookup
  now reads/decodes just the one row a token actually needs
  (`SafeTensors::get_f32_row`, bypassing `ModelWeights::Cached`'s
  whole-tensor cache entirely) instead of the whole embedding matrix.
  **Built and locally verified** (three new tests, including one that
  asserts the RAM cache registers zero hits/misses for a row read; the
  full real-model battery; clippy — actually *improved* the warning
  baseline by 1, fixing two pre-existing lints in code this patch
  already touched). No dedicated real-hardware re-profile: #106's own
  run already measured `embed`'s remaining cost (~630ms/step) closely
  enough that this fix's effect is implied by those numbers rather
  than needing a fresh cloud run to re-confirm from scratch.
- [`bf16-native-gpu-gemm.md`](bf16-native-gpu-gemm.md) — issue #111's fix: a BF16-on-disk weight is
  uploaded to the GPU as its raw 16-bit pattern (halving that weight's
  VRAM footprint once cached), widened to `f32` with a tiny CUDA kernel
  compiled at runtime via `nvrtc` and run **on the device itself**, then
  fed through the same `f32` `cublasGemm` call the rest of this module
  already uses — for the ~38% of calls that are a genuine GPU cache
  miss, the complement of #106's own ~62% cache-hit fix. **The first
  attempt (raw `cublasGemmEx` FFI with a mixed BF16/F32 operand pair)
  was run on real hardware and failed outright**
  (`CUBLAS_STATUS_NOT_SUPPORTED` on every call, cascading to a VRAM/OOM
  pressure the user spotted on the RunPod console) — cuBLAS's own
  BF16 support requires both input operands to share the type, which
  research confirmed from multiple independent sources. The device-side
  widening kernel above is the fix that followed from that finding.
  Run on real hardware, it confirmed the cuBLAS fix itself works (zero
  `CUBLAS_STATUS_NOT_SUPPORTED`), but surfaced a *second* real bug:
  `CUDA_ERROR_OUT_OF_MEMORY` 47,832 times, from a ratchet in the
  shared-VRAM-budget formula #111 itself introduced, found by
  re-deriving the math rather than another cloud run: `already_used_by_both
  + free_bytes * pct / 100` drifts the effective VRAM ceiling from
  `pct`% of total towards *all* of it as the two caches grow, instead
  of staying pinned; the fix, `(free_bytes + already_used_by_both) *
  pct / 100`, is stable under the caches' own growth but still reacts
  to everything else that changes how much VRAM is free. That fix was
  itself run on real hardware and surfaced a third real bug, this one
  independent of the first two: each of the two caches applied the
  combined ceiling as if it were its own, letting either cache alone
  grow to the full shared allowance regardless of what the other
  already held, so the two could sum to roughly double the intended
  ceiling, confirmed from that run's own numbers (27.6 GiB uploaded
  cumulatively against a 24.7 GiB device). Fixed by subtracting the
  other cache's current usage before handing a cache its own budget.
  **Locally verified** (4 new unit tests for the ratchet formula,
  runnable without a device; a new regression assertion in the
  existing shared-budget GPU-only test; clippy confirmed unchanged
  from `main`'s own current baseline). **Confirmed fixed on real
  hardware**: a fourth RunPod run against the same scenario was a
  clean pass -- zero `CUDA_ERROR_OUT_OF_MEMORY`, zero
  `CUBLAS_STATUS_NOT_SUPPORTED`, and `decode_tokens_per_sec=0.69`, the
  best result on this scenario of any run in this chain (better than
  #106's own 0.32 baseline). Scoped to the single-call GPU path only
  (q/k/v/o, router, `lm_head`, `swiglu`'s three calls); the batched
  MoE expert-matmul path is split off into issue #116.
- [`moe-batched-native-bf16-gemm.md`](moe-batched-native-bf16-gemm.md) — issue #116's extension of #111's
  own fix to the *batched* MoE expert-matmul path (#101), deliberately
  left out of #111 itself since the batched equivalent of the cuBLAS
  call that issue found broken for mixed BF16/F32 wasn't confirmed
  safe. Reuses the existing `cublasSgemmBatched` call unchanged and
  widens each batch index's BF16 bits on-device first, instead of
  risking a fourth unverified cuBLAS entry point. **Confirmed on real
  hardware, three times**: two RTX 4090 runs (`moe_ms` dropped ~22x,
  overall throughput ~14-15x vs. #111's own baseline, `experts`
  category RAM-misses confirmed at zero on every run — the mechanism
  proof) and one H100 80GB run (`decode_tokens_per_sec=8.34`, *lower*
  than either 4090 run, and `moe_ms` essentially unchanged despite
  H100's far higher raw compute — evidence `moe`'s remaining cost
  isn't compute-bound). All three runs generated identical,
  deterministic, factually-correct text on the same prompt/seed,
  including one 60-token run. A real VRAM-size confound between the
  compared runs (RunPod doesn't guarantee a fixed VRAM size per
  `--gpu-id`) and a token-count mismatch on the H100 run are both
  called out explicitly in that file, not glossed over — the
  headline multipliers above are real but not from a fully controlled
  A/B. `attn_ms` is now the next-largest category (30-43% of the
  step) and its own weight cache shows zero misses, meaning it's
  CPU-bound compute (RoPE/QK-norm/attention), not something this
  issue's own fix touches.
- [`gpu-int8-widen-qwen3-diagnostic.md`](gpu-int8-widen-qwen3-diagnostic.md) — issue #118's fix (upload the
  raw int8 bytes under `--quantize`, widen to `f32` on-device,
  mirroring #111's BF16 path) plus the two real-hardware bugs found
  chasing why the first two attempts at it measured **no improvement
  at all**: a widening-kernel launch that silently failed and fell
  back to the old slow path for any weight with >65535 rows
  (`lm_head`), and `ModelWeights::get_f32_row` dequantizing a
  quantized tensor's *whole* table just to read one row — the real
  dominant cost (~437ms/token on its own, dwarfing everything else).
  **Confirmed on real hardware**: `Qwen3-0.6B`'s `--quantize` decode
  now matches BF16 exactly (84.00 vs 84.52 tok/s, no measurable
  slowdown), up from the ~3.3-3.7x this file's own earlier numbers
  showed. `Qwen2.5-0.5B`/`Llama-3.1-8B-Instruct` still show the old
  slowdown after the same fixes — traced to a *different*, pre-existing
  cause (their `lm_head`'s hand-rolled CPU loop, never wired to the GPU
  cache at all) now squarely issue #121's scope, not this one's.
- [`moe-int8-vram-residency-qwen3-30b.md`](moe-int8-vram-residency-qwen3-30b.md) — tests #118's own
  original motivation directly: does int8's smaller GPU-cache
  footprint let more of `Qwen3-30B-A3B`'s MoE experts stay resident
  under VRAM pressure (fewer cache misses) than BF16? **No** — on an
  A100 80GB at a constrained `--max-vram-pct 50`, BF16 and
  `--quantize` show essentially the same cache hit rate (94.6% vs
  94.8%, within noise), and `--quantize` ends up ~1.2x *slower*
  (10.07 → 8.40 decode tok/s), not faster. Eviction here is driven by
  genuinely first-touch expert routing each decode step, not by
  distinct experts failing to fit — a smaller per-entry footprint
  doesn't help that. Don't reach for `--quantize` as a VRAM-pressure
  mitigation for MoE models expecting fewer cache misses.
- [`gpu-lm-head-qwen2-llama.md`](gpu-lm-head-qwen2-llama.md) — issue #125/PR #126's
  fix: `qwen2.rs`'s/`llama.rs`'s tied-embedding `lm_head` was a
  hand-rolled CPU-only loop, missed by #85's own GPU wiring. Routed
  through the same `gpu::Matmul::matmul_wt_cached_bf16_or_f32`
  dispatcher every other weight already used. **Large, consistent
  decode speedup on real hardware**: ~12.9x-17.6x plain `--gpu`,
  ~42.4x-43.4x `--gpu --quantize` (closing the long-standing
  `--quantize` decode penalty `gpu-wired-forward-pass-qwen2-llama.md`
  tracked across three follow-ups, as a side effect). Byte-identical
  output on all four base-vs-PR pairs; VRAM delta (+640 to +1408 MiB,
  caching the embedding table on GPU for the first time) stays well
  within budget at these model sizes.
- [`moe-expert-selection-skew.md`](moe-expert-selection-skew.md) — issue #161's
  "measure before you build" step for #113's frequency-aware-eviction
  idea: is real MoE expert selection skewed enough for a GDSF-style
  policy to beat plain LRU, or close enough to uniform that it
  wouldn't help? New opt-in instrumentation
  (`QUERN_LOG_EXPERT_PICKS=1`, `qwen3.rs`'s `expert_picks`) plus a
  diagnostic across **eight different-topic prompts** (not #116's
  single Mars prompt, which can't separate topic-locality from real
  frequency skew). **Run, on RunPod, H100 80GB** — selection is close
  to uniform (merged per-layer top3_share: 6.6-14.8%, median 11.2%;
  every layer touches 101-124 of 128 experts across just 8 prompts).
  **Recommendation: close #161 as "measured, not worth it"** rather
  than writing the eviction-policy code.
- [`coding-agent-battery-qwen3-30b-a3b.md`](coding-agent-battery-qwen3-30b-a3b.md) — issue #141's
  prerequisite check ahead of #134 (a brand-new architecture,
  `gpt-oss-20b`, meant specifically to help coding/dev agents): is a
  model this project *already* supports well actually good at being one?
  Five scenarios (file edit, a dependent multi-tool call, a tool-call
  error, long context, completion signal), run against real hardware.
  **4/5 passed on both LangChain and ADK**, identical pattern on both
  frameworks — the one failure, `file_edit`, is a real model-quality gap
  (describes the edit correctly, never calls `write_file`), not a wiring
  problem.
- [`agent-examples-multi-step-qwen3-30b-a3b.md`](agent-examples-multi-step-qwen3-30b-a3b.md) — issue #140's
  three remaining gaps beyond #141's five: parallel/concurrent tool
  calls, sub-agent delegation, and a longer-horizon
  "research-and-summarize" task — checked against the same
  already-supported model rather than waiting on #134. **6/7 (LangChain)
  and 5/7 (ADK)** on the extended seven-scenario battery (reproduces
  #141's own `file_edit` failure again; `parallel_tool_calls` passed on
  LangChain but failed on ADK, which hallucinated a wrong answer instead
  of reading the needed file); **real sub-agent delegation passed on
  both frameworks** (LangChain hand-rolled, ADK's native
  `mode="single_turn"`).
- [`raw/`](raw/) — the unedited log output `run_gpu_qualification.sh` downloads
  from each run, one file per run, timestamped and tagged by provider in
  the name (`-runpod-`, or `-gcp-`/untagged for the two kept for future
  use). The `.md` files above are the write-up; `raw/` is the evidence
  a write-up references, not something to read on its own.

## How a result gets here

1. A cloud run happens — **`cloud/runpod/README.md` is the default
   platform for this** (issue #61's own first real result came from
   there, after AWS and GCP both blocked on a new/low-usage account's
   GPU quota defaulting to `0`; see `gpu-offload-cuda.md` for the full
   trail). `cloud/aws/`/`cloud/gcp/` are kept for whenever a concrete
   reason to use a hyperscaler specifically comes up, not as an
   equally-likely default. Either way, it's
   `run_gpu_qualification.sh`, or later whatever script ends up
   qualifying a bigger model (#65's MoE work, once that exists).
2. Its raw log lands in `raw/`.
3. The relevant `.md` file here gets updated by hand: what was tested,
   on what hardware, what the result was, and — important — whether it's
   still current or superseded by a later run. A stale, unlabeled
   benchmark is worse than no benchmark.
