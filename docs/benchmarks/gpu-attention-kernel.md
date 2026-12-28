# GPU causal-attention kernel: correctness + throughput (issue #153)

**Status: RUN, on real hardware, 2026-12-28 — PASS.** Kernel
correctness: **pass** (matches `ops::causal_gqa_attention` across
plain MHA/GQA/MQA and across prefill + incremental decode). Decode
throughput at a moderately long context on dense `Qwen3-0.6B`:
**prefill ~18.6x faster, decode ~4.5x faster, wall time ~6.3x faster**
than `main`'s CPU attention path, both runs under `--gpu`.
`--continuous-batching` concurrency smoke check on Qwen3 (the one call
site that now launches this kernel concurrently across batched items):
**pass**, two concurrent requests, no crash, no hang. **Follow-up,
2026-12-28**: repeated the same decode-throughput comparison on the
much bigger MoE `Qwen3-30B-A3B` — still a real win, but far smaller
(**~1.75x prefill, ~1.27x decode**), because per-expert routing/SwiGLU
matmuls (already GPU-bound in both branches) dominate per-token cost
at this scale far more than attention does. Also repeated on dense
`Llama-3.1-8B` — a large win again (**~11.1x prefill, ~2.0x decode,
~5.5x wall time**), between the small-dense and MoE results. See
"Follow-up: Qwen3-30B-A3B" and "Follow-up: Llama-3.1-8B" below.

## Question being answered

1. **Does the new kernel actually match the CPU reference?**
   `causal_gqa_attention_matches_cpu_on_random_input` (`src/gpu.rs`)
   only ever *runs* its assertions on a machine with a real CUDA
   device — this is the first time it has.
2. **Does moving attention to the GPU actually help**, or does the
   per-call host↔device transfer cost (the same question
   `gpu-wired-forward-pass.md` asked of the matmul path) eat the gain?
   Issue #153's own motivation is that CPU attention cost grows with
   context length while everything else routed through `--gpu` doesn't
   — so this is measured at a prompt long enough for that to actually
   show up, not a short one where matmul dominates either way.
3. **Is the new concurrent-kernel-launch path safe?** Qwen3's
   `forward_batch` calls this kernel from inside a `rayon`
   `par_iter_mut` across batched items — under `--continuous-batching`
   with 2+ real concurrent requests, this is the first time a
   non-cuBLAS kernel in this codebase is launched that way (see
   `gpu.rs`'s own doc comment on issue #153 for why that's believed
   safe, following the same sharing assumptions `--max-concurrent`
   already relies on for cuBLAS). A smoke check, not a load test.

## How to run this

```bash
cloud/runpod/run_attention_gpu_qualification.sh [base-branch] [new-branch]
# defaults: base-branch=main, new-branch=this repo's current branch
```

Provisions a pod, clones and builds both branches `--release --features
gpu`, runs the attention kernel's own correctness test (plus the full
`gpu::` suite, informationally — see `remote/attention_gpu_check.sh`'s
own comment on two unrelated pre-existing flaky tests it doesn't gate
on), runs the same long-prompt decode on both branches under `--gpu`,
runs the `--continuous-batching` smoke check against the new branch,
downloads the result log to `docs/benchmarks/raw/`, and always tears
the pod down on exit — same shape as every other
`cloud/runpod/run_*_qualification.sh` script.

## Result

- Date: 2026-12-28
- Pod: RTX 4090, Secure Cloud, `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`
- Branches: `main` @ `ead15ba` vs. `issue-153-gpu-attention` @ `b7bb6f3`
- Checkpoint: `Qwen3-0.6B`

### Kernel correctness

`causal_gqa_attention_matches_cpu_on_random_input` covers plain MHA
(`kv_heads == heads`), GQA (`kv_heads < heads`) and MQA
(`kv_heads == 1`), each across a simulated 3-token prefill then two
1-token decode steps (exercising both `GpuKvCache`'s resync path and
its common in-sync-with-room append path) — **pass** on a real RTX
4090, within the test's `1e-3` float tolerance.

A real bug was found and fixed by this run, not just confirmed absent:
the first attempt failed with `"causal GQA attention GPU kernel
unavailable (nvrtc)"`. Isolated (by temporarily printing the swallowed
`nvrtc` error) to `nvrtc`'s default headerless compile having no
`<cfloat>`/`<math_constants.h>`, so the kernel's `-INFINITY` literal
didn't compile at all (`NVRTC_ERROR_COMPILATION`, `identifier
"INFINITY" is undefined`) — meaning every previous local build-only
check (no `nvrtc` available at all on a no-CUDA dev machine) had no way
to catch this; it degraded silently to the CPU fallback every single
call instead of ever actually running the kernel. Fixed by using
`-3.402823466e38f` (`-FLT_MAX`) instead, exactly equivalent here since
every real score is a finite dot product times `scale`. Re-run after
the fix: **pass**.

Also observed on the same pod, **unrelated to this change**: two
pre-existing tests (`f32_and_bf16_weight_caches_share_one_live_vram_budget`,
`f32_bf16_and_int8_weight_caches_share_one_live_vram_budget`) failed by
a handful of bytes — two `mem_get_info()` calls milliseconds apart
disagreeing slightly on free VRAM on this particular pod. Reproduced
with `--test-threads=1` too, so not a scheduling race within this
process. Not investigated further here: both predate this issue, and
neither is about attention.

### Decode throughput, long context

Prompt: "The quick brown fox jumps over the lazy dog, and then runs
away quickly into the forest. " × 40 (761 prefill tokens). `--seed 42
--temp 0 --max 32`, `--gpu` on both sides.

| | prefill tok/s | decode tok/s | wall time |
|---|---|---|---|
| `main` (CPU attention even under `--gpu`) | 15.95 | 6.83 | 57.8s |
| `issue-153-gpu-attention` (GPU kernel) | **296.74** | **30.55** | **9.1s** |

**~18.6x faster prefill, ~4.5x faster decode, ~6.3x faster wall time.**
Matches the issue's own premise directly: this prompt length was
chosen specifically because `main`'s CPU attention path
(`ops::causal_gqa_attention`) has no `rayon` parallelism at all (see
`qwen3.rs`'s own comment on this — only `matmul`/`matmul_wt` do) and is
`O(context²)` single-threaded, so its cost dominates increasingly as
context grows; a first attempt at this comparison used a 300-repeat
(~6000 token) prompt and had to be killed by hand after several minutes
of a single CPU core grinding through it without finishing — 40 repeats
is long enough to show the effect clearly without the baseline's own
pathological slowness becoming the thing being measured. Decode's
smaller multiplier than prefill's is expected: prefill processes the
whole long prompt's attention in one call (`O(n²)` all at once),
whereas each decode step after that only attends over a context that's
already been rotated onto (mostly) the GPU's own device-resident
`GpuKvCache` — still a real, large win, just not quite prefill's.

### Continuous-batching concurrency smoke check

`quern serve --model-dir models/Qwen3-0.6B --gpu --continuous-batching
--max-concurrent 4`, two concurrent `POST /v1/chat/completions`
(`max_tokens: 40` each) fired together. **Both completed cleanly** (no
crash, no hang), coherent (if truncated mid-"thinking" at the token
cap) output from both. Confirms the new concurrent-kernel-launch path
(`qwen3.rs`'s `forward_batch`, `par_iter_mut` across ≥2 batched items —
see `gpu.rs`'s own doc comment for why no new locking was added for
this) is stable in practice, not just type-checked — a smoke check, not
a throughput claim; a real `--continuous-batching` load benchmark
remains open future work if it's ever needed.

- Raw logs: `raw/attention-gpu-check-runpod-20261228T111107Z.txt` (the
  automated run, through the point its first version's test-gating
  aborted it — see that script's fix in this same PR),
  `raw/attention-gpu-check-runpod-20261228T112500Z-manual.txt` (the
  rest: kernel fix verification, the throughput comparison, the
  concurrency check — run by hand against the same pod's already-built
  binaries once the automated script's premature abort was diagnosed,
  to avoid re-provisioning)
- Cost: three pod sessions on this issue (one automated run that
  aborted early on the test-gating bug above; one short diagnostic run
  to isolate the `nvrtc`/`INFINITY` failure; one that completed the
  throughput + concurrency checks by hand) at $0.89/hr, each a few
  minutes — a few tens of cents total.

## Follow-up: Qwen3-30B-A3B (MoE)

**Status: RUN, on real hardware, 2026-12-28 — PASS, smaller win than
the dense case.** The check above only ever covered dense
`Qwen3-0.6B`; this repeats the same before/after decode-throughput
comparison on `Qwen/Qwen3-30B-A3B` (the MoE checkpoint this project's
own `gpu-wired-forward-pass.md` already used for a "does a bigger
model change the CPU-vs-GPU crossover point" question) to see whether
the attention kernel's win holds up once routing + per-expert SwiGLU
matmuls — already running through `gpu::Matmul` in *both* branches,
per issue #77's own qualification — dominate per-token cost far more
than they do for a small dense model.

- Pod: RTX 4090, Secure Cloud, 150GB container disk (model alone is
  ~61GB)
- Branches: `main` @ `ead15ba` vs. `issue-153-gpu-attention` @ `5fb17b4`
- Prompt: the same "quick brown fox" sentence, 10 repeats (191 prefill
  tokens — shorter than the dense check's 40 repeats, since this
  model's own per-token cost is already large regardless of context
  length; see `remote/attention_gpu_check_qwen3_moe.sh`'s own comment)
- `--max-ram-pct 20` on both runs: the default 50% OOM-killed both
  branches (exit 137) against this pod's ~80GB container memory
  limit — issue #107 already documented this exact model needing a
  lower `--max-ram-pct` on a memory-constrained pod; fixed by using
  the same value that issue already found to work, not a new
  discovery. The first automated run attempt also hit an unrelated
  truncated download (one safetensors shard arrived short); both
  problems and their fixes are logged in full in
  `raw/attention-gpu-check-moe-runpod-20261228T120000Z-manual.txt`.

| | prefill tok/s | decode tok/s |
|---|---|---|
| `main` (CPU attention even under `--gpu`) | 12.02 | 3.55 |
| `issue-153-gpu-attention` (GPU kernel) | **21.05** | **4.52** |

**~1.75x faster prefill, ~1.27x faster decode.** Output
byte-identical between both branches (`diff`, greedy `--temp 0`).
Much smaller than the dense `Qwen3-0.6B` result above — expected, not
a regression: this model's per-token forward pass spends far more
time in MoE routing and per-expert SwiGLU matmuls (dense, cuBLAS-GEMM
work already on the GPU in `main` too) than in attention itself, so
moving attention off the CPU closes a proportionally smaller share of
the per-token wall clock. Kernel correctness and the
`--continuous-batching` concurrency check were not re-run here: both
already verified on real hardware against `Qwen3-0.6B` and don't
depend on model size (the kernel itself is architecture-agnostic;
only Qwen3's `forward_batch` launches it via `rayon`, unrelated to
which checkpoint is loaded).

- Raw logs: `raw/attention-gpu-check-moe-runpod-20261228T120000Z-manual.txt`
- Cost: one pod session, ~1 hour wall time (mostly the ~61GB download
  and two release builds) at $0.89/hr ≈ $0.89.

## Follow-up: Llama-3.1-8B (dense, production-realistic size)

**Status: RUN, on real hardware, 2026-12-28 — PASS.** Repeats the
exact same comparison as the `Qwen3-0.6B` check above (same 40-repeat
prompt, same `--seed 42 --temp 0 --max 64 --gpu`), on
`meta-llama/Llama-3.1-8B` instead — the size flagged as the one that
actually matters for real use, and already used elsewhere in this
project (issue #132's lm_head remeasurement) as a production-realistic
dense checkpoint. Exercises `src/arch/llama.rs`'s own
`self.matmul.causal_gqa_attention` wiring directly, not just Qwen3's.

- Pod: RTX 4090, Secure Cloud, 60GB container disk
- Branches: `main` @ `ead15ba` vs. `issue-153-gpu-attention` @ `69efa8c`
- Checkpoint: `meta-llama/Llama-3.1-8B` (gated, 32 layers, `d=4096`,
  32 heads / 8 kv_heads GQA, 128256 vocab)
- Prompt: same "quick brown fox" sentence, 40 repeats (762 prefill
  tokens), 64 decode tokens — identical to the `Qwen3-0.6B` run above
- Ran clean on the first attempt: no OOM (this model's ~16GB of BF16
  weights fit comfortably within this pod's memory limit even at the
  default `--max-ram-pct 50`, unlike the much bigger MoE checkpoint
  above), no truncated download.

| | prefill tok/s | decode tok/s | wall time |
|---|---|---|---|
| `main` (CPU attention even under `--gpu`) | 13.26 | 3.86 | 74.0s |
| `issue-153-gpu-attention` (GPU kernel) | **146.87** | **7.79** | **13.4s** |

**~11.1x faster prefill, ~2.0x faster decode, ~5.5x faster wall
time.** Output byte-identical between both branches (`diff`, greedy
`--temp 0`). A real, substantial win — between the small dense
`Qwen3-0.6B` result (~18.6x/~4.5x) and the MoE `Qwen3-30B-A3B` result
(~1.75x/~1.27x) above. Decode's smaller multiplier than
`Qwen3-0.6B`'s own is plausible given Llama-3.1-8B's much larger
per-token matmul cost (`d=4096` vs. `Qwen3-0.6B`'s far smaller hidden
size) competing with attention for a share of each decode step's
total time, the same dynamic (just less extreme) as the MoE case
above. Kernel correctness and the `--continuous-batching` concurrency
check were not re-run here, for the same reason as the MoE follow-up:
both already verified on real hardware and don't depend on which
dense family or checkpoint size is loaded.

- Raw log: `raw/attention-gpu-check-llama8b-runpod-20261228T121237Z.txt`
- Cost: one pod session, a few minutes (download + two release builds
  + two generations) at $0.89/hr — well under $0.10.

## What this doesn't cover

RoPE and RMSNorm still run on the CPU (issue #153's own scope: a
separately verifiable follow-up, not assumed free once attention
moved). Gemma (`arch/gemma.rs`) and GPT-2 (`arch/model.rs`) are
untouched — neither holds a `gpu::Matmul` at all yet, so there's no
`CudaContext` for attention to reuse there; wiring either up is a
bigger, different change than this issue's scope. The kernel itself is
deliberately the simple, unfused, one-block-per-`(head, row)` version —
not tiled/warp-optimized for throughput, matching how every GEMM path
in this codebase started (a correct version first, optimized in later,
separate issues once one exists to measure against). A real
`--continuous-batching` *load* benchmark (many concurrent requests,
not just two) for the new kernel specifically remains open future work.
