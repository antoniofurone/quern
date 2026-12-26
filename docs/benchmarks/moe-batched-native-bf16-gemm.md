# Issue #116: extend #111's native BF16 GPU GEMM to the batched MoE path

#111 skipped the *batched* MoE expert-matmul path
(`GpuMatmul::matmul_wt_batched_cached`/`moe_single_token_batched_gpu`,
issue #101) on purpose: `cublasGemmBatchedEx`/`cublasGemmStridedBatchedEx`
(the batched equivalents of the `cublasGemmEx` call #111's own research
found cuBLAS rejects for a mixed BF16/F32 operand pair) weren't
confirmed to behave the same way, and #103 had already identified this
exact path as the dominant per-step cost (the `experts` category) — a
big enough combination of "unverified cuBLAS behavior" and "the hot
path" to deserve its own feasibility check rather than folding it into
an already-large change. This issue is that follow-up.

## Design choice: reuse `cublasSgemmBatched`, don't risk a fourth cuBLAS assumption

`cudarc` 0.19.10 does expose both `cublasGemmBatchedEx` (raw FFI,
`src/cublas/sys/mod.rs`) and a partially-wrapped
`cublasGemmStridedBatchedEx` (`src/cublas/result.rs`) — confirmed
present by reading the crate source directly, not assumed. Neither was
used. #111's own three real-hardware bugs (a cuBLAS type-combination
rejection, then two independent VRAM-budget bugs) all came from
trusting an assumption about cuBLAS or this project's own new
VRAM-sharing code that only real hardware actually falsified — adding
a *fourth* unverified cuBLAS entry point on top of that history, in
the same already-large area of the code, was judged not worth it for
a path that can be sped up a different way with zero new cuBLAS risk.

The fix instead keeps `cublasSgemmBatched` exactly as #101 built it
(independent device pointers per batch index, no contiguous-stride
requirement) and does what #111 already does for the single-call
path: upload each batch index's raw BF16 bits, widen them to `f32` on
the device with #111's own `bf16_bits_to_f32` kernel into an uncached
scratch buffer, per index, then hand the whole batch of now-`f32`
device buffers to the unchanged `cublasSgemmBatched` call. No new
cuBLAS entry point, no new type-combination risk — the only new
code is *what populates* `w_dev` before the batched call, not the
call itself.

## The fix, concretely

- `GpuMatmul::run_batched_sgemm`: the old `matmul_wt_batched_cached`'s
  tail (now shared), extracted to take a pre-resolved
  `w_dev: Vec<Arc<CudaSlice<f32>>>` instead of doing its own upload —
  the `a_batch` upload/dedup-by-pointer-identity, pointer-array
  construction, the `cublasSgemmBatched` call, and the device-to-host
  copy.
- `GpuMatmul::upload_and_widen_bf16`: per batch index, uploads via
  `cached_upload_bf16` (the cache-miss/cache-hit bookkeeping stays
  exactly #96/#97's own), then widens into a scratch `f32` buffer with
  #111's kernel — a deliberately separate copy of #111's own
  single-call `upload_and_widen` logic rather than a shared helper, to
  avoid any risk of regressing that already-hardware-verified method
  while changing this one.
- `GpuMatmul::matmul_wt_batched_cached_bf16_or_f32`: the new public
  entry point. Per batch index, tries the BF16 path (if the widening
  kernel compiled and this tensor is BF16 on disk), falls back to the
  existing `f32` cache (`cached_upload`) otherwise — same per-index
  fallback contract #111's own single-call `matmul_wt_cached_bf16_or_f32`
  already uses, just applied across a batch where different indices
  can take different paths (the `qwen3.rs` wiring below deliberately
  exercises exactly this: a mixed batch, not one uniform dtype).
- The old F32-only `GpuMatmul::matmul_wt_batched_cached` and
  `Matmul::try_matmul_wt_batched_cached` are deleted, not kept
  alongside the new method — nothing called them anymore once
  `qwen3.rs` switched over, and keeping a dead, un-exercised path
  alongside a real one is its own maintenance risk.
- `qwen3.rs`'s `moe_single_token_batched_gpu`: all three batched calls
  (gate/up/down expert projections) build both a BF16-bits closure
  `Vec` and an `f32` closure `Vec` per call, and pass both to the new
  method — this is the actual hot path #103 identified, now routed
  through the same device-side-widen mechanism #111 already proved
  out for the single-call projections.

## Verification

- `cargo build` / `--features gpu`: clean, no warnings, on this
  project's own no-CUDA dev machine.
- `cargo test` (no `gpu`): 147/147, unchanged from `main` — this
  change is either behind `#[cfg(feature = "gpu")]` or, for the
  always-compiled `qwen3.rs` wiring, provably inert without it (the
  new method returns `None` immediately with no device).
- `cargo test --features gpu`: 155/155 (one new GPU-only test, see
  below), all GPU-only tests skip gracefully without a device, same
  as every prior GPU issue in this project.
- New test,
  `matmul_wt_batched_cached_bf16_or_f32_matches_cpu_on_a_mixed_batch`:
  a batch of 4 items **alternating** BF16-on-disk and F32-on-disk
  weights (indices 0/2 BF16, 1/3 F32 — not grouped by dtype), all
  sharing the same activation slice by pointer identity (mirroring
  real usage), compared against a CPU reference computed from the
  same weights, within `1e-3`.
- `cargo clippy --all-targets` (both configs): compared directly
  against `main`'s own current clippy output, not assumed unchanged —
  found and fixed 3 new `type_complexity` warnings (a local
  `Bf16BitsClosure<'s>` type alias in `qwen3.rs`, used for the three
  per-projection closure `Vec`s) and 1 new `too_many_arguments`
  warning (the new method takes 8 parameters, same shape as its
  sibling `matmul_wt_cached_bf16_or_f32`, which already carries the
  same `#[allow(...)]`). After both fixes, both configs' clippy output
  is byte-identical to `main`'s own baseline.

## Real-hardware verification

Three RunPod runs, same `Qwen3-30B-A3B` checkpoint, same prompt
("Tell me a short fact about the planet Mars."), `seed=42`, `temp=0`
(greedy/deterministic, so the *generated text itself* is a real
correctness check, not just a numeric tolerance one).

### Runs 1 and 2 — RTX 4090, 20 tokens, reproducibility

| | Run 1 | Run 2 |
|---|---|---|
| Raw files | [`...173729Z.txt`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T173729Z.txt) / [`.log`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T173729Z.log) | [`...175451Z.txt`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T175451Z.txt) / [`.log`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T175451Z.log) |
| `decode_tokens_per_sec` | 10.15 | 10.67 |
| Steady-state sum/step | 98.72ms | 94.36ms |
| `moe_ms` (share) | 63.12ms (63.9%) | 58.47ms (62.0%) |
| `attn_ms` (share) | 29.30ms (29.7%) | 29.76ms (31.5%) |
| `lm_head_ms` (share) | 6.29ms (6.4%) | 6.13ms (6.5%) |
| `experts` category GPU-miss | 1821 misses, 5728.4MB | (same cumulative totals; deterministic run) |
| `experts` category RAM-miss | **0** | **0** |
| GPU weight cache hit rate (cumulative) | 90.2% | 90.2% |

**The mechanism fix, confirmed directly**: the `experts` category's
own RAM-miss count is **zero** in both runs — before this issue, that
was structurally impossible, since the batched MoE path never touched
the BF16 cache at all and always decoded to `f32` on the host on a
miss. Zero is the only value that proves the new path is actually
being taken, not an estimate.

**Compared against #111's own baseline** (same scenario, before this
issue — [`...162218Z.txt`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T162218Z.txt), `decode_tokens_per_sec=0.69`,
steady-state `moe_ms=1399.77ms`, 97.4% share): `moe_ms` dropped from
~1400ms to ~60ms, roughly a 22x drop in that one category alone, and
overall throughput improved roughly 14-15x (0.69 → 10.15-10.67).

**A real confound, flagged rather than glossed over**: both of these
runs' pods had **~50GB of VRAM** (`total_mb=50866`,
`budget_mb=40351`), while #111's own baseline run above had **~25GB**
(`total_mb=25252`, `budget_mb=19860`) — RunPod does not guarantee a
fixed VRAM size for a given `--gpu-id` string, and two separate
attempts to get a matched ~25GB pod for a cleaner comparison both
returned the ~50GB variant instead. The ~14-15x throughput figure is
therefore **not a clean, isolated measurement of this issue's code
change alone** — a materially larger VRAM budget (higher cache hit
rate, fewer misses to begin with) is mixed into it. The zero-RAM-miss
finding above is unaffected by this (it's a yes/no mechanism check,
not a magnitude), but the multiplier itself should be read as "a
large improvement, confirmed twice, on hardware that happened to also
have more VRAM than the baseline" rather than as an isolated effect
size.

**Quality, verified by exact text match, not just a numeric
tolerance**: both runs generated the identical 20-token continuation,
character for character — *"Mars is the fourth planet from the Sun
and is often called the Red Planet due to"* — matching #111's own
baseline run on the same prompt/seed/temperature exactly. This is a
real end-to-end correctness check (deterministic decoding makes any
numeric drift from the new path visible as a different token, not
just a different score), though it's one prompt at one length, not a
`qualify.py`-style quality battery across varied prompts — a good
signal, not a substitute for that broader check.

### Run 3 — H100 80GB HBM3, 60 tokens

Run with explicit user approval, to see whether a much more capable
GPU changes the picture. Raw files:
[`...180304Z.txt`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T180304Z.txt) / [`.log`](raw/qwen3-moe-profile-single-token-decode-runpod-Qwen3-30B-A3B-20261226T180304Z.log).

- `decode_tokens_per_sec=8.34` — **lower**, not higher, than either
  RTX 4090 run above (10.15/10.67).
- Steady-state (last 56 of 59 decode steps): `embed_ms=0.003
  attn_ms=50.42 moe_ms=64.22 lm_head_ms=3.71` (sum=118.35ms); share
  `attn=42.6% moe=54.3% lm_head=3.1%`.
- `moe_ms` (64.22ms) is essentially unchanged from both 4090 runs
  (58-63ms) despite H100's far higher raw compute and memory
  bandwidth — the strongest single piece of evidence in this issue
  that `moe`'s remaining cost on this workload isn't compute-bound in
  a way more GPU FLOPs would fix.
- `experts` category RAM-miss is again **0** — the mechanism holds on
  this hardware too. GPU weight-cache hit rate: 94.6% (vs. 90.2% on
  the 4090 runs), consistent with this pod's much larger
  `budget_mb=67516` (`total_mb=85019`).
- `attn_ms` rose to 50.42ms from ~29-30ms on the 4090 runs. **This is
  not a clean comparison**: this run generated 60 tokens (final
  `context_len=69`) against the other two runs' 20 tokens
  (`context_len=29`) — `causal_gqa_attention`'s own cost grows with
  KV-cache length, so part of this rise is expected from the longer
  run alone, not necessarily from anything about the H100 pod's CPU.
  This run cannot separate those two causes from its own data.
- Quality: 60 tokens, fully coherent and factually correct — *"Mars
  is the fourth planet from the Sun and is often called the Red
  Planet due to its reddish appearance which is caused by iron oxide
  rust on its surface. It has two small moons Phobos and Deimos. Mars
  has the largest volcano in the solar system."* A good sign that
  quality holds on a longer generation too, same caveat as above (one
  prompt, not a full battery).

**Caveats on this run, stated plainly rather than left implicit**:

- Not a controlled H100-vs-4090 comparison. Besides the VRAM
  difference (both the 4090 pods and this H100 pod had larger budgets
  than #111's own ~25GB baseline, each by a different amount), this
  run also used a different token count than the other two. A real
  "does H100 help here" answer needs matched token count, matched
  prompt, and ideally a check of which VRAM budget each pod actually
  got — none of which this one run alone establishes.
- The GPU time split this script reports (`upload`/`gemm`/`dtoh`,
  45.0%/5.7%/49.3% of *measured GPU-ns time* on this run) is a
  cumulative total across every GPU call in the step — `attn`'s own
  projections and `lm_head` as well as `moe`'s experts, not `moe`
  alone — and that GPU-ns total itself only accounts for roughly half
  of the step's own measured `sum` (≈53ms of GPU-ns out of ~118ms
  total on this run). It says something real about where GPU time
  goes once the GPU is doing anything, but it does **not** mean
  "upload is 45% of `moe`'s cost" or "45% of the step" — the other
  roughly half of the step (CPU-side routing, the attention/RoPE/
  QK-norm compute inside `attn_ms`, orchestration) isn't covered by
  these counters at all, and this one run's data can't apportion it.

## What's next, and what this does *not* establish

With `moe_ms` now far smaller in absolute terms, `attn_ms` is the
next-largest category by share across all three runs (30-43%) — but
per-category miss counts show `attn`'s own weight cache (q/k/v/o) at
**zero** misses in steady state on every run here, meaning `attn_ms`
is mostly CPU compute (RoPE, QK-norm, `causal_gqa_attention`), not a
cache or GPU-transfer cost — a different kind of bottleneck than the
one this issue and #106/#111 addressed, and not something this
issue's own fix touches.

On the `moe` side, upload-on-cache-miss is a real, visible remaining
cost (consistent 43-49% of GPU-ns time across all three runs, on two
very different VRAM budgets), but — per the caveat above — that
figure describes GPU-ns time, not the whole step, and shouldn't be
read as a full accounting of what's left in `moe_ms`. Two already-open
issues are the relevant candidates for reducing it further, named here
instead of inventing a new one: #113's "frequency-aware (not purely
recency-based) cache eviction" backlog idea (today's `BoundedCache`
from #96 is a plain LRU, with no notion that some tensors are touched
every token and others only when routed to), and #118 (uploading the
project's existing per-row int8 quantized weights the same way #111
and this issue upload BF16 — half the bytes of BF16, so fewer misses
to begin with on a fixed VRAM budget). **Not** #107 — that issue is
specifically about sizing `--max-ram-pct`'s *host-RAM* decode-cache
budget against the model's working set, a different cache from the
GPU VRAM one these numbers are about.
