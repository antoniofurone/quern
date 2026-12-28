# Continuous batching + GPU, measured together for the first time (issue #154)

**Status: RUN, on real hardware, 2026-12-28 — PASS.** Correctness:
**pass** — every response in every group (unbatched and batched, at
every concurrency level tested) was byte-identical for the same fixed
prompt/seed/`temperature: 0`. Throughput: **opposite of the CPU
result** — under `--gpu`, `--continuous-batching` is substantially
**faster**, not slower, than plain `--max-concurrent` at the same
concurrency: **~1.7x at 3 concurrent requests, ~3.4x at 6**.

## Question being answered

Confirmed by checking this project's own benchmark history before
opening this issue: every `--continuous-batching` measurement
(#64/#88/#90/#92, `continuous-batching.md`) ran CPU-only, and that doc's
own "Not tested here" section says so explicitly, with a specific
caveat: CPU batching's throughput *regression* was root-caused to one
coordinator thread serializing non-matmul elementwise work (rmsnorm,
bias/residual adds) across sequences, a cost that doesn't shrink just
because matmul itself gets cheaper on a GPU. Every `--gpu` measurement
(#77/#111/#116/#118) was single-request, unbatched, so it never
exercised that same coordinator path either. Nobody had measured what
happens when both are on at once — this issue runs that measurement
rather than assuming either side's result transfers.

## How to run this

```bash
cloud/runpod/run_continuous_batching_gpu_qualification.sh [branch]
# default: branch = this repo's current branch
```

Provisions a pod, clones and builds one branch `--release --features
gpu` (unlike the attention-kernel qualification scripts, there's no
before/after code change here — both `--continuous-batching` and
`--gpu` already exist on `main`; this measures a flag combination, not
a kernel), downloads `Qwen3-0.6B`, then at each of `[3, 6]` concurrency
levels runs `quern serve --gpu --max-concurrent N` once without
`--continuous-batching` and once with it, fires `N` identical
deterministic requests (`temperature: 0`, `seed: 42`, same prompt) at
each, times the whole group's wall clock, and checks every response in
the group is byte-identical — see `remote/continuous_batching_gpu_check.sh`
for the exact sequence. Downloads the result log to
`docs/benchmarks/raw/`, always tears the pod down on exit — same shape
as every other `cloud/runpod/run_*_qualification.sh` script.

## Result

- Date: 2026-12-28
- Pod: RTX 4090, Secure Cloud, `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`
- Branch: `issue-154-batching-gpu` @ `544372e`
- Checkpoint: `Qwen3-0.6B`
- Prompt: "Tell me a short fact about the planet Mars.", `max_tokens: 40,
  temperature: 0, seed: 42`, `--gpu` on every run, both batched and
  unbatched
- Raw log: `raw/continuous-batching-gpu-check-runpod-20261228T184547Z.txt`

### Correctness

Every response, in every one of the four groups (unbatched/batched ×
3/6 concurrent), was byte-identical to every other response in its own
group (same fixed prompt/seed/`temperature: 0`) — **pass**, same check
#64's own CPU measurement made.

### Throughput: wall time for the whole group to finish

| concurrent requests | unbatched (`--max-concurrent`, `--gpu`) | `--continuous-batching` (`--gpu`) |
|---|---|---|
| 3 | 4.22s | **2.49s** |
| 6 | 12.04s | **3.55s** |

**~1.7x faster at 3 concurrent, ~3.4x faster at 6** — batching's
advantage *grows* with concurrency here, the opposite shape from the
CPU result (`continuous-batching.md`'s own table shows batching get
*relatively* worse, not better, going from 3 to 6 concurrent requests
on CPU).

`RUST_LOG=debug`'s `run_batcher` log confirms batching actually
happened at close to the full configured size, not just nominally: at
concurrency 6, 34 of 39 `forward_batch` calls after the first ran at
`batch_size: 6`, the rest tailing off to 2 as individual requests in
the group finished early. Same pattern at concurrency 3 (most calls at
`batch_size: 3`).

### Why this plausibly reverses the CPU result (not isolated here, see "What this doesn't show")

`continuous-batching.md`'s own root-cause section attributes CPU
batching's *regression* to one coordinator thread (`run_batcher`)
absorbing all the per-sequence elementwise work (rmsnorm, bias/residual
adds) that `--max-concurrent`'s separate OS threads previously got "for
free" in real parallel — a cost that batching itself doesn't reduce,
since there's exactly as much elementwise work either way. Under
`--gpu`, the matmul calls this project already offloads
(`gpu-wired-forward-pass.md`) have a real, measured, per-call
host↔device round-trip cost; batching N sequences into one
`forward_batch` call means N times fewer such round trips for the same
total work, a saving that's specific to the GPU path and doesn't exist
on CPU. That tradeoff — coordinator-thread serialization cost (same on
both) vs. fewer host↔device round trips (GPU-only win) — is exactly the
two-sided question `continuous-batching.md`'s "Not tested here" section
posed, and this result says the round-trip saving dominates, at least
at this model size and these concurrency levels.

## What this doesn't show

- **Not a controlled ablation.** This measures wall time for the whole
  flag combination, the same methodology #64 used on CPU — it doesn't
  isolate how much of the GPU win is the host↔device round-trip saving
  specifically, versus something else (e.g. GPU kernel launch overhead
  amortizing across a bigger batch). The explanation above is the
  plausible mechanism given what's already measured elsewhere in this
  project, not a separately verified root cause.
- **One model, one GPU, two concurrency levels.** `Qwen3-0.6B` only, an
  RTX 4090, concurrency `[3, 6]` (matching #64's own CPU levels for
  direct comparability). A larger model (more host↔device transfer per
  call to begin with) or a MoE model (`gpu-attention-kernel.md`'s own
  follow-up found attention's GPU win shrinks a lot on
  `Qwen3-30B-A3B`, because per-expert matmul already dominates there)
  could show a different-sized effect, in either direction — not
  measured here.
- **Elementwise ops still run on CPU, same as #64's measurement.**
  `rmsnorm`/bias-add/residual-add are issue #88's own territory (now
  `rayon`-parallel, see that doc), not moved to the GPU — the batching
  win measured here comes from matmul's own host↔device round trips,
  not from eliminating the coordinator-thread elementwise cost
  `continuous-batching.md` root-caused on CPU. That cost still exists
  under `--gpu`; it's just outweighed here by the round-trip saving.
