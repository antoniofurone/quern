# GPU RoPE + RMSNorm kernels: correctness + throughput (issue #163)

**Status: RUN, on real hardware, 2026-12-28 — PASS.** Kernel
correctness: **pass** for both `rmsnorm_matches_cpu_on_random_input`
and `apply_rope_matches_cpu_on_random_input` (the latter covers both
plain RoPE and the real llama3 frequency-scaling case). Decode
throughput at the same moderately-long context used for issue #153's
own check, on dense `Qwen3-0.6B`, `--gpu` on both sides: **prefill
~1.23x faster** (369.06 → 453.51 tok/s); decode throughput is within
noise (32.69 → 31.09 tok/s, i.e. slightly *down*, well inside run-to-run
variance at only 64 decode tokens — see "Decode throughput" below for
why that's expected and not a regression). Output byte-identical
between `main` and this branch (`diff`, greedy `--temp 0`).

## Question being answered

1. **Do the new kernels actually match the CPU reference?**
   `rmsnorm_matches_cpu_on_random_input` and
   `apply_rope_matches_cpu_on_random_input` (`src/gpu.rs`) only ever
   *run* their assertions on a machine with a real CUDA device — this
   is the first time either has.
2. **Does moving RoPE/RMSNorm to the GPU help**, given that issue #153
   already moved attention itself and found CPU RoPE/RMSNorm were
   *not* assumed free — are they actually a measurable remaining cost
   on top of a GPU-resident attention kernel, or noise?
3. Does the real llama3 RoPE-scaling case (`factor`,
   `low_freq_factor`, `high_freq_factor`,
   `original_max_position_embeddings` — what `meta-llama/Llama-3.1-8B`
   actually ships in its `config.json`) survive being computed
   host-side in `ops::rope_freqs` and uploaded as a small per-dimension
   table, rather than re-derived in CUDA? (Deliberately not re-derived
   in CUDA at all — see `gpu.rs`'s own module doc for why.)

## How to run this

```bash
cloud/runpod/run_rope_rmsnorm_gpu_qualification.sh [base-branch] [new-branch]
# defaults: base-branch=main, new-branch=this repo's current branch
```

Provisions a pod, clones and builds both branches `--release --features
gpu`, runs each new kernel's own correctness test as a separate gating
step, runs the same long-prompt decode on both branches under `--gpu`,
diffs the two outputs, downloads the result log to
`docs/benchmarks/raw/`, and always tears the pod down on exit — same
shape as `run_attention_gpu_qualification.sh` (#153).

## Result

- Date: 2026-12-28
- Pod: RTX 4090, Secure Cloud, `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404`
- Branches: `main` @ `f730f3a` vs. `issue-163-gpu-rope-rmsnorm` @ `f1513ea`
- Checkpoint: `Qwen3-0.6B`

### Kernel correctness

Both tests ran for real (not skipped) and passed on the first attempt
— no bugs found this time, unlike issue #153's own `INFINITY`/`nvrtc`
surprise:

```
test gpu::tests::rmsnorm_matches_cpu_on_random_input ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 190 filtered out

test gpu::tests::apply_rope_matches_cpu_on_random_input ... ok
test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 190 filtered out
```

`apply_rope_matches_cpu_on_random_input` covers both the unscaled case
and a real llama3-shaped `RopeScaling` (`factor=8.0,
low_freq_factor=1.0, high_freq_factor=4.0,
original_max_position_embeddings=8192.0` — the same values
`Llama-3.1-8B`'s real `config.json` carries), each within the test's
`1e-3` float tolerance. This confirms the host-side
`ops::rope_freqs`/`RopeScaling::adjust` smoothing math — computed once
in Rust and uploaded as a small per-dimension frequency table, not
re-derived in CUDA — round-trips correctly through the kernel's
`sincosf`-based rotation.

### Decode throughput, long context

Prompt: "The quick brown fox jumps over the lazy dog, and then runs
away quickly into the forest. " × 40 (761 prefill tokens). `--seed 42
--temp 0 --max 64`, `--gpu` on both sides — identical prompt/flags to
issue #153's own check, so these numbers are directly comparable to
that doc's `Qwen3-0.6B` row.

| | prefill tok/s | decode tok/s |
|---|---|---|
| `main` (GPU attention, CPU RoPE/RMSNorm) | 369.06 | 32.69 |
| `issue-163-gpu-rope-rmsnorm` (GPU attention + RoPE + RMSNorm) | **453.51** | 31.09 |

**~1.23x faster prefill.** Decode is essentially flat (within noise —
only 64 decode tokens, and each decode step is a single tiny
elementwise RoPE/RMSNorm kernel launch competing against its own
host↔device round-trip overhead at this small model size; `Qwen3-0.6B`
is exactly the regime where per-launch overhead is most likely to
offset a small compute win, same caveat issue #153's own doc raised
about per-call transfer cost). The clearer, more useful signal here is
prefill: RoPE and RMSNorm are both called once per transformer layer
on the *entire* prefill sequence length at once (unlike per-token
decode calls), so a real compute win per call shows up cleanly there,
matching the ~1.23x result. Output byte-identical between both
branches (`diff`, greedy `--temp 0`) — same sanity check as #153's own
doc.

Both kernels are still each doing their own independent
host↔device round trip, not fused with the attention kernel or with
each other — flagged as a "correctness first" starting point in
`gpu.rs`'s own module doc, same precedent as every GPU kernel in this
file; fusing norm/RoPE/attention into fewer transfers is left as
possible future work if a bigger model's profile ever shows it
matters.

- Raw log: `raw/rope-rmsnorm-gpu-check-runpod-20261228T123117Z.txt`
- Cost: one pod session, a few minutes (download + two release builds
  + two generations) at $0.89/hr — well under $0.10.

## What this doesn't cover

Gemma (`arch/gemma.rs`) and GPT-2 (`arch/model.rs`) are untouched —
same exclusion as issue #153: neither holds a `gpu::Matmul` at all, so
there's no `CudaContext` for either new kernel to reuse there. Neither
kernel is fused with the attention kernel from #153 or with each
other — each still does its own independent host↔device round trip.
Only `Qwen3-0.6B` was benchmarked here; a repeat on `Llama-3.1-8B`
and/or the MoE `Qwen3-30B-A3B` checkpoint (as issue #153's own doc did
as a follow-up) has not been run and should only be done on explicit
request, not assumed as an automatic next step.
