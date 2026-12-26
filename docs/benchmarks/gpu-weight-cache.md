# GPU weight cache: does avoiding re-upload actually help? (issue #84)

**Status: NOT YET RUN on real hardware.** Correctness confirmed on this
no-GPU dev machine only in the two ways available here: the fast test
suite (CPU fallback path, since `matmul_wt_cached`'s `key` argument is
simply ignored when no GPU is active) and the full real-model battery
(`cargo test --release -- --ignored --test-threads=1`, confirming
`Qwen3Model`'s forward pass is unchanged end to end now that every one
of its `matmul_wt` calls goes through the cached entry point). Neither
confirms the GPU path itself works, or that caching helps throughput —
both need a real device, same as every other GPU claim in this
directory.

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

Not yet measured. No RunPod run has been made against this branch.
