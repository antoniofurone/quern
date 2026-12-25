# Benchmarks and qualification results

Where results from running `quern` on hardware this project's own dev
machine doesn't have get written up, once there's an actual result to
write. Not a running log of every benchmark ever run (that's what
`raw/` and the commit history are for) — one file per distinct
question, kept short, updated in place as new runs supersede old ones
rather than appended to forever.

This directory exists because of a standing piece of feedback: a GitHub
issue is for a discrete, closeable piece of work, not for "remember to
write results down later" — that belongs here instead, as a memory-note
habit, not as its own issue (issue #68 was opened, then closed, over
exactly this distinction).

## Files

- `gpu-offload-cuda.md` — issue #61's real-GPU correctness check: does
  `gpu::GpuMatmul::matmul_wt`'s cuBLAS call produce correct numbers on an
  actual CUDA device? **Passed**, on RunPod — see that file.
- `qwen3-moe-qualification.md` — issue #65's MoE forward pass, against a
  real `Qwen3-30B-A3B`/`Qwen3-235B-A22B` checkpoint: does it load, run,
  and generate coherent text, and does the "~3B active of 30B total"
  throughput claim hold up? **Load+run passed**, on RunPod — produces a
  correct, coherent completion against real bf16 weight data; a second
  run to capture load-time/quality numbers hit a pod-specific cgroup
  memory limit and got OOM-killed (also documented) — see that file.
- `gpu-wired-forward-pass.md` — issue #77's end-to-end GPU wiring
  (`src/qwen3.rs` only, via `gpu::Matmul`): does `--gpu` produce the
  same tokens as the CPU path, and is the per-call host↔device transfer
  cost actually worth paying? **Run, on RunPod** — correctness passed
  (byte-identical output); throughput is mixed on `Qwen3-0.6B`
  (`--gpu` prefill faster, `--gpu` decode slower) — see that file for
  the real numbers and why.
- `raw/` — the unedited log output `run_gpu_qualification.sh` downloads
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
