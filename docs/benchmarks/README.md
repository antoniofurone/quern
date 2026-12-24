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
  actual CUDA device? (Currently blocked — see that file.)
- `raw/` — the unedited log output `cloud/aws/run_gpu_qualification.sh`
  or `cloud/gcp/run_gpu_qualification.sh` downloads from each run, one
  file per run, timestamped (and tagged `-gcp-` in the name for the GCP
  ones). The `.md` files above are the write-up; `raw/` is the evidence
  a write-up references, not something to read on its own.

## How a result gets here

1. A cloud run happens (see `cloud/aws/README.md`/`cloud/gcp/README.md`
   — two providers exist because of how issue #61's own first run went,
   not because every future result needs both) via
   `run_gpu_qualification.sh` or, later, whatever script ends up
   qualifying a bigger model (#65's MoE work, once that exists).
2. Its raw log lands in `raw/`.
3. The relevant `.md` file here gets updated by hand: what was tested,
   on what hardware, what the result was, and — important — whether it's
   still current or superseded by a later run. A stale, unlabeled
   benchmark is worse than no benchmark.
