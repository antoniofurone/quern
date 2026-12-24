# Cloud qualification (AWS)

Scripts for the "qualify on rented hardware this project's own dev machine
doesn't have" half of the workflow described in the root README's
"Qualification" section — today used for exactly one thing: issue #61's
real-GPU correctness check, which could not be verified at all on a
machine with no NVIDIA driver, no CUDA toolkit and no GPU (see PR #74).
Not a general cloud-automation toolkit — extend it when the next concrete
need shows up (e.g. issue #65's MoE models, which will need a bigger GPU
and a model-qualification run instead of this one's bare matmul check),
rather than building out speculative options now.

## What's here

- `provision.sh` — launches a single on-demand GPU instance (default:
  `g4dn.xlarge` in `eu-north-1`), with SSH locked to the caller's own
  current public IP. Writes `.state/instance.env` so later scripts don't
  need the instance id passed around by hand.
- `teardown.sh` — terminates the instance `provision.sh` launched. Pass
  `--full` to also remove the security group and key pair it created (by
  default those are left in place, so a second run doesn't need to
  recreate them).
- `run_gpu_qualification.sh` — the one command to actually run: provisions,
  waits for SSH, runs `remote/gpu_matmul_check.sh` on the instance,
  downloads the result log to `docs/benchmarks/raw/`, and **always** tears
  the instance down on the way out (success, failure, or a crash partway
  through — via a bash `EXIT` trap), so a mistake in this script can't
  turn into a forgotten instance billing by the hour.
- `remote/gpu_matmul_check.sh` — runs *on* the instance (uploaded and
  invoked by `run_gpu_qualification.sh`, not meant to be run by hand):
  installs the cuBLAS runtime libraries matching quern's pinned
  `cuda-12000` feature (the AMI's NVIDIA driver provides `libcuda.so`, but
  not `libcublas.so` — that's a separate package), installs Rust, clones
  `quern` at the given branch, and runs `cargo test --release --features
  gpu gpu::` — the test that only ever actually exercises
  `GpuMatmul::matmul_wt` against a real device (see `src/gpu.rs`'s own doc
  comment).

## Usage

```
cloud/aws/run_gpu_qualification.sh [branch-or-commit]   # defaults to the current local branch
```

Needs `aws`-cli already authenticated (this was run against account
`719768632770`) and an SSH client. Nothing else — no Terraform, no stored
cloud state beyond the gitignored `.state`/`.keys` directories this
creates and `teardown.sh` removes again.

## Why `eu-north-1` (Stockholm)

Checked, not assumed: queried the AWS Price List API for every region's
on-demand `g4dn.xlarge` Linux price on 2026-12-24. Cheapest in the EU at
$0.558/hr, against $0.587 (Ireland), $0.615 (London/Paris), $0.616
(Milan), $0.658 (Frankfurt). Worth re-querying if this is picked up again
much later — on-demand prices move:

```
aws pricing get-products --service-code AmazonEC2 --region us-east-1 \
  --filters "Type=TERM_MATCH,Field=instanceType,Value=g4dn.xlarge" \
            "Type=TERM_MATCH,Field=operatingSystem,Value=Linux" \
            "Type=TERM_MATCH,Field=tenancy,Value=Shared" \
            "Type=TERM_MATCH,Field=preInstalledSw,Value=NA" \
            "Type=TERM_MATCH,Field=capacitystatus,Value=Used"
```

## Cost and safety notes

- `g4dn.xlarge` on-demand in `eu-north-1`: ~$0.56/hr. A full
  `run_gpu_qualification.sh` run (package installs + Rust toolchain
  install + `cargo test --release`) takes on the order of 10-15 minutes,
  so a single run costs well under $0.20.
- The security group only ever opens port 22, only to the IP address that
  was current when `provision.sh` last ran — not to `0.0.0.0/0`.
- The private key never leaves `.keys/` (gitignored) and is never printed.
- Nothing here is meant to stay running unattended: `run_gpu_qualification.sh`
  tears its instance down on every exit path. If a run is ever interrupted
  (e.g. this machine loses network mid-run), `cloud/aws/teardown.sh` is
  still safe to run by hand afterward — it reads the same state file.
