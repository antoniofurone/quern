# Cloud qualification (AWS)

**Not the default platform** — `cloud/runpod/README.md` is, since it's
the one that actually ran a qualification successfully (RunPod has no
GPU-quota approval process; this account's AWS G/VT vCPU quota is still
stuck at `0` pending manual review). Kept, not deleted, for whenever a
concrete reason to use AWS specifically comes up (a company landing
zone requirement, a GPU model RunPod doesn't offer, etc.).

Scripts for the "qualify on rented hardware this project's own dev machine
doesn't have" half of the workflow described in the root README's
"Qualification" section — written for issue #61's real-GPU correctness
check, which could not be verified at all on a machine with no NVIDIA
driver, no CUDA toolkit and no GPU (see PR #74), but never actually
completed a run on AWS itself (see `docs/benchmarks/gpu-offload-cuda.md`
for why). Not a general cloud-automation toolkit — extend it when the
next concrete need shows up, rather than building out speculative
options now.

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

## Running this without AI assistance

A self-contained runbook — everything needed to run, read the result of,
and clean up after this, without anyone walking through it step by step.

### Prerequisites

- `aws`-cli v2, already authenticated against the target account
  (`aws sts get-caller-identity` should print it, not an error).
- `ssh`/`scp` (any normal Linux/macOS shell has these).
- `bash`.
- Run everything from the repo root or `cloud/aws/` — the scripts resolve
  their own paths either way.

### Quick path (the normal case)

```bash
cloud/aws/run_gpu_qualification.sh            # tests the current branch
cloud/aws/run_gpu_qualification.sh main       # or a specific branch/commit
```

Takes about 10-15 minutes. Prints progress to stderr as it goes
(provisioning → waiting for SSH → package installs → the actual
`cargo test` → teardown). When it's done:

- **Exit code 0** = the GPU correctness test passed on real hardware.
- **Non-zero** = either the test failed, or something earlier in the
  pipeline (SSH never came up, the remote script errored) did — read the
  downloaded log to tell which.
- The full log is saved to `docs/benchmarks/raw/gpu-matmul-check-<UTC
  timestamp>.txt`. The line that matters most is near the end:
  `== RESULT_MARKER exit=<N> ==` — `0` is a pass. Above it, the
  `cargo test` output itself names which test(s) ran/failed.
- The instance is **already terminated** by the time the script returns,
  on every exit path — nothing further to do.

### Manual / step-by-step path (for debugging, or if you want to poke
around on the instance before it's torn down)

```bash
cloud/aws/provision.sh
# prints the instance id, public IP, and a ready-to-run ssh command;
# also writes cloud/aws/.state/instance.env with the same info

source cloud/aws/.state/instance.env   # loads REGION/PUBLIC_IP/KEY_FILE/etc.
ssh -i "$KEY_FILE" "ubuntu@$PUBLIC_IP"               # just look around, or:
scp -i "$KEY_FILE" cloud/aws/remote/gpu_matmul_check.sh "ubuntu@$PUBLIC_IP:~/"
ssh -i "$KEY_FILE" "ubuntu@$PUBLIC_IP" "chmod +x ~/gpu_matmul_check.sh && ~/gpu_matmul_check.sh main"
scp -i "$KEY_FILE" "ubuntu@$PUBLIC_IP:~/quern-gpu-qualify-result.txt" .

cloud/aws/teardown.sh          # ALWAYS do this when done, see below
```

SSH can take 30-60 seconds to start accepting connections even after the
instance shows as "running" — a failed first attempt right after
`provision.sh` finishes isn't necessarily a real problem, just retry.

### Cleaning up — do this every time

```bash
cloud/aws/teardown.sh          # terminates the instance
cloud/aws/teardown.sh --full   # also removes the security group + key pair
```

Safe to run even if you're not sure whether an instance is still up —
it's a no-op (prints "nothing to do") if `.state/instance.env` is
already gone.

**If `.state/instance.env` itself is lost or corrupted** (e.g. this
machine's disk died mid-run) and `teardown.sh` has nothing to read, find
and terminate it directly instead of leaving it running:

```bash
aws ec2 describe-instances --region eu-north-1 \
  --filters "Name=tag:project,Values=quern" "Name=instance-state-name,Values=running,pending" \
  --query 'Reservations[].Instances[].[InstanceId,PublicIpAddress,LaunchTime]' --output table

aws ec2 terminate-instances --region eu-north-1 --instance-ids <id-from-above>
```

(`eu-north-1` is this project's default region — check other regions too
with `--region` if `provision.sh` was ever run with `REGION` overridden.)

### Common problems

- **"A tracked instance already exists" from `provision.sh`**: either a
  previous run didn't get torn down (run `teardown.sh` first), or
  `.state/instance.env` is stale (the instance behind it is already gone
  — check with `aws ec2 describe-instances --instance-ids <id>`, then
  `rm cloud/aws/.state/instance.env` if it's confirmed gone).
- **"No matching AMI found"**: the exact AMI name/date changes over time;
  `provision.sh` always looks up the newest one matching its name pattern
  at run time, so this means AWS stopped publishing that AMI family in
  this region entirely — check `aws ec2 describe-images --owners amazon
  --filters "Name=name,Values=Deep Learning Base OSS Nvidia Driver GPU
  AMI*"` for what's current and update `AMI_NAME_PATTERN` in
  `provision.sh` if the naming changed.
- **SSH never comes up / times out**: check the instance actually reached
  "running" (`aws ec2 describe-instances --instance-ids <id> --query
  'Reservations[0].Instances[0].State.Name'`) and that the security group
  rule's IP actually matches your current one (home/office/VPN IP changes
  invalidate the old rule — re-run `provision.sh`, which refreshes it
  automatically when reusing an existing security group).
- **The remote script fails on the cuBLAS/apt step**: NVIDIA's package
  repo paths are versioned by Ubuntu release; if the AMI's Ubuntu version
  changes, `gpu_matmul_check.sh`'s `distro_codename` derivation (from
  `/etc/os-release`) and the keyring URL it builds may need a matching
  update.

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
