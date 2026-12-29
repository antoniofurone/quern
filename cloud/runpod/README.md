# Cloud qualification (RunPod)

**This is the default platform for cloud qualification runs** — start
here unless something concrete calls for AWS or GCP specifically (a GPU
model RunPod doesn't offer, a company landing zone requirement, etc.).

The third path to issue #61's real-GPU correctness check, after both
hyperscalers blocked on the same root cause: a brand-new/low-usage
account's GPU quota defaults to `0` (AWS: manual review, `CASE_OPENED`,
no fixed ETA; GCP: both the direct API request and two Console-submitted
ones came back denied within seconds — see
`docs/benchmarks/gpu-offload-cuda.md` for the full trail on both). RunPod
has no quota/approval system at all — just prepaid credit — and this is
the path that actually produced a real result: **PASS**, on a real RTX
4090, 2026-12-25. Read `cloud/aws/README.md` first if you haven't; this
file only calls out what's actually different.

## What's different from AWS/GCP

- **No quota, no approval queue.** Pod creation either succeeds or fails
  immediately (e.g. out of stock for that GPU in every region) — there is
  no multi-hour/multi-day review step. This is why this provider is the
  one with a real passing result and the other two don't (yet).
- **No security-group/firewall concept at all.** AWS scopes SSH to the
  caller's current public IP via a security group; GCP does the same via
  a firewall rule + network tag. RunPod has neither: once a pod is
  created with `--ports "22/tcp"`, SSH is reachable from *any* IP,
  authenticated only by the SSH key — there's no IP-allowlist mechanism
  to configure. Accepted here because the pod only lives for the few
  minutes a qualification run takes and is always torn down afterward
  (see "Cost and safety notes" below), but this is a real posture
  difference worth knowing before reusing this for anything longer-lived.
- **Account-level SSH keys, not a per-instance key pair.** AWS generates
  a `.pem` keypair per run; GCP provisions an ephemeral key via metadata.
  RunPod instead has you register a key once with the account
  (`runpodctl ssh add-key`) and it's injected into every pod you create
  afterward — `provision.sh` does this idempotently (safe to call on
  every run; it reports `"added": false` rather than erroring if the key
  is already registered).
- **No separate login step.** RunPod pods run as `root` by default — no
  `ubuntu@`/service-account user to remember.
- **The GPU/image choice is a real price tradeoff, not a rounding
  difference.** `runpodctl gpu list` advertises an RTX 4090 at
  **$0.34/hr** under "Community Cloud" pricing — but Community Cloud pods
  "aren't guaranteed a public IP address," per RunPod's own docs, which
  would make SSH unreachable. `provision.sh` therefore uses `--cloud-type
  SECURE`, and the pod this was actually developed against billed at
  **$0.89/hr** — confirmed via the pod's own `costPerHr` field, not
  assumed from the list price. If SSH reachability ever needs rechecking
  on Community Cloud (e.g. because it turns out to work for a given
  region/host), that's a real 2.6x cost difference to revisit.
- **No bundled-vs-driver-only question.** The `runpod/pytorch:*` image
  used here already has `libcublas.so` (confirmed live via `ldconfig -p`
  on the real pod) — `remote/gpu_matmul_check.sh` keeps the same
  defensive `ldconfig -p | grep libcublas.so` check as the AWS/GCP
  versions anyway, so it stays correct if the image is ever changed to a
  bare CUDA runtime or driver-only image.

## Usage

```bash
cloud/runpod/run_gpu_qualification.sh            # issue #61: bare cuBLAS kernel correctness, tests the current branch
cloud/runpod/run_gpu_qualification.sh main        # or a specific branch/commit

cloud/runpod/run_forward_pass_qualification.sh    # issue #77: Qwen3-0.6B, CPU vs --gpu, + scripts/qualify.py quality check
cloud/runpod/run_forward_pass_qualification.sh main

cloud/runpod/run_qwen2_llama_gpu_qualification.sh # issue #85: Qwen2.5-0.5B + Llama-3.2-1B + Llama-3.1-8B, CPU vs --gpu, --quantize vs BF16, + qualify.py
cloud/runpod/run_qwen2_llama_gpu_qualification.sh main

cloud/runpod/run_qwen3_moe_gpu_qualification.sh   # issue #65/#77: Qwen3-30B-A3B MoE forward pass, CPU vs --gpu
cloud/runpod/run_qwen3_moe_gpu_qualification.sh main

cloud/runpod/run_gpt_oss_qualification.sh         # issue #134: gpt-oss-20b (BF16 mirror) MoE forward pass, CPU vs --gpu, + qualify.py; OOM-retries with --quantize (~38GB of weights)
cloud/runpod/run_gpt_oss_qualification.sh main

cloud/runpod/run_agent_qualification.sh           # issue #128: lc/adk agent examples against quern serve on this pod, over an SSH tunnel (not GPU-related)
cloud/runpod/run_agent_qualification.sh main
```

Three separate orchestrator/remote-script pairs exist on purpose, not
one parameterized script: `gpu_matmul_check.sh` answers "is the cuBLAS
kernel's math correct in isolation" (no model involved, a few seconds of
GPU time); `gpu_forward_pass_check.sh` and
`gpu_forward_pass_check_qwen2_llama.sh` answer a different, larger
question — does a whole real model's forward pass produce the same
tokens end-to-end, and is the per-call host<->device transfer cost
actually worth paying — which needs a model download, a release build,
and `scripts/qualify.py` runs (CPU config and `--gpu` config) on top.
The `qwen2_llama` variant (issue #85) additionally downloads a gated
model (`meta-llama/Llama-3.2-1B`, then `meta-llama/Llama-3.1-8B` for a
larger production-realistic cut) — its orchestrator scp's the local
machine's own `~/.cache/huggingface/token` to the pod over the
already-authenticated SSH connection (never put on a command line or in
the environment, removed on the pod once used), and refuses to start if
that file isn't there locally — and compares `--quantize` against the
default BF16 weight-cache, both with `--gpu`, on `Qwen2.5-0.5B`. Each
writes its own result file(s) to `docs/benchmarks/raw/`, tagged by which
check produced them.

Needs `runpodctl` installed and authenticated:

```bash
curl -fsSL https://cli.runpod.net | sudo bash
runpodctl config --apiKey YOUR_KEY      # from the RunPod console, Settings > API Keys
```

## Why RTX 4090 / Secure Cloud

Checked live via `runpodctl gpu list` on 2026-12-25 (prices and stock
change in real time on this provider more than AWS/GCP's published
rates, so re-check rather than trust this if picked up again later).
Sorted by price among GPUs actually available: RTX 3070 ($0.13, Low
stock), RTX A5000 ($0.16, Low), RTX A4000 ($0.17, Low), RTX 4000 Ada
($0.20), RTX 3090 ($0.22), RTX A6000 ($0.33), **RTX 4090 ($0.34
Community-tier, High stock, secureCloud=true)**. RTX 4090 was picked
specifically for its "High" stock status, to avoid a repeat of AWS/GCP's
capacity/quota problems, and because it's the cheapest option that's
also available with `secureCloud=true` (guaranteed public IP, unlike
plain Community Cloud — see above). The real billed rate under Secure
Cloud for this GPU is $0.89/hr, not the $0.34 Community headline price.

## Running this without AI assistance

Same shape as `cloud/aws/README.md`'s own runbook section — read that one
for the full walkthrough. The RunPod-specific differences:

### Prerequisites

- `runpodctl`, installed and authenticated (see "Usage" above).
- `ssh`/`scp`, `bash`.
- Prepaid credit on the RunPod account (this has no invoicing — the pod
  simply won't create, or will be auto-stopped, if the balance runs out).

### Quick path

```bash
cloud/runpod/run_gpu_qualification.sh
```

Same exit-code/log conventions as AWS/GCP: exit 0 = pass, log saved to
`docs/benchmarks/raw/gpu-matmul-check-runpod-<UTC timestamp>.txt`, look
for `== RESULT_MARKER exit=<N> ==` near the end. Takes 2-5 minutes total
— noticeably faster than AWS/GCP's 10-15, since pod boot is a few seconds
(no instance-launch wait) and the image already has Python/CUDA/cuBLAS
preinstalled (only the Rust toolchain install is new work per run).

### Manual / step-by-step path

```bash
cloud/runpod/provision.sh
# prints the pod id, SSH command, and cost/hour; also writes
# cloud/runpod/.state/instance.env

source cloud/runpod/.state/instance.env
ssh -i "$KEY_FILE" -p "$SSH_PORT" "root@$PUBLIC_IP"                   # just look around, or:
scp -i "$KEY_FILE" -P "$SSH_PORT" cloud/runpod/remote/gpu_matmul_check.sh "root@$PUBLIC_IP:~/"
ssh -i "$KEY_FILE" -p "$SSH_PORT" "root@$PUBLIC_IP" "chmod +x ~/gpu_matmul_check.sh && ~/gpu_matmul_check.sh main"
scp -i "$KEY_FILE" -P "$SSH_PORT" "root@$PUBLIC_IP:~/quern-gpu-qualify-result.txt" .

cloud/runpod/teardown.sh        # ALWAYS do this when done
```

### Cleaning up — do this every time

```bash
cloud/runpod/teardown.sh          # deletes the pod
cloud/runpod/teardown.sh --full   # also removes the registered SSH key from the account
```

Safe to run even if unsure whether a pod is still up — it's a no-op if
`.state/instance.env` is already gone.

**If `.state/instance.env` itself is lost**, find and delete the pod
directly instead of leaving it running:

```bash
runpodctl pod list                       # find the id by name ("quern-gpu-test")
runpodctl pod delete <id-from-above>
```

### Common problems

- **"A tracked pod already exists" from `provision.sh`**: either a
  previous run didn't get torn down (run `teardown.sh` first), or
  `.state/instance.env` is stale — check with `runpodctl pod list`, then
  remove the file by hand if the pod it names is already gone.
- **`pod create` fails or times out waiting for SSH**: usually means that
  specific GPU is out of stock right now — rerun `runpodctl gpu list` to
  check `stockStatus`/`dataCenterAvailability` and either retry or pick a
  different `GPU_ID` (environment variable `provision.sh` reads).
- **SSH connects but the pod has no `libcublas.so` and the apt install
  fails**: means the `IMAGE` was changed to something other than a
  `runpod/pytorch:*` image — check what CUDA userspace packages that
  image actually ships before assuming the install step itself is wrong.

## Cost and safety notes

- RTX 4090, Secure Cloud: ~$0.89/hr actually billed (see above — not the
  $0.34 Community headline price). A full qualification run is 2-5
  minutes, so a single run costs a few cents.
- **No IP-allowlist on SSH** — see "What's different from AWS/GCP" above.
  Don't leave a pod running longer than an actual qualification run needs.
- The private key never leaves `.keys/` (gitignored) and is never printed.
- `run_gpu_qualification.sh` tears its pod down on every exit path. If a
  run is ever interrupted, `cloud/runpod/teardown.sh` is still safe to run
  by hand afterward — it reads the same state file.
