# Cloud qualification (GCP)

**Not the default platform** — `cloud/runpod/README.md` is, since it's
the one that actually ran a qualification successfully (RunPod has no
GPU-quota approval process; this project's GCP quota requests were
denied outright, same underlying wall as AWS). Kept, not deleted, for
whenever a concrete reason to use GCP specifically comes up.

The GCP counterpart to `cloud/aws/` — same purpose (issue #61's real-GPU
correctness check, unverifiable on this project's own no-GPU dev
machine), same shape (provision → run → download result → always tear
down), picked up specifically because AWS account `719768632770`'s
on-demand G/VT vCPU quota in `eu-north-1` started at `0` and needed a
manual AWS review with no fixed turnaround — this gives a second,
independent path to the same qualification run. Neither this nor the
AWS path ever actually completed a run; RunPod did (see
`docs/benchmarks/gpu-offload-cuda.md`). Read `cloud/aws/README.md`
first if you haven't; this file only calls out what's actually
different.

## What's different from the AWS version

- **No private key to manage.** `gcloud compute ssh`/`scp` provision an
  ephemeral SSH key themselves (via instance/project metadata) — there's
  no `.pem` file to create, protect or gitignore the way AWS's
  `.keys/quern-gpu-test.pem` needs.
- **Firewall rule instead of a security group.** Same effect (SSH open
  only to the provisioning machine's current public IP), scoped via a
  network tag (`quern-gpu-test`) on the instance rather than a
  security-group attachment.
- **The cuBLAS install step checks first.** GCP's `common-cu129-ubuntu-2204-nvidia-*`
  Deep Learning VM image family already bundles the full CUDA toolkit
  (confirmed: its own `description` field says "Deep Learning VM with
  CUDA... CUDA 12.9"), unlike the AWS AMI used in `cloud/aws/`, which is
  driver-only. `remote/gpu_matmul_check.sh` checks `ldconfig -p | grep
  libcublas.so` first and only installs the package if it's actually
  missing, so the same script stays correct regardless of which provider
  it ends up bundling it or not.
- **Region: `europe-west1` (Belgium), not `eu-north-1`.** GCP doesn't
  offer T4 GPUs in every EU region — only
  `europe-west1/west2/west3/west4/central2`. Checked via the Cloud
  Billing Catalog API on 2026-12-24 (not assumed): `europe-west1` priced
  cheapest among those, T4 at $0.35/h vs $0.41 in Warsaw/London/Frankfurt.
  Combined with `n1-standard-4`'s own ~$0.209/h in the same region, total
  is ~$0.56/h — close to parity with the $0.558/h found for AWS's
  `eu-north-1`, so the choice between the two providers for this specific
  check is really about quota/account availability, not price.

## Usage

```bash
cloud/gcp/run_gpu_qualification.sh            # tests the current branch
cloud/gcp/run_gpu_qualification.sh main       # or a specific branch/commit
```

Needs `gcloud` already authenticated with a project set (`gcloud config
list` should show both a project and an active account) — this was run
against project `aichemy-dev-01`.

## Running this without AI assistance

Same shape as `cloud/aws/README.md`'s own runbook section — read that
one for the full walkthrough (prerequisites, result interpretation,
manual step-by-step path, cleanup). The GCP-specific differences:

- Manual SSH/upload/run/download, instead of raw `ssh`/`scp` with a key
  file, uses `gcloud compute ssh`/`gcloud compute scp` with
  `--project`/`--zone` (both saved in `.state/instance.env` by
  `provision.sh`, loaded the same way via `source`).
- The raw-`gcloud`-fallback cleanup, if `.state/instance.env` itself is
  ever lost:
  ```bash
  gcloud compute instances list --filter="labels.project=quern" \
    --format="table(name,zone,status)"
  gcloud compute instances delete <name> --zone <zone-from-above> --quiet
  ```
- **"ERROR: ... quota exceeded" or a VPC/org-policy error on
  `instances create`**: unlike the AWS quota issue this was built to work
  around, this hasn't happened yet against project `aichemy-dev-01` — but
  if the project has organization policies restricting the `default`
  network, external IPs, or GPU quota in a given region, the error from
  `gcloud compute instances create` names which one; there's no generic
  workaround here, it has to be resolved in the GCP project/org settings
  themselves (IAM, quotas, or org policy constraints, depending on what
  the error names).

## Cost and safety notes

Same as `cloud/aws/README.md`'s own section: ~$0.56/h while running, a
full qualification run takes on the order of 10-15 minutes, the firewall
rule only ever opens port 22 to the IP that was current when
`provision.sh` last ran, and `run_gpu_qualification.sh` tears its
instance down on every exit path.
