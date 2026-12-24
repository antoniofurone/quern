# GPU offload correctness (issue #61)

**Status: blocked, not yet run.** This file is a placeholder, filled in
as far as it can be before the actual cloud run — see "Blocker" below for
why there's no result yet.

## Question being answered

`src/gpu.rs`'s `GpuMatmul::matmul_wt` wraps a cuBLAS GEMM call whose exact
parameters (transpose flags, leading dimensions) were derived by hand
from `ops::matmul_wt`'s row-major contract, using the standard
row-major-via-column-major BLAS identity (see `gpu.rs`'s own doc
comment). That derivation compiles and type-checks against the real
`cudarc` API (confirmed on a machine with no GPU at all, PR #74) but has
never run against an actual device — this is the first time it will.

Not a throughput benchmark: `gpu::GpuMatmul` isn't called from any
model's forward pass yet, so there's nothing to measure latency/tok-s on
yet. This is purely "does the kernel's math check out," via
`gpu::tests::matmul_wt_matches_cpu_on_random_input`, which compares its
output against `ops::matmul_wt`'s own (trusted, CPU) output on small
random input.

## Blocker (AWS path)

AWS account `719768632770`'s on-demand G/VT instance vCPU quota in
`eu-north-1` is `0` — a new/low-usage account default, not something
`cloud/aws/provision.sh` can work around. A quota increase request (to
8 vCPUs, enough for one `g4dn.xlarge`) was submitted via the Service
Quotas API on 2026-12-24
(`request-service-quota-increase --service-code ec2 --quota-code
L-DB2E81BA --desired-value 8`, request id
`8eed8ad70a3e42a29ed10ae22d27feb4q3HCMX42`), status `CASE_OPENED`
(AWS-side manual review, no fixed turnaround) as of this writing. Check
it with:

```bash
aws service-quotas get-requested-service-quota-change \
  --region eu-north-1 --request-id 8eed8ad70a3e42a29ed10ae22d27feb4q3HCMX42
```

No instance has run and no cost has been incurred on the AWS side --
`provision.sh` failed at the `RunInstances` API call itself, before
anything billable existed. The security group and key pair it created
along the way are harmless, cost nothing idle, and are reused
automatically once the quota clears.

Rather than wait on that review with no fixed ETA, `cloud/gcp/` was set
up as a second, independent path to the same check -- see "Blocker (GCP
path)" below, which hit the same kind of wall.

## Blocker (GCP path)

Same root cause as AWS, surfaced very differently at first: four
`gcloud compute instances create` attempts across three
`europe-west1` zones (T4) and `europe-west4-a` (T4) all failed with
`ZONE_RESOURCE_POOL_EXHAUSTED`, and a fifth attempt with an L4 GPU
instead (`g2-standard-4` + `nvidia-l4` in `europe-west1-b`) failed the
same way. That error message reads like a capacity problem, but
`gcloud compute project-info describe --project aichemy-dev-01` showed
the real cause: this project's `GPUS_ALL_REGIONS` quota is `0` --
GCP's generic "zone exhausted" message was masking a project-level
quota of zero, the same underlying problem AWS reported much more
plainly. A quota increase request (to 2 GPUs, enough for one) was
submitted via the Cloud Quotas API on 2026-12-24 (`POST
.../locations/global/quotaPreferences?quotaPreferenceId=quern-gpus-all-regions-2`,
quota id `GPUS-ALL-REGIONS-per-project`, service
`compute.googleapis.com`), status `reconciling` as of this writing.
Check it with:

```bash
gcloud alpha quota preferences describe quern-gpus-all-regions-2 \
  --project aichemy-dev-01 2>/dev/null || \
curl -s -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H "X-Goog-User-Project: aichemy-dev-01" \
  "https://cloudquotas.googleapis.com/v1/projects/aichemy-dev-01/locations/global/quotaPreferences/quern-gpus-all-regions-2"
```

No instance has run and no cost has been incurred on the GCP side
either -- every `instances create` call failed before anything billable
existed. The firewall rule it created along the way is harmless, costs
nothing idle, and is reused automatically once the quota clears.

## Result (GCP path)

_(to fill in once the quota above clears and
`cloud/gcp/run_gpu_qualification.sh` actually runs against
`gpu-offload-cudarc` -- or `main`, if PR #74 has merged by then)_

- Date:
- Instance: `n1-standard-4` + `nvidia-tesla-t4`, `europe-west1`, image family:
- `nvidia-smi` driver/GPU model:
- `cargo test --release --features gpu gpu::` result (pass/fail):
- Raw log: `docs/benchmarks/raw/gpu-matmul-check-gcp-<timestamp>.txt`
- Follow-up: if this passes, the next step is wiring `GpuMatmul` into an
  actual forward pass and measuring whether the per-call host<->device
  transfer cost is worth paying -- not assumed from a passing correctness
  test alone.

## Result (AWS path)

_(to fill in if/when the AWS quota clears and
`cloud/aws/run_gpu_qualification.sh` is run too -- not required once the
GCP result above exists, since this question only needs answering once,
but worth recording if it happens anyway, e.g. to cross-check against a
different GPU model.)_

- Date:
- Instance: `g4dn.xlarge`, `eu-north-1`, AMI:
- `nvidia-smi` driver/GPU model:
- `cargo test --release --features gpu gpu::` result (pass/fail):
- Raw log: `docs/benchmarks/raw/gpu-matmul-check-<timestamp>.txt`
