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

## Blocker

AWS account `719768632770`'s on-demand G/VT instance vCPU quota in
`eu-north-1` is `0` — a new/low-usage account default, not something
`cloud/aws/provision.sh` can work around. A quota increase request (to
8 vCPUs, enough for one `g4dn.xlarge`) was submitted via the Service
Quotas API on 2026-12-24
(`request-service-quota-increase --service-code ec2 --quota-code
L-DB2E81BA --desired-value 8`, request id
`8eed8ad70a3e42a29ed10ae22d27feb4q3HCMX42`), status `PENDING` as of this
writing. Check it with:

```bash
aws service-quotas get-requested-service-quota-change \
  --region eu-north-1 --request-id 8eed8ad70a3e42a29ed10ae22d27feb4q3HCMX42
```

No instance has run and no cost has been incurred — `provision.sh`
failed at the `RunInstances` API call itself, before anything billable
existed. The security group and key pair it created along the way are
harmless, cost nothing idle, and are reused automatically once the quota
clears.

## Result

_(to fill in once `cloud/aws/run_gpu_qualification.sh` actually runs
against `gpu-offload-cudarc` — or `main`, if PR #74 has merged by then)_

- Date:
- Instance: `g4dn.xlarge`, `eu-north-1`, AMI:
- `nvidia-smi` driver/GPU model:
- `cargo test --release --features gpu gpu::` result (pass/fail):
- Raw log: `docs/benchmarks/raw/gpu-matmul-check-<timestamp>.txt`
- Follow-up: if this passes, the next step is wiring `GpuMatmul` into an
  actual forward pass and measuring whether the per-call host↔device
  transfer cost is worth paying — not assumed from a passing correctness
  test alone.
