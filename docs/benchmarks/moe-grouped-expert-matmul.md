# Grouping MoE expert matmuls by selected expert: does it actually pay off on real weights? (issue #99)

**Status: measured on real GPU hardware (RunPod, RTX 4090), 2026-12-26.**
PR #100's own description left this open: correctness was verified locally
with a synthetic unit test (no real MoE checkpoint fits this dev machine),
but whether grouping tokens by selected expert actually speeds up real
`Qwen3-30B-A3B` decoding — or whether real routing spreads tokens too thin
across 128 experts for grouping to matter — hadn't been measured. It does:
**2.62x faster** per batched decode step at `batch_size=4`, with identical
generated text before and after.

## Question being answered

`forward_batch`'s MoE branch used to loop one token at a time regardless of
batch size: one router-logit matmul call and one `swiglu` call per
`(token, expert)` pair. Issue #99 batches the router-logit computation and
groups tokens by selected expert so each distinct expert touched by a batch
runs its `swiglu` once, over every token routed to it, instead of once per
token. Two things needed a real checkpoint to answer, not just a synthetic
test:

1. Does this actually reduce wall-clock/compute time on `Qwen3-30B-A3B`'s
   real weights, or does the bookkeeping overhead eat the savings?
2. Does real token routing (128 experts, top-8 per token) produce enough
   same-expert overlap within a batch for grouping to matter in practice?

## How this was run

`cloud/runpod/run_qwen3_moe_grouped_expert_qualification.sh main
moe-grouped-expert-matmul` — builds both refs from separate clones, shares
one ~61GB model download between them, then runs each as `quern serve --gpu
--continuous-batching --max-concurrent 4` with 4 identical concurrent
requests (`"Tell me a short fact about the planet Mars."`, `seed=42`,
`temp=0`, `max_tokens=12`). Compares `generate::run_batcher`'s own
`forward_ms` field (via `RUST_LOG=debug`) at `batch_size=4`, not
wall-clock, so HTTP/curl overhead doesn't dilute the comparison. Raw log:
`docs/benchmarks/raw/qwen3-moe-grouped-expert-check-runpod-Qwen3-30B-A3B-20261226T075054Z.txt`.

**Important caveat on this scenario**: all 4 requests share the exact same
prompt/seed/temperature. Under greedy decoding this means all 4 produce
identical token sequences, so every request routes to the *exact same*
experts at every step — 100% same-expert overlap within the batch, the best
case grouping can possibly see. Real traffic with different prompts would
very likely see less overlap and a smaller (but still real, since routing
is far from uniform across 128 experts for related inputs) speedup — not
measured here.

## Result

| | BEFORE (#99 not applied) | AFTER (#99 applied) |
|---|---|---|
| avg `forward_ms` at `batch_size=4` (steady state) | 20,388.47 ms (n=12 batches) | 7,780.94 ms (n=11 batches) |
| **speedup** | | **2.62x** |
| generated text | `<think>\nOkay, the user asked for a short fact about` | same, byte-identical |
| GPU activated | confirmed (`GPU active for matmul (cuBLAS)`) | confirmed |

**Correctness held on real weights**: both runs produced byte-identical
output for this prompt/seed, despite the floating-point reordering
`moe_dispatch_grouped_by_expert`'s own doc comment explains (summing a
token's selected experts in ascending `expert_idx` order instead of
`moe_topk`'s weight-descending order) — not guaranteed in general, just not
visible at this prompt's precision in this particular run.

**Absolute throughput is still slow, and #99 doesn't change that**: per the
server's own `decode_tokens_per_sec`, BEFORE and AFTER both land around
0.13–0.16 tokens/sec *per individual request* — barely different at this
rounding, because that figure blends in each run's own cold-start step
(GPU weight cache filling for the first time: 149s BEFORE, 17.9–21.8s
AFTER) with the steady-state batches. The real, isolated effect of #99 is
the steady-state `forward_ms` comparison above, not this blended per-request
figure. This model's absolute decode speed on this hardware is bottlenecked
by something #99 was never meant to fix — the sheer number of distinct
`(layer, expert)` weight matrices a single token must touch regardless of
batching (see "Open follow-up" below).

## A real script bug found and fixed along the way

The first attempt at this run completed all of its real work (both builds,
the download, both server runs, the full comparison, written to the result
file with a clean `RESULT_MARKER exit=0`) — but the orchestrator's own SSH
session never returned, leaving the pod running and accruing cost well past
when the work was actually done. Same root cause already documented in
`remote/qwen3_moe_gpu_vram_check.sh`'s own comment for its memory sampler:
`quern serve`'s background job had its stdout/stderr redirected to a log
file, but not its stdin, which stayed connected to the SSH session's own
channel — SSH waits for every fd on that channel to close, not just for the
named remote command to exit, so the long-lived background server kept
holding the whole session open even after it was `kill`ed (the fd reference
is released on exit, but the exit itself only happens once this script
reaches that point, long after SSH itself needed to release the channel to
let the script continue past the first server run). Fixed in
`remote/qwen3_moe_grouped_expert_check.sh`: `</dev/null` on both `quern
serve` launches, plus `disown`. Recovered by hand this time (manual `scp` +
`cloud/runpod/teardown.sh`) rather than losing the already-complete result.

## Open follow-up

Issue #101 (opened from this benchmark): a single, unbatched request's own
decode step still has nothing to group against — one token alone still
touches 8 of 128 experts × 48 layers independently, with no other token in
the same batch call to share an expert with. That's a different, narrower
problem than #99 solved (which is about *multiple tokens in one batch*
sharing an expert) — the per-call overhead of many small matmuls for a
*single* token's own selected experts.
