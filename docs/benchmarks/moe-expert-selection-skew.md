# Issue #161: is MoE expert selection skewed enough for a frequency-aware eviction policy to be worth writing?

#161 was split off from #113's six candidate ideas for `BoundedCache`
(#96, the GPU VRAM weight cache): today's cache is a plain LRU, with
no notion that a layer's own router/norm weights are touched every
token while an individual MoE expert is only touched when the router
selects it. #116's own real-hardware measurement (90.2%/94.6% GPU
weight-cache hit rate, with upload-on-miss costing 43-49% of measured
GPU-ns time) is real motivation for *wanting* a smarter policy, but it
says nothing about whether one would actually help: a GDSF-style
frequency-aware score only beats plain LRU if expert selection is
genuinely skewed (some experts picked far more often than others). If
routing is close to uniform — plausible, since load-balancing across
experts is often an explicit training objective — no eviction policy
can exploit frequency it doesn't have.

#116's own benchmark can't answer this: one prompt ("Tell me a short
fact about the planet Mars."), greedy/deterministic decoding, 20
tokens. If a MoE router specializes by topic/domain at all, that
single short run would only ever show *that one topic's* expert
subset, however skewed or uniform that happens to look — not a
believable sample of real traffic.

## What this measures, and how

`qwen3.rs`'s `Qwen3Model::moe_single_token` (the single-token decode
path — the realistic `quern serve`/CLI decode-loop case, not prefill)
now records a cumulative `(layer_idx, expert_idx) -> times selected`
count in a `Mutex<HashMap<..>>` field, `expert_picks`. Always
collected (a handful of `HashMap` inserts per layer per token,
negligible next to a GEMM); only ever read and logged — one
`tracing::info!` line, cumulative counts as a compact
`"layer:expert=count"` CSV field — when `QUERN_LOG_EXPERT_PICKS` is
set, so default behavior for every other `quern`/`quern serve` run is
unchanged. No eviction-policy code was written for this issue; this
is purely the "measure before you build" step #161's own text asked
for.

`cloud/runpod/remote/qwen3_moe_expert_pick_diagnostic.sh` runs the
real `Qwen3-30B-A3B` checkpoint once per prompt across **eight
different topics/domains** (astronomy, cooking, history, code,
poetry, sports, finance, math — deliberately not variations on one
subject), 80 tokens each, `seed=42 temp=0 --gpu`, each with
`QUERN_LOG_EXPERT_PICKS=1`. `cloud/runpod/remote/analyze_expert_picks.py`
parses every run's diagnostic line, reports per-layer concentration
(top-1/top-3 share of picks, Gini coefficient) per prompt and merged
across all eight, and prints an explicit "worth it or not" read based
on the merged per-layer median top-3 share.

## Real-hardware run (RunPod, H100 80GB HBM3)

Branch `issue-161-expert-selection-diagnostic`, commit `f3396b9`,
`Qwen/Qwen3-30B-A3B`. All eight prompts completed; raw per-prompt logs
and the full result (including per-prompt tables, not just the merged
one) are in
[`raw/qwen3-moe-expert-pick-diagnostic-runpod-Qwen3-30B-A3B-20261228T135647Z.txt`](raw/qwen3-moe-expert-pick-diagnostic-runpod-Qwen3-30B-A3B-20261228T135647Z.txt)
and
[`raw/qwen3-moe-expert-pick-diagnostic-runpod-Qwen3-30B-A3B-20261228T135647Z-logs/`](raw/qwen3-moe-expert-pick-diagnostic-runpod-Qwen3-30B-A3B-20261228T135647Z-logs/).

Merged across all 8 prompts (242,688 total picks, 48 MoE layers, 128
experts/layer):

| | min | median | max |
|---|---|---|---|
| top1_share (per layer) | 2.5% | 4.4% | 8.4% |
| top3_share (per layer) | 6.6% | 11.2% | 14.8% |
| Gini coefficient (per layer) | 0.37 | 0.49 | 0.53 |

Every layer saw 101-124 distinct experts touched out of 128 available,
even with only 8 prompts x 80 tokens. For reference, perfectly uniform
selection over 128 experts would give `top1_share ≈ 0.8%`; the
measured 2.5-8.4% is above that, but far below the kind of
concentration (a handful of experts dominating, e.g. top3_share well
above 40%) that would make a frequency-aware score clearly worth its
added complexity over plain LRU.

Generated text was coherent and on-topic for all 8 prompts (greedy
decode; several ran past their natural answer within the 80-token
budget and continued elaborating the prompt's own constraints instead
of stopping, a base-model behavior unrelated to this diagnostic).

## Conclusion

Expert selection is **close to uniform** across these eight varied
prompts, not meaningfully skewed. A GDSF-style frequency-aware
eviction policy has little room to beat plain LRU here — the
measurement #161's own text asked for before implementing anything
now exists, and it doesn't support writing that code.
**Recommendation: close #161 as "measured, not worth it"** rather than
implementing the policy, consistent with this project's own "a
mechanism that sounds plausible isn't the same as one that's been
measured to help" posture elsewhere in this directory (e.g.
`moe-int8-vram-residency-qwen3-30b.md`'s own negative result).

If a future model's router turns out to specialize much more sharply
by domain than `Qwen3-30B-A3B`'s does here, or if a specific
production traffic mix shows different skew than these eight
synthetic prompts, this same instrumentation
(`QUERN_LOG_EXPERT_PICKS=1`) can be pointed at that real traffic
without writing anything new.
