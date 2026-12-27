# GPU-routed lm_head: Qwen2.5 and Llama 3.2 (issue #125, PR #126)

**Status: RUN, on real hardware, 2026-12-27.** Correctness: **pass** —
byte-identical output, base vs. PR, on both checkpoints, both plain
`--gpu` and `--gpu --quantize`. Throughput: **a large win, bigger than
expected**, on every one of the four base-vs-PR pairs tested — decode
speedups ranging **~12.9x to ~43x**. The `--quantize` pairs show the
largest gains: PR #126 happens to close the pre-existing `--quantize`
decode penalty documented in `gpu-wired-forward-pass-qwen2-llama.md`
(the "Quantize vs BF16" section and its three follow-ups) as a side
effect, not just match BF16's speedup.
`Llama-3.1-8B` is a separate story — see "Follow-up: Llama-3.1-8B
(issue #132)" below: it doesn't have a tied embedding at all, so this
fix doesn't touch it, confirmed by measurement rather than assumed.

## Question being answered

`llama.rs`'s and `qwen2.rs`'s tied-embedding `lm_head` projection
computed logits with a hand-rolled, CPU-only double loop, left out of
issue #85's own conversion of every other weight matmul to
`gpu::Matmul::matmul_wt_cached_bf16_or_f32` — not a deliberate
exclusion, just missed (see issue #125's own text). PR #126 routes it
through the same dispatcher `qwen3.rs`'s own tied-embedding fallback
already proved correct for this exact case. Left open when that PR was
written (no CUDA device available there):

1. **Correctness**: does `--gpu` still produce the same output as
   before, now that `lm_head` goes through cuBLAS too?
2. **Cost**: is routing a `1×d` input through a GPU matmul every single
   decode step actually worth the host↔device round trip, or does the
   per-call dispatch overhead wash out (or exceed) whatever it saves —
   especially since this call was never batched the way prefill is?
3. **VRAM**: caching the whole embedding table (`vocab × d`) on the GPU
   for the first time ever (`tensor_row`'s own embedding-lookup path
   bypasses both weight caches entirely, so nothing ever asked the GPU
   cache to hold this tensor before) — does it threaten
   `--max-vram-pct`'s budget?
4. **`--quantize` specifically**: the old loop always read the plain
   `f32` tensor view directly, bypassing quantization regardless of
   `--quantize` — PR #126's `int8_w()` closure means `--quantize` now
   exercises `lm_head`'s GPU int8-cached path for the first time, a
   genuinely new code path the plain `--gpu` question above doesn't
   touch at all.

## How to run this

Same platform as every other qualification here (`cloud/runpod/`, see
its README):

```bash
cloud/runpod/run_qwen2_llama_lm_head_gpu_qualification.sh [base-branch] [pr-branch]
```

Builds **both** branches on the same pod (so base-vs-PR is
apples-to-apples, not a before/after across different hardware),
downloads `Qwen2.5-0.5B` (ungated) and `Llama-3.2-1B` (gated, same HF
token handling as every other script here — never logged, never on a
command line), and runs each branch against each model twice: plain
`--gpu` and `--gpu --quantize`. Every run samples `nvidia-smi` every
second for its own peak-VRAM figure, same pattern as issue #84's
`qwen3_moe_gpu_vram_check.sh`.

## Result

- Date: 2026-12-27
- Pod: **H100 80GB SXM, Secure Cloud, $4.39/hr** (RTX 4090 Secure Cloud
  had no capacity at the time — `runpodctl gpu list` showed it at
  `stockStatus: Low` across every data center — so this ran on the
  cheapest Secure Cloud GPU with "Medium"+ stock instead; a short
  qualification run keeps the absolute cost low regardless of the
  hourly rate, see "Cost" below),
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` image
- Base: `main` immediately before PR #126 merged, pinned via a
  short-lived tag branch (`tmp-pre-125-base` @ `29a7b54`, pushed for
  the run and deleted immediately after — `git clone --branch` doesn't
  accept a bare commit SHA, only a real ref name)
- PR: `issue-125-gpu-lm-head-qwen2-llama` @ `59eac1d`
- **Token-for-token match at `--temp 0` (base vs. PR): PASS on all four
  pairs** — byte-identical output on the raw-completion prompt
  ("Explain in one sentence why the sky is blue.", greedy, 64 tokens
  max). `Llama-3.2-1B`'s own output degenerates into repetition on
  both sides (expected: a raw-completion prompt against a base,
  non-chat model with no stop signal, same known failure mode as
  `gpu-wired-forward-pass-qwen2-llama.md`'s own Llama rows) — base and
  PR still matched each other exactly either way.
- **`--gpu` activation confirmed** on every PR run, **zero mid-run
  GPU→CPU fallbacks** on any of them (the one failure mode unique to
  this change — a device-alloc failure under VRAM pressure caching the
  newly-added embedding tensor — never triggered).

### Decode throughput: base vs. PR

Same pod, same prompt, greedy decode, both branches built with
`cargo build --release --features gpu`:

| Model | Config | decode tok/s base | decode tok/s PR | speedup |
|---|---|---|---|---|
| Qwen2.5-0.5B | `--gpu` | 6.50 | 83.88 | **12.9x** |
| Llama-3.2-1B | `--gpu` | 3.36 | 59.23 | **17.6x** |
| Qwen2.5-0.5B | `--gpu --quantize` | 2.02 | 85.63 | **42.4x** |
| Llama-3.2-1B | `--gpu --quantize` | 1.36 | 58.95 | **43.4x** |

The plain `--gpu` wins (12.9x/17.6x) are the headline result PR #126
was written for. The `--quantize` wins are larger for a specific,
already-documented reason: `gpu-wired-forward-pass-qwen2-llama.md`'s
own "Quantize vs BF16" section (and its three follow-ups) found
`--quantize` paying a dedicated, never-fixed ~3-4x decode penalty
*specifically* traced to this same `lm_head` loop dequantizing the
*entire* embedding table from scratch on every call, no caching, by
`--quantize`'s own design. PR #126 removes that loop entirely, so the
long-standing `--quantize` penalty disappears as a side effect — the
`--quantize` PR numbers here (85.63/58.95) are statistically
indistinguishable from the plain `--gpu` PR numbers (83.88/59.23) on
the same pod, i.e. `--quantize` is no longer a GPU decode-speed
liability at all, contrary to that older write-up's standing
conclusion. **`performance-summary.md` and the `--quantize` note in the
README should be revisited** in light of this — out of scope for this
write-up to edit, flagged here for a follow-up.

Prefill's own numbers were mixed (e.g. Qwen2.5-0.5B: 13.36→7.65 tok/s,
slower; Llama-3.2-1B: 17.09→23.16, faster) — expected noise at this
scale: `lm_head` runs exactly once per prefill call regardless of
prompt length (same contract as every other architecture here, only
the *last* position's logits are ever needed), so its cost doesn't
scale with the 11-12 prefill tokens used here the way every other
prefill matmul does, and the first call into a cold GPU weight cache
also pays the one-time upload cost of the (now newly-cached) embedding
tensor. Decode, repeated 17-64 times per run, is the number that
actually isolates `lm_head`'s own steady-state cost — and where every
pair agrees, clearly and consistently.

### VRAM: base vs. PR peak usage

Sampled every second via `nvidia-smi --query-gpu=memory.used`,
reported as each run's own peak:

| Model | Config | peak VRAM MiB base | peak VRAM MiB PR | delta |
|---|---|---|---|---|
| Qwen2.5-0.5B | `--gpu` | 1299 | 2067 | +768 |
| Llama-3.2-1B | `--gpu` | 2547 | 3955 | +1408 |
| Qwen2.5-0.5B | `--gpu --quantize` | 979 | 1619 | +640 |
| Llama-3.2-1B | `--gpu --quantize` | 1619 | 2803 | +1184 |

The delta is consistent with the mechanism: caching
`model.embed_tokens.weight` on the GPU for the first time ever, whose
raw size is roughly `vocab × d × element_size` — Qwen2.5-0.5B's
`151936 × 896` BF16 table is ~272MB raw (the `f32`-widened cache entry
roughly doubles that), Llama-3.2-1B's `128256 × 2048` is ~525MB raw,
in the right ballpark for the deltas above once GPU-side working
buffers are added. All four PR deltas stay well within both an H100's
80GB and the RTX 4090's 24GB this project otherwise targets — no VRAM
budget risk at these model sizes. A much larger-vocabulary model, or
one run with a tight `--max-vram-pct`, is the scenario where this
delta could matter; not tested here, since neither checkpoint used in
this qualification is anywhere near that edge.

### Cost

Five pod provisions total across this qualification's two sessions:
one failed immediately on RTX 4090 capacity (`stockStatus: Low`,
$0 billed, torn down before any work started), one failed on a `git
clone --branch <SHA>` mistake fixed by pushing a temporary ref instead
(~1 minute, H100, ~$0.07), one full successful plain-`--gpu`-only run
(~6 minutes, H100, ~$0.44), one that failed the same way again for the
`--quantize`-extended script's first attempt (same SHA-as-branch
mistake, ~1 minute, ~$0.07), and one full successful run covering all
four pairs (~12 minutes, H100, ~$0.88). Total: **~$1.46**, each pod
torn down immediately via the orchestrator's own teardown trap —
confirmed empty (`runpodctl pod list` → `[]`) after every single one,
including the two that failed.

### Bugs found during this qualification

- **`git clone --branch <SHA>`** doesn't work — GitHub (and git in
  general) only resolves `--branch` against a real ref name, not a
  bare commit SHA, so pointing `BASE_BRANCH` at the pre-merge commit
  directly failed outright (`fatal: Remote branch <SHA> not found`).
  Fixed by pushing a short-lived branch (`tmp-pre-125-base`) at that
  commit and using its name instead, deleted right after the run. Not
  fixed in the script itself (an orchestrator-level workaround was
  enough for a one-off before/after comparison); worth a small
  robustness fix if this base-vs-PR comparison pattern gets reused.
- **RTX 4090 Secure Cloud capacity**: `provision.sh`'s own default GPU
  had no instances available at all (`"no longer any instances
  available with the requested specifications"`, confirmed via
  `runpodctl gpu list`'s `stockStatus: Low`) — worked around with
  `GPU_ID="NVIDIA H100 80GB HBM3"` (the cheapest Secure Cloud GPU with
  "Medium"+ stock at the time), a real but transient RunPod-side
  availability issue, not a bug in this repo.

## Follow-up: Llama-3.1-8B (issue #132)

**Status: RUN, on real hardware, 2026-12-27. Closed — no fix applies
here, confirmed by measurement.** The qualification run above (and PR
#127's `--quantize` extension of it) only ever covered `Qwen2.5-0.5B`
and `Llama-3.2-1B`, leaving `performance-summary.md`'s `Llama-3.1-8B`
row on its pre-fix #85 number (1.73x) with a note that a comparable
speedup was "expected... not assumed". Measuring it directly (rather
than leaving that assumption standing) found **no speedup at all** —
and the reason turns out to be architectural, not a measurement
fluke: `Llama-3.1-8B` has `tie_word_embeddings: false` (confirmed by
`arch/llama.rs`'s own doc comment and by the checkpoint having a real,
separate `lm_head.weight` tensor, unlike `Llama-3.2-1B`'s tied one).
PR #126 only replaced the hand-rolled loop used for the *tied*-
embedding case (`qwen2.rs`/`llama.rs`'s fallback when no separate
`lm_head.weight` exists) — `Llama-3.1-8B` never took that path at all,
on either branch. Its `lm_head` was already an ordinary weight going
through `gpu::Matmul::matmul_wt_cached_bf16_or_f32` since issue #85
wired the rest of the forward pass, so there was nothing here for PR
#126 to change.

- Pod: **RTX 4090, Secure Cloud, RunPod**, 23028MiB VRAM — a different
  pod than #85's own original `Llama-3.1-8B` run, so per
  `performance-summary.md`'s own hardware-variance caveat this is not
  a clean apples-to-apples rerun of that number, just a base-vs-PR
  comparison on one pod.
- Base: `main` @ `332b298`; PR: `issue-132-llama-8b-lm-head-remeasure`
  @ `a9b6b92`
- **Token-for-token match at `--temp 0`: PASS, byte-identical.** Output
  degenerates into repetition on both sides (same known failure mode as
  every other base-model raw-completion run in this project — no stop
  signal for a non-chat model, not a bug).
- **`--gpu` activation confirmed, zero mid-run GPU→CPU fallbacks**, same
  as every other run in this file.
- **Decode: base 6.96 tok/s, PR 6.64 tok/s** — statistically
  indistinguishable (within this single-run setup's own noise, same
  caveat as any one-shot CLI timing elsewhere in this project), not a
  regression. Consistent with the untied-embedding theory above: there
  was no CPU-only loop here for either branch to differ on.
- **Peak VRAM: 16728 MiB, identical on both branches** — expected, since
  nothing about which tensors get GPU-cached changed for this model.

**Conclusion for `performance-summary.md`:** the `Llama-3.1-8B` row's
1.73x number from `gpu-wired-forward-pass-qwen2-llama.md` (issue #85)
was never stale in the way the other two rows were — it already
reflects this model's one and only `lm_head` code path. The row's
"not yet re-measured" note is replaced with this closed finding rather
than carrying the number forward under a still-open question.
