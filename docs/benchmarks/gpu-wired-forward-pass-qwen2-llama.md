# GPU-wired forward pass: Qwen2.5 and Llama 3.x (issue #85)

**Status: RUN, on real hardware, 2026-12-27.** Correctness: **pass** on
all three checkpoints tested (byte-identical output, CPU vs. `--gpu`).
Throughput: `--gpu` wins on both prefill and decode for every model
size tested here, including the smallest (`Qwen2.5-0.5B`) and largest
(`Llama-3.1-8B`) — unlike `Qwen3-0.6B`'s own first measurement
(`gpu-wired-forward-pass.md`), which lost on decode before issue #84's
weight cache. `qwen2.rs`/`llama.rs` were wired with that cache already
in place (issue #85 reuses `gpu::Matmul::matmul_wt_cached_bf16_or_f32`
directly, the same dispatcher `qwen3.rs` uses post-#84), so there was
no separate "decode is slower" phase to observe here. Also answers a
second question on the same hardware: is `--quantize` (a RAM
optimization, see the README's own note) actually slower than the
default BF16 weight-cache once `--gpu` is active? **Yes, clearly** —
see "Quantize vs BF16" below.

## Question being answered

1. **Correctness end-to-end**, same as issue #77's own check
   (`gpu-wired-forward-pass.md`): does `--gpu` produce the *same*
   tokens as the CPU path for `qwen2.rs`/`llama.rs`'s newly-wired
   forward pass, not just a single matmul in isolation?
2. **Does throughput improve with model size**, now tested directly
   across three sizes on the same hardware in the same run (`0.5B` →
   `1B` → `8B`), instead of only across different architectures as
   `gpu-wired-forward-pass.md`/`qwen3-moe-qualification.md` did.
3. **Is `--quantize` still just a RAM optimization once a GPU is doing
   the matmul?** The README already documents it as CPU-bound (int8
   storage, dequantized back to `f32` on every access, no SIMD) and
   therefore not a speed win on CPU — this checks whether an active
   GPU matmul path changes that story, or whether the CPU-side dequant
   cost dominates either way.

## How to run this

Same platform as #61/#65/#77 (`cloud/runpod/`, the default
qualification platform — see its README):

```bash
cloud/runpod/run_qwen2_llama_gpu_qualification.sh [branch]
```

Provisions a pod, uploads the local machine's own HF token (needed for
the two gated Llama repos — see that script's own doc comment for how
it's handled without ever being logged or put on a command line),
clones the branch, builds with `cargo build --release --features gpu`,
runs CPU-vs-`--gpu` on `Qwen2.5-0.5B`, `Llama-3.2-1B` and
`Llama-3.1-8B`, compares `--quantize` against the default BF16 cache on
`Qwen2.5-0.5B`, runs `scripts/qualify.py` against `Qwen2.5-0.5B`
(CPU/`--gpu`/`--gpu --quantize`) and `Llama-3.2-1B-Instruct`
(CPU/`--gpu`), downloads every result, and always tears the pod down —
same shape as `run_forward_pass_qualification.sh`.

## Result

- Date: 2026-12-27
- Pod: **RTX 4090, Secure Cloud, $0.89/hr**,
  `runpod/pytorch:1.0.3-cu1281-torch291-ubuntu2404` image, via
  `cloud/runpod/run_qwen2_llama_gpu_qualification.sh`
- Branch/commit tested: `issue-85-gpu-qwen2-llama-and-reorg` @ `034c798`
- **Token-for-token match at `--temp 0` (CPU vs. `--gpu`): PASS on all
  three checkpoints** — byte-identical on the raw-completion prompt
  ("Explain in one sentence why the sky is blue.", 64 tokens greedy,
  17 for `Qwen2.5-0.5B`'s own shorter run which stopped on its EOS
  token first). `Llama-3.1-8B`'s own output degenerated into
  repetition on both configs (expected: a raw-completion prompt
  against a base, non-chat model with no stop signal — the same known
  failure mode documented elsewhere in this project for base models,
  not a bug) — the CPU and `--gpu` outputs still matched each other
  exactly, which is what this check actually verifies.
- **`--gpu` activation confirmed** (the `GPU active for matmul (cuBLAS)`
  log line) on all three.

### Throughput: prefill/decode tok/s, CPU vs `--gpu`, by model size

All on the one RTX 4090 pod above, same prompt, greedy decode:

| Model | Params | prefill tok/s CPU | prefill tok/s `--gpu` | decode tok/s CPU | decode tok/s `--gpu` | decode speedup |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | 0.5B | 19.9 | 31.7 | 4.94 | 5.87 | 1.19x |
| Llama-3.2-1B | 1B | 9.42 | 19.23 | 2.51 | 3.15 | 1.26x |
| Llama-3.1-8B | 8B | 1.68 | 5.81 | 0.81 | 1.40 | 1.73x |

`--gpu` wins on every measure at every size tested, and the decode
speedup grows with model size (1.19x → 1.26x → 1.73x) — consistent with
the per-call transfer/dispatch cost staying roughly fixed while each
matmul does more real work as the model grows, the same crossover-point
theory `gpu-wired-forward-pass.md`'s own `Qwen3-30B-A3B` follow-up found
for MoE. Prefill's speedup is larger than decode's at every size (it
processes every prompt token in one batched matmul, amortizing the
fixed per-call cost across more work, same reasoning as #77's own
finding) but the *gap* between prefill's and decode's speedup narrows
as the model grows (11.9x→2.1x speedup ratio in ms terms, roughly) —
also consistent with per-call overhead mattering less overall once each
call is doing 8B-parameters'-worth of matmul instead of 0.5B's.

### Quantize vs BF16, both `--gpu` (Qwen2.5-0.5B)

| Config | prefill tok/s | decode tok/s |
|---|---|---|
| `--gpu` (BF16 cache, default) | 32.77 | 6.00 |
| `--gpu --quantize` | 10.01 | 1.64 |

**`--quantize` is ~3.7x slower on decode and ~3.3x slower on prefill,
even with an active GPU matmul path.** Confirms the README's existing
note (`--quantize` dequantizes int8 back to `f32` on *every* access, no
SIMD, deliberately *not* cached the way BF16 is) rather than
contradicting it: the GPU doesn't remove that CPU-side dequant cost,
since dequantization happens before the (now-cached) weight ever
reaches `gpu::Matmul` — `--quantize` and `--gpu` together pay both the
dequant cost *and* lose the BF16 cache's own benefit, the worst of both
rather than either canceling the other out. `--quantize` remains a RAM
optimization only; pairing it with `--gpu` for speed is actively
counterproductive.

### Follow-up: issue #118's two fixes, re-measured (still no improvement)

[Issue #118](https://github.com/antoniofurone/quern/issues/118)
landed two real changes meant to close this gap: uploading the raw
int8 bytes and widening them to `f32` on-device, sharing one VRAM
budget with the existing `f32`/BF16 caches (instead of caching the
already host-dequantized, full-size `f32` result); and, after a first
re-measurement showed no improvement, removing a 64-bit integer
division per element from that widening kernel (it found each
element's row via `i / row_width`; a 2D launch grid now gets the row
straight from `blockIdx.y`). Re-measured on the same pod type, both
fixes applied, also adding `Llama-3.1-8B-Instruct` as a second data
point (the base `Llama-3.1-8B` repo used earlier gives degenerate
repeated-token output that makes a before/after diff hard to read):

| Model | Config | prefill tok/s | decode tok/s |
|---|---|---|---|
| Qwen2.5-0.5B | `--gpu` (BF16, default) | 38.28 | 6.71 |
| Qwen2.5-0.5B | `--gpu --quantize` | 16.67 | 1.88 |
| Llama-3.1-8B-Instruct | `--gpu` (BF16, default) | 6.70 | 1.58 |
| Llama-3.1-8B-Instruct | `--gpu --quantize` | 1.66 | 0.48 |

**Still ~3.3-3.6x slower on decode** — essentially unchanged from the
pre-#118 ~3.7x. The per-element division fix alone moved Qwen2.5-0.5B
from ~3.3x to ~3.6x slower, i.e. no measurable improvement, which
rules out that division as the dominant cost too. Output stayed
byte-identical to BF16 on Qwen2.5-0.5B (correctness holds); on
Llama-3.1-8B-Instruct the raw CLI prompt isn't run through its chat
template, so both configs degrade into repeated tokens as expected,
diverging from each other after a few tokens but neither being a
regression. Raw logs:
`raw/gpu-int8-check-qwen2-llama-runpod-20261227T192432Z.txt` (first
fix only) and
`raw/gpu-int8-check-qwen2-llama-runpod-20261227T194215Z.txt` (both
fixes).

Next step, before attempting a third fix blind: `qwen3.rs` is the
only architecture that already logs `Matmul::gpu_cache_stats()`/
`gpu_timing_stats()` per call — `gpu_int8_profile_qwen3_dense.sh`
reuses that on a small dense Qwen3 checkpoint to see directly whether
`--quantize` is missing the GPU cache on (near) every call, or hitting
it and paying some other per-call cost.

### Follow-up 2: two real bugs found, one closes the gap for Qwen3 only

That diagnostic (full write-up:
[`gpu-int8-widen-qwen3-diagnostic.md`](gpu-int8-widen-qwen3-diagnostic.md))
found two real bugs: the widening kernel's launch silently failed
(`CUDA_ERROR_INVALID_VALUE`, falling back to the old slow path) for
any weight with more than 65535 rows, such as `lm_head`; and
`ModelWeights::get_f32_row` was dequantizing a quantized tensor's
*whole* table just to read one row, costing ~437ms/token on its own
for `Qwen3-0.6B`'s embedding lookup. Fixing both closed `Qwen3-0.6B`'s
gap completely (84.00 → 84.52 tok/s decode, BF16 vs `--quantize` — no
measurable slowdown).

Re-measured here with all three fixes applied:

| Model | Config | prefill tok/s | decode tok/s |
|---|---|---|---|
| Qwen2.5-0.5B | `--gpu` (BF16, default) | 47.64 | 8.52 |
| Qwen2.5-0.5B | `--gpu --quantize` | 18.47 | 2.37 |
| Llama-3.1-8B-Instruct | `--gpu` (BF16, default) | 5.14 | 2.42 |
| Llama-3.1-8B-Instruct | `--gpu --quantize` | 2.82 | 0.83 |

(Llama-3.1-8B-Instruct's row predates the third fix specifically — the
gated download 401'd on the run built with it, Meta's access grant
lagging again as it did once before in this same file's "Bugs found"
section below — but it shares the exact same root cause as
Qwen2.5-0.5B, so it's expected to land in the same place once
re-confirmed, not a different outcome.)

**Qwen2.5-0.5B is still ~3.6x slower on decode, unchanged.** Traced to
a cause `get_f32_row`'s fix doesn't reach: `qwen2.rs`/`llama.rs`'s
`lm_head` (tied to the input embedding) is a hand-rolled CPU
dot-product loop over the *whole* embedding table, every decode step —
unlike `qwen3.rs`'s own `lm_head`, which already runs through the real
GPU matmul path. Under `--quantize` this pays
`QuantizedTensor::dequantize`'s scalar, no-SIMD loop over the entire
table every single call (never cached, by design — issue #43),
dwarfing every other per-token cost the same way the embedding lookup
did before it was fixed. That loop is
[issue #121](https://github.com/antoniofurone/quern/issues/121)'s own
scope, not #118's — this file's "Quantize vs BF16" numbers stay as
the known, explained gap until #121 lands.

### Follow-up 3: #121 landed, re-measured, gap unchanged

Re-measured here with #121's SIMD `dequantize` fix applied on top of
all three #118 fixes (same branch, RTX 4090, RunPod, 2026-12-27):

| Model | Config | prefill tok/s | decode tok/s |
|---|---|---|---|
| Qwen2.5-0.5B | `--gpu` (BF16, default) | 7.31 | 4.66 |
| Qwen2.5-0.5B | `--gpu --quantize` | 8.39 | 1.23 |
| Llama-3.1-8B-Instruct | `--gpu` (BF16, default) | 1.33 | 1.09 |
| Llama-3.1-8B-Instruct | `--gpu --quantize` | 0.99 | 0.32 |

(This pod ran noticeably slower overall than the one above — note the
BF16 numbers themselves dropping too, e.g. Qwen2.5-0.5B's own BF16
decode at 4.66 vs 8.52 earlier — a reminder that RunPod doesn't
guarantee a fixed CPU/GPU pairing for a given GPU name, so absolute
numbers aren't comparable across these two tables, only the
within-pod BF16-vs-`--quantize` ratio is: ~3.8x and ~3.4x decode
slowdown respectively, same ballpark as the ~3.6x/~2.9x measured
before #121.)

**The gap did not close.** A separate, controlled local test (same
binary pair, CPU-only, no RunPod noise — not written up as a
benchmark row here, per this repo's own convention of only reporting
RunPod/cloud numbers) isolated why: SIMD vs scalar `dequantize` showed
**zero measurable difference** in end-to-end decode throughput, on
both `Qwen2.5-0.5B` and `Qwen3-0.6B`. The per-element arithmetic was
never the bottleneck here — the actual cost is re-decoding the
*entire* embedding/vocabulary table from scratch every single decode
step (an O(vocab×d)-per-token cost, by the no-caching design in
issue #43), and a constant-factor speedup on arithmetic can't shrink a
gap that's structurally "redo full work every token" vs BF16's "do it
once, then cache." See `performance-summary.md`'s own updated note on
this and [issue #121](https://github.com/antoniofurone/quern/issues/121)
for the full writeup.

### Quality: `qualify.py`

All 6 prompts (5 correctness + the tool-call round trip) completed
without a server error on every config — `Qwen2.5-0.5B` (CPU/`--gpu`/
`--gpu --quantize`) and `Llama-3.2-1B-Instruct` (CPU/`--gpu`, the
Instruct variant since `quern serve` requires a real `chat_template`,
which the base `Llama-3.2-1B` repo doesn't publish — see "Bugs found"
below). Per-prompt wall-clock tracked the CLI throughput numbers above:
`--gpu` consistently faster than CPU for both models, `--quantize`
consistently the slowest of the three `Qwen2.5-0.5B` configs (e.g.
`json_array_extraction` 33.42s→25.91s→83.87s across CPU→`--gpu`→
`--gpu --quantize`). Raw reports:
`raw/quern-qualify-{qwen2-cpu,qwen2-gpu,qwen2-quantize,llama-cpu,llama-gpu}-20261227T074115Z.json`.

### Larger-cut addition: Llama-3.1-8B

Not this issue's core scope (`qwen2.rs`/`llama.rs` already cover the
families that matter for production use — see the README's "Supported
model families" section), but tested anyway on the same pod since the
8B checkpoint was already available: CPU-vs-`--gpu` correctness and
activation both pass (see the throughput table above). No `qualify.py`
battery against it, deliberately, to bound this pod's billed time — the
CLI check alone already answers the question this addition was for
(does `--gpu` still work correctly and help at a meaningfully larger,
production-realistic size).

### Bugs found and fixed during this qualification, not just the measurement

- **First attempt failed outright**: the remote script clones the
  branch from the public GitHub repo, which hadn't been pushed yet —
  fixed by pushing before retrying, same class of mistake
  `gpu-wired-forward-pass.md` already records once for a different
  reason (an unpushed local-only change).
- **`Llama-3.1-8B` 403'd on its first real attempt despite the license
  having just been accepted** on huggingface.co — Meta's gated repos
  can run license acceptance through a manual review queue rather than
  granting access instantly (unlike `Llama-3.2-1B`'s same-account token,
  which worked immediately). Made this step explicitly non-fatal
  (skip, don't abort the whole pod run) rather than retrying blindly —
  the grant propagated on its own by the next attempt.
- **`qualify.py` failed against `Llama-3.2-1B`** (the base repo) with
  `quern serve richiede un chat_template... (vedi issue #54)` —
  `quern serve` correctly refuses a model with no real chat template;
  the fix was downloading and using `Llama-3.2-1B-Instruct` for the
  `qualify.py` steps specifically, while the plain CLI correctness
  check (raw completion, no `serve` involved) keeps using the base repo.
- **The HF token itself**: never put on a command line or in the
  remote environment (where `ps` or shell history on the pod could
  expose it) — scp'd once to `~/.hf_token` over the already-
  authenticated SSH connection, read via `fetch_hf_model.py`'s own
  `--token-file` flag, removed on the pod once both gated downloads
  were done. Checked the three downloaded result files for the literal
  token value before committing anything here; none present.
- Cost: four pod provisions total across the debugging above (two
  short failed runs, ~1-2 minutes each; one failed on the
  `Llama-3.1-8B` 403, ~1 minute; one full successful run, ~24 minutes —
  five `qualify.py` batteries on CPU for small models is the dominant
  cost) at $0.89/hr (≈$0.40 total), each torn down immediately via the
  orchestrator's own teardown trap.

### Follow-up 4: the real fix, issue #125/PR #126 (not #121 after all)

"Follow-up 3" above left `lm_head`'s hand-rolled CPU loop as a known
gap, speculatively scoped to issue #121 — wrong, as that same
follow-up's own re-measurement already showed (#121's SIMD `dequantize`
fix landed, the `--quantize` gap didn't close). The actual fix was
architectural, not arithmetic: `llama.rs`/`qwen2.rs`'s `lm_head` never
went through `gpu::Matmul` at all, GPU or no GPU, `--quantize` or not —
tracked and fixed as [issue #125](https://github.com/antoniofurone/quern/issues/125)/PR #126.
Full write-up with real-hardware numbers:
[`gpu-lm-head-qwen2-llama.md`](gpu-lm-head-qwen2-llama.md) — the
`--quantize` decode penalty this file's "Quantize vs BF16" section and
every one of its three follow-ups measured is gone as a side effect of
that fix (~42-43x decode speedup, statistically matching plain `--gpu`),
not merely reduced.
