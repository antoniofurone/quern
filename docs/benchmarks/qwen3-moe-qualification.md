# Qwen3 MoE qualification (issue #65)

**Status: the forward pass runs against real `Qwen3-30B-A3B` weight
data and produces a correct, coherent completion — confirmed three
independent times on RunPod, 2026-12-25, including a real
`load_ms`/throughput measurement, and a controlled CPU-vs-`--gpu`
comparison where `--gpu` won on every measure (see "Result" and "CPU
vs GPU" below). The full `qualify.py` quality battery also now passed
against this same checkpoint over `--gpu` — issue #86, see "qualify.py
quality battery" below.** Both the config/tensor-name dispatch (done
first, locally, no weight download needed) and the actual forward pass
(done second, on rented hardware) are now confirmed, and issue #77's
GPU dispatch — already shared across the dense and MoE paths in
`src/qwen3.rs`, contrary to an earlier (wrong) note here — has now
been measured on this checkpoint too. What's still open: separating
the MoE path's real compute cost from this cloud provider's own
pod-to-pod hardware variance (six runs total: two OOM-killed on a
too-tight per-pod cgroup memory limit before any fix existed, four
succeeded — see "Result" for all of them).

## Question being answered

1. **Does it load and run at all against the real checkpoint?** Every
   expert's tensor names (`mlp.gate.weight`, `mlp.experts.{e}.
   {gate,up,down}_proj.weight`) were derived from the real
   `config.json`/`model.safetensors.index.json` (see
   `docs/models/qwen3.md`'s "MoE" section) and, as of 2026-12-25,
   exhaustively resolved against both real checkpoints' actual
   `weight_map` (zero missing, zero unaccounted-for, on either
   checkpoint) — not just derived and left unchecked. That same pass
   also caught a real dispatch bug: both real checkpoints report
   `config.json`'s `model_type` as `"qwen3_moe"`, which `generate.rs`'s
   family dispatcher didn't list at all, so either checkpoint would
   have silently fallen through to the GPT-2 loader and failed with a
   confusing, wrong-family error instead of ever reaching
   `Qwen3Model::load`. Fixed, with a regression test that needs no real
   weights to catch it (see `docs/models/qwen3.md`'s own note on this).
   What's **still** unconfirmed: whether the forward pass runs
   correctly against the *real tensor data* (not just real tensor
   *names*) — a missing/misnamed tensor fails loudly at load time by
   design (see `qwen3.rs`'s `load`), but a shape mismatch or a wrong
   per-expert weight only shows up once actual data is loaded and run.
2. **Does generation actually produce coherent text?** Per the standing
   convention from here on (see root README's "Known limitations and
   roadmap" section): this needs both a throughput number *and* a
   qualitative read of real responses
   (`python3 scripts/qualify.py --model-dir <path>`), not throughput
   alone — this is the first model qualified under that convention.
3. **Does the "~3B active of 30B total" claim hold up in practice?**
   Decode throughput compared against a similarly-active-param dense
   model already measured (e.g. `Qwen3-0.6B`'s own numbers), not just
   taken on faith from the parameter-count marketing framing.

## How to run this

A third, dedicated RunPod script pair — deliberately separate from
issue #61's bare matmul check and issue #77's CPU-vs-`--gpu` check,
since this one is CPU-only on purpose (isolating "does MoE-at-this-
scale work at all" from the GPU throughput question):

```bash
cloud/runpod/run_qwen3_moe_qualification.sh [branch-or-commit] [hf-repo]
# defaults: current branch, Qwen/Qwen3-30B-A3B
```

`cloud/runpod/remote/qwen3_moe_check.sh` (what actually runs on the
pod) builds release, downloads the sharded checkpoint via
`scripts/fetch_hf_model.py`, and runs one short generation
(`--seed 42 --temp 0 --max 16`). As of the second run below, it also
retries automatically with `--quantize` if the unquantized attempt is
OOM-killed or times out — see that script's own comment for why.

The full `qualify.py` quality battery against this checkpoint hasn't
been run yet (point 2 above) — at ~0.2-0.3 decode tok/s (see "Result"),
each of its 6 prompts would take a long time; worth doing once there's
either `--gpu` wired through this path too, or acceptance of the cost.

## Result

### Run 1 — 2026-12-25, RunPod, `Qwen3-30B-A3B`, unquantized: PASS

- Pod: RTX 4090, Secure Cloud, 503GiB total host RAM (485GiB available)
- Build: 17.47s. Download: 57GB (16 shards) in 208s.
- Generation (`--seed 42 --temp 0 --max 16`, prompt "The capital of
  France is"): **succeeded**, producing
  `"Paris. The capital of the United Kingdom is London. The capital of
  Germany is"` — coherent and correct, confirming the MoE forward pass
  (routing + per-expert SwiGLU) runs correctly against real bf16
  weight data, not just resolves tensor names.
- Throughput: prefill 0.31 tok/s (5 tokens in 16002.13ms), decode
  0.2 tok/s (16 tokens in 81907.9ms) — very slow. Not yet confirmed
  why (lazy BF16->f32 decode of a huge number of expert tensors read
  from a 57GB file is the leading theory, not yet isolated from disk
  I/O or anything else).
- This run predates the `load_ms` instrumentation (added right after,
  in response to this very question) — no load-time number from this
  run.
- Raw log: `raw/qwen3-moe-check-runpod-Qwen3-30B-A3B-20261225T090607Z.txt`

### Run 2 — 2026-12-25, RunPod, `Qwen3-30B-A3B`, unquantized: FAILED (exit 137)

Relaunched specifically to capture the new `load_ms` measurement.

- Pod: RTX 4090, Secure Cloud — same `GPU_ID`/image as run 1, but a
  **much tighter allocation**: 251GiB total host RAM (vs. run 1's
  503GiB), and critically a **cgroup memory limit of only ~31.7GB**
  (`cgroup_available_mb: 31718` vs. `host_available_mb: 218923` —
  quern's own `hw.rs` correctly detected and logged this, and
  correctly chose not to try caching the 122GB decoded-f32 corpus
  against only a ~15.9GB budget). Build and download both succeeded
  (10.46s / 135s); the process was SIGKILL'd during generation itself,
  before any `"generation complete"` line.
- **Finding, not yet root-caused with certainty** (the pod was already
  torn down, so no `dmesg`/cgroup OOM log was captured): RunPod hands
  out a *different* cgroup memory limit per pod even for the exact
  same `GPU_ID`/image request. The most likely explanation is a cgroup
  OOM kill once resident memory (page cache from reading the 57GB
  file, plus per-access decode buffers, plus whatever else) exceeded
  the ~31.7GB limit — not a bug in quern's own budget logic, which
  behaved correctly up to that point.
  See [`cloud/runpod/remote/qwen3_moe_check.sh`](../../cloud/runpod/remote/qwen3_moe_check.sh)'s
  own comment for the automatic `--quantize` retry this led to.
- Still no `load_ms` number from this run either.
- Raw log: `raw/qwen3-moe-check-runpod-Qwen3-30B-A3B-20261225T091502Z.txt`

### Run 3 — 2026-12-25, RunPod, `Qwen3-30B-A3B`, unquantized: FAILED (exit 137)

Relaunched again, now with the `--quantize` fallback described above.

- Pod: RTX 4090, Secure Cloud — a **third** different allocation for the
  same request: 187GiB total host RAM, cgroup limit ~37.9GB
  (`cgroup_available_mb: 37904` vs. `host_available_mb: 129547`) — more
  headroom than run 2's ~31.7GB, but still far below the model's 57GB.
  Killed even earlier than run 2: this time not even quern's own
  "BF16 weights over RAM budget" log line was reached before the
  SIGKILL, consistent with the page-cache-pressure theory above (simply
  reading/mmapping the 16 shard files to parse headers was enough).
- **A second, unrelated bug found on this same run**: the `--quantize`
  fallback never actually ran. Root cause: `run_generation` restored
  `set -e` *inside itself*, right before its own `return`, and under
  bash, a `return` with non-zero status aborts the whole script
  immediately when errexit is active *at the point `return` executes*
  — regardless of how the caller guards the call site (confirmed by
  direct experiment locally, including that a `return "$ec" || true`
  guard inside the function does **not** help either; the only fix
  that worked was leaving errexit off through the `return` itself, and
  letting every call site restore it afterward). Fixed; verified with a
  local harness reproducing the exact two-call-site structure before
  trusting it against real cloud time again.
- Raw log: `raw/qwen3-moe-check-runpod-Qwen3-30B-A3B-20261225T092522Z.txt`

### Run 4 — 2026-12-25, RunPod, `Qwen3-30B-A3B`, unquantized: PASS

Relaunched after fixing the `set -e`/`return` bug above.

- Pod: RTX 4090, Secure Cloud — this time a generously large
  allocation: **1.0TiB total host RAM, 910GiB available**, no cgroup
  limit tighter than the host (no such log line fired). Build 11.10s,
  download 137s.
- Generation: **succeeded** (exit 0), same prompt/seed/temp as run 1,
  producing the identical completion:
  `"Paris. The capital of the United Kingdom is London. The capital of
  Germany is"` — correctness reconfirmed on a second, independent pod.
- Throughput: prefill **0.15** tok/s, decode **0.11** tok/s — slower
  than run 1's 0.31/0.2, despite having *more* RAM available (910GiB
  vs. 485GiB), not less. This argues against "not enough RAM to cache
  decoded weights" being the main driver of the slow throughput itself
  (point 3 below) — if caching were the bottleneck, more headroom
  should have helped, not hurt. Pod-to-pod CPU/storage variance (a
  different physical host each time, same as the RAM variance already
  seen across runs 1-3) is the more likely explanation for the
  run-to-run difference, not something about this run's memory budget.
- **Still no `load_ms` number — a separate, real gap, caught here**:
  `qwen3_moe_check.sh`'s success path only ever grepped the
  `"generation complete"` line from quern's stderr, never the
  `"model weights loaded"` line the earlier instrumentation commit
  added — so even on a clean, successful run, `load_ms` was logged by
  quern but never surfaced in the captured result. Predates this
  session's `--quantize`-fallback work (run 1, from before `load_ms`
  existed at all, has the same gap, harmlessly, since there was
  nothing to grep for yet). Fixed: the script now also greps for
  `"model weights loaded"` on every run, success or failure.
- Raw log: `raw/qwen3-moe-check-runpod-Qwen3-30B-A3B-20261225T093223Z.txt`

### Run 5 — 2026-12-25, RunPod, `Qwen3-30B-A3B`, unquantized: PASS, `load_ms` captured

- Pod: RTX 4090, Secure Cloud — again 1.0TiB total host RAM (891GiB
  available), no tight cgroup limit. Build 8.73s, download 178s.
- Generation: **succeeded** (exit 0), same completion as runs 1 and 4
  (`"Paris. The capital of the United Kingdom is London. The capital
  of Germany is"`) — correctness confirmed a third independent time.
- **`load_ms`: 76348.89ms (~76.3s)** — reading/mapping the 57GB of
  real weight data before generation could even start. The first
  real number for this question.
- Throughput: prefill 0.3 tok/s, decode 0.2 tok/s — matching run 1
  almost exactly (0.31/0.2), not run 4's slower 0.15/0.11 despite both
  this run and run 4 having similarly large RAM. This supports run 4's
  own tentative conclusion: the run-to-run throughput difference looks
  like ordinary pod-to-pod hardware variance (CPU/storage), not a
  RAM-driven caching effect — available RAM was large and roughly
  similar across runs 1, 4 and 5, yet throughput varied by ~2x between
  them anyway.
- Raw log: `raw/qwen3-moe-check-runpod-Qwen3-30B-A3B-20261225T094122Z.txt`

## CPU vs GPU (issue #77's dispatch, measured on MoE)

**2026-12-25, RunPod, `Qwen3-30B-A3B`: `--gpu` won on every measure.**
Unlike the five runs above (each on a separate pod, so pod-to-pod
hardware variance is mixed into any comparison between them), this
one ran CPU and `--gpu` back-to-back **on the same pod** — the only
genuinely controlled comparison in this whole qualification, the
same way issue #77's own check compared CPU vs. `--gpu` for
`Qwen3-0.6B`. `--gpu` was confirmed actually activated (not a silent
CPU fallback), and produced byte-identical output to the CPU run.

|          | CPU        | `--gpu`    |
|----------|------------|------------|
| load_ms  | 62601.84   | 53621.65   |
| prefill  | 0.2 tok/s  | 0.29 tok/s |
| decode   | 0.12 tok/s | 0.14 tok/s |

This is a different pattern from `Qwen3-0.6B`'s own result
(`gpu-wired-forward-pass.md`): there, `--gpu` won on prefill but
*lost* on decode, because the per-call host↔device transfer cost
dominates a single tiny per-token matmul. Here it won across the
board, including decode. The likely reason: MoE's decode step still
runs several substantial per-expert matmuls per layer (one `gate`/
`up`/`down` projection per selected expert, `num_experts_per_tok` of
them), not one small dense matmul — enough real work per GPU call
to outweigh the fixed transfer cost, unlike the dense 0.6B case.

Caveats, stated plainly rather than oversold: this is **one** pod,
**one** prompt, **one** seed — not a statistically controlled
benchmark, and the absolute throughput here (0.12-0.14 tok/s decode)
is itself within the same slow range as runs 1/4/5's CPU-only
numbers, still far below a similarly-active-param dense model. GPU
helping is a real, measured result; GPU making this model *fast
enough to be practical* is a separate claim this run does not make.

**Caveat added 2026-12-26, after issue #84's own qualification**: this
comparison's `--max 16` generation was almost certainly *already*
running past the point where `GpuMatmul`'s weight cache saturates the
device's VRAM — `gpu-weight-cache.md`'s own measurement found
saturation happens in ~9 seconds, during the prefill of a 6-token
prompt, far short of 16 decode steps. So this table was never
comparing CPU against a cleanly-cached, nothing-evicted GPU path; both
runs here likely already included some amount of the
upload-fails-falls-back-to-CPU behavior #84 found and measured
directly. That `--gpu` still came out ahead anyway, even partially
degraded, is itself informative (the fallback path costs about what
the CPU path alone would, since it calls `ops::matmul_wt` directly
with no GPU dispatch overhead first) — but "won on every measure"
should be read as "won even once partially cache-saturated," not as
evidence of what an unsaturated cache would do. See
`gpu-weight-cache.md` for the full finding and issue #96 for the
follow-up (a bounded/LRU cache) this motivates.

- Raw log: `raw/qwen3-moe-gpu-check-runpod-Qwen3-30B-A3B-20261225T095245Z.txt`

## `qualify.py` quality battery (issue #86)

**2026-12-27, RunPod, RTX 4090, `Qwen3-30B-A3B`, `--gpu --no-think`:
PASS, all 6 steps.** Deferred twice at this file's original CPU-only
~0.1-0.3 decode tok/s (point 2 above) — not practical to run 6 prompts
in one sitting at that speed. What motivated trying again now:
#99/#101/#111/#116's batched native-BF16 GPU GEMM work for the MoE
expert path (see `moe-batched-native-bf16-gemm.md`,
`moe-int8-vram-residency-qwen3-30b.md`) measured ~8-10 decode tok/s on
real hardware — **this run's own per-token timing did not reproduce
that figure, see the "Caution on speed" note below for why, read
before taking anything here as a throughput number.** `qualify.py`
itself gained a `--max-ram-pct` passthrough as part of this issue (it
had no way to forward the `20` every other real-weights script
against this checkpoint needs to avoid runs 2/3's OOM kill above,
until now).

Every step returned `finish_reason: "stop"` (no timeout, no error),
`http_status: 200`:

| Prompt | Elapsed | Completion tokens | Elapsed/token | Result |
|---|---|---|---|---|
| `json_extraction` | 26.83s | 34 | ~0.79s/tok | Correct JSON (name/email/amount extracted) |
| `pii_substitution` | 10.51s | 10 | ~1.05s/tok | Correct, email replaced with `[EMAIL]` |
| `json_array_extraction` | 48.47s | 103 | ~0.47s/tok | Correct 3-item JSON array, right qty/price per item |
| `logic_riddle` | 8.81s | 1 | n/a (mostly prefill) | `"Dog"` — correct |
| `multi_type_pii_listing` | 27.13s | 51 | ~0.53s/tok | Correct: name, email, phone, patient file number, one per line |
| `tool_call_round_trip` | 32.18s | (no `usage` on a tool-call leg) | — | Correct `get_weather(city="Paris")` call, then a correct natural-language answer using the tool's result |

Total wall time for the whole battery (model load + all 6 steps):
under 3 minutes — well within "one sitting." Raw log/full JSON report:
[`raw/qwen3-moe-qualify-battery-runpod-Qwen3-30B-A3B-20261227T230256Z.txt`](raw/qwen3-moe-qualify-battery-runpod-Qwen3-30B-A3B-20261227T230256Z.txt) /
[`.json`](raw/qwen3-moe-qualify-battery-runpod-Qwen3-30B-A3B-20261227T230256Z.json).

**Caution on speed, stated plainly rather than left implicit**: the
"elapsed/token" column above — the only timing this run captured — is
**~1-2 tok/s equivalent**, far below the ~8-10 decode tok/s
`moe-batched-native-bf16-gemm.md`/`moe-int8-vram-residency-qwen3-30b.md`
measured on the same checkpoint/hardware class. Two real, named
reasons, not just a discrepancy noted and left unexplained:

1. **This run's own real `decode_tokens_per_sec` was never captured.**
   `qualify.py` starts `quern serve` with its stdout to `/dev/null` and
   only reads its stderr pipe if startup itself fails
   (`run_correctness_prompt`/`main` in `scripts/qualify.py`) — so the
   `"generation complete"` log line quern itself writes, with the real
   prefill/decode split every other benchmark here relies on, was
   silently discarded for all 6 successful requests. The numbers in
   the table above are client-side HTTP wall time divided by completion
   tokens, which **includes prefill and HTTP/serialization overhead**,
   not decode alone — `logic_riddle`'s single completion token making
   its "elapsed/token" meaningless (8.81s is almost entirely prefill of
   its longer riddle prompt) is the clearest sign of this, not a reason
   to trust the other rows' ratios as decode speed either.
2. **Six different prompts, not one prompt repeated.** The dedicated
   throughput runs above measured steady-state decode on the *same*
   prompt/seed called repeatedly — the GPU expert weight cache stays
   warm against the one routing pattern that prompt produces. This
   battery sends 6 genuinely different prompts through one long-lived
   `quern serve` process; each one's top-8-of-128 routing touches a
   different subset of experts, so each request pays a real share of
   fresh cache misses rather than hitting an already-warm cache the
   way the controlled benchmarks did. Expected to be slower for that
   reason alone, independent of point 1's missing instrumentation.

Net: this run confirms **correctness** (all 6 steps passed, as the
issue asked) and that the *wall-clock* battery is practical in one
sitting — it does **not** confirm steady-state decode throughput at
anything like the 8-10 tok/s figure, and that figure should not be
read onto this run. A real decode-tok/s number for a *mixed-prompt*
qualify.py-style workload is still open — would need the remote
script to capture `quern serve`'s own stderr (trivial: redirect to a
file instead of `/dev/null`/a discarded pipe) on a future run, not
assumed from this one.

Caveat: one run, one seed per prompt, greedy decoding (`temperature`
values from `scripts/qualify.py`'s own fixed prompt table) — the same
scope every other `qualify.py` invocation in this project has (it
grades nothing itself; a human reads the raw responses). Not re-run
against `--quantize` or CPU-only here — `moe-int8-vram-residency-qwen3-30b.md`
already covers the `--quantize` question for this model, and the CPU
case's impracticality is exactly what this run was waiting on GPU work
to fix, not something worth re-confirming by actually running it.

### Still open

- Point 3 above (decode throughput vs. a similarly-active-param dense
  model) — all three successful runs (0.2, 0.11, 0.2 tok/s decode) are
  far slower than `Qwen3-0.6B`'s own CPU decode throughput (~11 tok/s,
  from issue #77's qualification), the opposite of what "~3B active
  params" alone would predict. This now looks like a genuine
  compute/architecture cost of the MoE path itself (many small
  per-expert matmuls, not one large dense one) rather than a memory/
  caching artifact, since RAM availability didn't track the throughput
  differences seen — a real candidate finding, though still not
  isolated with a controlled (non-cloud, non-pod-variance) comparison.
- ~~A real CPU-vs-`--gpu` comparison on this checkpoint~~ — done, see
  "CPU vs GPU" above: `--gpu` won on load, prefill, *and* decode here,
  unlike `Qwen3-0.6B`'s own result. Issue #64's batching work remains
  a separate, unmeasured lever on top of this.
