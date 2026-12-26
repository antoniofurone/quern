# GPU weight cache: does avoiding re-upload actually help? (issue #84)

**Status: RUN, on real hardware, 2026-12-26, `Qwen3-0.6B`.** Correctness:
**pass** (byte-identical CPU vs. `--gpu`, same as the uncached baseline;
all 6 `qualify.py` prompts completed with `finish_reason: "stop"` on
both configs). Throughput: **a real win, not just "less bad"** — see
"Result" below. This flips the conclusion `gpu-wired-forward-pass.md`
reached for this same model: there, `--gpu` *lost* on decode because
the per-call transfer cost dominated; here, with the weight upload
cached, `--gpu` wins on every measure. The `Qwen3-30B-A3B` run (the one
that also answers the VRAM-risk question) is still open — see below.

## Question being answered

1. **Correctness on a real device.** `GpuMatmul::matmul_wt_cached`'s own
   unit test (`matmul_wt_cached_matches_cpu_and_reuses_the_upload_on_a_hit`)
   only runs when `available()` is `true` — never on this machine. Does
   a cache *hit* (the second-or-later call for a given tensor name)
   still produce the same numbers as the CPU, not just a cache *miss*
   (the first call, which is just `matmul_wt` with extra bookkeeping)?
2. **Does skipping the re-upload actually move throughput?** The
   question `gpu-wired-forward-pass.md` left open for `Qwen3-0.6B`: its
   per-call host↔device transfer cost (upload `a`, upload `w`, download
   `y`) was found to dominate decode on a small dense model, making
   `--gpu` *slower* than CPU there. This issue removes one of the three
   transfers per call (the `w` upload, once a tensor has been seen
   once) — does that close the gap on `Qwen3-0.6B`'s decode, and does it
   widen `--gpu`'s existing lead on `Qwen3-30B-A3B` (where
   `qwen3-moe-qualification.md` found `--gpu` already won on every
   measure, including decode, likely because each MoE decode step's
   several per-expert matmuls do enough real work to outweigh the
   *uncached* transfer cost already)?
3. **Does the unconditional, unbounded cache actually fit in VRAM for
   the models already qualified on real hardware?** `Qwen3-0.6B`'s full
   weight set is small enough that caching all of it is clearly safe.
   `Qwen3-30B-A3B`'s ~57GB of bf16 weights against an RTX 4090's 24GB of
   VRAM is the opposite case — flagged as a real, currently-unguarded
   OOM risk in `src/gpu.rs`'s own module doc comment, not a hypothetical
   one, since nothing here evicts a cached tensor. Whether it actually
   OOMs in practice (vs. only ever caching the subset of experts real
   traffic happens to select) is itself worth finding out rather than
   assuming either way.

## How to run this

Same platform and pattern as every other GPU claim in this directory
(`cloud/runpod/`, the default qualification platform):

```bash
cargo build --release --features gpu
./target/release/quern --model-dir models/Qwen3-0.6B --seed 42 --temp 0 --max 64 --gpu "prompt" > gpu_cached.out
diff gpu.out gpu_cached.out   # exact match expected vs. the uncached --gpu run in gpu-wired-forward-pass.md
```

For the throughput question, the same two prompts/scripts already used
in `gpu-wired-forward-pass.md` (`Qwen3-0.6B`) and
`qwen3-moe-qualification.md` (`Qwen3-30B-A3B`) are the right comparison
points — this issue changes nothing about the model, only about how
many times the same weight gets uploaded, so re-running those same
measurements against this branch is the controlled comparison, not a
new prompt. For the VRAM question specifically: run the MoE checkpoint
long enough (more decode steps than the earlier qualification runs
used) to see whether the cache's resident size climbs toward the
device's VRAM limit, or plateaus once the active experts have mostly
been seen once — `nvidia-smi` alongside the run, not just `quern`'s own
logs, is the way to actually observe this rather than infer it.

## Result

### `Qwen3-0.6B` — 2026-12-26

- Pod: RTX 4090, Secure Cloud, same image/script shape as every other
  run in this directory, via `cloud/runpod/run_forward_pass_qualification.sh
  gpu-weight-cache`
- Branch/commit tested: `gpu-weight-cache` @ `5000ab0` (this PR)
- **Token-for-token match at `--temp 0` (CPU vs. `--gpu`): PASS** —
  byte-identical, same as the uncached baseline in
  `gpu-wired-forward-pass.md`. A cache *hit* (every call after the
  first for a given tensor name — i.e. every token generated after the
  first) produces the same numbers as a cache *miss*, confirmed by this
  being an unconditional diff over a 64-token greedy decode, not a
  single-call unit test.
- Throughput, same prompt (11-token prefill, 64-token greedy decode),
  same pod for both configs (so this comparison is apples-to-apples,
  even though the absolute numbers aren't comparable to
  `gpu-wired-forward-pass.md`'s own run, on a different pod with
  different CPU specs):

  | | prefill tok/s | decode tok/s |
  |---|---|---|
  | CPU | 10.53 | 13.09 |
  | `--gpu` (cached) | **26.16** | **57.85** |

  **`--gpu` now wins on both measures** — prefill ~2.5x faster, decode
  ~4.4x faster. This is the opposite of `gpu-wired-forward-pass.md`'s
  own finding for this exact model (`--gpu` lost on decode there,
  ~0.58x). The difference is entirely this issue's own change: that
  run's `--gpu` re-uploaded every weight on every call; this one
  uploads each weight once (on this model, the very first forward
  call) and reuses it for every token after. Decode's per-token cost
  used to be dominated by the `w` upload; removing it was enough to
  flip the model's own decode-is-slower-on-GPU conclusion, not just
  narrow it.
- Quality: `qualify.py`'s 6-prompt battery ran clean on both configs
  (all `finish_reason: "stop"`, no errors) — and `--gpu` was faster on
  **every single prompt**, not just on average (CPU total ≈35.5s,
  `--gpu` total ≈11.9s — roughly the same ~3x this table's decode
  number would predict): `json_extraction` 5.36s→2.09s,
  `pii_substitution` 1.85s→0.46s, `json_array_extraction`
  13.69s→4.48s, `logic_riddle` 2.02s→0.66s, `multi_type_pii_listing`
  3.3s→1.15s, `tool_call_round_trip` 9.29s→3.2s. Unlike
  `gpu-wired-forward-pass.md`'s own mixed per-prompt result (some
  prompts got slower on `--gpu` there), every prompt improved here.
- Raw logs: `raw/gpu-forward-pass-check-runpod-20261226T052341Z.txt`,
  `raw/gpu-forward-pass-qualify-{cpu,gpu}-runpod-20261226T052341Z.json`
- Cost: one pod run, ~1 hour of wall clock mostly spent on this
  session's own investigation/build steps before launching, but the
  pod itself was up for only a few minutes (build + download + CLI
  runs + two `qualify.py` passes) at $0.89/hr, torn down immediately
  after via the orchestrator script's own teardown trap.

### `Qwen3-30B-A3B` — not yet run

Still open: whether caching narrows the gap further on a model where
`--gpu` already won on every measure *without* caching
(`qwen3-moe-qualification.md`'s own finding), and — the question this
model actually exists to answer for this issue — whether the cache's
unconditional, unbounded growth threatens the RTX 4090's 24GB of VRAM
against this checkpoint's ~57GB of bf16 weights. Planned as a
follow-up run with `nvidia-smi` sampled alongside a longer generation
than earlier MoE runs used, specifically to watch the cache's resident
size rather than just confirm it completes.
