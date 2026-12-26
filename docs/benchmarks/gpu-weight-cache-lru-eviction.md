# GPU weight cache eviction: does `--max-vram-pct` actually prevent the saturation seen in #84? (issue #96, GPU side)

**Status: implemented, locally verified, and confirmed on real GPU hardware.**
`gpu-weight-cache.md` (issue #84) found the GPU weight-upload cache's original
unconditional growth genuinely saturates an RTX 4090's 24GB VRAM in roughly 9
seconds against `Qwen3-30B-A3B`'s MoE experts. This is the fix: a generic,
budget-bounded, least-recently-used-evicting cache (`src/cache.rs`'s
`BoundedCache`), sized to `--max-vram-pct` percent of the device's free VRAM
at startup. Re-run on the same model/prompt/scenario `gpu-weight-cache.md`
already used once, on RunPod: VRAM plateaus at the configured budget instead
of saturating, and the fallback storm is gone entirely (0 events vs. 102,667)
— see "Real hardware (RunPod, RTX 4090): confirmed" below for the full
numbers.

## Question being answered

1. Does a generic, bounded, LRU-evicting cache (reusable later for issue
   #98's host-RAM cache, not just this GPU one) correctly bound VRAM usage
   instead of growing without limit, while staying correct under concurrent
   access from multiple request threads (`--continuous-batching`/
   `--max-concurrent`)?
2. On `Qwen3-30B-A3B`, does VRAM usage now plateau near the configured budget
   instead of saturating to ~97% as it did in #84's own run, and does that
   change the fallback-storm/throughput picture `gpu-weight-cache.md` measured?

## What changed

- `src/cache.rs` (new): `BoundedCache<K, V>`, a hand-rolled (not an `lru`-crate
  dependency — see the module's own doc comment for why) budget-bounded cache.
  `insert` evicts the least-recently-used entry first once a new one would
  exceed the budget; `insert_if_idle` is the same, but skips an eviction
  candidate a caller-supplied predicate marks as still in use, falling
  through to the next-least-recently-used one instead, or accepting a
  transient overshoot if every remaining entry is currently busy.
- `src/gpu.rs`: `GpuMatmul::weight_cache` changed from an unconditional
  `Mutex<HashMap<String, Arc<CudaSlice<f32>>>>` to a
  `Mutex<BoundedCache<String, Arc<CudaSlice<f32>>>>`. `GpuMatmul::new` now
  queries `CudaContext::mem_get_info()` for the device's free/total VRAM and
  sizes the cache's budget to `max_vram_pct` percent of the free figure —
  logged (`free_mb`/`total_mb`/`budget_mb`) so a real run's log confirms what
  budget was actually used, not just what was requested.
  `GpuMatmul::cached_upload` now calls `insert_if_idle` with
  `|v| Arc::strong_count(v) <= 1` as the "is this entry idle" predicate.
- New CLI flag `--max-vram-pct N` (default `80`), threaded through both
  `quern`'s plain CLI and `quern serve`, mirroring `--max-ram-pct`'s own
  plumbing. Higher default than `--max-ram-pct`'s `50`: a GPU's VRAM, unlike
  host RAM, isn't normally shared with an entire operating system.

## The concurrency gap this doesn't eliminate — only narrows

Raised explicitly mid-implementation (not discovered after the fact): `quern
serve`'s `--max-concurrent`/`--continuous-batching` run multiple request
threads against one shared `Arc<LoadedModel>` with no lock around the forward
pass itself (see `server.rs`'s own module doc comment — this is deliberate and
already safe for the model's read-only weights). `BoundedCache::get` hands out
a *clone* of the cached `Arc<CudaSlice<f32>>`, which the caller then uses for
the rest of its own in-flight cuBLAS call *after* releasing the cache's lock.
A second thread can legally evict that same cache entry in the meantime. This
stays memory-safe on its own — the `Arc`'s device buffer isn't actually freed
until every clone, including the first thread's in-flight one, is dropped —
but it means the cache's own `used_bytes` bookkeeping can silently undercount
memory that's still genuinely resident, letting a *further* insert overshoot
the real VRAM budget by however much is alive only because another thread is
still using it.

`insert_if_idle`'s `is_idle` predicate (`Arc::strong_count(v) <= 1`) narrows
this gap rather than closing it: eviction prefers an entry nobody else holds a
reference to right now, but if every remaining entry happens to be busy at the
exact moment an insert needs room, the new entry is still inserted anyway,
exceeding the configured budget rather than blocking the caller's forward pass
or refusing to cache. The resulting overshoot is bounded by however many
distinct tensors are concurrently in flight — at most `--max-concurrent` (or
`--continuous-batching`'s own batch size) entries' worth, not unbounded — judged
a better trade than making one thread's forward pass wait on another's.

Not yet measured under real concurrent load: this project's own `--continuous-
batching` measurements (`continuous-batching.md`, issues #64/#88/#90/#92) were
all CPU-only, and the GPU case was already flagged there as untested. Doing so
would need a real multi-request `quern serve` benchmark against a GPU pod,
which hasn't been run.

## Local verification (this machine has no GPU — see `gpu.rs`'s own module
doc comment for why that caps what can be confirmed here)

- `cargo build` / `cargo build --features gpu`: both clean.
- `cargo test` (132 passed) / `cargo test --features gpu` (134 passed, the two
  extra being the pre-existing GPU-gated tests that skip their body on this
  no-device machine): no regressions. `cache.rs`'s own 11 unit tests cover
  budget enforcement, LRU ordering, recency-bumping on `get`, an oversized
  single entry, and both `insert_if_idle` cases (a busy entry surviving while
  a less-recently-used idle one is evicted instead; every entry busy forcing
  an accepted overshoot).
- `cargo test --release -- --ignored --test-threads=1` (the full real-model
  battery, including `qwen3.rs`'s dense-path KV-cache-vs-batch correctness
  test): unaffected by this change, since this machine never exercises the
  `gpu` feature's code paths at all.
- `cargo clippy --all-targets` / `--all-targets --features gpu`: both at the
  established baseline of 21 warnings, none in `cache.rs` or `gpu.rs`.

## Real hardware (RunPod, RTX 4090): confirmed

Re-ran `cloud/runpod/run_qwen3_moe_gpu_vram_qualification.sh` on this branch —
the exact same model/prompt/scenario `gpu-weight-cache.md`'s own run used to
originally find the pre-fix saturation (`--gpu`, `Qwen3-30B-A3B`, `--max
200`, `nvidia-smi` sampled every 3s) — raw logs in
`docs/benchmarks/raw/qwen3-moe-gpu-vram-{check,memlog}-runpod-Qwen3-30B-A3B-20261226T064731Z.{txt,csv}`.

- **Budget honored**: `GpuMatmul::new` logged `free_mb=24825, total_mb=25252,
  budget_mb=19860` (80% of free VRAM) at startup.
- **VRAM plateaus instead of saturating**: observed usage climbed once to
  **21,304 MiB** (out of 24,564 MiB total) and then stayed exactly there —
  confirmed flat across every single one of the ~400 samples taken over the
  full ~20-minute run, never climbing further. The ~1,444 MiB above the
  19,860 MiB weight budget is the uncached per-call activation buffers
  (`a_dev`/`y_dev`) plus CUDA/cuBLAS context overhead — accounted for by
  design (see "What changed" above), not unexplained headroom.
- **Zero fallback events, for the entire run**: `fallback_count=0` — a
  complete elimination of `gpu-weight-cache.md`'s own 102,667-event fallback
  storm on this identical scenario, not just an improvement.
- **Generation completed normally**: `finish_reason: "length"`, all 200
  tokens produced, text coherent throughout (European capitals, one per
  sentence, no repetition or corruption).
- **Throughput**: `prefill_tokens_per_sec=0.42`, `decode_tokens_per_sec=0.18`,
  `load_ms=71747.12` (~71.7s to load ~57GB of weights). Both throughput
  figures are in the same ~0.1–0.4 tok/s range already documented for this
  MoE checkpoint pre-fix — eliminating the fallback storm did **not** turn
  out to meaningfully change absolute throughput here, unlike the
  "plausible" guess this section previously made. The real, separate
  bottleneck (many small per-(token, expert) matmul calls instead of few
  large ones) is tracked by issue #99, not this one.
- The cuBLAS-path correctness tests (`matmul_wt_matches_cpu_on_random_input`,
  `matmul_wt_cached_matches_cpu_and_reuses_the_upload_on_a_hit`) aren't
  re-confirmed by this particular run (it doesn't run the test suite, only
  the CLI) — still only confirmed on real CUDA hardware for the pre-eviction
  cache (#84's own run), not re-run against this change specifically.
