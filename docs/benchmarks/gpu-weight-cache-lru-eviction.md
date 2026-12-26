# GPU weight cache eviction: does `--max-vram-pct` actually prevent the saturation seen in #84? (issue #96, GPU side)

**Status: implemented and locally verified (build, unit tests, real-model
regression battery); not yet re-run on real GPU hardware.** `gpu-weight-cache.md`
(issue #84) found the GPU weight-upload cache's original unconditional growth
genuinely saturates an RTX 4090's 24GB VRAM in roughly 9 seconds against
`Qwen3-30B-A3B`'s MoE experts. This is the fix: a generic, budget-bounded,
least-recently-used-evicting cache (`src/cache.rs`'s `BoundedCache`), sized to
`--max-vram-pct` percent of the device's free VRAM at startup. The real-hardware
question this still needs to answer — does VRAM actually plateau under the
configured budget this time, instead of climbing to ~97% and triggering a mass
fallback storm — is left open below, pending a decision on spending another
RunPod run to re-verify it (the same model/prompt/scenario `gpu-weight-cache.md`
already ran once).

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

## What real hardware would still need to confirm

- That `GpuMatmul::new`'s logged `budget_mb` is actually honored — VRAM usage,
  sampled the same way `gpu-weight-cache.md`'s own `nvidia-smi` time series
  was, should plateau near that figure on `Qwen3-30B-A3B` instead of climbing
  to ~97% as it did before this fix.
- Whether preventing the fallback storm changes `gpu-weight-cache.md`'s own
  "throughput reverts to roughly CPU speed past the saturation point" finding
  — plausible that it would, not yet measured.
- The cuBLAS-path correctness tests (`matmul_wt_matches_cpu_on_random_input`,
  `matmul_wt_cached_matches_cpu_and_reuses_the_upload_on_a_hit`) only ever run
  on a machine with a real CUDA device — confirmed passing once already for
  the pre-eviction cache (#84's own run); not yet re-confirmed against this
  change specifically.
