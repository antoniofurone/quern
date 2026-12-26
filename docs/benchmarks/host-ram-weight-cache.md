# Host-RAM decoded-weight cache (issue #98)

Split off from #96, whose GPU-side half (`gpu-weight-cache-lru-eviction.md`)
landed first via PR #97. This is the other half: `safetensors.rs`'s
decoded-BF16-weight cache (`ModelWeights::Cached`) used to be a binary,
all-or-nothing decision made once at load time — if the *entire* model's
BF16 weights fit `--max-ram-pct`'s budget as decoded `f32`, every one of
them was decoded upfront and kept forever; if the model didn't fit as a
whole, **nothing at all was cached**, and every tensor (even ones read on
every single token) was re-decoded from BF16 on every `get_f32_view`
call. Two questions this change needed to answer:

1. Does replacing that all-or-nothing cache with `#96`'s same bounded,
   evicting `BoundedCache` (`V = Arc<Vec<f32>>` this time, not
   `Arc<CudaSlice<f32>>`) produce correct results — including the new
   case the old design never had to handle, a model whose BF16 weights
   don't all fit, now caching *some* of them instead of none?
2. Making that correct under `quern serve`'s concurrent request threads
   (`--max-concurrent`/`--continuous-batching`) needs a `Mutex` around
   what used to be a lock-free `HashMap` read. Issue #98 asked explicitly
   whether that locking cost should be *measured*, not assumed
   negligible — this is that measurement.

## Correctness

Verified locally, no cloud hardware needed (unlike #96's GPU half, this
is pure host-RAM/CPU, so nothing here depends on a GPU being present):

- New unit tests in `safetensors.rs`: a cache hit reuses the exact same
  decoded allocation (`Arc::ptr_eq` on two `TensorView::Shared` results
  for the same tensor, not just equal values — confirming a hit actually
  skips re-decoding, not just that the numbers happen to match); a tight
  budget (10 bytes, forcing eviction) still produces correct values for
  *both* of two competing BF16 tensors, confirmed by directly inspecting
  `BoundedCache::len()` after the second access to show the first was
  genuinely evicted, not accidentally retained past the configured
  budget; a budget of 1 byte (nowhere near enough to cache even one
  tensor) still produces correct values on every access, the same
  lazy-redecode behavior the old design had for this case, but now
  reached via `Cached`'s own miss path instead of `cache_bf16_lazily`
  skipping the wrapper entirely.
- Full real-model battery (`--ignored --test-threads=1`): all 6 passed,
  covering every one of the 5 model families whose `fn tensor()` wrapper
  this change touched (their return type changed from
  `std::borrow::Cow<'_, [f32]>` to the new `TensorView<'_>`, a 3-variant
  enum — `Borrowed`/`Owned`/`Shared` — added specifically because `Cow`
  has no room for `Shared`'s case: an `Arc` clone out of a cache that can
  legally evict the entry it came from out from under a concurrent
  reader, which a `Cow` borrowing straight from `&self` could not survive).
- Full fast suite (135 tests) and `clippy` (`--all-targets`, with and
  without `--features gpu`): clean, same 19 pre-existing warnings as
  `main`, no new ones.

## The Mutex cost

### First attempt: real `quern serve`, inconclusive

Built a `main` (pre-#98) binary via a temporary `git worktree` and this
branch's binary, ran `quern serve --model-dir models/Qwen2.5-0.5B
--max-concurrent 8` (BF16, dense, fits comfortably in RAM either way —
isolates the lock itself, not a caching-effectiveness difference) for
each, sent 8 concurrent identical chat-completion requests (40 tokens
each) after a warmup request, measured wall-clock for all 8 to complete.
Three repeated runs, same machine, same everything:

| Run | before (no lock) | after (`Mutex`) | after/before |
|---|---|---|---|
| 1 | 19.08s | 23.21s | 1.22x slower |
| 2 | 23.55s | 24.67s | 1.05x slower |
| 3 | 27.74s | 24.40s | **0.88x — faster** |

The sign flips between runs. This machine's background load (an active
IDE, language servers, this very session) swamps whatever the lock
actually costs at this scale — **not a usable measurement**, reported
here instead of a cleaner-looking single run, since picking the
one favorable or unfavorable run would misrepresent the real
uncertainty.

### Second attempt: isolated microbenchmark, conclusive about the right thing

A standalone throwaway program (not part of the `quern` crate — no
useful way to benchmark just the lock from outside a binary-only crate
without reimplementing the two shapes being compared), run outside this
repo entirely: `N` threads each doing 500,000 lookups against 24 rotating
keys, comparing a `HashMap` behind a plain shared reference (today's
lock-free shape) against the same data behind `Mutex<HashMap<String,
Arc<Vec<f32>>>>` (this change's shape, lock + lookup + `Arc` clone).

| Threads | lock-free | `Mutex` | slowdown |
|---|---|---|---|
| 1 | 81.1M ops/s | 46.7M ops/s | 1.74x |
| 2 | 143.8M ops/s | 10.3M ops/s | 13.98x |
| 4 | 206.2M ops/s | 9.5M ops/s | 21.70x |
| 8 | 316.0M ops/s | 6.1M ops/s | 52.17x |
| 14 | 357.5M ops/s | 4.1M ops/s | 87.01x |

Taken alone this looks damning — up to 87x slower under heavy
contention. **It would be a mistake to stop reading there.** This
measures the lock hammered in a tight loop with nothing else happening
between calls — not how `quern` actually calls `get_f32_view`. A real
forward pass calls it maybe ~250-300 times per token for a small dense
model (a handful of BF16 tensors per layer, ~24 layers), each call
immediately followed by a matmul that takes milliseconds — not another
lock acquisition microseconds later. Even at 8 concurrent threads each
decoding, optimistically, tens of tokens/second, that's on the order of
tens of thousands of real calls/second **against this microbenchmark's
own measured floor of 6.1M mutex-locked ops/second at that same thread
count** — three orders of magnitude below where contention shows up here.

### Conclusion

The two measurements are consistent with each other once read together,
not contradictory: the first (real end-to-end) found no reliable signal
because the lock's actual cost at `quern`'s real call rate is far below
this machine's own background noise floor; the second (isolated) shows
*why* that's expected — the lock only becomes expensive at a call
frequency several orders of magnitude higher than a real forward pass
ever reaches, because real calls are spaced apart by actual compute, not
issued back-to-back. **Worth re-measuring if `--max-concurrent` is ever
pushed much higher, or against a far smaller/faster model where the
compute-to-lock-call ratio shrinks** — not re-opened as a concern here,
since at every configuration this project currently runs, the lock is
not the bottleneck.
