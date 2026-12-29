//! A generic byte-budget-bounded, least-recently-used-evicting cache
//! (issue #96). Factored out of `gpu.rs`'s weight cache (issue #84) once
//! real hardware (`docs/benchmarks/gpu-weight-cache.md`) confirmed that
//! cache's original unconditional growth genuinely exhausts a GPU's VRAM
//! on a large enough model (`Qwen3-30B-A3B` saturated an RTX 4090's 24GB
//! in roughly 9 seconds) -- this is the fix: once inserting a new entry
//! would exceed the configured budget, the least-recently-used entry (by
//! `get`/`insert` order, not wall-clock recency) is evicted first, freeing
//! whatever resource dropping its value actually holds, before the new
//! entry is inserted.
//!
//! Deliberately hand-rolled rather than pulling in an `lru`-style crate:
//! a real intrusive doubly-linked-list LRU is fiddly to get right in safe
//! Rust, and a bug there could silently leak real GPU memory (a missed
//! `Drop`) in a way that's hard to notice until a long-running server's
//! VRAM mysteriously fills up anyway. This implementation is `O(n)` on
//! eviction (a linear scan for the least-recently-used entry) instead of
//! the `O(1)` a linked-list/intrusive-index design would give -- an
//! explicit trade for simplicity, acceptable because eviction is the
//! exception, not the common case: a cache sized to its working set
//! evicts rarely, and `n` here is a tensor *count* (tens to low
//! thousands, even for the MoE models in `docs/benchmarks/`), not a byte
//! count.
//!
//! Generic over `K`/`V` so the same type serves both `gpu.rs`'s GPU
//! weight cache (`V = Arc<CudaSlice<f32>>`, where dropping the last `Arc`
//! frees real device memory) and, per issue #98 (split off from #96), a
//! future host-RAM decoded-weight cache in `safetensors.rs` (`V =
//! Arc<Vec<f32>>`) -- deliberately *not* implemented here yet: that
//! change also needs `get_f32_view`'s signature to return an owned `Arc`
//! clone instead of a `Cow` borrow (an eviction could otherwise
//! invalidate an in-flight borrow under `quern serve`'s concurrent
//! requests) and a lock around what's an uncontended, lock-free
//! `HashMap` lookup today -- both a larger, separate change than this
//! module alone, left for issue #98.
//!
//! This cache's own instance IS always shared under a `Mutex` by both of
//! those callers (`quern serve`'s `--max-concurrent`/`--continuous-batching`
//! run multiple request threads against one `Arc<LoadedModel>`, see
//! `server.rs`'s own module doc comment), so every method call here is
//! already serialized -- no race *within* `BoundedCache` itself. The real
//! concurrency hazard is one level up, for an `Arc`-valued cache like
//! `gpu.rs`'s: [`BoundedCache::get`] hands out a *clone* of the cached
//! `Arc` to its caller, who then uses it for the rest of their own
//! in-flight operation (a cuBLAS call, say) *after* releasing this
//! cache's lock -- so a second thread can legally evict that same entry
//! out of the `HashMap` in the meantime. That's still memory-safe (the
//! `Arc`'s underlying device buffer isn't actually freed until every
//! clone, including the first thread's in-flight one, is dropped), but
//! it means `used_bytes` can silently undercount memory that's still
//! genuinely resident, letting a *further* insert overshoot the real
//! budget by however much is alive only because another thread is still
//! using it. [`BoundedCache::insert_if_idle`] is how a caller narrows
//! that gap instead of ignoring it.

use std::borrow::Borrow;
use std::collections::HashMap;
use std::hash::Hash;

/// A single cached entry: its value, the number of bytes it counts
/// against the budget (not `size_of::<V>()` -- a caller passes the real
/// resource size, e.g. a tensor's byte length, since `V` itself is often
/// just a handle such as `Arc<CudaSlice<f32>>`), and when it was last
/// touched, in units of this cache's own logical clock.
struct Entry<V> {
    value: V,
    bytes: u64,
    last_used: u64,
}

/// See this module's own doc comment for the design and its trade-offs.
pub struct BoundedCache<K, V> {
    budget_bytes: u64,
    used_bytes: u64,
    /// A monotonically increasing counter, bumped on every `get`/`insert`
    /// -- not a wall-clock timestamp, since all that matters is relative
    /// order ("which entry was touched least recently among these"), and
    /// a counter can't skip or go backwards the way a clock read twice in
    /// the same millisecond could.
    clock: u64,
    entries: HashMap<K, Entry<V>>,
}

// `allow(dead_code)` on the whole impl: `gpu.rs` is this module's only
// real caller today, and only `insert_if_idle` (via `cached_upload`) --
// reached solely through `#[cfg(feature = "gpu")]` code, so a plain
// `cargo build` (no features) sees every method here as unreferenced.
// `new`/`get`/`insert` are exercised directly by this module's own tests
// regardless, and are kept for the host-RAM caching use this module's
// own doc comment describes as a deliberate future follow-up, not
// speculative -- same "real, not hypothetical, just not wired up yet"
// posture as `Matmul::matmul_wt`'s own `allow(dead_code)` in `gpu.rs`.
#[allow(dead_code)]
impl<K: Eq + Hash + Clone, V> BoundedCache<K, V> {
    pub fn new(budget_bytes: u64) -> Self {
        Self { budget_bytes, used_bytes: 0, clock: 0, entries: HashMap::new() }
    }

    /// Returns a clone of `key`'s cached value, if present, and marks it
    /// as the most recently used entry. `O(1)`. Generic over the
    /// borrowed form `Q` (exactly `HashMap::get`'s own signature) so a
    /// `BoundedCache<String, V>` can be looked up with a plain `&str`,
    /// without forcing a caller to allocate a `String` just to query it.
    pub fn get<Q>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
        V: Clone,
    {
        self.clock += 1;
        let clock = self.clock;
        self.entries.get_mut(key).map(|e| {
            e.last_used = clock;
            e.value.clone()
        })
    }

    /// Read-only membership check, with no side effect on recency or the
    /// access clock -- unlike [`BoundedCache::get`], deliberately does
    /// *not* count as a use for LRU purposes. For an optional
    /// diagnostic peek (issue #134's `MoeKeyDiag`, in `gpt_oss.rs`)
    /// that must not itself perturb which entry gets evicted next, the
    /// way even a cache-miss-free `get` would.
    pub fn contains_key<Q>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
        Q: Hash + Eq + ?Sized,
    {
        self.entries.contains_key(key)
    }

    /// Inserts `value` under `key`, counting `bytes` against the budget,
    /// evicting least-recently-used entries first as needed to make
    /// room -- equivalent to [`BoundedCache::insert_if_idle`] with every
    /// entry treated as evictable; see that method for a caller (e.g.
    /// `gpu.rs`) that needs to protect an entry currently in use
    /// elsewhere from being evicted out from under it.
    pub fn insert(&mut self, key: K, value: V, bytes: u64) {
        self.insert_if_idle(key, value, bytes, |_| true);
    }

    /// Same as [`BoundedCache::insert`], but `is_idle` decides whether a
    /// given candidate entry may actually be evicted to make room: an
    /// entry for which it returns `false` is skipped, and eviction moves
    /// on to the next-least-recently-used one instead. If *every*
    /// remaining entry is not idle (all genuinely in use right now), the
    /// new entry is inserted anyway, exceeding the configured budget
    /// rather than blocking the caller or refusing to cache -- a
    /// transient overshoot bounded by however many entries are
    /// concurrently in use, which this project judges a better trade
    /// than making a forward pass block on another thread's in-flight
    /// call (see this module's own doc comment for the concurrency
    /// hazard this exists to narrow).
    ///
    /// `O(n)` in the entry count to find an eviction candidate -- see
    /// this module's own doc comment for why that trade is accepted here.
    pub fn insert_if_idle<F>(&mut self, key: K, value: V, bytes: u64, is_idle: F)
    where
        F: Fn(&V) -> bool,
    {
        while self.used_bytes + bytes > self.budget_bytes {
            let lru_idle_key =
                self.entries.iter().filter(|(_, e)| is_idle(&e.value)).min_by_key(|(_, e)| e.last_used).map(|(k, _)| k.clone());
            match lru_idle_key {
                Some(k) => {
                    if let Some(e) = self.entries.remove(&k) {
                        self.used_bytes -= e.bytes;
                    }
                }
                // Either the cache is empty, or every remaining entry is
                // currently in use -- nothing more can be evicted.
                None => break,
            }
        }
        self.clock += 1;
        let clock = self.clock;
        if let Some(old) = self.entries.insert(key, Entry { value, bytes, last_used: clock }) {
            self.used_bytes -= old.bytes;
        }
        self.used_bytes += bytes;
    }

    /// Test-only: `gpu.rs`'s own tests use this (cross-module, hence
    /// `pub(crate)` rather than private) to confirm how many entries are
    /// actually resident, e.g. that a cache hit didn't add a second one.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// How many bytes this cache's own entries currently count against
    /// its budget -- cross-module (`gpu.rs`, issue #111), not test-only:
    /// a caller holding *two* separate `BoundedCache` instances that
    /// together draw on one real, shared resource (e.g. one GPU's VRAM,
    /// split between an F32 weight cache and a BF16 one) needs this to
    /// compute a combined live budget before calling
    /// [`BoundedCache::set_budget_bytes`]/`insert_if_idle` on either one
    /// -- see `gpu.rs`'s `GpuMatmul::live_combined_budget_bytes`.
    pub(crate) fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    /// Overrides this cache's own byte budget, effective starting with
    /// its *next* eviction/insert decision (issue #111) -- for a caller
    /// that wants a live, externally recomputed figure (e.g. real free
    /// VRAM queried fresh via `cudarc`'s `mem_get_info`, shared across
    /// two independent `BoundedCache` instances) instead of the fixed
    /// value given to [`BoundedCache::new`] once at construction, which
    /// can't see any pressure that arises afterward (another cache's own
    /// growth, a concurrent request's activation buffers, another
    /// process on the same device, ...). Doesn't itself evict anything:
    /// a lower budget than what's currently resident only takes effect
    /// the next time `insert`/`insert_if_idle` actually runs, exactly
    /// like the construction-time budget always did.
    pub(crate) fn set_budget_bytes(&mut self, budget_bytes: u64) {
        self.budget_bytes = budget_bytes;
    }

    /// This cache's own current byte budget -- originally test-only, to
    /// confirm a caller computed the right *per-cache* figure (e.g. a
    /// combined multi-cache budget minus the other cache's own
    /// `used_bytes()`, issue #111's own double-booking bug) rather than
    /// asserting on `used_bytes()`/eviction behavior alone, which a
    /// wrong budget can still pass under light enough load to not yet
    /// overflow real VRAM. Also a real (non-test) caller now, issue
    /// #134's `GpuMatmul::weight_cache_bf16_budget_bytes`, for a
    /// trace-based cache-policy simulation that needs the real budget
    /// the cache enforced, not a guess.
    pub(crate) fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_on_a_miss_returns_none_and_does_not_panic() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(100);
        assert_eq!(cache.get(&"missing"), None);
    }

    #[test]
    fn insert_then_get_returns_a_clone_of_the_value() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(100);
        cache.insert("a", 42, 10);
        assert_eq!(cache.get(&"a"), Some(42));
    }

    #[test]
    fn inserting_past_the_budget_evicts_the_least_recently_used_entry() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(25);
        cache.insert("a", 1, 10);
        cache.insert("b", 2, 10);
        // Budget is 25; a+b = 20. Inserting c (10 bytes) needs 30, so
        // something must be evicted. Neither a nor b has been touched
        // since insertion, so a (inserted first, "less recently used"
        // than b) should go.
        cache.insert("c", 3, 10);
        assert_eq!(cache.get(&"a"), None, "a should have been evicted");
        assert_eq!(cache.get(&"b"), Some(2), "b should still be cached");
        assert_eq!(cache.get(&"c"), Some(3), "c should still be cached");
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn get_bumps_recency_so_a_just_read_entry_survives_eviction() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(25);
        cache.insert("a", 1, 10);
        cache.insert("b", 2, 10);
        // Touch a, so it's now more recently used than b.
        assert_eq!(cache.get(&"a"), Some(1));
        cache.insert("c", 3, 10);
        // b, not a, should be the one evicted now.
        assert_eq!(cache.get(&"b"), None, "b should have been evicted");
        assert_eq!(cache.get(&"a"), Some(1), "a should still be cached (just read)");
        assert_eq!(cache.get(&"c"), Some(3), "c should still be cached");
    }

    #[test]
    fn inserting_the_same_key_again_replaces_the_value_and_updates_used_bytes() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(100);
        cache.insert("a", 1, 10);
        cache.insert("a", 2, 20);
        assert_eq!(cache.get(&"a"), Some(2));
        assert_eq!(cache.used_bytes, 20, "replacing a's entry should account only the new size");
        assert_eq!(cache.len(), 1);
    }

    #[test]
    fn an_entry_larger_than_the_whole_budget_is_still_inserted_alone() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(10);
        cache.insert("huge", 1, 1_000);
        assert_eq!(cache.get(&"huge"), Some(1), "nothing else to do with an oversized entry than cache it alone");
        assert_eq!(cache.len(), 1);
    }

    /// Not a test of `BoundedCache` itself (the test just above already
    /// confirms it inserts an oversized entry anyway, overshooting its
    /// own budget) -- this documents the guard a caller needs to add at
    /// its own call site to *avoid* that overshoot, exactly the idiom
    /// `gpt_oss.rs`'s `cached_expert_row_f32` uses (issue #134, a
    /// Copilot review point on that cache's first version): check
    /// `bytes <= cache.budget_bytes()` before calling `insert`, skipping
    /// it (not erroring) when it wouldn't fit, and still returning the
    /// freshly-decoded value to the caller either way -- the whole
    /// point of a cache that's allowed a budget of exactly 0 (a real
    /// case here, see `GptOssModel::load`'s own `moe_cache_budget`) is
    /// graceful degradation to "no caching", never a crash or a
    /// budget violation.
    #[test]
    fn a_caller_that_checks_budget_bytes_before_inserting_skips_an_oversized_entry_instead_of_overshooting() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(10);
        let bytes = 1_000;
        if bytes <= cache.budget_bytes() {
            cache.insert("huge", 1, bytes);
        }
        assert_eq!(cache.get(&"huge"), None, "the guard should have skipped this insert entirely");
        assert_eq!(cache.used_bytes(), 0, "no partial/overshot accounting left behind");

        // A budget of exactly 0 (the real `moe_cache_budget` case when
        // `--max-ram-pct` leaves nothing over for this cache) must skip
        // every insert, not just oversized ones.
        let mut zero_budget_cache: BoundedCache<&str, u32> = BoundedCache::new(0);
        let small = 1;
        if small <= zero_budget_cache.budget_bytes() {
            zero_budget_cache.insert("tiny", 1, small);
        }
        assert_eq!(zero_budget_cache.get(&"tiny"), None);
        assert_eq!(zero_budget_cache.used_bytes(), 0);

        // An item that genuinely fits is still cached normally -- the
        // guard only ever skips, never degrades the ordinary case.
        let mut cache2: BoundedCache<&str, u32> = BoundedCache::new(10);
        let fits = 5;
        if fits <= cache2.budget_bytes() {
            cache2.insert("fits", 7, fits);
        }
        assert_eq!(cache2.get(&"fits"), Some(7));
    }

    #[test]
    fn an_oversized_entry_is_evicted_by_the_next_insert() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(10);
        cache.insert("huge", 1, 1_000);
        cache.insert("normal", 2, 5);
        assert_eq!(cache.get(&"huge"), None, "the oversized entry should be evicted to make room");
        assert_eq!(cache.get(&"normal"), Some(2));
    }

    #[test]
    fn many_small_entries_evict_in_strict_insertion_order_when_never_read() {
        let mut cache: BoundedCache<String, u32> = BoundedCache::new(30);
        for i in 0..6u32 {
            cache.insert(i.to_string(), i, 10);
        }
        // Budget 30 / 10 bytes each = room for 3; the last 3 inserted
        // (3, 4, 5) should have survived, 0/1/2 evicted in that order.
        for i in 0..3u32 {
            assert_eq!(cache.get(&i.to_string()), None, "{i} should have been evicted");
        }
        for i in 3..6u32 {
            assert_eq!(cache.get(&i.to_string()), Some(i), "{i} should still be cached");
        }
    }

    #[test]
    fn get_accepts_a_borrowed_str_against_a_string_keyed_cache() {
        // The whole point of the `Borrow`-generic `get` (gpu.rs's own
        // cache is keyed by `String` but looked up with a borrowed
        // tensor-name `&str`) -- this is a compile-time check as much as
        // a runtime one.
        let mut cache: BoundedCache<String, u32> = BoundedCache::new(100);
        cache.insert("a".to_string(), 1, 10);
        assert_eq!(cache.get("a"), Some(1));
    }

    #[test]
    fn insert_if_idle_skips_a_busy_entry_and_evicts_the_next_lru_one_instead() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(25);
        cache.insert("a", 1, 10);
        cache.insert("b", 2, 10);
        // a is the least-recently-used, but mark it "busy" (as gpu.rs
        // would via `Arc::strong_count(v) > 1` for a value some other
        // thread is still mid-call on) -- b should be evicted instead,
        // even though it's more recently used, since a is off-limits.
        cache.insert_if_idle("c", 3, 10, |v| *v != 1);
        assert_eq!(cache.get(&"a"), Some(1), "a should survive: marked busy");
        assert_eq!(cache.get(&"b"), None, "b should have been evicted instead");
        assert_eq!(cache.get(&"c"), Some(3));
    }

    #[test]
    fn insert_if_idle_overshoots_the_budget_when_every_entry_is_busy() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(10);
        cache.insert("a", 1, 10);
        // Budget is exactly full; a is the only entry and it's busy, so
        // there's nothing this insert *can* evict -- it must still
        // proceed, exceeding the budget, rather than lose c's upload.
        cache.insert_if_idle("c", 3, 10, |_| false);
        assert_eq!(cache.get(&"a"), Some(1), "a should survive: it was busy, nothing else to evict");
        assert_eq!(cache.get(&"c"), Some(3), "c must still be cached even though the budget is now exceeded");
    }

    #[test]
    fn used_bytes_tracks_insertions_and_evictions() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(100);
        assert_eq!(cache.used_bytes(), 0);
        cache.insert("a", 1, 10);
        assert_eq!(cache.used_bytes(), 10);
        cache.insert("b", 2, 20);
        assert_eq!(cache.used_bytes(), 30);
    }

    #[test]
    fn set_budget_bytes_only_takes_effect_on_the_next_insert() {
        let mut cache: BoundedCache<&str, u32> = BoundedCache::new(100);
        cache.insert("a", 1, 90);
        // Shrink the budget below what's already resident -- nothing is
        // evicted just by calling this; a is still over the new budget
        // but untouched until the next insert actually runs.
        cache.set_budget_bytes(10);
        assert_eq!(cache.get(&"a"), Some(1), "lowering the budget alone evicts nothing");
        // Now an insert runs against the new, lower budget: a (the only
        // entry, least-recently-used by definition) must go to make room.
        cache.insert("b", 2, 10);
        assert_eq!(cache.get(&"a"), None, "a should have been evicted once an insert ran under the new budget");
        assert_eq!(cache.get(&"b"), Some(2));
    }
}
