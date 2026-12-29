//! Hardware inspection: how much RAM is actually available (used to decide
//! how to load the model weights, see `safetensors.rs`), how many CPU
//! threads to use (used to size the parallel thread pool, see `ops.rs`),
//! and which SIMD instruction set `ops.rs`'s `dot`/`axpy` can actually use
//! on this CPU. Building blocks for the broader "inspect the hardware,
//! then configure itself" direction described in the README's next steps.
//!
//! RAM detection accounts for cgroup memory limits (Docker, Kubernetes,
//! Cloud Run and similar all enforce these), not just the host's own
//! memory: `sysinfo` alone only ever sees the *host*, which can be far
//! larger than what this process is actually allowed to use inside a
//! container (see issue #16). Whichever constraint is tighter wins, since
//! both apply at once.
//!
//! `simd_tier`/`gpu_summary` are purely for the one startup log line (see
//! `generate::run`): `ops.rs`'s actual SIMD dispatch re-checks the CPU
//! feature itself at the call site (via the same `is_x86_feature_detected!`
//! this module uses, cheap after the first call per its own documentation)
//! rather than reading a value computed here, so the two never need to be
//! kept in sync.

use std::fs;
use sysinfo::System;

/// Bytes of RAM `quern` is allowed to use for the model weights: `pct`
/// percent of the tighter of (a) the system's currently available RAM and
/// (b) the remaining headroom under a cgroup memory limit, if one is
/// actually set (not just present and unlimited, the common case on a
/// bare VM or most dev machines).
pub fn ram_budget_bytes(pct: u8) -> u64 {
    let mut sys = match System::new() {
        Ok(sys) => sys,
        Err(_) => {
            tracing::warn!("unable to inspect system RAM; assuming no budget limit");
            return u64::MAX;
        }
    };
    sys.refresh_memory();
    let host_available = sys.available_memory();

    let available = match cgroup_available_bytes() {
        Some(cgroup_available) if cgroup_available < host_available => {
            tracing::info!(
                cgroup_available_mb = cgroup_available / 1_000_000,
                host_available_mb = host_available / 1_000_000,
                "cgroup memory limit is tighter than the host's; using the cgroup limit"
            );
            cgroup_available
        }
        _ => host_available,
    };
    available * pct.min(100) as u64 / 100
}

/// Bytes one transformer layer's attention weights (q/k/v/o, GQA-aware) take
/// up once decoded to `f32` -- part of the per-token working-set estimate
/// `arch/*.rs`'s `load()` functions compare `ram_budget_bytes` against (see
/// `warn_if_ram_budget_thrashes`, issue #107). `q_dim`/`kv_dim` are
/// `heads*head_dim`/`kv_heads*head_dim` for a GQA model; for GPT-2's
/// combined, non-GQA `c_attn.weight` (no separate q/k/v matrices),
/// `q_dim = kv_dim = d` gives the same total element count (3*d^2 for the
/// combined QKV matrix + d^2 for the output projection = 4*d^2, exactly
/// what `2*d*d + 2*d*d` below works out to).
pub fn attn_layer_f32_bytes(d: usize, q_dim: usize, kv_dim: usize) -> u64 {
    (2 * q_dim * d + 2 * kv_dim * d) as u64 * 4
}

/// Bytes one dense MLP block (gate/up/down, SwiGLU-shaped) takes up once
/// decoded to `f32` -- see `attn_layer_f32_bytes`'s doc comment.
pub fn mlp_layer_f32_bytes(d: usize, ff: usize) -> u64 {
    (3 * ff * d) as u64 * 4
}

/// Bytes the *active* experts of one MoE layer take up once decoded to
/// `f32` -- only `num_experts_per_tok` of them, the minimum any single
/// token's forward pass must decode regardless of which ones the router
/// actually picks (every expert shares the same shape). See
/// `attn_layer_f32_bytes`'s doc comment.
pub fn moe_mlp_layer_f32_bytes(d: usize, moe_ff: usize, num_experts_per_tok: usize) -> u64 {
    (3 * moe_ff * d * num_experts_per_tok) as u64 * 4
}

/// Bytes `lm_head.weight` (or, when tied, `model.embed_tokens.weight`)
/// takes up once decoded to `f32` -- see `attn_layer_f32_bytes`'s doc
/// comment for the working-set estimate this feeds into. Deliberately
/// *not* added automatically inside that estimate: a caller includes
/// this only when its own `lm_head` really goes through the whole-tensor
/// RAM decode cache (`tensor`/`get_f32_view`), not when it's read one
/// row at a time (`tensor_row`/`get_f32_row`, which bypasses that cache
/// entirely -- same reasoning as the embedding lookup during decode).
///
/// Found missing from both `gpt_oss.rs`'s and `qwen3.rs`'s own estimates
/// (issue #134's RunPod profiling session, 2026-12-29): on gpt-oss-20b,
/// this alone is ~2.3GB (`vocab=201088`, `d=2880`) -- large enough that
/// omitting it let `warn_if_ram_budget_thrashes` stay silent on a real
/// RunPod pod whose cgroup RAM limit made the actual (attn + lm_head)
/// working set exceed the cache budget, even though attention weights
/// alone fit under it. The RAM decode cache then thrashed to a
/// confirmed 0% hit rate for the rest of the generation.
pub fn lm_head_f32_bytes(vocab: usize, d: usize) -> u64 {
    (vocab * d) as u64 * 4
}

/// Warns, but doesn't refuse to start, when `ram_budget_bytes` is smaller
/// than `working_set_bytes`: below that floor, the lazy BF16->F32 RAM
/// decode cache (`weights::safetensors::ModelWeights::cache_bf16_lazily`)
/// is mathematically guaranteed to evict every tensor before it can ever be
/// reused -- exactly the 0% hit rate issue #107 measured on real hardware
/// (`Qwen3-30B-A3B` under `--max-ram-pct 20` on a 62GB pod). Warn-only is
/// deliberate: `working_set_bytes` is an estimate, and a wrong estimate
/// should never turn into a hard failure for a model that would otherwise
/// run fine, just without caching. Returns whether it warned, so callers
/// and tests can observe the decision without scraping log output; callers
/// are expected to call this only once the RAM cache is confirmed active
/// (`weights::safetensors::ModelWeights::ram_cache_stats().is_some()`) --
/// skipped entirely under `--quantize` or an all-F32 checkpoint, neither of
/// which ever uses this cache.
pub fn warn_if_ram_budget_thrashes(ram_budget_bytes: u64, working_set_bytes: u64) -> bool {
    if ram_budget_bytes >= working_set_bytes {
        return false;
    }
    tracing::warn!(
        ram_budget_mb = ram_budget_bytes / 1_000_000,
        working_set_mb = working_set_bytes / 1_000_000,
        "--max-ram-pct's decode-cache budget is smaller than one full forward pass's own working \
         set; the RAM cache will likely thrash near a 0% hit rate instead of helping -- raise \
         --max-ram-pct or use a host/pod with more free RAM"
    );
    true
}

/// Remaining headroom under a cgroup memory limit, or `None` if there
/// isn't a real one to account for: not Linux, no cgroup memory
/// controller mounted, or the limit is set to "unlimited" (cgroup v2's
/// literal `"max"`, or cgroup v1's huge sentinel value) -- which is the
/// ordinary case outside an actually memory-constrained container.
fn cgroup_available_bytes() -> Option<u64> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    if let Ok(max) = fs::read_to_string("/sys/fs/cgroup/memory.max") {
        let current = fs::read_to_string("/sys/fs/cgroup/memory.current").ok();
        return parse_cgroup_v2(&max, current.as_deref());
    }
    if let Ok(limit) = fs::read_to_string("/sys/fs/cgroup/memory/memory.limit_in_bytes") {
        let usage = fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes").ok();
        return parse_cgroup_v1(&limit, usage.as_deref());
    }
    None
}

/// Parses cgroup v2's `memory.max` (+ optional `memory.current`) content.
/// `"max"` means unlimited. When current usage can't be read, assumes
/// nothing's used yet (optimistic, but this is a defensive fallback for an
/// unlikely I/O hiccup, not the normal path).
fn parse_cgroup_v2(max: &str, current: Option<&str>) -> Option<u64> {
    let max = max.trim();
    if max == "max" {
        return None;
    }
    let limit: u64 = max.parse().ok()?;
    let used: u64 = current.and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    Some(limit.saturating_sub(used))
}

/// Parses cgroup v1's `memory.limit_in_bytes` (+ optional
/// `memory.usage_in_bytes`) content. Unlike v2 there's no explicit
/// "unlimited" marker: the kernel reports a huge sentinel instead (close to
/// `i64::MAX`, rounded to a page boundary), which this treats as
/// unlimited by checking against a threshold no real machine's RAM reaches.
fn parse_cgroup_v1(limit: &str, usage: Option<&str>) -> Option<u64> {
    const V1_UNLIMITED_THRESHOLD: u64 = 1 << 62;
    let limit: u64 = limit.trim().parse().ok()?;
    if limit >= V1_UNLIMITED_THRESHOLD {
        return None;
    }
    let used: u64 = usage.and_then(|s| s.trim().parse().ok()).unwrap_or(0);
    Some(limit.saturating_sub(used))
}

/// Number of CPU threads to parallelize matmul across, when not overridden
/// by `--threads`. Falls back to 1 (sequential) if the OS doesn't report it.
pub fn cpu_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Which SIMD kernel `ops::dot`/`ops::axpy` will actually use on this CPU,
/// as a human-readable label for the startup log -- not used to make any
/// decision itself (see this module's doc comment for why).
pub fn simd_tier() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            return "avx2+fma";
        }
        "scalar"
    }
    #[cfg(target_arch = "aarch64")]
    {
        // Part of the aarch64 baseline ISA (every ARMv8-A core has it), so
        // no runtime check is needed the way x86_64's AVX2 does -- unlike
        // x86_64, where it's an optional extension even on 64-bit chips.
        return "neon";
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "scalar"
    }
}

/// Whether `/dev` holds any `/dev/nvidia<N>` device node -- not just
/// `/dev/nvidia0` specifically, since a multi-tenant host (seen on RunPod,
/// issue #104) can hand a container a device numbered higher than 0 while
/// leaving `/dev/nvidia0` absent, which made `gpu_summary` report "none
/// detected" for a GPU that was present and in active use the whole time.
/// Takes the directory to scan so the test below doesn't need a real `/dev`.
/// Matches only a bare number after `nvidia` (`nvidia0`, `nvidia4`, ...),
/// not sibling control nodes like `nvidiactl` or `nvidia-uvm`, which exist
/// alongside the numbered nodes regardless of how many devices are present
/// and so say nothing about device count.
fn nvidia_device_node_present_in(dev_dir: &std::path::Path) -> bool {
    std::fs::read_dir(dev_dir)
        .map(|entries| {
            entries.filter_map(|e| e.ok()).any(|e| {
                e.file_name()
                    .to_str()
                    .and_then(|name| name.strip_prefix("nvidia"))
                    .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
            })
        })
        .unwrap_or(false)
}

/// Best-effort GPU presence check, for the startup log only -- this never
/// changes behavior, only what gets reported, since no model's forward
/// pass actually dispatches to `gpu::GpuMatmul` yet even when it's compiled
/// in and a device is available (see `gpu.rs`'s own doc comment for why:
/// the host<->device transfer cost per call hasn't been measured against
/// the CPU path yet). `/dev/nvidia*` presence is checked unconditionally
/// (cheap, no `gpu` feature needed) so a build without the feature still
/// tells the user a GPU is there, just not usable without rebuilding.
pub fn gpu_summary() -> &'static str {
    if !(cfg!(target_os = "linux") && nvidia_device_node_present_in(std::path::Path::new("/dev")))
    {
        "none detected"
    } else if crate::gpu::available() {
        "nvidia (gpu feature compiled in, device available -- not yet used by any forward pass)"
    } else if cfg!(feature = "gpu") {
        "nvidia (detected, but gpu feature's own device init failed)"
    } else {
        "nvidia (detected, no GPU backend compiled in -- build with --features gpu)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_device_node_present_finds_non_zero_numbered_node() {
        let dir = std::env::temp_dir()
            .join(format!("quern-test-nvidia-nonzero-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("nvidia4"), b"").unwrap();
        assert!(nvidia_device_node_present_in(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn nvidia_device_node_present_ignores_control_nodes_without_a_number() {
        let dir =
            std::env::temp_dir().join(format!("quern-test-nvidia-ctl-only-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("nvidiactl"), b"").unwrap();
        std::fs::write(dir.join("nvidia-uvm"), b"").unwrap();
        assert!(!nvidia_device_node_present_in(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn nvidia_device_node_present_is_false_on_an_empty_or_missing_dir() {
        let dir =
            std::env::temp_dir().join(format!("quern-test-nvidia-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        assert!(!nvidia_device_node_present_in(&dir));
    }

    #[test]
    fn cgroup_v2_max_means_unlimited() {
        assert_eq!(parse_cgroup_v2("max\n", Some("1000")), None);
    }

    #[test]
    fn cgroup_v2_computes_headroom_from_limit_and_current_usage() {
        assert_eq!(parse_cgroup_v2("1000\n", Some("400\n")), Some(600));
    }

    #[test]
    fn cgroup_v2_assumes_nothing_used_when_current_is_unreadable() {
        assert_eq!(parse_cgroup_v2("1000", None), Some(1000));
    }

    #[test]
    fn cgroup_v2_usage_over_limit_saturates_to_zero_not_underflow() {
        assert_eq!(parse_cgroup_v2("1000", Some("1500")), Some(0));
    }

    #[test]
    fn cgroup_v2_rejects_malformed_limit() {
        assert_eq!(parse_cgroup_v2("not-a-number", Some("0")), None);
    }

    #[test]
    fn cgroup_v1_sentinel_means_unlimited() {
        assert_eq!(parse_cgroup_v1("9223372036854771712\n", Some("400")), None);
    }

    #[test]
    fn cgroup_v1_computes_headroom_from_limit_and_usage() {
        assert_eq!(parse_cgroup_v1("1000\n", Some("300\n")), Some(700));
    }

    #[test]
    fn cgroup_v1_assumes_nothing_used_when_usage_is_unreadable() {
        assert_eq!(parse_cgroup_v1("1000", None), Some(1000));
    }

    #[test]
    fn attn_layer_f32_bytes_matches_hand_computed_element_count() {
        // q_dim=8, kv_dim=4, d=16: 2*8*16 + 2*4*16 = 256+128 = 384 elems.
        assert_eq!(attn_layer_f32_bytes(16, 8, 4), 384 * 4);
    }

    #[test]
    fn mlp_layer_f32_bytes_matches_hand_computed_element_count() {
        // ff=32, d=16: 3*32*16 = 1536 elems.
        assert_eq!(mlp_layer_f32_bytes(16, 32), 1536 * 4);
    }

    #[test]
    fn lm_head_f32_bytes_matches_hand_computed_element_count() {
        // vocab=100, d=16: 100*16 = 1600 elems.
        assert_eq!(lm_head_f32_bytes(100, 16), 1600 * 4);
    }

    #[test]
    fn moe_mlp_layer_f32_bytes_counts_only_the_active_experts() {
        // moe_ff=32, d=16, 2 active experts out of however many exist:
        // 3*32*16*2 = 3072 elems -- same whether there are 8 experts total
        // or 128, since only the active ones are counted.
        assert_eq!(moe_mlp_layer_f32_bytes(16, 32, 2), 3072 * 4);
    }

    #[test]
    fn warn_if_ram_budget_thrashes_warns_when_budget_is_too_small() {
        assert!(warn_if_ram_budget_thrashes(100, 101));
    }

    #[test]
    fn warn_if_ram_budget_thrashes_does_not_warn_when_budget_exactly_fits() {
        assert!(!warn_if_ram_budget_thrashes(100, 100));
    }

    #[test]
    fn warn_if_ram_budget_thrashes_does_not_warn_when_budget_is_generous() {
        assert!(!warn_if_ram_budget_thrashes(1_000_000, 100));
    }
}
