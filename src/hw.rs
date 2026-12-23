//! Hardware inspection: how much RAM is actually available (used to decide
//! how to load the model weights, see `safetensors.rs`) and how many CPU
//! threads to use (used to size the parallel thread pool, see `ops.rs`).
//! Building blocks for the broader "inspect the hardware, then configure
//! itself" direction described in the README's next steps. SIMD/GPU-aware
//! tuning is tracked separately (issue #11), not handled here.
//!
//! RAM detection accounts for cgroup memory limits (Docker, Kubernetes,
//! Cloud Run and similar all enforce these), not just the host's own
//! memory: `sysinfo` alone only ever sees the *host*, which can be far
//! larger than what this process is actually allowed to use inside a
//! container (see issue #16). Whichever constraint is tighter wins, since
//! both apply at once.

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
            eprintln!("[quern: unable to inspect system RAM; assuming no budget limit]");
            return u64::MAX;
        }
    };
    sys.refresh_memory();
    let host_available = sys.available_memory();

    let available = match cgroup_available_bytes() {
        Some(cgroup_available) if cgroup_available < host_available => {
            eprintln!(
                "[quern: cgroup memory limit detected ({:.0} MB available), tighter than the host's {:.0} MB -- using the cgroup limit]",
                cgroup_available as f64 / 1e6,
                host_available as f64 / 1e6
            );
            cgroup_available
        }
        _ => host_available,
    };
    available * pct.min(100) as u64 / 100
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
