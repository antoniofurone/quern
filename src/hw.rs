//! Hardware inspection: how much RAM is actually available (used to decide
//! how to load the model weights, see `safetensors.rs`) and how many CPU
//! threads to use (used to size the parallel thread pool, see `ops.rs`).
//! Building blocks for the broader "inspect the hardware, then configure
//! itself" direction described in the README's next steps. SIMD/GPU-aware
//! tuning is tracked separately (issue #11), not handled here.

use sysinfo::System;

/// Bytes of RAM `quern` is allowed to use for the model weights: `pct`
/// percent of the system's currently available RAM (not total RAM: this
/// leaves headroom for whatever else is already running on the machine).
pub fn ram_budget_bytes(pct: u8) -> u64 {
    let mut sys = match System::new() {
        Ok(sys) => sys,
        Err(_) => {
            eprintln!("[quern: unable to inspect system RAM; assuming no budget limit]");
            return u64::MAX;
        }
    };
    sys.refresh_memory();
    sys.available_memory() * pct.min(100) as u64 / 100
}

/// Number of CPU threads to parallelize matmul across, when not overridden
/// by `--threads`. Falls back to 1 (sequential) if the OS doesn't report it.
pub fn cpu_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}
