//! Hardware inspection: for now just how much RAM is actually available,
//! used to decide how to load the model weights (see `safetensors.rs`).
//! First building block for the broader "inspect the hardware, then
//! configure itself" direction described in the README's next steps.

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
