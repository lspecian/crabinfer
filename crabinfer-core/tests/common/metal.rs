//! Helper for Metal GPU tests.
//!
//! Convention: GPU-correctness tests are
//! `#[cfg(feature = "metal")] #[test] #[ignore = "metal-gpu: needs a real Apple GPU (run scripts/metal-local.sh)"]`,
//! are named `metal_*`, and call `require_metal()`. Hosted CI does not run them;
//! `scripts/metal-local.sh` does, with `CRABINFER_REQUIRE_METAL=1`.
#![allow(dead_code)]

use candle_core::Device;

/// Returns the Metal device, or None if unavailable. Panics instead of
/// returning None when `CRABINFER_REQUIRE_METAL=1`.
pub fn require_metal() -> Option<Device> {
    let required = std::env::var("CRABINFER_REQUIRE_METAL").map(|v| v == "1").unwrap_or(false);
    match Device::new_metal(0) {
        Ok(d) => Some(d),
        Err(e) => {
            if required {
                panic!("CRABINFER_REQUIRE_METAL=1 but no Metal device: {e:?}");
            }
            None
        }
    }
}
