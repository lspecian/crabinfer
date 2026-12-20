//! Auto-fit of the serving config to the hardware (17-07 implements it).
//!
//! 17-04 ships the identity stub: [`apply`] returns the config unchanged and
//! no report. `ServingLoader::load` calls it before every load, so 17-07 only
//! has to fill in the body.

use crate::ServerConfig;
use crabinfer_core::serving::host_ram::HostRamAccountant;

/// What auto-fit chose for a load (reported in `/health` and `/metrics` by 17-07).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AutofitReport {
    /// Label of the chosen plan row.
    pub chosen: String,
    pub predicted_vram_bytes: u64,
    pub predicted_ram_bytes: u64,
    /// ServerConfig fields auto-fit set (names).
    pub fields_set: Vec<String>,
}

/// Fit `cfg` to the hardware. Identity until 17-07.
pub fn apply(
    cfg: &ServerConfig,
    host_ram: Option<&HostRamAccountant>,
) -> Result<(ServerConfig, Option<AutofitReport>), String> {
    let _ = host_ram;
    Ok((cfg.clone(), None))
}

#[cfg(test)]
mod tests {
    #[test]
    fn autofit_stub_is_identity() {
        let cfg = crate::ServerConfig { model_path: "x".into(), workers: 3, ..Default::default() };
        let (out, rep) = super::apply(&cfg, None).unwrap();
        assert_eq!(out.model_path, "x");
        assert_eq!(out.workers, 3);
        assert!(rep.is_none());
    }
}
