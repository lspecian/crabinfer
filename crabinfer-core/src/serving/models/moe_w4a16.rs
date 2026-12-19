//! `IndexedW4A16` expert executor (GPTQ/AWQ experts through an indexed
//! Marlin-style kernel, zero host syncs per layer) and quantized expert loading.
//!
//! Contract stub: the executor is implemented by plan 12-07. Quantized expert
//! loading is implemented minimally here (per-expert `load_proj_auto`).

use std::sync::Arc;

use candle_core::{Device, Result};

use super::moe::{ExpertExecutor, ExpertLoadSpec, ExpertWeights, RouterConfig};
use super::SwiGluMlp;
use crate::serving::safetensors_loader::load_proj_auto;

/// Build the IndexedW4A16 executor, or explain why it is unavailable.
pub(crate) fn try_build(
    _experts: &ExpertWeights,
    _cfg: &RouterConfig,
    _device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    Err("IndexedW4A16 executor not implemented in this build (12-07)".to_string())
}

/// Per expert `load_proj_auto` for gate/up/down -> `ExpertWeights::Quantized`.
///
/// `{prefix}.{e}.{proj}.qweight` present -> GPTQ/AWQ (per `spec.quantization`);
/// otherwise the dense `.weight` is loaded with `spec.quantization` applied at
/// load time (runtime INT8/GPTQ re-quantization, as before Phase 12).
pub(crate) fn load_quantized_experts(spec: &ExpertLoadSpec) -> Result<ExpertWeights> {
    let mut out = Vec::with_capacity(spec.num_experts);
    for e in 0..spec.num_experts {
        let p = format!("{}.{e}", spec.prefix);
        let load = |proj: &str| {
            load_proj_auto(spec.weights, &format!("{p}.{proj}"), &spec.device, spec.quantization, spec.dtype)
        };
        out.push(SwiGluMlp::new(load("gate_proj")?, load("down_proj")?, load("up_proj")?));
    }
    Ok(ExpertWeights::Quantized(out))
}
