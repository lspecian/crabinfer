//! `FusedHalf` expert executor (stacked bf16/f16 experts through
//! `candle_nn::moe::moe_gemm`, zero host syncs per layer).
//!
//! Contract stub: implemented by plan 12-03. `select_executor` calls
//! [`try_build`]; `Auto` falls through to the next executor on `Err`, and an
//! explicit `CRABINFER_MOE_EXECUTOR=fused_half` fails at load with the reason.

use std::sync::Arc;

use candle_core::Device;

use super::moe::{ExpertExecutor, ExpertWeights, RouterConfig};

/// Build the FusedHalf executor, or explain why it is unavailable.
pub(crate) fn try_build(
    _experts: &ExpertWeights,
    _cfg: &RouterConfig,
    _device: &Device,
) -> std::result::Result<Arc<dyn ExpertExecutor>, String> {
    Err("FusedHalf executor not implemented in this build (12-03)".to_string())
}
