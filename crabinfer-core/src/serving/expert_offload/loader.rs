//! Offload-aware streaming loader (OFFL-01, Pitfall 1).
//!
//! Free functions over `&MmapedSafetensors`; `safetensors_loader.rs` is not
//! touched here (14-04 adds the single offload branch that calls these).
//! - [`load_non_expert_tensors`]: every tensor except routed experts, loaded as
//!   today (direct to the device, CPU fallback). Routed experts never become
//!   candle Tensors and never reach the GPU.
//! - [`stream_experts_into_arena`]: routed expert bytes go from the mmap
//!   (`TensorView::data()`, zero copy) through the exact GPTQ->Q4_0 repack straight
//!   into the arena, MoE layer by MoE layer, experts in parallel. After each layer
//!   the consumed source pages are dropped (`madvise(DONTNEED)` on our private
//!   read-only mapping + `posix_fadvise(DONTNEED)` on the files) so page cache does
//!   not compete with the arena.
//!
//! Caller order (14-04): `load_non_expert_tensors` -> `plan_arena` + `allocate`
//! -> `stream_experts_into_arena` -> `pin`. Writes precede pinning by design.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use candle_core::safetensors::MmapedSafetensors;
use candle_core::{Device, Result, Tensor};
use rayon::prelude::*;

use super::arena::{ArenaLayout, HostExpertArena};
use super::repack::{repack_gptq_sym_to_q4_0, GptqProjBytes, ZeroConvention};
use super::{ExpertProj, ExpertShape};

/// Which part of a GPTQ (or dense) expert projection a tensor is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GptqPart {
    QWeight,
    Scales,
    QZeros,
    GIdx,
    DenseWeight,
}

/// `model.layers.{l}.mlp.experts.{e}.{gate|up|down}_proj.{qweight|scales|qzeros|g_idx|weight}`
/// -> `(model layer, expert, proj, part)`. Shared experts, the router and fused
/// expert tensors (`mlp.experts.gate_up_proj`) are not matched.
pub fn parse_expert_tensor_name(name: &str) -> Option<(usize, usize, ExpertProj, GptqPart)> {
    let rest = name.strip_prefix("model.layers.")?;
    let (l, rest) = rest.split_once('.')?;
    let rest = rest.strip_prefix("mlp.experts.")?;
    let (e, rest) = rest.split_once('.')?;
    let (proj, part) = rest.split_once('.')?;
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(l) || !digits(e) {
        return None;
    }
    let proj = match proj {
        "gate_proj" => ExpertProj::Gate,
        "up_proj" => ExpertProj::Up,
        "down_proj" => ExpertProj::Down,
        _ => return None,
    };
    let part = match part {
        "qweight" => GptqPart::QWeight,
        "scales" => GptqPart::Scales,
        "qzeros" => GptqPart::QZeros,
        "g_idx" => GptqPart::GIdx,
        "weight" => GptqPart::DenseWeight,
        _ => return None,
    };
    Some((l.parse().ok()?, e.parse().ok()?, proj, part))
}

fn is_routed_expert_name(name: &str) -> bool {
    name.contains(".mlp.experts.")
}

/// Routed-expert geometry of an MoE checkpoint, read from `config.json`.
/// Distinct from Phase 12's `models::moe::ExpertLoadSpec` (which loads Tensors).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OffloadExpertSpec {
    pub num_layers: usize,
    /// Model layer indices that have routed experts, ascending. Position = MoE index.
    pub moe_layers: Vec<usize>,
    pub num_experts: usize,
    pub top_k: usize,
    pub shape: ExpertShape,
    pub group_size: usize,
    pub zeros: ZeroConvention,
}

fn cfg_err(m: String) -> candle_core::Error {
    candle_core::Error::Msg(format!("expert offload config: {m}"))
}

impl OffloadExpertSpec {
    /// Supports Qwen2/3-MoE (`num_experts`, `decoder_sparse_step`, `mlp_only_layers`,
    /// `moe_intermediate_size`), OLMoE (`num_experts`, `intermediate_size`) and
    /// DeepSeek (`n_routed_experts`, `first_k_dense_replace`, `moe_layer_freq`).
    pub fn from_config(
        cfg: &serde_json::Value,
        group_size: usize,
        zeros: ZeroConvention,
    ) -> Result<Self> {
        let u = |k: &str| cfg.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
        let req = |k: &str| u(k).ok_or_else(|| cfg_err(format!("missing `{k}`")));
        let num_layers = req("num_hidden_layers")?;
        let hidden = req("hidden_size")?;
        let top_k = req("num_experts_per_tok")?;

        let (num_experts, moe_layers, inter) = if let Some(e) = u("n_routed_experts") {
            let first_k = u("first_k_dense_replace").unwrap_or(0);
            let freq = u("moe_layer_freq").unwrap_or(1).max(1);
            let layers: Vec<usize> =
                (0..num_layers).filter(|&l| e > 0 && l >= first_k && l % freq == 0).collect();
            (e, layers, req("moe_intermediate_size")?)
        } else if let Some(e) = u("num_experts") {
            let step = u("decoder_sparse_step").unwrap_or(1).max(1);
            let mlp_only: Vec<usize> = cfg
                .get("mlp_only_layers")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_default();
            let layers: Vec<usize> = (0..num_layers)
                .filter(|&l| e > 0 && !mlp_only.contains(&l) && (l + 1) % step == 0)
                .collect();
            let inter = u("moe_intermediate_size")
                .or_else(|| u("intermediate_size"))
                .ok_or_else(|| cfg_err("missing `moe_intermediate_size`".into()))?;
            (e, layers, inter)
        } else {
            return Err(cfg_err("no `num_experts` or `n_routed_experts`: not an MoE config".into()));
        };
        if moe_layers.is_empty() {
            return Err(cfg_err("config has no MoE layers".into()));
        }
        let shape = ExpertShape { hidden, inter };
        shape.validate().map_err(cfg_err)?;
        if group_size == 0 || group_size % super::QK != 0 {
            return Err(cfg_err(format!("group size {group_size} must be a multiple of 32")));
        }
        Ok(Self { num_layers, moe_layers, num_experts, top_k, shape, group_size, zeros })
    }

    /// MoE index of a model layer (None for dense layers).
    pub fn moe_index(&self, model_layer: usize) -> Option<usize> {
        self.moe_layers.binary_search(&model_layer).ok()
    }

    pub fn arena_layout(&self, max_chunk_bytes: usize) -> ArenaLayout {
        ArenaLayout::new(self.moe_layers.len(), self.num_experts, self.shape, max_chunk_bytes)
    }
}

/// Result of [`stream_experts_into_arena`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamReport {
    pub experts: usize,
    pub bytes_written: u64,
    pub elapsed_ms: u64,
    /// GPTQ source bytes whose pages were dropped after their layer.
    pub dropped_source_bytes: u64,
}

fn unsupported(name: &str) -> candle_core::Error {
    candle_core::Error::Msg(format!(
        "offload requires symmetric GPTQ experts (v1.1); found dense or missing tensor {name}"
    ))
}

/// The four GPTQ tensors of one projection, borrowed from the mmap.
struct ProjSrc<'a> {
    qweight: &'a [u8],
    scales: &'a [u8],
    qzeros: &'a [u8],
    g_idx: Option<&'a [u8]>,
    prefix: String,
}

fn view_bytes<'a>(
    st: &'a MmapedSafetensors,
    name: &str,
    dtype: &str,
    shape: &[usize],
) -> Result<&'a [u8]> {
    let v = st.get(name).map_err(|_| unsupported(name))?;
    let dt = format!("{:?}", v.dtype());
    if dt != dtype {
        return Err(candle_core::Error::Msg(format!(
            "expert offload: {name} has dtype {dt}, expected {dtype}"
        )));
    }
    if v.shape() != shape {
        return Err(candle_core::Error::Msg(format!(
            "expert offload: {name} has shape {:?}, expected {shape:?}",
            v.shape()
        )));
    }
    // TensorView::data() is &'data [u8]: a zero-copy borrow of the mmap in `st`.
    Ok(v.data())
}

fn proj_src<'a>(
    st: &'a MmapedSafetensors,
    spec: &OffloadExpertSpec,
    layer: usize,
    expert: usize,
    proj: ExpertProj,
) -> Result<ProjSrc<'a>> {
    let p = match proj {
        ExpertProj::Gate => "gate_proj",
        ExpertProj::Up => "up_proj",
        ExpertProj::Down => "down_proj",
    };
    let prefix = format!("model.layers.{layer}.mlp.experts.{expert}.{p}");
    let (n, k) = spec.shape.dims(proj);
    let g = spec.group_size;
    if k % g != 0 {
        return Err(candle_core::Error::Msg(format!(
            "expert offload: {prefix}: in_features {k} not a multiple of group {g}"
        )));
    }
    if st.get(&format!("{prefix}.qweight")).is_err() && st.get(&format!("{prefix}.weight")).is_ok() {
        return Err(unsupported(&format!("{prefix}.weight")));
    }
    let qweight = view_bytes(st, &format!("{prefix}.qweight"), "I32", &[k / 8, n])?;
    let scales = view_bytes(st, &format!("{prefix}.scales"), "F16", &[k / g, n])?;
    let qzeros = view_bytes(st, &format!("{prefix}.qzeros"), "I32", &[k / g, n / 8])?;
    let gname = format!("{prefix}.g_idx");
    let g_idx = match st.get(&gname) {
        Ok(_) => Some(view_bytes(st, &gname, "I32", &[k])?),
        Err(_) => None,
    };
    Ok(ProjSrc { qweight, scales, qzeros, g_idx, prefix })
}

/// Drop our mapping of the pages behind `ranges` (private read-only file mapping:
/// later reads would re-fault from the file). Returns the bytes covered.
fn drop_source_pages(ranges: &[(usize, usize)]) -> u64 {
    let mut total = 0u64;
    #[cfg(target_os = "linux")]
    {
        let page = 4096usize;
        for &(ptr, len) in ranges {
            if len == 0 {
                continue;
            }
            let start = ptr / page * page;
            let end = (ptr + len).div_ceil(page) * page;
            // SAFETY: the range lies in a read-only private file mapping; DONTNEED
            // only discards clean pages, which re-fault with identical contents.
            unsafe {
                libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
            }
            total += len as u64;
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        total = ranges.iter().map(|r| r.1 as u64).sum();
    }
    total
}

fn fadvise_dontneed(files: &[PathBuf]) {
    #[cfg(target_os = "linux")]
    for f in files {
        use std::os::fd::AsRawFd;
        if let Ok(fh) = std::fs::File::open(f) {
            // SAFETY: valid fd for the duration of the call.
            unsafe {
                libc::posix_fadvise(fh.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    let _ = files;
}

/// Repack every routed expert into `arena` (see module docs). `files` are the
/// safetensors paths behind `st` (for `posix_fadvise`).
pub fn stream_experts_into_arena(
    st: &MmapedSafetensors,
    files: &[PathBuf],
    spec: &OffloadExpertSpec,
    arena: &mut HostExpertArena,
) -> Result<StreamReport> {
    stream_experts_into_arena_with(st, files, spec, arena, &mut |_, _| {})
}

/// [`stream_experts_into_arena`] with `on_layer(arena, experts_written)` called
/// after each MoE layer is repacked (`experts_written` = layer-major arena slots
/// filled so far). The loader uses it to pin chunks as soon as they are complete.
pub fn stream_experts_into_arena_with(
    st: &MmapedSafetensors,
    files: &[PathBuf],
    spec: &OffloadExpertSpec,
    arena: &mut HostExpertArena,
    on_layer: &mut dyn FnMut(&mut HostExpertArena, usize),
) -> Result<StreamReport> {
    let start = Instant::now();
    let want = spec.arena_layout(arena.layout().experts_per_chunk * spec.shape.expert_bytes());
    let have = arena.layout();
    if have.num_layers != want.num_layers
        || have.num_experts != want.num_experts
        || have.shape != want.shape
    {
        return Err(candle_core::Error::Msg(format!(
            "expert offload: arena layout {have:?} does not match the checkpoint spec {want:?}"
        )));
    }
    // Refuse dense, fused or otherwise unrecognised routed-expert tensors up front.
    for (name, _) in st.tensors() {
        if is_routed_expert_name(&name) {
            match parse_expert_tensor_name(&name) {
                Some((_, _, _, GptqPart::DenseWeight)) | None => return Err(unsupported(&name)),
                Some(_) => {}
            }
        }
    }

    let shape = spec.shape;
    let mut report = StreamReport::default();
    let n_moe = spec.moe_layers.len();
    for (moe_idx, &layer) in spec.moe_layers.iter().enumerate() {
        // Gather borrowed sources first (cheap, sequential), then repack in parallel.
        let mut srcs = Vec::with_capacity(spec.num_experts);
        for e in 0..spec.num_experts {
            let mut p = Vec::with_capacity(3);
            for proj in [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down] {
                p.push((proj, proj_src(st, spec, layer, e, proj)?));
            }
            srcs.push(p);
        }
        let blobs = arena.layer_experts_mut(moe_idx);
        blobs.into_par_iter().zip(srcs.par_iter()).try_for_each(|(blob, projs)| {
            for (proj, s) in projs {
                let (n, k) = shape.dims(*proj);
                let off = shape.proj_offset(*proj);
                let len = shape.proj_bytes(*proj);
                let p = GptqProjBytes {
                    qweight: s.qweight,
                    scales: s.scales,
                    qzeros: s.qzeros,
                    g_idx: s.g_idx,
                    n,
                    k,
                    group_size: spec.group_size,
                    name: &s.prefix,
                };
                repack_gptq_sym_to_q4_0(&p, spec.zeros, &mut blob[off..off + len])
                    .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
            }
            Ok::<(), candle_core::Error>(())
        })?;

        let ranges: Vec<(usize, usize)> = srcs
            .iter()
            .flatten()
            .flat_map(|(_, s)| {
                [Some(s.qweight), Some(s.scales), Some(s.qzeros), s.g_idx]
                    .into_iter()
                    .flatten()
                    .map(|b| (b.as_ptr() as usize, b.len()))
            })
            .collect();
        drop(srcs);
        report.dropped_source_bytes += drop_source_pages(&ranges);
        fadvise_dontneed(files);

        report.experts += spec.num_experts;
        report.bytes_written += (spec.num_experts * shape.expert_bytes()) as u64;
        on_layer(arena, (moe_idx + 1) * spec.num_experts);
        if (moe_idx + 1) % 8 == 0 || moe_idx + 1 == n_moe {
            tracing::info!(
                "expert offload: repacked {}/{} MoE layers ({} experts, {:.2} GiB) in {:.1} s",
                moe_idx + 1,
                n_moe,
                report.experts,
                report.bytes_written as f64 / (1u64 << 30) as f64,
                start.elapsed().as_secs_f64(),
            );
        }
    }
    report.elapsed_ms = start.elapsed().as_millis() as u64;
    Ok(report)
}

/// Every tensor except routed experts, with the same device semantics as
/// `load_safetensors_model` (direct device load, CPU fallback on failure).
pub fn load_non_expert_tensors(
    st: &MmapedSafetensors,
    device: &Device,
) -> Result<HashMap<String, Tensor>> {
    load_non_expert_tensors_with(st, device, &[])
}

/// Like [`load_non_expert_tensors`], but the tensors named in `host_names`
/// stay on the CPU in their on-disk dtype (14-07: host `embed_tokens`), so
/// they never touch the device, not even transiently.
pub fn load_non_expert_tensors_with(
    st: &MmapedSafetensors,
    device: &Device,
    host_names: &[&str],
) -> Result<HashMap<String, Tensor>> {
    let mut out = HashMap::new();
    for (name, _view) in st.tensors() {
        if is_routed_expert_name(&name) || parse_expert_tensor_name(&name).is_some() {
            continue;
        }
        let t = if host_names.contains(&name.as_str()) {
            st.load(&name, &Device::Cpu)?
        } else if device.is_cuda() {
            match st.load(&name, device) {
                Ok(t) => t,
                Err(e) => {
                    tracing::debug!("Direct GPU load failed for '{name}', falling back to CPU: {e}");
                    st.load(&name, &Device::Cpu)?
                }
            }
        } else {
            st.load(&name, &Device::Cpu)?
        };
        out.insert(name, t);
    }
    Ok(out)
}

/// On-disk bytes of all routed-expert tensors (for logging).
pub fn routed_expert_bytes_on_disk(st: &MmapedSafetensors) -> u64 {
    st.tensors()
        .iter()
        .filter(|(n, _)| parse_expert_tensor_name(n).is_some())
        .map(|(_, v)| v.data().len() as u64)
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::expert_offload::arena::DEFAULT_CHUNK_BYTES;
    use crate::serving::expert_offload::repack::{pack_gptq_sym, q4_0_bytes, GptqPacked};
    use candle_core::DType;
    use serde_json::json;

    #[test]
    fn parse_names() {
        assert_eq!(
            parse_expert_tensor_name("model.layers.7.mlp.experts.113.down_proj.qzeros"),
            Some((7, 113, ExpertProj::Down, GptqPart::QZeros))
        );
        assert_eq!(parse_expert_tensor_name("model.layers.7.mlp.shared_expert.up_proj.qweight"), None);
        assert_eq!(parse_expert_tensor_name("model.layers.7.mlp.gate.weight"), None);
        assert_eq!(parse_expert_tensor_name("model.layers.7.mlp.experts.gate_up_proj"), None);
        assert_eq!(
            parse_expert_tensor_name("model.layers.3.mlp.experts.2.up_proj.weight"),
            Some((3, 2, ExpertProj::Up, GptqPart::DenseWeight))
        );
        assert_eq!(
            parse_expert_tensor_name("model.layers.0.mlp.experts.0.gate_proj.g_idx"),
            Some((0, 0, ExpertProj::Gate, GptqPart::GIdx))
        );
        assert_eq!(parse_expert_tensor_name("model.layers.x.mlp.experts.1.up_proj.scales"), None);
        assert_eq!(parse_expert_tensor_name("model.layers.1.mlp.experts.1.up_proj.scales.x"), None);
    }

    fn qwen_cfg(mlp_only: serde_json::Value) -> serde_json::Value {
        json!({
            "num_hidden_layers": 48, "num_experts": 128, "num_experts_per_tok": 8,
            "moe_intermediate_size": 768, "intermediate_size": 6144, "hidden_size": 2048,
            "decoder_sparse_step": 1, "mlp_only_layers": mlp_only
        })
    }

    #[test]
    fn spec_from_config() {
        let s = OffloadExpertSpec::from_config(&qwen_cfg(json!([])), 128, ZeroConvention::V1Offset)
            .unwrap();
        assert_eq!(s.moe_layers.len(), 48);
        assert_eq!(s.shape, ExpertShape { hidden: 2048, inter: 768 });
        assert_eq!((s.num_experts, s.top_k), (128, 8));
        assert_eq!(s.arena_layout(DEFAULT_CHUNK_BYTES).total_bytes(), 16_307_453_952);

        let s = OffloadExpertSpec::from_config(&qwen_cfg(json!([0])), 128, ZeroConvention::True)
            .unwrap();
        assert_eq!(s.moe_layers.len(), 47);
        assert_eq!(s.moe_index(0), None);
        assert_eq!(s.moe_index(1), Some(0));
        assert_eq!(s.moe_index(47), Some(46));

        let ds = json!({
            "num_hidden_layers": 27, "n_routed_experts": 64, "num_experts_per_tok": 6,
            "moe_intermediate_size": 1408, "hidden_size": 2048,
            "first_k_dense_replace": 1, "moe_layer_freq": 1, "n_shared_experts": 2
        });
        let s = OffloadExpertSpec::from_config(&ds, 128, ZeroConvention::V1Offset).unwrap();
        assert_eq!(s.moe_layers.len(), 26);
        assert_eq!(s.moe_index(0), None);
        assert_eq!(s.moe_index(1), Some(0));
        assert_eq!(s.shape, ExpertShape { hidden: 2048, inter: 1408 });

        let olmoe = json!({
            "num_hidden_layers": 16, "num_experts": 64, "num_experts_per_tok": 8,
            "intermediate_size": 1024, "hidden_size": 2048
        });
        let s = OffloadExpertSpec::from_config(&olmoe, 128, ZeroConvention::V1Offset).unwrap();
        assert_eq!(s.moe_layers.len(), 16);
        assert_eq!(s.shape.inter, 1024);

        let dense = json!({"num_hidden_layers": 2, "hidden_size": 64, "num_experts_per_tok": 1});
        assert!(OffloadExpertSpec::from_config(&dense, 32, ZeroConvention::True).is_err());
    }

    // ── synthetic checkpoint ──

    const H: usize = 64;
    const I: usize = 32;
    const G: usize = 32;
    const LAYERS: usize = 2;
    const EXPERTS: usize = 4;

    fn tiny_cfg() -> serde_json::Value {
        json!({
            "num_hidden_layers": LAYERS, "num_experts": EXPERTS, "num_experts_per_tok": 2,
            "moe_intermediate_size": I, "hidden_size": H, "decoder_sparse_step": 1,
            "mlp_only_layers": []
        })
    }

    fn i32_tensor(b: &[u8], shape: &[usize]) -> Tensor {
        let v: Vec<i32> =
            b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    fn f16_tensor(b: &[u8], shape: &[usize]) -> Tensor {
        let v: Vec<half::f16> =
            b.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]])).collect();
        Tensor::from_vec(v, shape, &Device::Cpu).unwrap()
    }

    fn weights(l: usize, e: usize, p: ExpertProj) -> Vec<f32> {
        let (n, k) = ExpertShape { hidden: H, inter: I }.dims(p);
        let seed = (l * 131 + e * 17 + p as usize * 7 + 1) as f32;
        (0..n * k).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.05).collect()
    }

    fn insert_proj(m: &mut HashMap<String, Tensor>, prefix: &str, pk: &GptqPacked, n: usize, k: usize) {
        m.insert(format!("{prefix}.qweight"), i32_tensor(&pk.qweight, &[k / 8, n]));
        m.insert(format!("{prefix}.scales"), f16_tensor(&pk.scales, &[k / G, n]));
        m.insert(format!("{prefix}.qzeros"), i32_tensor(&pk.qzeros, &[k / G, n / 8]));
        m.insert(format!("{prefix}.g_idx"), i32_tensor(&pk.g_idx, &[k]));
    }

    fn proj_name(p: ExpertProj) -> &'static str {
        match p {
            ExpertProj::Gate => "gate_proj",
            ExpertProj::Up => "up_proj",
            ExpertProj::Down => "down_proj",
        }
    }

    const PROJS: [ExpertProj; 3] = [ExpertProj::Gate, ExpertProj::Up, ExpertProj::Down];

    fn write_tiny(dir: &std::path::Path) -> PathBuf {
        let shape = ExpertShape { hidden: H, inter: I };
        let mut m = HashMap::new();
        for l in 0..LAYERS {
            for e in 0..EXPERTS {
                for p in PROJS {
                    let (n, k) = shape.dims(p);
                    let pk = pack_gptq_sym(&weights(l, e, p), n, k, G, ZeroConvention::V1Offset);
                    insert_proj(&mut m, &format!("model.layers.{l}.mlp.experts.{e}.{}", proj_name(p)), &pk, n, k);
                }
            }
            m.insert(
                format!("model.layers.{l}.mlp.gate.weight"),
                Tensor::zeros((EXPERTS, H), DType::F16, &Device::Cpu).unwrap(),
            );
            m.insert(
                format!("model.layers.{l}.mlp.shared_expert.up_proj.weight"),
                Tensor::zeros((I, H), DType::F16, &Device::Cpu).unwrap(),
            );
        }
        m.insert(
            "model.embed_tokens.weight".into(),
            Tensor::ones((16, H), DType::F16, &Device::Cpu).unwrap(),
        );
        let path = dir.join("model.safetensors");
        candle_core::safetensors::save(&m, &path).unwrap();
        path
    }

    fn spec() -> OffloadExpertSpec {
        OffloadExpertSpec::from_config(&tiny_cfg(), G, ZeroConvention::V1Offset).unwrap()
    }

    #[test]
    fn stream_roundtrip() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny(dir.path());
        let st = unsafe { MmapedSafetensors::new(&path).unwrap() };
        let spec = spec();
        // Small chunks so experts span several chunks (exercises padding).
        let layout = spec.arena_layout(3 * spec.shape.expert_bytes());
        let mut arena = HostExpertArena::allocate(layout).unwrap();
        let rep = stream_experts_into_arena(&st, &[path.clone()], &spec, &mut arena).unwrap();
        assert_eq!(rep.experts, LAYERS * EXPERTS);
        assert_eq!(rep.bytes_written, (LAYERS * EXPERTS * spec.shape.expert_bytes()) as u64);
        assert!(rep.dropped_source_bytes > 0);

        for l in 0..LAYERS {
            for e in 0..EXPERTS {
                let r = arena.expert(spec.moe_index(l).unwrap(), e);
                let blob = unsafe { r.as_slice() };
                for p in PROJS {
                    let (n, k) = spec.shape.dims(p);
                    let pk = pack_gptq_sym(&weights(l, e, p), n, k, G, ZeroConvention::True);
                    let mut want = vec![0u8; q4_0_bytes(n, k)];
                    repack_gptq_sym_to_q4_0(
                        &GptqProjBytes {
                            qweight: &pk.qweight,
                            scales: &pk.scales,
                            qzeros: &pk.qzeros,
                            g_idx: Some(&pk.g_idx),
                            n,
                            k,
                            group_size: G,
                            name: "ref",
                        },
                        ZeroConvention::True,
                        &mut want,
                    )
                    .unwrap();
                    let off = spec.shape.proj_offset(p);
                    assert_eq!(&blob[off..off + want.len()], &want[..], "layer {l} expert {e} {p:?}");
                }
            }
        }
        // Source mapping still readable after DONTNEED (pages re-fault from the file).
        let again = st.get("model.layers.0.mlp.experts.0.gate_proj.qweight").unwrap();
        assert_eq!(again.data().len(), (H / 8) * I * 4);
        assert_eq!(
            routed_expert_bytes_on_disk(&st),
            (LAYERS * EXPERTS) as u64
                * PROJS
                    .iter()
                    .map(|&p| {
                        let (n, k) = spec.shape.dims(p);
                        ((k / 8) * n * 4 + (k / G) * n * 2 + (k / G) * (n / 8) * 4 + k * 4) as u64
                    })
                    .sum::<u64>()
        );
    }

    #[test]
    fn stream_dense_experts_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut m = HashMap::new();
        for l in 0..LAYERS {
            for e in 0..EXPERTS {
                for p in PROJS {
                    let (n, k) = ExpertShape { hidden: H, inter: I }.dims(p);
                    m.insert(
                        format!("model.layers.{l}.mlp.experts.{e}.{}.weight", proj_name(p)),
                        Tensor::zeros((n, k), DType::F16, &Device::Cpu).unwrap(),
                    );
                }
            }
        }
        let path = dir.path().join("model.safetensors");
        candle_core::safetensors::save(&m, &path).unwrap();
        let st = unsafe { MmapedSafetensors::new(&path).unwrap() };
        let spec = spec();
        let mut arena = HostExpertArena::allocate(spec.arena_layout(DEFAULT_CHUNK_BYTES)).unwrap();
        let e = stream_experts_into_arena(&st, &[path], &spec, &mut arena).unwrap_err();
        assert!(e.to_string().contains("offload requires symmetric GPTQ experts"), "{e}");
    }

    #[test]
    fn stream_missing_layer_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny(dir.path());
        let st = unsafe { MmapedSafetensors::new(&path).unwrap() };
        let mut cfg = tiny_cfg();
        cfg["num_hidden_layers"] = json!(3);
        let spec = OffloadExpertSpec::from_config(&cfg, G, ZeroConvention::V1Offset).unwrap();
        let mut arena = HostExpertArena::allocate(spec.arena_layout(DEFAULT_CHUNK_BYTES)).unwrap();
        let e = stream_experts_into_arena(&st, &[path], &spec, &mut arena).unwrap_err();
        let s = e.to_string();
        assert!(s.contains("missing tensor model.layers.2.mlp.experts.0.gate_proj.qweight"), "{s}");
    }

    #[test]
    fn stream_asym_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny(dir.path());
        let st = unsafe { MmapedSafetensors::new(&path).unwrap() };
        // Reading v1 (stored 7) zeros as true zeros -> asymmetric (zero 7).
        let spec = OffloadExpertSpec::from_config(&tiny_cfg(), G, ZeroConvention::True).unwrap();
        let mut arena = HostExpertArena::allocate(spec.arena_layout(DEFAULT_CHUNK_BYTES)).unwrap();
        let e = stream_experts_into_arena(&st, &[path], &spec, &mut arena).unwrap_err();
        assert!(e.to_string().contains("asymmetric"), "{e}");
    }

    #[test]
    fn non_expert_filter() {
        let dir = tempfile::tempdir().unwrap();
        let path = write_tiny(dir.path());
        let st = unsafe { MmapedSafetensors::new(&path).unwrap() };
        let m = load_non_expert_tensors(&st, &Device::Cpu).unwrap();
        assert!(m.contains_key("model.embed_tokens.weight"));
        assert!(m.contains_key("model.layers.0.mlp.gate.weight"));
        assert!(m.contains_key("model.layers.1.mlp.shared_expert.up_proj.weight"));
        assert!(m.keys().all(|k| !k.contains(".mlp.experts.")));
        assert_eq!(m.len(), 1 + 2 * LAYERS);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_vram_non_expert_only() {
        use crate::serving::gpu_memory::query_gpu_memory_info;
        // Device-wide VRAM deltas: no other in-process GPU test may allocate meanwhile.
        let _gpu = crate::serving::testing::gpu_test_lock();
        let dir = tempfile::tempdir().unwrap();
        let mut m = HashMap::new();
        // Experts: 4 layers x 8 experts x (hidden 2048, inter 768) GPTQ ~ 77 MB.
        let shape = ExpertShape { hidden: 2048, inter: 768 };
        let mut expert_bytes = 0usize;
        for l in 0..4 {
            for e in 0..8 {
                for p in PROJS {
                    let (n, k) = shape.dims(p);
                    let pre = format!("model.layers.{l}.mlp.experts.{e}.{}", proj_name(p));
                    let qw = Tensor::zeros((k / 8, n), DType::I32, &Device::Cpu).unwrap();
                    let sc = Tensor::zeros((k / 128, n), DType::F16, &Device::Cpu).unwrap();
                    let qz = Tensor::zeros((k / 128, n / 8), DType::I32, &Device::Cpu).unwrap();
                    expert_bytes += (k / 8) * n * 4 + (k / 128) * n * 2 + (k / 128) * (n / 8) * 4;
                    m.insert(format!("{pre}.qweight"), qw);
                    m.insert(format!("{pre}.scales"), sc);
                    m.insert(format!("{pre}.qzeros"), qz);
                }
            }
        }
        assert!(expert_bytes >= 64 << 20);
        // Non-expert: 4 MiB.
        m.insert(
            "model.embed_tokens.weight".into(),
            Tensor::zeros((1024, 2048), DType::F16, &Device::Cpu).unwrap(),
        );
        let path = dir.path().join("model.safetensors");
        candle_core::safetensors::save(&m, &path).unwrap();
        drop(m);
        let st = unsafe { MmapedSafetensors::new(&path).unwrap() };
        let dev = Device::new_cuda(0).unwrap();
        dev.synchronize().unwrap();
        let before = query_gpu_memory_info().unwrap().used_bytes as i64;
        let w = load_non_expert_tensors(&st, &dev).unwrap();
        dev.synchronize().unwrap();
        let after = query_gpu_memory_info().unwrap().used_bytes as i64;
        assert_eq!(w.len(), 1);
        assert!(w["model.embed_tokens.weight"].device().is_cuda());
        let delta = after - before;
        // Control arm: putting the experts on the device moves VRAM by about their size.
        let experts_on_gpu: Vec<Tensor> = st
            .tensors()
            .iter()
            .filter(|(n, _)| parse_expert_tensor_name(n).is_some())
            .map(|(n, _)| st.load(n, &dev).unwrap())
            .collect();
        dev.synchronize().unwrap();
        let control = query_gpu_memory_info().unwrap().used_bytes as i64 - after;
        let mib = |b: i64| b as f64 / (1 << 20) as f64;
        eprintln!(
            "cuda_vram_non_expert_only: non-expert load VRAM delta {:.1} MiB (4 MiB of data); \
             control (experts to GPU) delta {:.1} MiB for {:.1} MiB of experts",
            mib(delta),
            mib(control),
            mib(expert_bytes as i64)
        );
        drop(experts_on_gpu);
        // The device allocator grows in 32 MiB granules, so a 4 MiB load may read as
        // exactly 32 MiB. Experts (74.8 MiB) would show up as >= 64 MiB.
        assert!(delta <= 32 << 20, "VRAM delta {delta} bytes");
        assert!(control >= (expert_bytes as i64) * 3 / 4, "control delta {control} bytes");
    }
}
