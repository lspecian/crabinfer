//! Disk-only model metadata for `--lazy` starts (17-10, 17-RESEARCH Pattern 3).
//!
//! [`resolve_static_meta`] yields the same [`StaticModelMeta`] an eager load
//! would (model id, host tokenizer, chat template arch, max_model_len) from
//! config.json, tokenizer.json, safetensors headers or the GGUF header only.
//! It never creates a Device, a kernel backend or a CUDA context, never
//! queries GPU memory, and never downloads: HF repo ids must already be
//! resolved by [`crate::resolve_model_source`].

use crate::state::StaticModelMeta;
use crate::ServerConfig;
use crabinfer_core::serving::planner::meta::ModelMeta;
use crabinfer_core::serving::tokenizer_cache::CachedTokenizer;
use std::path::Path;
use std::sync::Arc;

/// Tokenizer cache capacity; the same value the loader uses.
const TOKENIZER_CACHE: usize = 2048;

/// Resolve the static model facts of `cfg` from disk metadata only.
pub fn resolve_static_meta(cfg: &ServerConfig) -> Result<StaticModelMeta, String> {
    if crabinfer_core::serving::hub_download::is_hf_repo_id(&cfg.model_path) {
        return Err(format!(
            "unresolved HF repo id: call resolve_model_source first ({})",
            cfg.model_path
        ));
    }
    let path = Path::new(&cfg.model_path);
    let is_safetensors = crabinfer_core::serving::safetensors_loader::is_safetensors_dir(path);
    let (model_id, tokenizer, arch, native_max, embedding_only) = if is_safetensors {
        safetensors_facts(cfg, path)?
    } else if path.is_file() {
        gguf_facts(cfg, path)?
    } else {
        return Err(format!("{}: no such model file or directory", path.display()));
    };
    // Same rule as the loader: an embedding-only model reports its native
    // context; otherwise --max-model-len (clamped under --expert-offload)
    // or the checkpoint's max position.
    let max_model_len = if embedding_only {
        native_max
    } else if cfg.expert_offload {
        crate::config::apply_offload_limits(
            cfg.workers,
            cfg.max_num_seqs,
            cfg.offload_max_batch,
            cfg.max_model_len,
            native_max,
        )
        .max_model_len
    } else {
        cfg.max_model_len.unwrap_or(native_max)
    };
    // 23-08: the same hybrid overrides the loader applies (prefix cache and
    // speculation off for qwen4exp), so /metrics agrees before the first load.
    let features = {
        let hybrid_arch = if is_safetensors { None } else { crate::gguf_architecture(path) }
            .filter(|a| crate::is_hybrid_arch(a));
        let mut eff = cfg.clone();
        if let Some(a) = hybrid_arch.as_deref() {
            crate::check_hybrid_serving_flags(cfg, a)?.apply(&mut eff);
        }
        let mut f = crate::state::ModelFeatures::from_config(&eff, hybrid_arch.is_some());
        // 23-13: the loader loads the mmproj resolve_mmproj picks.
        f.vision = crate::resolve_mmproj(cfg)?.is_some();
        f
    };
    Ok(StaticModelMeta {
        model_id,
        tokenizer: Some(Arc::new(CachedTokenizer::new(tokenizer, TOKENIZER_CACHE))),
        chat_template_arch: arch,
        max_model_len,
        features,
    })
}

type Facts = (String, tokenizers::Tokenizer, String, usize, bool);

fn safetensors_facts(cfg: &ServerConfig, dir: &Path) -> Result<Facts, String> {
    let model_id = cfg.hf_repo_id.clone().unwrap_or_else(|| {
        dir.file_name().and_then(|s| s.to_str()).unwrap_or("unknown").to_string()
    });
    let tok_path = dir.join("tokenizer.json");
    if !tok_path.exists() {
        return Err(format!("No tokenizer.json found in {}", dir.display()));
    }
    let tokenizer =
        tokenizers::Tokenizer::from_file(&tok_path).map_err(|e| format!("Failed to load tokenizer: {e}"))?;
    let config_json: serde_json::Value = std::fs::read_to_string(dir.join("config.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_default();
    let heuristic = crate::chat_template_arch(config_json.get("model_type").and_then(|v| v.as_str()).unwrap_or("llama"));
    let template = crate::safetensors_chat_template(dir);
    let arch = crate::detect_chat_arch(heuristic, template.as_deref(), |t| tokenizer.token_to_id(t).is_some());

    let probe: crabinfer_core::serving::safetensors_loader::HfArchitectureProbe =
        serde_json::from_value(config_json.clone()).unwrap_or_default();
    let embedding_only = crabinfer_core::serving::safetensors_loader::ModelArchitecture::detect_checked(
        &probe.architectures,
        probe.model_type.as_deref(),
    )
    .map(|a| a.is_embedding_only())
    .unwrap_or(false);
    let native_max = match ModelMeta::read(dir) {
        Ok(m) => m.max_position,
        // Embedding-only or unmapped archs: the loader's HfConfig default.
        Err(_) => config_json
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(4096),
    };
    Ok((model_id, tokenizer, arch, native_max, embedding_only))
}

fn gguf_facts(cfg: &ServerConfig, path: &Path) -> Result<Facts, String> {
    use candle_core::quantized::gguf_file;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Failed to open model file: {e}"))?;
    let ct = gguf_file::Content::read(&mut file).map_err(|e| format!("Failed to read GGUF content: {e}"))?;
    let info = crate::extract_model_info(&ct, path).map_err(|e| e.to_string())?;
    let template = crate::gguf_chat_template(&ct);
    drop(ct);
    let model_id = cfg.hf_repo_id.clone().unwrap_or_else(|| info.model_name.clone());
    let tokenizer = crate::load_tokenizer(path).map_err(|e| e.to_string())?;
    let arch = crate::detect_chat_arch(&info.architecture, template.as_deref(), |t| tokenizer.token_to_id(t).is_some());
    let native_max = match ModelMeta::read(path) {
        Ok(m) => m.max_position,
        Err(_) => info.context_length as usize,
    };
    Ok((model_id, tokenizer, arch, native_max, false))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crabinfer_core::serving::testing::{tiny_llama, tiny_moe};

    fn cfg(dir: &Path) -> ServerConfig {
        ServerConfig {
            model_path: dir.to_string_lossy().to_string(),
            serving: true,
            cpu: true,
            workers: 1,
            enforce_eager: true,
            block_size: 16,
            max_num_seqs: 4,
            max_num_batched_tokens: 256,
            spec: Some("off".into()),
            ..ServerConfig::default()
        }
    }

    fn eager_meta(c: &ServerConfig) -> StaticModelMeta {
        use crate::engine_slot::EngineLoader;
        let loaded = crate::ServingLoader { host_ram: None }.load(c).expect("eager load");
        let m = loaded.static_meta();
        let slot = crate::engine_slot::EngineSlot::new(
            c.clone(),
            crate::engine_slot::SlotOptions::default(),
            Arc::new(crate::ServingLoader { host_ram: None }),
        );
        slot.install_loaded(loaded);
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
        rt.block_on(slot.unload(None, crate::engine_slot::UnloadReason::Api)).expect("unload");
        m
    }

    fn assert_same(a: &StaticModelMeta, b: &StaticModelMeta) {
        assert_eq!(a.model_id, b.model_id);
        assert_eq!(a.max_model_len, b.max_model_len);
        assert_eq!(a.chat_template_arch, b.chat_template_arch);
        let (ta, tb) = (a.tokenizer.as_ref().unwrap(), b.tokenizer.as_ref().unwrap());
        let ea = ta.encode("hello world").unwrap();
        let eb = tb.encode("hello world").unwrap();
        assert_eq!(ea, eb);
    }

    #[test]
    fn static_meta_matches_eager_tiny_moe() {
        let dir = tempfile::tempdir().unwrap();
        tiny_moe::write_tiny_moe(dir.path()).unwrap();
        for max in [None, Some(256)] {
            let mut c = cfg(dir.path());
            c.max_model_len = max;
            let lazy = resolve_static_meta(&c).expect("static meta");
            assert_same(&lazy, &eager_meta(&c));
        }
    }

    #[test]
    fn static_meta_matches_eager_tiny_llama() {
        let dir = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(dir.path()).unwrap();
        let c = cfg(dir.path());
        let lazy = resolve_static_meta(&c).expect("static meta");
        assert_eq!(lazy.max_model_len, tiny_llama::MAX_POS);
        assert_same(&lazy, &eager_meta(&c));
    }

    #[test]
    fn static_meta_uses_hf_repo_id() {
        let dir = tempfile::tempdir().unwrap();
        tiny_llama::write_tiny_llama(dir.path()).unwrap();
        let mut c = cfg(dir.path());
        c.hf_repo_id = Some("org/tiny".into());
        assert_eq!(resolve_static_meta(&c).unwrap().model_id, "org/tiny");
        c.model_path = "Qwen/Qwen2.5-0.5B-Instruct".into();
        let e = resolve_static_meta(&c).err().expect("unresolved repo id refused");
        assert!(e.contains("resolve_model_source"), "{e}");
    }

    #[test]
    fn static_meta_reads_no_weights() {
        let dir = tempfile::tempdir().unwrap();
        tiny_moe::write_tiny_moe(dir.path()).unwrap();
        let full = resolve_static_meta(&cfg(dir.path())).unwrap();
        // Truncate every shard right after its header: no tensor data left.
        for e in std::fs::read_dir(dir.path()).unwrap() {
            let p = e.unwrap().path();
            if p.extension().and_then(|x| x.to_str()) != Some("safetensors") {
                continue;
            }
            let bytes = std::fs::read(&p).unwrap();
            let n = u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
            std::fs::write(&p, &bytes[..8 + n]).unwrap();
        }
        let trunc = resolve_static_meta(&cfg(dir.path())).expect("metadata without weights");
        assert_eq!(trunc.model_id, full.model_id);
        assert_eq!(trunc.max_model_len, full.max_model_len);
        assert_eq!(trunc.chat_template_arch, full.chat_template_arch);
    }
}
