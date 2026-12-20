//! `crabinfer plan` acceptance (17-07, OPS-05): runs the built binary on
//! metadata-only fixtures (config.json + safetensors headers with no tensor
//! data), so the plan provably never needs the weights.

use std::path::{Path, PathBuf};
use std::process::Command;

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_crabinfer"))
}

fn tmpdir(tag: &str) -> PathBuf {
    // Unique per call: tests run in parallel and share fixture tags.
    static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let d = std::env::temp_dir().join(format!("crabinfer_plan_cli_{tag}_{}_{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// A safetensors file holding only its header (F32 tensors; data truncated).
fn write_header_only(path: &Path, tensors: &[(String, Vec<usize>)]) {
    let mut off = 0usize;
    let mut map = serde_json::Map::new();
    for (name, shape) in tensors {
        let n = shape.iter().product::<usize>() * 4;
        map.insert(name.clone(), serde_json::json!({"dtype": "F32", "shape": shape, "data_offsets": [off, off + n]}));
        off += n;
    }
    let header = serde_json::Value::Object(map).to_string().into_bytes();
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    std::fs::write(path, bytes).unwrap();
}

fn attn(i: usize, h: usize, kv: usize) -> Vec<(String, Vec<usize>)> {
    let p = format!("model.layers.{i}");
    vec![
        (format!("{p}.self_attn.q_proj.weight"), vec![h, h]),
        (format!("{p}.self_attn.k_proj.weight"), vec![kv, h]),
        (format!("{p}.self_attn.v_proj.weight"), vec![kv, h]),
        (format!("{p}.self_attn.o_proj.weight"), vec![h, h]),
        (format!("{p}.input_layernorm.weight"), vec![h]),
        (format!("{p}.post_attention_layernorm.weight"), vec![h]),
    ]
}

/// Llama-like dense fixture: hidden 64, 2 layers, 4 heads (2 KV), vocab 256, 1024 positions.
fn dense_fixture() -> PathBuf {
    let d = tmpdir("dense");
    std::fs::write(
        d.join("config.json"),
        serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_hidden_layers": 2, "vocab_size": 256,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0
        })
        .to_string(),
    )
    .unwrap();
    let mut t = vec![("model.embed_tokens.weight".to_string(), vec![256, 64]), ("model.norm.weight".to_string(), vec![64]), ("lm_head.weight".to_string(), vec![256, 64])];
    for i in 0..2 {
        t.extend(attn(i, 64, 32));
        let p = format!("model.layers.{i}.mlp");
        t.push((format!("{p}.gate_proj.weight"), vec![128, 64]));
        t.push((format!("{p}.up_proj.weight"), vec![128, 64]));
        t.push((format!("{p}.down_proj.weight"), vec![64, 128]));
    }
    write_header_only(&d.join("model.safetensors"), &t);
    d
}

/// Qwen3-MoE-like fixture: 4 layers x 8 experts (top-2), moe_intermediate_size 64.
fn moe_fixture() -> PathBuf {
    let d = tmpdir("moe");
    std::fs::write(
        d.join("config.json"),
        serde_json::json!({
            "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
            "hidden_size": 64, "intermediate_size": 128, "moe_intermediate_size": 64,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "num_hidden_layers": 4, "vocab_size": 256, "max_position_embeddings": 2048,
            "num_experts": 8, "num_experts_per_tok": 2, "rms_norm_eps": 1e-6, "rope_theta": 1e6
        })
        .to_string(),
    )
    .unwrap();
    let mut t = vec![("model.embed_tokens.weight".to_string(), vec![256, 64]), ("model.norm.weight".to_string(), vec![64]), ("lm_head.weight".to_string(), vec![256, 64])];
    for i in 0..4 {
        t.extend(attn(i, 64, 32));
        t.push((format!("model.layers.{i}.mlp.gate.weight"), vec![8, 64]));
        for e in 0..8 {
            let p = format!("model.layers.{i}.mlp.experts.{e}");
            t.push((format!("{p}.gate_proj.weight"), vec![64, 64]));
            t.push((format!("{p}.up_proj.weight"), vec![64, 64]));
            t.push((format!("{p}.down_proj.weight"), vec![64, 64]));
        }
    }
    write_header_only(&d.join("model.safetensors"), &t);
    d
}

fn run(args: &[&str]) -> (i32, String, String) {
    let o = bin().args(args).output().expect("run crabinfer");
    (o.status.code().unwrap_or(-1), String::from_utf8_lossy(&o.stdout).into_owned(), String::from_utf8_lossy(&o.stderr).into_owned())
}

// covers: OPS-05
#[test]
fn plan_cli_table() {
    let d = dense_fixture();
    let (code, out, err) = run(&["plan", d.to_str().unwrap(), "--vram-mib", "6144", "--ram-mib", "30720"]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(out.contains("Hardware:"), "{out}");
    assert!(out.contains("Model:"), "{out}");
    assert!(out.contains(" weights KV ") && out.contains("VRAM need") && out.contains("fits"), "{out}");
    assert!(out.lines().any(|l| l.contains(" yes ")), "{out}");
    let rec = out.lines().find(|l| l.starts_with("Recommended (auto-fit):")).expect("recommended line");
    // The fixture's max position is 1024, so auto-fit picks the full 1024 context with float KV.
    assert!(rec.contains("ctx 1024") && rec.contains("KV auto") && rec.contains("--max-model-len 1024"), "{rec}");
    let _ = std::fs::remove_dir_all(d);
}

// covers: OPS-05
#[test]
fn plan_cli_json() {
    let d = dense_fixture();
    let (code, out, err) = run(&["plan", d.to_str().unwrap(), "--vram-mib", "6144", "--ram-mib", "30720", "--json", "--context", "512", "--context", "1024", "--kv", "auto,int8"]);
    assert_eq!(code, 0, "{err}");
    let v: serde_json::Value = serde_json::from_str(&out).unwrap_or_else(|e| panic!("json: {e}\n{out}"));
    let rows = v["rows"].as_array().expect("rows");
    assert!(!rows.is_empty());
    for r in rows {
        for k in ["kv", "max_model_len", "offload", "vram_need", "fits"] {
            assert!(r.get(k).is_some(), "row lacks {k}: {r}");
        }
    }
    assert!(rows.iter().all(|r| r["kv"] == "auto" || r["kv"] == "int8"), "--kv filter");
    let ctxs: std::collections::BTreeSet<u64> = rows.iter().map(|r| r["max_model_len"].as_u64().unwrap()).collect();
    assert_eq!(ctxs.into_iter().collect::<Vec<_>>(), vec![512, 1024]);
    assert_eq!(v["recommended"]["max_model_len"], 1024);
    assert_eq!(v["hardware"]["vram_total"], 6144u64 << 20);
    let _ = std::fs::remove_dir_all(d);
}

// covers: OPS-05
#[test]
fn plan_cli_moe() {
    let d = moe_fixture();
    // 64 MiB of VRAM: below the CUDA context overhead, so nothing fits; offload rows are still listed.
    let (code, out, err) = run(&["plan", d.to_str().unwrap(), "--vram-mib", "64", "--ram-mib", "30720"]);
    assert_eq!(code, 0, "{err}");
    assert!(out.contains("8 experts top-2"), "{out}");
    assert!(out.contains("experts (cpu"), "offload rows listed:\n{out}");
    assert!(out.contains("single worker, batch cap"), "{out}");
    assert!(out.contains("Recommended (auto-fit): nothing fits"), "{out}");
    // With room, an offload-free row fits (tiny weights) and is preferred.
    let (_, out, _) = run(&["plan", d.to_str().unwrap(), "--vram-mib", "6144", "--ram-mib", "30720", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    assert_eq!(v["recommended"]["offload"], "none");
    let off: Vec<&serde_json::Value> = v["rows"].as_array().unwrap().iter().filter(|r| r["offload"].is_object()).collect();
    assert!(!off.is_empty());
    // Arena = 4 layers x 8 experts x Q4_0 bytes of a (64 x 64) expert (3 projections).
    let q4 = 3 * 64 * (64 / 32) * 18;
    assert!(off.iter().all(|r| r["ram_need"] == 4 * 8 * q4), "{:?}", off[0]);
    assert!(off.iter().any(|r| r["fits"] == true && r["offload"]["cache_slots"].as_u64().unwrap() > 0));
    let _ = std::fs::remove_dir_all(d);
}

// covers: OPS-05
#[test]
fn plan_cli_bad_path() {
    let (code, _, err) = run(&["plan", "/nonexistent/model/dir", "--vram-mib", "6144", "--ram-mib", "30720"]);
    assert_eq!(code, 2);
    assert!(err.contains("cannot read model metadata"), "{err}");
    let (code, _, err) = run(&["plan", "nobody-has/this-model-xyz", "--vram-mib", "6144", "--ram-mib", "30720"]);
    assert_eq!(code, 2);
    assert!(err.contains("cannot read model metadata") && err.contains("does not download"), "{err}");
}

/// Head-64 dense fixture (hidden 256): k8v4 is a valid KV mode for it.
fn dense_head64_fixture() -> PathBuf {
    let d = tmpdir("dense64");
    std::fs::write(
        d.join("config.json"),
        serde_json::json!({
            "architectures": ["LlamaForCausalLM"], "model_type": "llama",
            "hidden_size": 256, "intermediate_size": 512, "num_attention_heads": 4,
            "num_key_value_heads": 2, "num_hidden_layers": 2, "vocab_size": 256,
            "max_position_embeddings": 1024, "rms_norm_eps": 1e-6, "rope_theta": 10000.0
        })
        .to_string(),
    )
    .unwrap();
    let mut t = vec![("model.embed_tokens.weight".to_string(), vec![256, 256]), ("lm_head.weight".to_string(), vec![256, 256])];
    for i in 0..2 {
        t.extend(attn(i, 256, 128));
    }
    write_header_only(&d.join("model.safetensors"), &t);
    d
}

// covers: OPS-05, OPS-06 (owner decision 2026-12-20: k8v4 listed, never recommended)
#[test]
fn plan_cli_k8v4_experimental() {
    let d = dense_head64_fixture();
    let p = d.to_str().unwrap();
    let (code, out, err) = run(&["plan", p, "--vram-mib", "6144", "--ram-mib", "30720"]);
    assert_eq!(code, 0, "{out}\n{err}");
    assert!(out.lines().any(|l| l.contains("k8v4*") && l.contains(" yes ")), "k8v4 rows listed and fitting:\n{out}");
    assert!(out.contains("experimental KV mode") && out.contains("never recommended by auto-fit"), "{out}");
    let rec = out.lines().find(|l| l.starts_with("Recommended (auto-fit):")).expect("recommended line");
    assert!(!rec.contains("k8v4"), "{rec}");
    let (_, out, _) = run(&["plan", p, "--vram-mib", "6144", "--ram-mib", "30720", "--json"]);
    let v: serde_json::Value = serde_json::from_str(&out).unwrap();
    let rows = v["rows"].as_array().unwrap();
    assert!(rows.iter().all(|r| r["kv_experimental"] == (r["kv"] == "k8v4")), "{rows:?}");
    assert_ne!(v["recommended"]["kv"], "k8v4");
    // Only k8v4 requested: recommended, and said to be experimental.
    let (code, out, _) = run(&["plan", p, "--vram-mib", "6144", "--ram-mib", "30720", "--kv", "k8v4"]);
    assert_eq!(code, 0);
    let rec = out.lines().find(|l| l.starts_with("Recommended (auto-fit):")).expect("recommended line");
    assert!(rec.contains("KV k8v4") && rec.contains("experimental KV, requested with --kv"), "{rec}");
    let _ = std::fs::remove_dir_all(d);
}
