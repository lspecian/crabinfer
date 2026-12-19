//! HF-transformers golden logits for the Phase 12 MoE fixtures.
//!
//! The goldens are produced by `scripts/moe_golden.py` (pinned transformers,
//! CPU float32) from the fixture dirs that `dump_moe_fixtures` writes, and are
//! committed under `testing/golden/`. CI never runs Python.
//!
//! Protocol: `input_ids` = the fixture tokenizer's encoding of `prompt_text`
//! (`num_prompt` ids, no BOS) followed by 4 HF greedy continuation tokens
//! (teacher forced). `logits[i]` is HF's logits row at position `i`. Rust
//! consumers prefill the first `num_prompt` ids, then decode the remaining ids
//! ONE AT A TIME through the paged cache, comparing each step's row.
//!
//! Regenerate (after any writer change; `golden_fixture_hashes_match` fails
//! until you do):
//! ```text
//! CRABINFER_FIXTURE_OUT=/tmp/crabinfer-moe/moe_fixtures cargo test -p crabinfer-core \
//!   --no-default-features --features cpu-only,providers,test-fixtures \
//!   --lib testing::golden::dump_moe_fixtures -- --ignored
//! # then the uv command in the header of scripts/moe_golden.py, without --check
//! ```

use std::path::Path;

use candle_core::Result;
use serde::Deserialize;

use super::tiny_moe::{
    ds_v2_group_params, ds_v2_yarn_params, ds_v3_params, sha256_file, write_tiny_moe_with, TinyMoeParams,
};
use super::tiny_qwen_moe::{
    olmoe_params, qwen2_moe_params, qwen3_moe_gptq_params, qwen3_moe_params, qwen3_moe_skewed_params,
    write_dense_twin, write_tiny_qwen_moe, QwenMoeParams,
};

/// Rows whose HF top1-top2 margin is below this are excluded from bf16 top-1
/// asserts (bf16 noise can legitimately flip them). Tune from the 12-04/12-05
/// CUDA runs.
pub const BF16_MARGIN_BOUND: f32 = 0.25;

/// The fixed golden prompt (char-level tokenizer: 15 ids).
pub const GOLDEN_PROMPT: &str = "the capital is ";

#[derive(Debug, Clone, Deserialize)]
pub struct Golden {
    pub fixture: String,
    pub transformers_version: String,
    pub safetensors_sha256: String,
    pub prompt_text: String,
    pub num_prompt: usize,
    pub input_ids: Vec<u32>,
    /// One row per position of `input_ids`.
    pub logits: Vec<Vec<f32>>,
    /// top1 - top2 logit per row.
    pub margins: Vec<f32>,
}

/// Fixture variants that have a golden.
#[derive(Debug, Clone)]
pub enum GoldenFixture {
    DeepSeek(TinyMoeParams),
    Qwen(QwenMoeParams),
    /// Dense twin of a GPTQ Qwen variant.
    QwenTwin(QwenMoeParams),
}

impl GoldenFixture {
    /// Write the fixture `golden` was computed from into `dir`.
    pub fn write(&self, dir: &Path) -> Result<()> {
        match self {
            GoldenFixture::DeepSeek(p) => write_tiny_moe_with(dir, p).map(|_| ()),
            GoldenFixture::Qwen(p) => write_tiny_qwen_moe(dir, p).map(|_| ()),
            GoldenFixture::QwenTwin(p) => write_dense_twin(dir, p),
        }
    }
}

/// Every golden fixture, by name (= golden file stem = dump dir name).
pub fn golden_fixtures() -> Vec<(&'static str, GoldenFixture)> {
    vec![
        ("ds_v2_yarn", GoldenFixture::DeepSeek(ds_v2_yarn_params())),
        ("ds_v2_group", GoldenFixture::DeepSeek(ds_v2_group_params())),
        ("ds_v3", GoldenFixture::DeepSeek(ds_v3_params())),
        ("qwen2_moe", GoldenFixture::Qwen(qwen2_moe_params())),
        ("qwen3_moe", GoldenFixture::Qwen(qwen3_moe_params())),
        ("olmoe", GoldenFixture::Qwen(olmoe_params())),
        ("qwen3_moe_gptq_dense_twin", GoldenFixture::QwenTwin(qwen3_moe_gptq_params())),
        ("qwen3_moe_skewed", GoldenFixture::Qwen(qwen3_moe_skewed_params())),
    ]
}

/// Golden JSONs, embedded at compile time.
const GOLDENS: &[(&str, &str)] = &[
    ("ds_v2_yarn", include_str!("golden/ds_v2_yarn.json")),
    ("ds_v2_group", include_str!("golden/ds_v2_group.json")),
    ("ds_v3", include_str!("golden/ds_v3.json")),
    ("qwen2_moe", include_str!("golden/qwen2_moe.json")),
    ("qwen3_moe", include_str!("golden/qwen3_moe.json")),
    ("olmoe", include_str!("golden/olmoe.json")),
    ("qwen3_moe_gptq_dense_twin", include_str!("golden/qwen3_moe_gptq_dense_twin.json")),
    ("qwen3_moe_skewed", include_str!("golden/qwen3_moe_skewed.json")),
];

/// Load the committed golden `testing/golden/{name}.json`.
pub fn load_golden(name: &str) -> Golden {
    let (_, text) = GOLDENS
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("no golden named {name:?}"));
    let g: Golden = serde_json::from_str(text).unwrap_or_else(|e| panic!("golden {name}: {e}"));
    assert_eq!(g.fixture, name);
    assert_eq!(g.logits.len(), g.input_ids.len(), "golden {name}: one row per position");
    assert_eq!(g.margins.len(), g.logits.len(), "golden {name}: one margin per row");
    g
}

/// Panic unless `dir/model.safetensors` is the file the golden was made from.
pub fn check_fixture_hash(dir: &Path, g: &Golden) {
    let got = sha256_file(&dir.join("model.safetensors"))
        .unwrap_or_else(|e| panic!("{}: cannot hash model.safetensors: {e}", g.fixture));
    assert_eq!(
        got, g.safetensors_sha256,
        "fixture {} drifted from its golden: the writer changed. Regenerate goldens \
         (see testing/golden.rs module docs and scripts/moe_golden.py).",
        g.fixture
    );
}

/// Index of the largest value (first one on ties).
pub fn top1(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, |m, d| if d.is_nan() { f32::NAN } else { m.max(d) })
}

/// Assert `max |got - want| <= max_abs` (NaN fails).
pub fn assert_logits_close(got: &[f32], want: &[f32], max_abs: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    let d = max_abs_diff(got, want);
    assert!(d <= max_abs, "{ctx}: max_abs {d} > {max_abs} (top1 got {} want {})", top1(got), top1(want));
}

/// bf16 comparison: on ALL rows `max_abs / max|golden row| <= rel_max_abs`;
/// top-1 must match on rows whose golden margin is >= `BF16_MARGIN_BOUND`.
/// Low-margin rows are printed, not asserted.
pub fn assert_bf16_agreement(got_rows: &[Vec<f32>], g: &Golden, rel_max_abs: f32, ctx: &str) {
    assert_eq!(got_rows.len(), g.logits.len(), "{ctx}: row count mismatch vs golden {}", g.fixture);
    for (i, (got, want)) in got_rows.iter().zip(&g.logits).enumerate() {
        assert_eq!(got.len(), want.len(), "{ctx}: row {i} length");
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let rel = max_abs_diff(got, want) / scale;
        assert!(rel <= rel_max_abs, "{ctx}: row {i} rel max_abs {rel} > {rel_max_abs}");
        if g.margins[i] >= BF16_MARGIN_BOUND {
            assert_eq!(top1(got), top1(want), "{ctx}: row {i} top-1 (margin {})", g.margins[i]);
        } else {
            eprintln!(
                "{ctx}: row {i} margin {} < {BF16_MARGIN_BOUND}: top-1 not asserted (got {}, want {})",
                g.margins[i],
                top1(got),
                top1(want)
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Write every variant into `$CRABINFER_FIXTURE_OUT/{name}/` for
    /// `scripts/moe_golden.py`. The GPTQ checkpoint itself (`qwen3_moe_gptq`)
    /// is written too; only its dense twin has a golden.
    #[test]
    #[ignore]
    fn dump_moe_fixtures() {
        let out = std::env::var("CRABINFER_FIXTURE_OUT").expect("set CRABINFER_FIXTURE_OUT");
        let out = Path::new(&out);
        for (name, f) in golden_fixtures() {
            let d = out.join(name);
            let _ = std::fs::remove_dir_all(&d);
            f.write(&d).unwrap();
            println!("wrote {}", d.display());
        }
        let d = out.join("qwen3_moe_gptq");
        let _ = std::fs::remove_dir_all(&d);
        write_tiny_qwen_moe(&d, &qwen3_moe_gptq_params()).unwrap();
        println!("wrote {}", d.display());
    }

    #[test]
    fn golden_fixture_hashes_match() {
        for (name, f) in golden_fixtures() {
            let g = load_golden(name);
            let d = tempfile::tempdir().unwrap();
            f.write(d.path()).unwrap();
            check_fixture_hash(d.path(), &g);
        }
    }

    #[test]
    fn goldens_are_well_formed() {
        let tok_dir = tempfile::tempdir().unwrap();
        super::super::tiny_moe::write_tiny_moe(tok_dir.path()).unwrap();
        let tok = tokenizers::Tokenizer::from_file(tok_dir.path().join("tokenizer.json")).unwrap();
        let prompt_ids = tok.encode(GOLDEN_PROMPT, false).unwrap().get_ids().to_vec();
        assert_eq!(prompt_ids.len(), 15);
        for (name, _) in golden_fixtures() {
            let g = load_golden(name);
            assert_eq!(g.prompt_text, GOLDEN_PROMPT, "{name}");
            assert_eq!(g.num_prompt, prompt_ids.len(), "{name}");
            assert_eq!(&g.input_ids[..g.num_prompt], &prompt_ids[..], "{name}");
            assert_eq!(g.input_ids.len(), g.num_prompt + 4, "{name}");
            assert!(!g.transformers_version.is_empty());
            for (i, row) in g.logits.iter().enumerate() {
                assert_eq!(row.len(), super::super::tiny_moe::VOCAB, "{name} row {i}");
                assert!(row.iter().all(|v| v.is_finite()), "{name} row {i}");
                let mut s = row.clone();
                s.sort_by(|a, b| b.partial_cmp(a).unwrap());
                assert!((s[0] - s[1] - g.margins[i]).abs() < 1e-3, "{name} row {i} margin");
                // Teacher forcing: each continuation id is the greedy argmax of the previous row.
                if i + 1 >= g.num_prompt && i + 1 < g.input_ids.len() {
                    assert_eq!(top1(row) as u32, g.input_ids[i + 1], "{name} row {i}");
                }
            }
        }
    }

    #[test]
    fn helpers_behave() {
        assert_eq!(top1(&[0.0, 2.0, 2.0, 1.0]), 1);
        assert_logits_close(&[1.0, 2.0], &[1.05, 2.0], 0.1, "close");
        let r = std::panic::catch_unwind(|| assert_logits_close(&[f32::NAN], &[0.0], 1.0, "nan"));
        assert!(r.is_err());
        let g = Golden {
            fixture: "x".into(),
            transformers_version: "t".into(),
            safetensors_sha256: String::new(),
            prompt_text: String::new(),
            num_prompt: 1,
            input_ids: vec![0, 1],
            logits: vec![vec![1.0, 0.9], vec![0.0, 3.0]],
            margins: vec![0.1, 3.0],
        };
        // Row 0 is low-margin: its top-1 flip is tolerated; row 1 must match.
        assert_bf16_agreement(&[vec![0.9, 1.0], vec![0.0, 3.0]], &g, 0.2, "ok");
        let r = std::panic::catch_unwind(|| assert_bf16_agreement(&[vec![1.0, 0.9], vec![3.0, 0.0]], &g, 10.0, "flip"));
        assert!(r.is_err());
    }
}
