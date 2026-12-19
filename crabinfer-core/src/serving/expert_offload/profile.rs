//! Persisted expert usage profile (OFFL-05, Pitfall 14).
//!
//! Decayed per-(MoE layer, expert) routing counts. Decode assignments count
//! 1.0, prefill assignments [`PREFILL_WEIGHT`]; every decode step multiplies
//! all counts by `decay` first. The global ranking orders the VRAM cache fill
//! (and the arena pin order), so a restarted server starts with the hot
//! experts resident.
//!
//! The file is a hint only: it is fingerprinted by the model (config.json,
//! quantize_config.json, safetensors headers and file sizes), written
//! atomically (tmp + fsync + rename + dir fsync), and a mismatched or corrupt
//! file is rejected with a log line and ignored.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::arena::ArenaLayout;

/// On-disk format version (also hashed into the fingerprint).
pub const PROFILE_FORMAT: u32 = 1;
/// Per decode step decay of every count.
pub const DEFAULT_DECAY: f32 = 0.999;
/// Weight of one prefill assignment (decode = 1.0).
pub const PREFILL_WEIGHT: f32 = 0.1;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertProfile {
    pub format: u32,
    /// `"sha256:<hex>"` from [`fingerprint`].
    pub fingerprint: String,
    pub model_id: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub decay: f32,
    pub decode_tokens_seen: u64,
    /// `[num_layers][num_experts]` decayed counts.
    pub counts: Vec<Vec<f32>>,
}

/// Why a profile file was not used.
#[derive(Debug, Clone, PartialEq)]
pub enum ProfileError {
    Missing,
    Mismatch { found: String, expected: String },
    Corrupt(String),
}

impl std::fmt::Display for ProfileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ProfileError::Missing => write!(f, "no profile file"),
            ProfileError::Mismatch { found, expected } => {
                write!(f, "fingerprint mismatch (file {found}, model {expected})")
            }
            ProfileError::Corrupt(m) => write!(f, "corrupt profile: {m}"),
        }
    }
}

impl ExpertProfile {
    pub fn new(fingerprint: String, model_id: String, num_layers: usize, num_experts: usize, top_k: usize) -> Self {
        Self {
            format: PROFILE_FORMAT,
            fingerprint,
            model_id,
            num_layers,
            num_experts,
            top_k,
            decay: DEFAULT_DECAY,
            decode_tokens_seen: 0,
            counts: vec![vec![0.0; num_experts]; num_layers],
        }
    }

    /// Add `weight` per routed assignment in `ids` of `moe_layer` (out-of-range
    /// layers and ids are ignored).
    pub fn observe(&mut self, moe_layer: usize, ids: &[u32], weight: f32) {
        let Some(row) = self.counts.get_mut(moe_layer) else { return };
        for &e in ids {
            if let Some(c) = row.get_mut(e as usize) {
                *c += weight;
            }
        }
    }

    /// One decode step: multiply every count by `decay`.
    pub fn decay_step(&mut self) {
        let d = self.decay;
        self.decay_by(d);
    }

    /// Multiply every count by `factor`.
    pub fn decay_by(&mut self, factor: f32) {
        for row in &mut self.counts {
            for c in row {
                *c *= factor;
            }
        }
    }

    /// Global ranking: count descending, ties by (layer, expert) ascending.
    pub fn ranking(&self) -> Vec<(usize, u32)> {
        let mut v: Vec<(usize, u32, f32)> = self
            .counts
            .iter()
            .enumerate()
            .flat_map(|(l, row)| row.iter().enumerate().map(move |(e, &c)| (l, e as u32, c)))
            .collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
        v.into_iter().map(|(l, e, _)| (l, e)).collect()
    }

    /// Experts of one layer, hottest first (ties by id); all E ids.
    pub fn layer_order(&self, moe_layer: usize) -> Vec<u32> {
        let Some(row) = self.counts.get(moe_layer) else {
            return (0..self.num_experts as u32).collect();
        };
        let mut v: Vec<(u32, f32)> = row.iter().enumerate().map(|(e, &c)| (e as u32, c)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        v.into_iter().map(|(e, _)| e).collect()
    }

    /// Arena chunks ranked by the summed counts of their experts (descending,
    /// ties by chunk id), so the hottest experts get pinned first.
    pub fn chunk_order(&self, layout: &ArenaLayout) -> Vec<usize> {
        let n = layout.num_chunks();
        let mut score = vec![0f64; n];
        for (l, row) in self.counts.iter().enumerate().take(layout.num_layers) {
            for (e, &c) in row.iter().enumerate().take(layout.num_experts) {
                let ch = layout.chunk_of(l, e);
                if ch < n {
                    score[ch] += c as f64;
                }
            }
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        order
    }

    /// True when the profile has the given shape.
    pub fn matches_shape(&self, num_layers: usize, num_experts: usize) -> bool {
        self.num_layers == num_layers
            && self.num_experts == num_experts
            && self.counts.len() == num_layers
            && self.counts.iter().all(|r| r.len() == num_experts)
    }

    /// Write atomically: `path.tmp`, fsync, rename over `path`, fsync the dir.
    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
        std::fs::create_dir_all(dir)?;
        let tmp = tmp_path(path);
        let json = serde_json::to_vec(self).map_err(std::io::Error::other)?;
        {
            let mut f = std::fs::File::create(&tmp)?;
            f.write_all(&json)?;
            f.sync_all()?;
        }
        std::fs::rename(&tmp, path)?;
        if let Ok(d) = std::fs::File::open(dir) {
            let _ = d.sync_all();
        }
        Ok(())
    }

    /// Load `path` and check its fingerprint against `expected_fp`.
    pub fn load(path: &Path, expected_fp: &str) -> Result<Self, ProfileError> {
        let bytes = match std::fs::read(path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(ProfileError::Missing),
            Err(e) => return Err(ProfileError::Corrupt(format!("{}: {e}", path.display()))),
        };
        let p: ExpertProfile =
            serde_json::from_slice(&bytes).map_err(|e| ProfileError::Corrupt(format!("{}: {e}", path.display())))?;
        if p.format != PROFILE_FORMAT {
            return Err(ProfileError::Corrupt(format!("format {} (expected {PROFILE_FORMAT})", p.format)));
        }
        if p.fingerprint != expected_fp {
            return Err(ProfileError::Mismatch { found: p.fingerprint, expected: expected_fp.to_string() });
        }
        if !p.matches_shape(p.num_layers, p.num_experts) {
            return Err(ProfileError::Corrupt("counts do not match num_layers x num_experts".into()));
        }
        if p.counts.iter().flatten().any(|c| !c.is_finite() || *c < 0.0) {
            return Err(ProfileError::Corrupt("non-finite or negative count".into()));
        }
        Ok(p)
    }
}

/// Fill ranking for the cache: the profile's experts with a positive count
/// (hottest first), then the remaining pairs in the default round-robin id
/// order. Without a profile: the default order.
pub fn fill_ranking(profile: Option<&ExpertProfile>, num_layers: usize, num_experts: usize) -> Vec<(usize, u32)> {
    let default = super::budget::default_ranking(num_layers, num_experts);
    let Some(p) = profile.filter(|p| p.matches_shape(num_layers, num_experts)) else {
        return default;
    };
    let mut seen = std::collections::HashSet::new();
    let mut out: Vec<(usize, u32)> = p
        .ranking()
        .into_iter()
        .filter(|&(l, e)| p.counts[l][e as usize] > 0.0)
        .inspect(|&x| {
            seen.insert(x);
        })
        .collect();
    out.extend(default.into_iter().filter(|x| !seen.contains(x)));
    out
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_owned();
    s.push(".tmp");
    PathBuf::from(s)
}

/// `$HOME/.cache/crabinfer/expert-profiles/<first 16 hex of the fingerprint>.json`.
pub fn default_profile_path(fp: &str) -> PathBuf {
    let hex = fp.strip_prefix("sha256:").unwrap_or(fp);
    let short: String = hex.chars().take(16).collect();
    let home = std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    home.join(".cache/crabinfer/expert-profiles").join(format!("{short}.json"))
}

/// Model fingerprint: sha256 over the format version, config.json,
/// quantize_config.json (if present) and, for each `*.safetensors` (sorted),
/// its name, file size, 8-byte header length and header JSON. Never reads
/// tensor data; mtimes are not included.
pub fn fingerprint(model_dir: &Path) -> std::io::Result<String> {
    let mut read = 0u64;
    fingerprint_counting(model_dir, &mut read)
}

/// [`fingerprint`] that also reports the bytes it read.
pub fn fingerprint_counting(model_dir: &Path, bytes_read: &mut u64) -> std::io::Result<String> {
    let mut h = Sha256::new();
    h.update(b"crabinfer-expert-profile");
    h.update(PROFILE_FORMAT.to_le_bytes());
    let cfg = std::fs::read(model_dir.join("config.json"))?;
    *bytes_read += cfg.len() as u64;
    h.update(b"config.json");
    h.update((cfg.len() as u64).to_le_bytes());
    h.update(&cfg);
    match std::fs::read(model_dir.join("quantize_config.json")) {
        Ok(q) => {
            *bytes_read += q.len() as u64;
            h.update(b"quantize_config.json");
            h.update((q.len() as u64).to_le_bytes());
            h.update(&q);
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => h.update(b"no-quantize-config"),
        Err(e) => return Err(e),
    }
    let mut files: Vec<PathBuf> = std::fs::read_dir(model_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|x| x.to_str()) == Some("safetensors"))
        .collect();
    files.sort();
    for p in files {
        let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        let mut f = std::fs::File::open(&p)?;
        let size = f.metadata()?.len();
        let mut len8 = [0u8; 8];
        f.read_exact(&mut len8)?;
        let hlen = u64::from_le_bytes(len8);
        if hlen > size.saturating_sub(8) || hlen > (100 << 20) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("{}: bad safetensors header length {hlen}", p.display()),
            ));
        }
        let mut header = vec![0u8; hlen as usize];
        f.read_exact(&mut header)?;
        *bytes_read += 8 + hlen;
        h.update(name.as_bytes());
        h.update(size.to_le_bytes());
        h.update(len8);
        h.update(&header);
    }
    let digest = h.finalize();
    let hex: String = digest.iter().map(|b| format!("{b:02x}")).collect();
    Ok(format!("sha256:{hex}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::expert_offload::ExpertShape;

    fn prof(l: usize, e: usize) -> ExpertProfile {
        ExpertProfile::new("sha256:ab".into(), "m".into(), l, e, 2)
    }

    #[test]
    fn observe_decay() {
        let mut p = prof(2, 8);
        p.observe(0, &[3, 3, 5], 1.0);
        p.decay_by(0.5);
        assert_eq!(p.counts[0][3], 1.0);
        assert_eq!(p.counts[0][5], 0.5);
        p.observe(1, &[2, 4], PREFILL_WEIGHT);
        assert!((p.counts[1][2] - 0.1).abs() < 1e-7 && (p.counts[1][4] - 0.1).abs() < 1e-7);
        // Out of range is ignored.
        p.observe(9, &[1], 1.0);
        p.observe(0, &[99], 1.0);
        let before = p.counts[0][3];
        p.decay_step();
        assert!((p.counts[0][3] - before * DEFAULT_DECAY).abs() < 1e-7);
    }

    #[test]
    fn ranking() {
        let mut p = prof(2, 4);
        p.observe(1, &[3, 3], 1.0);
        p.observe(0, &[1, 1], 1.0); // tie with (1,3): layer 0 first
        p.observe(0, &[2], 1.0);
        let r = p.ranking();
        assert_eq!(&r[..3], &[(0, 1), (1, 3), (0, 2)]);
        // Zero counts follow in (layer, expert) order; all pairs present.
        assert_eq!(&r[3..], &[(0, 0), (0, 3), (1, 0), (1, 1), (1, 2)]);
        assert_eq!(p.ranking(), r, "stable");
        assert_eq!(p.layer_order(0), vec![1, 2, 0, 3]);
        // fill_ranking: positive counts first, then the round-robin default.
        let f = fill_ranking(Some(&p), 2, 4);
        assert_eq!(&f[..3], &[(0, 1), (1, 3), (0, 2)]);
        assert_eq!(&f[3..6], &[(0, 0), (1, 0), (1, 1)]);
        assert_eq!(f.len(), 8);
        assert_eq!(fill_ranking(None, 2, 4), crate::serving::expert_offload::budget::default_ranking(2, 4));
        // Wrong shape: ignored.
        assert_eq!(fill_ranking(Some(&p), 3, 4).len(), 12);
    }

    fn write_st(path: &Path, header: &str, data_len: u64) {
        let mut f = std::fs::File::create(path).unwrap();
        f.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        f.write_all(header.as_bytes()).unwrap();
        f.set_len(8 + header.len() as u64 + data_len).unwrap();
    }

    fn model_dir() -> tempfile::TempDir {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("config.json"), r#"{"model_type":"qwen3_moe","num_experts":16}"#).unwrap();
        std::fs::write(d.path().join("quantize_config.json"), r#"{"bits":4,"sym":true}"#).unwrap();
        write_st(&d.path().join("model.safetensors"), r#"{"a":{"dtype":"F16","shape":[4],"data_offsets":[0,8]}}"#, 8);
        d
    }

    #[test]
    fn fingerprint_stable() {
        let d = model_dir();
        let a = fingerprint(d.path()).unwrap();
        assert!(a.starts_with("sha256:") && a.len() == 7 + 64, "{a}");
        assert_eq!(fingerprint(d.path()).unwrap(), a);
        // mtime alone does not change it.
        let cfg = d.path().join("config.json");
        let f = std::fs::File::options().write(true).open(&cfg).unwrap();
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(3600)).unwrap();
        drop(f);
        assert_eq!(fingerprint(d.path()).unwrap(), a);
        // One byte of config.json changes it.
        let mut t = std::fs::read(&cfg).unwrap();
        *t.last_mut().unwrap() = b' ';
        t.push(b'}');
        std::fs::write(&cfg, &t).unwrap();
        let b = fingerprint(d.path()).unwrap();
        assert_ne!(a, b);
        // quantize_config.json and the safetensors size are covered too.
        std::fs::write(d.path().join("quantize_config.json"), r#"{"bits":4,"sym":false}"#).unwrap();
        let c = fingerprint(d.path()).unwrap();
        assert_ne!(b, c);
        let st = d.path().join("model.safetensors");
        std::fs::File::options().write(true).open(&st).unwrap().set_len(1000).unwrap();
        assert_ne!(fingerprint(d.path()).unwrap(), c);
    }

    #[test]
    fn fingerprint_cheap() {
        let d = model_dir();
        // A 64 MiB (sparse) shard: only its header may be read.
        let header = r#"{"big":{"dtype":"U8","shape":[67108864],"data_offsets":[0,67108864]}}"#;
        write_st(&d.path().join("model-00002.safetensors"), header, 64 << 20);
        let mut read = 0u64;
        let t0 = std::time::Instant::now();
        fingerprint_counting(d.path(), &mut read).unwrap();
        let el = t0.elapsed();
        assert!(read < 4096, "read {read} bytes; tensor data must not be read");
        assert!(el < std::time::Duration::from_millis(50), "{el:?}");
    }

    #[test]
    fn save_load_roundtrip() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("sub/dir/p.json");
        let mut p = prof(3, 16);
        p.observe(2, &[15, 14, 15], 1.0);
        p.decode_tokens_seen = 7;
        p.save_atomic(&path).unwrap();
        assert!(!tmp_path(&path).exists(), "tmp renamed away");
        let q = ExpertProfile::load(&path, "sha256:ab").unwrap();
        assert_eq!(q, p);
        // A crash before the rename leaves the old file intact.
        let mut newer = p.clone();
        newer.observe(0, &[1], 5.0);
        std::fs::write(tmp_path(&path), b"{\"partial").unwrap();
        assert_eq!(ExpertProfile::load(&path, "sha256:ab").unwrap(), p);
        // The next save replaces the stale tmp.
        newer.save_atomic(&path).unwrap();
        assert_eq!(ExpertProfile::load(&path, "sha256:ab").unwrap(), newer);
    }

    #[test]
    fn load_mismatch() {
        let d = tempfile::tempdir().unwrap();
        let path = d.path().join("p.json");
        assert_eq!(ExpertProfile::load(&path, "sha256:ab"), Err(ProfileError::Missing));
        prof(1, 4).save_atomic(&path).unwrap();
        match ExpertProfile::load(&path, "sha256:cd") {
            Err(ProfileError::Mismatch { found, expected }) => {
                assert_eq!((found.as_str(), expected.as_str()), ("sha256:ab", "sha256:cd"));
            }
            other => panic!("{other:?}"),
        }
        std::fs::write(&path, b"{not json").unwrap();
        assert!(matches!(ExpertProfile::load(&path, "sha256:ab"), Err(ProfileError::Corrupt(_))));
        let mut bad = prof(2, 4);
        bad.counts[1].pop();
        bad.save_atomic(&path).unwrap();
        assert!(matches!(ExpertProfile::load(&path, "sha256:ab"), Err(ProfileError::Corrupt(_))));
    }

    #[test]
    fn pin_order_from_profile() {
        let shape = ExpertShape { hidden: 64, inter: 64 };
        // 2 layers x 8 experts, 4 experts per chunk: chunks 0..4 (layer 0: 0,1; layer 1: 2,3).
        let layout = ArenaLayout::new(2, 8, shape, 4 * shape.expert_bytes());
        assert_eq!(layout.num_chunks(), 4);
        let mut p = prof(2, 8);
        p.observe(1, &[1, 2, 3], 1.0); // chunk 2 (layer 1, experts 0..4)
        p.observe(0, &[5], 1.0); // chunk 1
        let order = p.chunk_order(&layout);
        assert_eq!(layout.chunk_of(1, 1), 2);
        assert_eq!(order, vec![2, 1, 0, 3]);
        // A one-chunk pin budget pins chunk 2 (the arena pins in this order).
        let budget_chunks = 1;
        assert_eq!(&order[..budget_chunks], &[2]);
    }

    #[test]
    fn default_path() {
        let fp = format!("sha256:{}", "0123456789abcdef".repeat(4));
        let home = std::env::var_os("HOME").map(PathBuf::from).unwrap();
        assert_eq!(
            default_profile_path(&fp),
            home.join(".cache/crabinfer/expert-profiles/0123456789abcdef.json")
        );
    }
}
