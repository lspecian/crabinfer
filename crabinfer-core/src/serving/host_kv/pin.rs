//! Auto-pinned shared system prefixes (HKV-04).
//!
//! The registry is bookkeeping only. The scheduler owns every side effect: host
//! pins (`HostKvTier::pin`/`unpin`), GPU soft refs (`KVCacheManager::touch`/
//! `free_blocks`) and stats.
//!
//! - A request with a system-prefix hint nominates the chain prefix of `k` full
//!   blocks, keyed by the chain hash of block `k - 1`. That hash already encodes the
//!   cache salt, the KV tag and the whole prefix, so a key identifies one tenant's
//!   exact prefix.
//! - [`PinRegistry::observe`] counts sightings. Only a prefix seen
//!   `min_sightings` times (default 2) is pinned, so one-off prompts never are.
//! - At most `max_entries` pins, replaced LRU. The candidate table is bounded
//!   ([`MAX_CANDIDATES`]) and also replaced LRU.

use std::collections::HashMap;

use super::PinConfig;
use crate::serving::block::{BlockHash, BlockId};

/// Bound on remembered (not yet pinned) candidate prefixes.
pub const MAX_CANDIDATES: usize = 64;

/// What the scheduler should do after a sighting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PinDecision {
    /// Pinning disabled.
    Ignore,
    /// Counted. Either not seen often enough yet, or already pinned (refresh only).
    Observed { seen: u32 },
    /// Seen `min_sightings` times and not pinned yet: pin it now.
    Pin,
}

/// One pinned prefix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinEntry {
    /// Chain hash of the last pinned block.
    pub key: BlockHash,
    /// The chain hashes of the pinned blocks, in chain order (`hashes.last() == key`).
    pub hashes: Vec<BlockHash>,
    /// GPU blocks the registry holds one soft ref on (a chain-order prefix of the pin).
    pub gpu_blocks: Vec<BlockId>,
    /// At least one block is pinned in the host tier.
    pub host_pinned: bool,
    /// How many leading `hashes` this entry pinned in the host tier.
    pub host_pinned_blocks: usize,
    /// Tokens covered (`hashes.len() * block_size`).
    pub tokens: usize,
    pub seen: u32,
    /// LRU tick (larger = more recently used).
    pub tick: u64,
}

impl PinEntry {
    /// The hashes this entry pinned in the host tier.
    pub fn host_hashes(&self) -> &[BlockHash] {
        &self.hashes[..self.host_pinned_blocks.min(self.hashes.len())]
    }
}

/// Reuse-confirmed pin registry (one per scheduler, only with a host tier).
#[derive(Debug)]
pub struct PinRegistry {
    cfg: PinConfig,
    /// key -> (sightings, LRU tick).
    candidates: HashMap<BlockHash, (u32, u64)>,
    pinned: Vec<PinEntry>,
    tick: u64,
}

impl PinRegistry {
    pub fn new(cfg: PinConfig) -> Self {
        Self { cfg, candidates: HashMap::new(), pinned: Vec::new(), tick: 0 }
    }

    pub fn config(&self) -> &PinConfig {
        &self.cfg
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Full blocks to pin for a hint of `hint_tokens`:
    /// `min(hint, max_tokens) / block_size`, capped at `max_admissible_blocks`.
    /// 0 when disabled.
    pub fn blocks_for_hint(&self, hint_tokens: usize, max_admissible_blocks: usize, block_size: usize) -> usize {
        if !self.cfg.enabled || block_size == 0 || self.cfg.max_entries == 0 {
            return 0;
        }
        (hint_tokens.min(self.cfg.max_tokens) / block_size).min(max_admissible_blocks)
    }

    /// One sighting of `key` (all its blocks registered on the GPU).
    pub fn observe(&mut self, key: BlockHash) -> PinDecision {
        if !self.cfg.enabled || self.cfg.max_entries == 0 {
            return PinDecision::Ignore;
        }
        let t = self.next_tick();
        if let Some(e) = self.pinned.iter_mut().find(|e| e.key == key) {
            e.seen = e.seen.saturating_add(1);
            e.tick = t;
            return PinDecision::Observed { seen: e.seen };
        }
        if !self.candidates.contains_key(&key) && self.candidates.len() >= MAX_CANDIDATES {
            if let Some(&old) = self.candidates.iter().min_by_key(|(_, &(_, tk))| tk).map(|(k, _)| k) {
                self.candidates.remove(&old);
            }
        }
        let c = self.candidates.entry(key).or_insert((0, t));
        c.0 = c.0.saturating_add(1);
        c.1 = t;
        let seen = c.0;
        if seen >= self.cfg.min_sightings.max(1) {
            PinDecision::Pin
        } else {
            PinDecision::Observed { seen }
        }
    }

    pub fn is_pinned(&self, key: BlockHash) -> bool {
        self.pinned.iter().any(|e| e.key == key)
    }

    pub fn entry(&self, key: BlockHash) -> Option<&PinEntry> {
        self.pinned.iter().find(|e| e.key == key)
    }

    pub fn entry_mut(&mut self, key: BlockHash) -> Option<&mut PinEntry> {
        self.pinned.iter_mut().find(|e| e.key == key)
    }

    pub fn entries(&self) -> &[PinEntry] {
        &self.pinned
    }

    pub fn len(&self) -> usize {
        self.pinned.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pinned.is_empty()
    }

    pub fn num_candidates(&self) -> usize {
        self.candidates.len()
    }

    /// Evict the LRU entry if the registry is full (room for one more).
    /// The caller drops the evicted entry's GPU refs and host pins.
    pub fn make_room(&mut self) -> Option<PinEntry> {
        if self.pinned.len() < self.cfg.max_entries.max(1) {
            return None;
        }
        let i = self.pinned.iter().enumerate().min_by_key(|(_, e)| e.tick).map(|(i, _)| i)?;
        Some(self.pinned.remove(i))
    }

    /// Record a new pin (replacing an entry with the same key). Returns the LRU
    /// entry evicted when over `max_entries`.
    pub fn admit(&mut self, mut entry: PinEntry) -> Option<PinEntry> {
        self.candidates.remove(&entry.key);
        self.pinned.retain(|e| e.key != entry.key);
        let evicted = self.make_room();
        entry.tick = self.next_tick();
        self.pinned.push(entry);
        evicted
    }

    /// Remove an entry (the caller drops its refs and pins).
    pub fn remove(&mut self, key: BlockHash) -> Option<PinEntry> {
        let i = self.pinned.iter().position(|e| e.key == key)?;
        Some(self.pinned.remove(i))
    }

    /// Remove every entry and candidate (the caller drops refs and pins).
    pub fn clear(&mut self) -> Vec<PinEntry> {
        self.candidates.clear();
        std::mem::take(&mut self.pinned)
    }

    /// GPU soft refs currently held across all entries.
    pub fn gpu_soft_blocks(&self) -> usize {
        self.pinned.iter().map(|e| e.gpu_blocks.len()).sum()
    }

    /// Drop every GPU soft ref (entries and host pins stay). Returns the block ids
    /// whose ref the caller must drop (`free_blocks`).
    pub fn release_gpu_soft_pins(&mut self) -> Vec<BlockId> {
        self.pinned.iter_mut().flat_map(|e| std::mem::take(&mut e.gpu_blocks)).collect()
    }

    /// Whether some other entry than `except` pinned `hash` in the host tier
    /// (prefixes may share leading blocks; the tier's pin flag is not refcounted).
    pub fn host_pinned_elsewhere(&self, hash: BlockHash, except: Option<BlockHash>) -> bool {
        self.pinned.iter().any(|e| Some(e.key) != except && e.host_hashes().contains(&hash))
    }

    /// Tokens covered by all entries (the `pinned_tokens` gauge).
    pub fn pinned_tokens(&self) -> usize {
        self.pinned.iter().map(|e| e.tokens).sum()
    }

    /// Mark `key` most recently used.
    pub fn touch(&mut self, key: BlockHash) {
        let t = self.next_tick();
        if let Some(e) = self.pinned.iter_mut().find(|e| e.key == key) {
            e.tick = t;
        } else if let Some(c) = self.candidates.get_mut(&key) {
            c.1 = t;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(x: u64) -> BlockHash {
        BlockHash(x)
    }

    fn entry(key: u64, gpu: Vec<BlockId>) -> PinEntry {
        PinEntry {
            key: h(key),
            hashes: vec![h(key)],
            gpu_blocks: gpu,
            host_pinned: true,
            host_pinned_blocks: 1,
            tokens: 16,
            seen: 2,
            tick: 0,
        }
    }

    #[test]
    fn blocks_for_hint() {
        let r = PinRegistry::new(PinConfig::default());
        assert_eq!(r.blocks_for_hint(100, 1000, 16), 6);
        assert_eq!(r.blocks_for_hint(100, 4, 16), 4);
        assert_eq!(r.blocks_for_hint(10, 1000, 16), 0);
        let r = PinRegistry::new(PinConfig { max_tokens: 32, ..PinConfig::default() });
        assert_eq!(r.blocks_for_hint(100, 1000, 16), 2);
        let r = PinRegistry::new(PinConfig { enabled: false, ..PinConfig::default() });
        assert_eq!(r.blocks_for_hint(100, 1000, 16), 0);
    }

    #[test]
    fn observe_twice() {
        let mut r = PinRegistry::new(PinConfig::default());
        assert_eq!(r.observe(h(7)), PinDecision::Observed { seen: 1 });
        assert_eq!(r.observe(h(7)), PinDecision::Pin);
        assert!(!r.is_pinned(h(7)));
        assert!(r.admit(entry(7, vec![])).is_none());
        assert!(r.is_pinned(h(7)));
        assert_eq!(r.num_candidates(), 0, "admit consumes the candidate");
        assert!(matches!(r.observe(h(7)), PinDecision::Observed { .. }), "no double pin");
        assert!(r.is_pinned(h(7)));
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn min_sightings_1() {
        let mut r = PinRegistry::new(PinConfig { min_sightings: 1, ..PinConfig::default() });
        assert_eq!(r.observe(h(1)), PinDecision::Pin);
    }

    #[test]
    fn disabled() {
        let mut r = PinRegistry::new(PinConfig { enabled: false, ..PinConfig::default() });
        for _ in 0..5 {
            assert_eq!(r.observe(h(1)), PinDecision::Ignore);
        }
        assert_eq!(r.num_candidates(), 0);
    }

    #[test]
    fn max_entries_lru() {
        let mut r = PinRegistry::new(PinConfig { max_entries: 2, ..PinConfig::default() });
        assert!(r.admit(entry(1, vec![])).is_none());
        assert!(r.admit(entry(2, vec![])).is_none());
        r.touch(h(1));
        let ev = r.admit(entry(3, vec![])).expect("evicts one");
        assert_eq!(ev.key, h(2));
        assert!(r.is_pinned(h(1)) && r.is_pinned(h(3)) && !r.is_pinned(h(2)));
        assert_eq!(r.len(), 2);
    }

    #[test]
    fn release_soft() {
        let mut r = PinRegistry::new(PinConfig::default());
        r.admit(entry(1, vec![1, 2, 3]));
        r.admit(entry(2, vec![7, 8]));
        assert_eq!(r.gpu_soft_blocks(), 5);
        let mut ids = r.release_gpu_soft_pins();
        ids.sort_unstable();
        assert_eq!(ids, vec![1, 2, 3, 7, 8]);
        assert_eq!(r.gpu_soft_blocks(), 0);
        assert_eq!(r.len(), 2, "entries (host pins) stay");
        assert!(r.entries().iter().all(|e| e.host_pinned));
        assert!(r.release_gpu_soft_pins().is_empty());
    }

    #[test]
    fn candidates_bounded() {
        let mut r = PinRegistry::new(PinConfig::default());
        for i in 0..1000u64 {
            r.observe(h(i));
        }
        assert!(r.num_candidates() <= MAX_CANDIDATES);
        // The most recent survive; the oldest were dropped.
        assert_eq!(r.observe(h(999)), PinDecision::Pin);
        assert_eq!(r.observe(h(0)), PinDecision::Observed { seen: 1 });
        assert!(r.num_candidates() <= MAX_CANDIDATES);
    }

    #[test]
    fn pinned_tokens_and_shared_hashes() {
        let mut r = PinRegistry::new(PinConfig::default());
        let mut a = entry(1, vec![]);
        a.hashes = vec![h(10), h(1)];
        a.host_pinned_blocks = 2;
        a.tokens = 32;
        let mut b = entry(2, vec![]);
        b.hashes = vec![h(10), h(11), h(2)];
        b.host_pinned_blocks = 1;
        b.tokens = 48;
        r.admit(a);
        r.admit(b);
        assert_eq!(r.pinned_tokens(), 80);
        assert!(r.host_pinned_elsewhere(h(10), Some(h(1))));
        assert!(!r.host_pinned_elsewhere(h(1), Some(h(1))));
        assert!(!r.host_pinned_elsewhere(h(11), None), "b pinned only its first block");
        assert_eq!(r.clear().len(), 2);
        assert_eq!(r.pinned_tokens(), 0);
    }
}
