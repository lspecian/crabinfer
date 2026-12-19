//! Host KV tier (HKV-01/02/05): a bounded, hash-addressed second home in host RAM for
//! evicted GPU prefix blocks.
//!
//! - One host slot holds one whole GPU block: every KV layer (including MTP layers)
//!   and every plane (k, v and, for int8/k8v4, the scale planes). See [`copier::SlotLayout`].
//! - Slots live in chunks reserved through the shared
//!   [`HostRamAccountant`](crate::serving::host_ram::HostRamAccountant) before
//!   allocation (pinned on CUDA, heap on CPU). See [`chunk`].
//! - Isolation (HKV-02) holds by construction: one tier per engine, built for one
//!   [`TierNamespace`], and every entry is verified on lookup against its `salt_id`,
//!   parent hash and token ids.
//! - Copies go through [`copier::KvBlockCopier`] (16-03 implements CPU and CUDA).

pub mod chunk;
pub mod copier;
pub mod cpu_copier;
#[cfg(feature = "cuda")]
pub mod cuda_copier;
pub mod pin;
pub mod stats;

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use candle_core::{DType, Device};
use sha2::{Digest, Sha256};

use crate::serving::block::{BlockHash, BlockId};
use crate::serving::host_ram::HostRamAccountant;
use crate::serving::quantization::KvCacheSpec;

pub use chunk::{ChunkBacking, ChunkOptions, HostChunk};
pub use copier::{HostSlot, KvBlockCopier, SlotLayout};
pub use stats::{HostKvStats, HostKvStatsSnapshot};

/// Version of the host slot format; part of the namespace digest.
pub const HOST_KV_FORMAT_V1: &str = "crabinfer-host-kv-v1";

/// Isolation namespace of a tier (one per engine / loaded model).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TierNamespace(pub u64);

impl TierNamespace {
    /// 16 lowercase hex chars (namespace info gauge, 16-04/16-05).
    pub fn hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// Everything that makes host KV bytes reusable.
pub struct NamespaceInputs<'a> {
    /// Model identity (e.g. 14-07's `fingerprint(model_dir)`, or GGUF size + header hash).
    pub model_fingerprint: &'a [u8],
    pub spec: &'a KvCacheSpec,
    pub serving_dtype: DType,
    /// e.g. "none", "gptq", "awq", "gguf-q4_k".
    pub quant_method: &'a str,
    /// Rope scaling and max_model_len, canonically formatted by the caller.
    pub rope_key: &'a str,
}

fn put(h: &mut Sha256, bytes: &[u8]) {
    h.update((bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

fn first_u64(d: &[u8]) -> u64 {
    u64::from_le_bytes(d[..8].try_into().expect("sha256 is 32 bytes"))
}

/// Namespace digest: the first 8 bytes (LE) of SHA-256 over the length-prefixed fields
/// `HOST_KV_FORMAT_V1, fingerprint, mode, data_dtype, num_layers, num_kv_heads,
/// head_size, block_size, serving_dtype, quant_method, rope_key`.
///
/// `data_dtype` is explicit because `KvCacheSpec::hash_tag()` is 0 for BOTH f16 and
/// bf16 float caches, and the GPU `BlockHash` carries no model identity at all: an
/// f16 entry must never be restored into a bf16 cache (Pitfall 3).
pub fn namespace(inp: &NamespaceInputs) -> TierNamespace {
    let s = inp.spec;
    let mut h = Sha256::new();
    put(&mut h, HOST_KV_FORMAT_V1.as_bytes());
    put(&mut h, inp.model_fingerprint);
    put(&mut h, format!("{:?}", s.mode).as_bytes());
    put(&mut h, format!("{:?}", s.data_dtype).as_bytes());
    for v in [s.num_layers, s.num_kv_heads, s.head_size, s.block_size] {
        put(&mut h, &(v as u64).to_le_bytes());
    }
    put(&mut h, format!("{:?}", inp.serving_dtype).as_bytes());
    put(&mut h, inp.quant_method.as_bytes());
    put(&mut h, inp.rope_key.as_bytes());
    TierNamespace(first_u64(&h.finalize()))
}

/// Per-entry tenant id: 0 iff both are None; else the first 8 bytes of
/// SHA-256(`"salt\0{salt}\0lora\0{lora}"`), where an absent value is encoded with a
/// distinct marker so `Some("")` and `None` differ. Never 0 for a non-empty pair.
///
/// The LoRA adapter is mixed in although the engine does not apply adapters yet, so a
/// future LoRA wiring cannot alias host entries across adapters. NOTE for the LoRA
/// owner: the GPU `BlockHash` has the same latent gap (adapter not in the hash).
pub fn salt_id(cache_salt: Option<&str>, lora_adapter: Option<&str>) -> u64 {
    if cache_salt.is_none() && lora_adapter.is_none() {
        return 0;
    }
    let enc = |v: Option<&str>| match v {
        Some(s) => format!("={s}"),
        None => "\u{1}none".to_string(),
    };
    let text = format!("salt\0{}\0lora\0{}", enc(cache_salt), enc(lora_adapter));
    match first_u64(&Sha256::digest(text.as_bytes())) {
        0 => 1,
        v => v,
    }
}

/// What a host entry is verified against on lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlockMeta {
    pub salt_id: u64,
    pub parent: Option<BlockHash>,
    pub tokens: Box<[u32]>,
}

/// A slot inside the tier: `(chunk index, slot index)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotRef {
    pub chunk: u32,
    pub index: u32,
}

/// Why a demotion or restore was skipped (metrics label `reason`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SkipReason {
    /// The host-RAM accountant refused growth (free-RAM floor).
    Floor,
    /// The host-RAM accountant refused growth (`--host-ram-limit-mib`).
    Cap,
    /// The tier is at its byte budget and only pinned/held entries remain.
    Budget,
    /// The tier is off.
    Disabled,
    /// A copy failed to enqueue.
    CopyError,
    /// The restore is too small to beat recompute.
    MinBlocks,
    /// The serving stream is capturing a CUDA graph.
    Capturing,
}

impl SkipReason {
    pub const COUNT: usize = 7;
    pub const ALL: [SkipReason; Self::COUNT] = [
        SkipReason::Floor,
        SkipReason::Cap,
        SkipReason::Budget,
        SkipReason::Disabled,
        SkipReason::CopyError,
        SkipReason::MinBlocks,
        SkipReason::Capturing,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SkipReason::Floor => "floor",
            SkipReason::Cap => "cap",
            SkipReason::Budget => "budget",
            SkipReason::Disabled => "disabled",
            SkipReason::CopyError => "copy_error",
            SkipReason::MinBlocks => "min_blocks",
            SkipReason::Capturing => "capturing",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// Result of [`HostKvTier::insert`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InsertOutcome {
    /// Already resident: touched, no copy needed.
    Deduped(SlotRef),
    /// A fresh slot; the caller must fill it (d2h).
    Inserted(SlotRef),
    Skipped(SkipReason),
}

/// Tier sizing.
#[derive(Debug, Clone)]
pub struct HostKvConfig {
    /// Upper bound on `capacity_bytes` (sum of chunk lengths).
    pub budget_bytes: u64,
    /// Target chunk size (rounded down to whole slots, at least one).
    pub chunk_bytes: u64,
    /// Pin chunks on CUDA (mmap + cuMemHostRegister_v2).
    pub want_pinned: bool,
    /// Upper bound of pinned ENTRY bytes (HKV-04 pins) as a fraction of `budget_bytes`.
    pub max_pinned_fraction: f64,
}

pub const DEFAULT_CHUNK_BYTES: u64 = 64 << 20;

impl Default for HostKvConfig {
    fn default() -> Self {
        Self {
            budget_bytes: 0,
            chunk_bytes: DEFAULT_CHUNK_BYTES,
            want_pinned: true,
            max_pinned_fraction: 0.25,
        }
    }
}

impl HostKvConfig {
    pub fn with_budget(budget_bytes: u64) -> Self {
        Self { budget_bytes, ..Default::default() }
    }
}

/// Auto-pinned system prefix (HKV-04, 16-11).
#[derive(Debug, Clone)]
pub struct PinConfig {
    pub enabled: bool,
    pub max_tokens: usize,
    pub gpu_max_fraction: f64,
    pub host_max_fraction: f64,
    pub max_entries: usize,
    pub min_sightings: u32,
}

impl Default for PinConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_tokens: 32768,
            gpu_max_fraction: 0.25,
            host_max_fraction: 0.25,
            max_entries: 2,
            min_sightings: 2,
        }
    }
}

/// When a host hit is worth restoring instead of recomputing.
#[derive(Debug, Clone)]
pub struct RestorePolicy {
    pub min_restore_blocks: usize,
    /// Measured H2D bandwidth (16-03/16-07), if known.
    pub h2d_bytes_per_sec: Option<f64>,
    /// Measured prefill throughput, if known.
    pub prefill_tok_per_sec: Option<f64>,
}

impl Default for RestorePolicy {
    fn default() -> Self {
        Self { min_restore_blocks: 2, h2d_bytes_per_sec: None, prefill_tok_per_sec: None }
    }
}

impl RestorePolicy {
    /// `Err(MinBlocks)` if fewer than `min_restore_blocks`, or (when both rates are known)
    /// if the copy would take at least half the time of recomputing the tokens.
    pub fn should_restore(&self, blocks: usize, bytes: u64, tokens: usize) -> Result<(), SkipReason> {
        if blocks < self.min_restore_blocks {
            return Err(SkipReason::MinBlocks);
        }
        if let (Some(bw), Some(tps)) = (self.h2d_bytes_per_sec, self.prefill_tok_per_sec) {
            if bw > 0.0 && tps > 0.0 && bytes as f64 / bw >= 0.5 * tokens as f64 / tps {
                return Err(SkipReason::MinBlocks);
            }
        }
        Ok(())
    }
}

// ─── The tier ─────────────────────────────────────────────────────────────

type EntryId = usize;

#[derive(Debug)]
struct Entry {
    hash: BlockHash,
    slot: SlotRef,
    meta: BlockMeta,
    pinned: bool,
    /// Nested holds by in-flight restores.
    held: u32,
    tick: u64,
}

impl Entry {
    fn evictable(&self) -> bool {
        !self.pinned && self.held == 0
    }
}

/// Hash-addressed slab of whole-block host slots. See the module docs.
///
/// The index is keyed by `BlockHash` only: the namespace is a property of the tier
/// (one tier per engine, built with one namespace). Every entry stores its salt id,
/// parent hash and tokens, and [`lookup_verified`](Self::lookup_verified) checks all three.
pub struct HostKvTier {
    ns: TierNamespace,
    layout: SlotLayout,
    cfg: HostKvConfig,
    acct: Arc<HostRamAccountant>,
    device: Device,
    chunk_opts: ChunkOptions,
    chunks: Vec<Option<HostChunk>>,
    index: HashMap<BlockHash, EntryId>,
    entries: Vec<Option<Entry>>,
    free_entries: Vec<EntryId>,
    /// tick -> entry, oldest first.
    lru: BTreeMap<u64, EntryId>,
    tick: u64,
    pinned_bytes: u64,
    held: usize,
    stats: Arc<HostKvStats>,
}

impl std::fmt::Debug for HostKvTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostKvTier")
            .field("ns", &self.ns.hex())
            .field("slot_bytes", &self.layout.slot_bytes)
            .field("entries", &self.index.len())
            .field("capacity_bytes", &self.capacity_bytes())
            .field("budget_bytes", &self.cfg.budget_bytes)
            .finish()
    }
}

impl HostKvTier {
    pub fn new(
        ns: TierNamespace,
        layout: SlotLayout,
        cfg: HostKvConfig,
        acct: Arc<HostRamAccountant>,
        device: &Device,
    ) -> Self {
        let t = Self {
            ns,
            layout,
            cfg,
            acct,
            device: device.clone(),
            chunk_opts: ChunkOptions::default(),
            chunks: vec![],
            index: HashMap::new(),
            entries: vec![],
            free_entries: vec![],
            lru: BTreeMap::new(),
            tick: 0,
            pinned_bytes: 0,
            held: 0,
            stats: Arc::new(HostKvStats::default()),
        };
        t.sync_gauges();
        t
    }

    /// Test hook: options for every chunk this tier allocates.
    pub fn set_chunk_options(&mut self, o: ChunkOptions) {
        self.chunk_opts = o;
    }

    pub fn namespace(&self) -> TierNamespace {
        self.ns
    }

    pub fn layout(&self) -> &SlotLayout {
        &self.layout
    }

    pub fn config(&self) -> &HostKvConfig {
        &self.cfg
    }

    pub fn accountant(&self) -> &Arc<HostRamAccountant> {
        &self.acct
    }

    pub fn stats(&self) -> Arc<HostKvStats> {
        self.stats.clone()
    }

    pub fn contains(&self, hash: BlockHash) -> bool {
        self.index.contains_key(&hash)
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn held_count(&self) -> usize {
        self.held
    }

    pub fn pinned_bytes(&self) -> u64 {
        self.pinned_bytes
    }

    pub fn used_bytes(&self) -> u64 {
        (self.index.len() * self.layout.slot_bytes) as u64
    }

    pub fn capacity_bytes(&self) -> u64 {
        self.chunks.iter().flatten().map(|c| c.len() as u64).sum()
    }

    pub fn num_chunks(&self) -> usize {
        self.chunks.iter().flatten().count()
    }

    /// Backing of a live chunk (None if freed or out of range).
    pub fn chunk_backing(&self, chunk: u32) -> Option<ChunkBacking> {
        self.chunks.get(chunk as usize).and_then(|c| c.as_ref()).map(|c| c.backing())
    }

    pub fn slot(&self, s: SlotRef) -> HostSlot {
        let c = self.chunks[s.chunk as usize].as_ref().expect("slot of a freed chunk");
        HostSlot { ptr: c.slot_ptr(s.index), len: self.layout.slot_bytes, chunk: s.chunk, index: s.index }
    }

    /// Slot of a resident entry, without verification (tests, restore bookkeeping).
    pub fn slot_of(&self, hash: BlockHash) -> Option<SlotRef> {
        self.index.get(&hash).map(|&id| self.entry(id).slot)
    }

    fn entry(&self, id: EntryId) -> &Entry {
        self.entries[id].as_ref().expect("live entry")
    }

    fn entry_mut(&mut self, id: EntryId) -> &mut Entry {
        self.entries[id].as_mut().expect("live entry")
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    fn sync_gauges(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        self.stats.bytes_used.store(self.used_bytes(), Relaxed);
        self.stats.capacity_bytes.store(self.capacity_bytes(), Relaxed);
        self.stats.entries.store(self.index.len() as u64, Relaxed);
        self.stats.budget_bytes.store(self.cfg.budget_bytes, Relaxed);
    }

    pub fn touch(&mut self, hash: BlockHash) {
        if let Some(&id) = self.index.get(&hash) {
            let t = self.next_tick();
            let old = std::mem::replace(&mut self.entry_mut(id).tick, t);
            self.lru.remove(&old);
            self.lru.insert(t, id);
        }
    }

    /// A slot for `hash`: dedupe if resident; else a free slot, a new chunk (within the
    /// budget, reserved through the accountant), or the LRU evictable entry's slot.
    /// Skips are recorded in `stats.skipped`.
    pub fn insert(&mut self, hash: BlockHash, meta: &BlockMeta) -> InsertOutcome {
        if let Some(&id) = self.index.get(&hash) {
            let slot = self.entry(id).slot;
            self.touch(hash);
            return InsertOutcome::Deduped(slot);
        }
        let slot = match self.alloc_slot() {
            Ok(s) => s,
            Err(r) => {
                self.stats.record_skip(r);
                return InsertOutcome::Skipped(r);
            }
        };
        let tick = self.next_tick();
        let e = Entry { hash, slot, meta: meta.clone(), pinned: false, held: 0, tick };
        let id = match self.free_entries.pop() {
            Some(id) => {
                self.entries[id] = Some(e);
                id
            }
            None => {
                self.entries.push(Some(e));
                self.entries.len() - 1
            }
        };
        self.index.insert(hash, id);
        self.lru.insert(tick, id);
        self.sync_gauges();
        InsertOutcome::Inserted(slot)
    }

    fn alloc_slot(&mut self) -> Result<SlotRef, SkipReason> {
        // 1. A free slot in a live chunk.
        for (ci, c) in self.chunks.iter_mut().enumerate() {
            if let Some(c) = c {
                if let Some(i) = c.alloc_slot() {
                    return Ok(SlotRef { chunk: ci as u32, index: i });
                }
            }
        }
        // 2. Grow, if the budget allows.
        let (_, chunk_len) = chunk::chunk_geometry(self.layout.slot_bytes, self.cfg.chunk_bytes);
        let mut refusal = SkipReason::Budget;
        if self.capacity_bytes() + chunk_len as u64 <= self.cfg.budget_bytes {
            match HostChunk::alloc(
                &self.acct,
                self.layout.slot_bytes,
                self.cfg.chunk_bytes,
                self.cfg.want_pinned,
                &self.device,
                self.chunk_opts,
            ) {
                Ok(mut c) => {
                    let i = c.alloc_slot().expect("a new chunk has a slot");
                    let ci = match self.chunks.iter().position(Option::is_none) {
                        Some(p) => {
                            self.chunks[p] = Some(c);
                            p
                        }
                        None => {
                            self.chunks.push(Some(c));
                            self.chunks.len() - 1
                        }
                    };
                    return Ok(SlotRef { chunk: ci as u32, index: i });
                }
                Err(r) => refusal = r,
            }
        }
        // 3. Reuse the LRU evictable entry's slot (no new memory).
        match self.lru_victim() {
            Some(id) => {
                let slot = self.entry(id).slot;
                self.drop_entry(id, false);
                self.stats.evictions.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(slot)
            }
            None => Err(refusal),
        }
    }

    fn lru_victim(&self) -> Option<EntryId> {
        self.lru.values().copied().find(|&id| self.entry(id).evictable())
    }

    /// Remove an entry from the index/LRU. `free_slot` returns its slot to its chunk.
    fn drop_entry(&mut self, id: EntryId, free_slot: bool) {
        let e = self.entries[id].take().expect("live entry");
        self.index.remove(&e.hash);
        self.lru.remove(&e.tick);
        self.free_entries.push(id);
        if e.pinned {
            self.pinned_bytes -= self.layout.slot_bytes as u64;
        }
        if e.held > 0 {
            self.held -= 1;
        }
        if free_slot {
            if let Some(c) = self.chunks[e.slot.chunk as usize].as_mut() {
                c.free_slot(e.slot.index);
            }
        }
    }

    /// Drop an entry and free its slot (e.g. after a failed copy).
    pub fn remove(&mut self, hash: BlockHash) {
        if let Some(&id) = self.index.get(&hash) {
            self.drop_entry(id, true);
            self.sync_gauges();
        }
    }

    /// The entry's slot iff it is resident AND its salt id, parent and tokens all match.
    pub fn lookup_verified(
        &self,
        hash: BlockHash,
        salt_id: u64,
        parent: Option<BlockHash>,
        tokens: &[u32],
    ) -> Option<SlotRef> {
        let e = self.entry(*self.index.get(&hash)?);
        (e.meta.salt_id == salt_id && e.meta.parent == parent && *e.meta.tokens == *tokens)
            .then_some(e.slot)
    }

    /// Pin an entry (never LRU-evicted). False if absent or the host pin bound
    /// (`max_pinned_fraction * budget_bytes`) would be exceeded. Idempotent.
    pub fn pin(&mut self, hash: BlockHash) -> bool {
        let Some(&id) = self.index.get(&hash) else { return false };
        if self.entry(id).pinned {
            return true;
        }
        let sb = self.layout.slot_bytes as u64;
        let bound = (self.cfg.max_pinned_fraction * self.cfg.budget_bytes as f64) as u64;
        if self.pinned_bytes + sb > bound {
            return false;
        }
        self.entry_mut(id).pinned = true;
        self.pinned_bytes += sb;
        true
    }

    pub fn unpin(&mut self, hash: BlockHash) {
        if let Some(&id) = self.index.get(&hash) {
            let e = self.entry_mut(id);
            if std::mem::take(&mut e.pinned) {
                self.pinned_bytes -= self.layout.slot_bytes as u64;
            }
        }
    }

    pub fn is_pinned(&self, hash: BlockHash) -> bool {
        self.index.get(&hash).is_some_and(|&id| self.entry(id).pinned)
    }

    /// Mark entries as held by an in-flight restore: not evictable, slots not reusable,
    /// until [`release`](Self::release). Holds nest. Returns how many were present.
    pub fn hold(&mut self, hashes: &[BlockHash]) -> usize {
        let mut n = 0;
        for h in hashes {
            if let Some(&id) = self.index.get(h) {
                let e = self.entry_mut(id);
                e.held += 1;
                if e.held == 1 {
                    self.held += 1;
                }
                n += 1;
            }
        }
        n
    }

    pub fn release(&mut self, hashes: &[BlockHash]) {
        for h in hashes {
            if let Some(&id) = self.index.get(h) {
                let e = self.entry_mut(id);
                if e.held > 0 {
                    e.held -= 1;
                    if e.held == 0 {
                        self.held -= 1;
                    }
                }
            }
        }
    }

    pub fn is_held(&self, hash: BlockHash) -> bool {
        self.index.get(&hash).is_some_and(|&id| self.entry(id).held > 0)
    }

    /// Shrink capacity to at most `target_capacity_bytes` where possible. Victim chunks
    /// are those without pinned or held entries, emptiest first, then least recently
    /// used (newest entry oldest). Their entries are evicted, `sync()` is called ONCE
    /// before any chunk is freed (pending copies may still target them), then the chunks
    /// are dropped (releasing their accountant reservations). Returns bytes freed.
    /// `sync` is the copier's serving-stream synchronize, never a context-wide sync.
    pub fn shrink_to(
        &mut self,
        target_capacity_bytes: u64,
        sync: &dyn Fn() -> candle_core::Result<()>,
    ) -> u64 {
        let cap = self.capacity_bytes();
        if cap <= target_capacity_bytes {
            return 0;
        }
        // Per chunk: (live entries, newest tick, blocked by pin/hold).
        let mut info: HashMap<u32, (usize, u64, bool)> = HashMap::new();
        for (ci, c) in self.chunks.iter().enumerate() {
            if c.is_some() {
                info.insert(ci as u32, (0, 0, false));
            }
        }
        for e in self.entries.iter().flatten() {
            let i = info.get_mut(&e.slot.chunk).expect("entry in a live chunk");
            i.0 += 1;
            i.1 = i.1.max(e.tick);
            i.2 |= !e.evictable();
        }
        let mut cands: Vec<(u32, usize, u64)> =
            info.into_iter().filter(|(_, v)| !v.2).map(|(c, v)| (c, v.0, v.1)).collect();
        cands.sort_by_key(|&(c, n, t)| (n, t, c));
        let mut victims = Vec::new();
        let mut left = cap;
        for (c, _, _) in cands {
            if left <= target_capacity_bytes {
                break;
            }
            left -= self.chunks[c as usize].as_ref().map_or(0, |ch| ch.len() as u64);
            victims.push(c);
        }
        if victims.is_empty() {
            return 0;
        }
        let ids: Vec<EntryId> = self
            .entries
            .iter()
            .enumerate()
            .filter_map(|(id, e)| e.as_ref().filter(|e| victims.contains(&e.slot.chunk)).map(|_| id))
            .collect();
        let evicted = ids.len() as u64;
        for id in ids {
            self.drop_entry(id, true);
        }
        self.stats.evictions.fetch_add(evicted, std::sync::atomic::Ordering::Relaxed);
        if let Err(e) = sync() {
            tracing::warn!("host KV: sync before shrink failed: {e}");
        }
        let mut freed = 0u64;
        for c in victims {
            if let Some(ch) = self.chunks[c as usize].take() {
                freed += ch.len() as u64;
                drop(ch);
            }
        }
        self.sync_gauges();
        freed
    }

    /// Drop every entry and chunk (including pinned and held ones), after one `sync()`.
    pub fn clear(&mut self, sync: &dyn Fn() -> candle_core::Result<()>) {
        self.index.clear();
        self.entries.clear();
        self.free_entries.clear();
        self.lru.clear();
        self.pinned_bytes = 0;
        self.held = 0;
        if self.chunks.iter().any(Option::is_some) {
            if let Err(e) = sync() {
                tracing::warn!("host KV: sync before clear failed: {e}");
            }
        }
        self.chunks.clear();
        self.sync_gauges();
    }
}

// ─── Runtime: tier + copier + policies ───────────────────────────────────

/// Tier + copier + policies behind one lock. Only the engine thread uses it; the
/// Mutex exists for Send + sharing between the BlockPool demotion sink and the scheduler.
pub struct HostKvRuntime {
    pub tier: HostKvTier,
    pub copier: Box<dyn KvBlockCopier>,
    pub restore: RestorePolicy,
    pub pin: PinConfig,
}

pub type SharedHostKv = Arc<std::sync::Mutex<HostKvRuntime>>;

impl HostKvRuntime {
    pub fn new(tier: HostKvTier, copier: Box<dyn KvBlockCopier>) -> Self {
        Self { tier, copier, restore: RestorePolicy::default(), pin: PinConfig::default() }
    }

    pub fn into_shared(self) -> SharedHostKv {
        Arc::new(std::sync::Mutex::new(self))
    }

    /// Enqueue-at-evict. FIRST `copier.can_enqueue()` (refusal: `stats.skipped[reason]`,
    /// nothing allocated), then dedupe (touch + `deduped_blocks`) or insert + immediately
    /// enqueue `copier.d2h`. Never fails: a refused slot is counted by the tier; a copy
    /// error records `skipped{copy_error}` and removes the entry.
    pub fn demote(&mut self, block_id: BlockId, hash: BlockHash, meta: &BlockMeta) {
        use std::sync::atomic::Ordering::Relaxed;
        let stats = self.tier.stats.clone();
        if let Err(r) = self.copier.can_enqueue() {
            stats.record_skip(r);
            return;
        }
        match self.tier.insert(hash, meta) {
            InsertOutcome::Deduped(_) => {
                stats.deduped_blocks.fetch_add(1, Relaxed);
            }
            InsertOutcome::Skipped(_) => {}
            InsertOutcome::Inserted(s) => {
                let slot = self.tier.slot(s);
                match self.copier.d2h(&[(block_id, slot)]) {
                    Ok(b) => {
                        stats.demoted_blocks.fetch_add(1, Relaxed);
                        stats.copy_bytes_d2h.fetch_add(b, Relaxed);
                    }
                    Err(e) => {
                        tracing::debug!("host KV: demotion of block {block_id} failed: {e}");
                        stats.record_skip(SkipReason::CopyError);
                        self.tier.remove(hash);
                    }
                }
            }
        }
    }

    /// Enqueue h2d for each `(slot, hash, fresh GPU block)` in order; touches tail first,
    /// head last (the head of a shared prefix ends most recently used). Host entries are
    /// kept ("borrowed"), so a later GPU eviction dedupes instead of re-copying.
    /// `restore_nanos` is host-side enqueue time (a lower bound on CUDA).
    /// Err if an entry is missing/moved or the copier fails (the caller frees the fresh
    /// blocks unregistered); a copier error also records `skipped{copy_error}`.
    pub fn restore(
        &mut self,
        items: &[(SlotRef, BlockHash, BlockId)],
        block_size: usize,
    ) -> candle_core::Result<()> {
        use std::sync::atomic::Ordering::Relaxed;
        if items.is_empty() {
            return Ok(());
        }
        let t = std::time::Instant::now();
        for (s, h, _) in items {
            if self.tier.slot_of(*h) != Some(*s) {
                candle_core::bail!("host KV restore: entry {h:?} is not resident at {s:?}");
            }
        }
        for (_, h, _) in items.iter().rev() {
            self.tier.touch(*h);
        }
        let copies: Vec<(HostSlot, BlockId)> =
            items.iter().map(|(s, _, b)| (self.tier.slot(*s), *b)).collect();
        let stats = self.tier.stats.clone();
        match self.copier.h2d(&copies) {
            Ok(bytes) => {
                stats.restored_blocks.fetch_add(items.len() as u64, Relaxed);
                stats.restored_tokens.fetch_add((items.len() * block_size) as u64, Relaxed);
                stats.copy_bytes_h2d.fetch_add(bytes, Relaxed);
                stats.restore_nanos.fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                Ok(())
            }
            Err(e) => {
                stats.record_skip(SkipReason::CopyError);
                Err(e)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::quantization::KvQuantMode;

    fn spec(mode: KvQuantMode, dt: DType, block: usize) -> KvCacheSpec {
        KvCacheSpec {
            mode,
            data_dtype: dt,
            num_layers: 2,
            num_kv_heads: 2,
            head_size: 16,
            block_size: block,
        }
    }

    fn ns(fp: &[u8], s: &KvCacheSpec) -> TierNamespace {
        namespace(&NamespaceInputs {
            model_fingerprint: fp,
            spec: s,
            serving_dtype: DType::BF16,
            quant_method: "none",
            rope_key: "rope=none;max=4096",
        })
    }

    #[test]
    fn host_kv_namespace_dtype() {
        let f16 = spec(KvQuantMode::None, DType::F16, 16);
        let bf16 = spec(KvQuantMode::None, DType::BF16, 16);
        assert_eq!(f16.hash_tag(), bf16.hash_tag());
        assert_ne!(ns(b"a", &f16), ns(b"a", &bf16));
        let int8 = spec(KvQuantMode::Int8, DType::U8, 16);
        assert_ne!(ns(b"a", &int8), ns(b"a", &spec(KvQuantMode::None, DType::U8, 16)));
        assert_ne!(ns(b"a", &f16), ns(b"a", &spec(KvQuantMode::None, DType::F16, 32)));
        assert_ne!(ns(b"a", &f16), ns(b"b", &f16));
        assert_eq!(ns(b"a", &f16), ns(b"a", &f16.clone()));
        // Serving dtype, quant method and rope key all matter.
        let base = NamespaceInputs {
            model_fingerprint: b"a",
            spec: &f16,
            serving_dtype: DType::BF16,
            quant_method: "none",
            rope_key: "r",
        };
        let n0 = namespace(&base);
        assert_ne!(n0, namespace(&NamespaceInputs { serving_dtype: DType::F16, ..base }));
        let base = NamespaceInputs { model_fingerprint: b"a", spec: &f16, serving_dtype: DType::BF16, quant_method: "none", rope_key: "r" };
        assert_ne!(n0, namespace(&NamespaceInputs { quant_method: "gptq", ..base }));
        let base = NamespaceInputs { model_fingerprint: b"a", spec: &f16, serving_dtype: DType::BF16, quant_method: "none", rope_key: "r" };
        assert_ne!(n0, namespace(&NamespaceInputs { rope_key: "r2", ..base }));
        let h = n0.hex();
        assert_eq!(h.len(), 16);
        assert!(h.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
    }

    #[test]
    fn host_kv_salt_id_values() {
        assert_eq!(salt_id(None, None), 0);
        assert_ne!(salt_id(Some("s1"), None), salt_id(Some("s2"), None));
        assert_ne!(salt_id(Some("s"), Some("lora")), salt_id(Some("s"), None));
        assert_ne!(salt_id(Some(""), None), salt_id(None, Some("")));
        assert_ne!(salt_id(Some(""), None), 0);
        assert_eq!(salt_id(Some("s"), None), salt_id(Some("s"), None));
    }

    #[test]
    fn host_kv_restore_policy() {
        let p = RestorePolicy::default();
        assert_eq!(p.should_restore(1, 1, 16), Err(SkipReason::MinBlocks));
        assert_eq!(p.should_restore(2, 1 << 30, 32), Ok(()));
        // 1 MB at 1 GB/s = 1 ms; 32 tokens at 1000 tok/s = 32 ms -> restore.
        let q = RestorePolicy { h2d_bytes_per_sec: Some(1e9), prefill_tok_per_sec: Some(1000.0), ..p };
        assert_eq!(q.should_restore(2, 1_000_000, 32), Ok(()));
        // 100 MB = 100 ms >= 0.5 * 32 ms -> recompute.
        assert_eq!(q.should_restore(2, 100_000_000, 32), Err(SkipReason::MinBlocks));
    }

    #[test]
    fn host_kv_skip_labels() {
        let l: Vec<_> = SkipReason::ALL.iter().map(|r| r.label()).collect();
        assert_eq!(l, ["floor", "cap", "budget", "disabled", "copy_error", "min_blocks", "capturing"]);
        for (i, r) in SkipReason::ALL.iter().enumerate() {
            assert_eq!(r.index(), i);
        }
    }
}

#[cfg(test)]
mod tier_tests {
    use super::*;
    use crate::serving::host_kv::copier::RecordingCopier;
    use crate::serving::host_ram::{HostRamConsumer, HostRamInfo, RamProbe};
    use std::cell::Cell;
    use std::sync::atomic::Ordering::Relaxed;

    const SB: u64 = 8192;

    fn acct(avail: u64, floor: u64) -> Arc<HostRamAccountant> {
        let p: RamProbe = Arc::new(move || HostRamInfo {
            mem_total: avail,
            mem_available: avail,
            ..Default::default()
        });
        HostRamAccountant::shared_with_probe(floor, None, p)
    }

    fn layout() -> SlotLayout {
        SlotLayout::new(2, vec![2048, 2048]) // 8192-byte slots
    }

    fn tier_with(a: Arc<HostRamAccountant>, chunk_slots: u64, budget_slots: u64, pin_frac: f64) -> HostKvTier {
        let cfg = HostKvConfig {
            budget_bytes: budget_slots * SB,
            chunk_bytes: chunk_slots * SB,
            want_pinned: false,
            max_pinned_fraction: pin_frac,
        };
        HostKvTier::new(TierNamespace(7), layout(), cfg, a, &Device::Cpu)
    }

    fn tier(chunk_slots: u64, budget_slots: u64) -> HostKvTier {
        tier_with(acct(1 << 40, 0), chunk_slots, budget_slots, 0.25)
    }

    fn h(i: u64) -> BlockHash {
        BlockHash(0x1000 + i)
    }

    fn meta(i: u64) -> BlockMeta {
        BlockMeta {
            salt_id: 0,
            parent: (i > 1).then(|| h(i - 1)),
            tokens: (0..16u32).map(|t| t + i as u32 * 100).collect(),
        }
    }

    fn ins(t: &mut HostKvTier, i: u64) -> SlotRef {
        match t.insert(h(i), &meta(i)) {
            InsertOutcome::Inserted(s) => s,
            o => panic!("insert {i}: {o:?}"),
        }
    }

    fn fill(t: &HostKvTier, s: SlotRef, b: u8) {
        let sl = t.slot(s);
        unsafe { std::ptr::write_bytes(sl.ptr, b, sl.len) };
    }

    fn bytes(t: &HostKvTier, s: SlotRef) -> Vec<u8> {
        let sl = t.slot(s);
        unsafe { std::slice::from_raw_parts(sl.ptr, sl.len).to_vec() }
    }

    fn recording(rt: &mut HostKvRuntime) -> &mut RecordingCopier {
        let any: &mut dyn std::any::Any = &mut *rt.copier;
        any.downcast_mut::<RecordingCopier>().expect("RecordingCopier")
    }

    fn runtime(chunk_slots: u64, budget_slots: u64) -> HostKvRuntime {
        let t = tier(chunk_slots, budget_slots);
        let c = RecordingCopier::new(layout(), 8);
        HostKvRuntime::new(t, Box::new(c))
    }

    #[test]
    fn host_kv_insert_lookup() {
        let mut t = tier(4, 8);
        let m = meta(1);
        let s = ins(&mut t, 1);
        assert_eq!(t.lookup_verified(h(1), m.salt_id, m.parent, &m.tokens), Some(s));
        assert_eq!(t.lookup_verified(h(1), 99, m.parent, &m.tokens), None, "salt");
        assert_eq!(t.lookup_verified(h(1), m.salt_id, Some(h(42)), &m.tokens), None, "parent");
        let mut tok = m.tokens.to_vec();
        tok[3] += 1;
        assert_eq!(t.lookup_verified(h(1), m.salt_id, m.parent, &tok), None, "tokens");
        assert_eq!(t.lookup_verified(h(1), m.salt_id, m.parent, &tok[..15]), None, "length");
        assert_eq!(t.lookup_verified(h(2), m.salt_id, m.parent, &m.tokens), None, "absent");
        let st = t.stats().snapshot();
        assert_eq!(st.entries, 1);
        assert_eq!(st.bytes_used, SB);
        assert_eq!(st.capacity_bytes, 4 * SB);
        assert_eq!(st.budget_bytes, 8 * SB);
        assert_eq!(t.used_bytes(), SB);
        assert_eq!(t.accountant().reserved(HostRamConsumer::HostKv), 4 * SB);
        assert!(t.contains(h(1)));
        assert_eq!(t.len(), 1);
    }

    #[test]
    fn host_kv_dedupe() {
        let mut t = tier(4, 8);
        let s = ins(&mut t, 1);
        let cap = t.capacity_bytes();
        assert_eq!(t.insert(h(1), &meta(1)), InsertOutcome::Deduped(s));
        assert_eq!(t.capacity_bytes(), cap);
        assert_eq!(t.len(), 1);
        assert_eq!(t.stats().snapshot().deduped_blocks, 0, "the runtime counts dedupes");
    }

    #[test]
    fn host_kv_lru_evict() {
        let mut t = tier(2, 4);
        for i in 1..=4 {
            ins(&mut t, i);
        }
        assert_eq!(t.num_chunks(), 2);
        t.touch(h(1));
        let s2 = t.slot_of(h(2)).unwrap();
        let s5 = ins(&mut t, 5);
        assert_eq!(s5, s2, "the LRU slot is reused");
        assert!(!t.contains(h(2)));
        assert!(t.contains(h(1)));
        assert_eq!(t.stats().snapshot().evictions, 1);
        assert_eq!(t.num_chunks(), 2, "no growth past the budget");
    }

    #[test]
    fn host_kv_pinned_never_evicted() {
        let mut t = tier(4, 8);
        for i in 1..=8 {
            ins(&mut t, i);
        }
        assert!(t.pin(h(1)) && t.pin(h(2)));
        assert_eq!(t.pinned_bytes(), 2 * SB);
        for i in 9..=20 {
            ins(&mut t, i);
            assert!(t.contains(h(1)) && t.contains(h(2)), "pinned evicted at {i}");
        }
        // All slots pinned: Budget.
        let mut t = tier_with(acct(1 << 40, 0), 2, 4, 1.0);
        for i in 1..=4 {
            ins(&mut t, i);
            assert!(t.pin(h(i)));
        }
        assert_eq!(t.insert(h(5), &meta(5)), InsertOutcome::Skipped(SkipReason::Budget));
        assert_eq!(t.stats().skipped(SkipReason::Budget), 1);
        t.unpin(h(3));
        assert_eq!(t.pinned_bytes(), 3 * SB);
        ins(&mut t, 5);
        assert!(!t.contains(h(3)));
    }

    #[test]
    fn host_kv_held_never_recycled() {
        let mut t = tier(2, 4);
        let slots: Vec<SlotRef> = (1..=4).map(|i| ins(&mut t, i)).collect();
        for (i, s) in slots.iter().enumerate() {
            fill(&t, *s, 0x10 + i as u8);
        }
        let all: Vec<BlockHash> = (1..=4).map(h).collect();
        assert_eq!(t.hold(&all), 4);
        assert_eq!(t.hold(&[h(99)]), 0);
        assert_eq!(t.held_count(), 4);
        assert_eq!(t.insert(h(5), &meta(5)), InsertOutcome::Skipped(SkipReason::Budget));
        for (i, s) in slots.iter().enumerate() {
            assert!(bytes(&t, *s).iter().all(|b| *b == 0x10 + i as u8), "slot {i} recycled");
        }
        // Nested hold on h2 survives one release.
        t.hold(&[h(2)]);
        t.release(&[h(1), h(2)]);
        assert!(t.is_held(h(2)) && !t.is_held(h(1)));
        assert_eq!(t.held_count(), 3);
        let s5 = ins(&mut t, 5);
        assert_eq!(s5, slots[0], "h1 is the LRU among unheld");
        assert!(!t.contains(h(1)));
        assert_eq!(t.held_count(), 3);
    }

    #[test]
    fn host_kv_host_pin_bound() {
        let mut t = tier(4, 8); // 0.25 * 8 slots = 2 pinned slots
        for i in 1..=3 {
            ins(&mut t, i);
        }
        assert!(t.pin(h(1)));
        assert!(t.pin(h(1)), "idempotent");
        assert!(t.pin(h(2)));
        assert!(!t.pin(h(3)));
        assert!(!t.pin(h(9)), "absent");
        assert_eq!(t.pinned_bytes(), 2 * SB);
        t.remove(h(1));
        assert_eq!(t.pinned_bytes(), SB);
        assert!(t.pin(h(3)));
    }

    #[test]
    fn host_kv_floor_skip() {
        let mut t = tier_with(acct(1 << 30, 2 << 30), 4, 8, 0.25);
        assert_eq!(t.insert(h(1), &meta(1)), InsertOutcome::Skipped(SkipReason::Floor));
        assert_eq!(t.stats().skipped(SkipReason::Floor), 1);
        assert_eq!(t.capacity_bytes(), 0);
        assert_eq!(t.len(), 0);
        assert_eq!(t.accountant().refusals(HostRamConsumer::HostKv, "floor"), 1);
    }

    #[test]
    fn host_kv_shrink() {
        let mut t = tier(2, 6);
        for i in 1..=6 {
            ins(&mut t, i);
        }
        assert_eq!(t.num_chunks(), 3);
        t.touch(h(1)); // chunk of h1/h2 becomes the most recently used
        let calls = Cell::new(0);
        let sync = || {
            calls.set(calls.get() + 1);
            Ok(())
        };
        let freed = t.shrink_to(2 * SB, &sync);
        assert_eq!(freed, 4 * SB);
        assert_eq!(calls.get(), 1);
        assert_eq!(t.capacity_bytes(), 2 * SB);
        assert_eq!(t.accountant().reserved(HostRamConsumer::HostKv), 2 * SB);
        assert!(t.contains(h(1)) && t.contains(h(2)));
        assert_eq!(t.len(), 2);
        assert_eq!(t.stats().snapshot().evictions, 4);
        assert_eq!(t.stats().snapshot().capacity_bytes, 2 * SB);
        // Nothing to do: no sync.
        assert_eq!(t.shrink_to(2 * SB, &sync), 0);
        assert_eq!(calls.get(), 1);
        // A pinned entry keeps its chunk.
        assert!(t.pin(h(1)));
        assert_eq!(t.shrink_to(0, &sync), 0);
        assert!(t.contains(h(1)));
        // The tier grows again after a shrink.
        for i in 7..=10 {
            ins(&mut t, i);
        }
        assert_eq!(t.capacity_bytes(), 6 * SB);
        t.clear(&sync);
        assert_eq!(t.capacity_bytes(), 0);
        assert_eq!(t.accountant().reserved_bytes(), 0);
        assert_eq!((t.len(), t.pinned_bytes(), t.held_count()), (0, 0, 0));
    }

    #[test]
    fn host_kv_capture_refused_before_insert() {
        let mut rt = runtime(4, 8);
        recording(&mut rt).capturing = true;
        rt.demote(2, h(1), &meta(1));
        let st = rt.tier.stats().snapshot();
        assert_eq!(st.skipped(SkipReason::Capturing), 1);
        assert_eq!(rt.tier.len(), 0);
        assert_eq!(rt.tier.num_chunks(), 0);
        assert_eq!(rt.tier.accountant().reserved_bytes(), 0);
        assert!(recording(&mut rt).d2h_calls.is_empty());
    }

    #[test]
    fn host_kv_runtime_demote_restore() {
        let mut rt = runtime(4, 8);
        let orig = recording(&mut rt).device_blocks[2].clone();
        rt.demote(2, h(1), &meta(1));
        assert_eq!(recording(&mut rt).d2h_calls, vec![vec![2]]);
        assert_eq!(rt.tier.stats().snapshot().demoted_blocks, 1);
        rt.demote(2, h(1), &meta(1));
        let st = rt.tier.stats().snapshot();
        assert_eq!(st.deduped_blocks, 1);
        assert_eq!(st.copy_bytes_d2h, SB);
        assert_eq!(recording(&mut rt).d2h_calls.len(), 1);
        // The GPU block is overwritten by its next owner.
        recording(&mut rt).device_blocks[2].iter_mut().for_each(|b| *b = 0);
        let m = meta(1);
        let s = rt.tier.lookup_verified(h(1), m.salt_id, m.parent, &m.tokens).unwrap();
        rt.restore(&[(s, h(1), 7)], 16).unwrap();
        assert_eq!(recording(&mut rt).device_blocks[7], orig);
        assert_eq!(recording(&mut rt).h2d_calls, vec![vec![7]]);
        let st = rt.tier.stats().snapshot();
        assert_eq!(st.restored_blocks, 1);
        assert_eq!(st.restored_tokens, 16);
        assert_eq!(st.copy_bytes_h2d, SB);
        assert!(rt.tier.contains(h(1)), "restore keeps the host entry");
        // A stale slot is refused.
        let bad = SlotRef { chunk: 0, index: 3 };
        assert!(rt.restore(&[(bad, h(1), 6)], 16).is_err());
        assert!(rt.restore(&[], 16).is_ok());
        assert!(rt.tier.stats().restore_nanos.load(Relaxed) > 0);
    }

    #[test]
    fn host_kv_restore_touch_order() {
        let mut rt = runtime(2, 4);
        for i in 1..=4 {
            rt.demote(i as usize, h(i), &meta(i));
        }
        let items: Vec<_> = (1..=2).map(|i| (rt.tier.slot_of(h(i)).unwrap(), h(i), 4 + i as usize)).collect();
        rt.restore(&items, 16).unwrap();
        // LRU now: h3, h4, h2, h1 (head most recent).
        for (next, gone) in [(5, 3), (6, 4), (7, 2)] {
            rt.demote(0, h(next), &meta(next));
            assert!(!rt.tier.contains(h(gone)), "expected h{gone} evicted");
        }
        assert!(rt.tier.contains(h(1)));
    }

    #[test]
    fn host_kv_runtime_copy_error() {
        let mut rt = runtime(4, 8);
        recording(&mut rt).fail_next = true;
        rt.demote(2, h(1), &meta(1));
        let st = rt.tier.stats().snapshot();
        assert_eq!(st.skipped(SkipReason::CopyError), 1);
        assert_eq!(st.demoted_blocks, 0);
        assert!(!rt.tier.contains(h(1)));
        assert_eq!(rt.tier.len(), 0);
        // The freed slot is reused by the next demotion.
        rt.demote(2, h(1), &meta(1));
        assert!(rt.tier.contains(h(1)));
        // A restore copy error is an Err and counts copy_error.
        recording(&mut rt).fail_next = true;
        let s = rt.tier.slot_of(h(1)).unwrap();
        assert!(rt.restore(&[(s, h(1), 5)], 16).is_err());
        assert_eq!(rt.tier.stats().skipped(SkipReason::CopyError), 2);
        assert_eq!(rt.tier.stats().snapshot().restored_blocks, 0);
    }

    #[test]
    fn host_kv_shared_runtime_is_send() {
        fn is_send<T: Send>() {}
        is_send::<HostKvRuntime>();
        let shared: SharedHostKv = runtime(1, 1).into_shared();
        assert_eq!(shared.lock().unwrap().copier.name(), "recording");
    }
}
