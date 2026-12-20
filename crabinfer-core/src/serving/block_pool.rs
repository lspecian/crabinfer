//! Block pool: physical KV cache block allocation with prefix caching.
//!
//! Manages a fixed-size pool of physical blocks, providing O(1) allocation,
//! O(1) freeing, and content-hash-based prefix caching with LRU eviction.
//!
//! Design follows vLLM V1's BlockPool. With a host KV tier installed (Phase 16,
//! [`HostKvSink`]), a prefix-cached block that is about to be reused is first
//! offered to the tier (enqueue-at-evict demotion), so evicted prefixes get a
//! second home in host RAM and can be restored on a later hit.

use std::sync::Arc;

use super::block::{BlockHash, BlockHashMap, BlockId, FreeBlockQueue, KVCacheBlock};
use super::host_kv::{BlockMeta, SharedHostKv};

/// Receives prefix-cached blocks right before their hash is dropped for reuse.
///
/// Called from [`BlockPool::allocate`] (and therefore from every allocation path:
/// admission, decode growth, speculative steps and copy-on-write) for each popped
/// block that has BOTH a hash and metadata. A refusal or failure inside the sink
/// never fails the allocation.
pub trait DemotionSink: Send {
    fn demote(&mut self, block_id: BlockId, hash: BlockHash, meta: &BlockMeta);
    /// The prefix cache was reset (weights changed): drop every demoted entry.
    fn reset(&mut self) {}
}

/// Demotion sink over the shared host KV runtime.
///
/// The copy is enqueued IMMEDIATELY (not deferred to a later sync point): every
/// later GPU write to this block id (reshape_and_cache of its next owner, a CoW
/// copy_blocks, an H2D restore) is enqueued after the D2H read on the same
/// serving stream, so stream order makes the read see the old contents
/// (research Pattern 2).
///
/// Locking: `demote` locks the runtime mutex. The scheduler therefore NEVER holds
/// a `MutexGuard` of the same runtime across a `KVCacheManager` / `BlockPool`
/// call (any allocation may land here); a re-entrant lock would deadlock. A
/// poisoned lock is treated as "skip".
pub struct HostKvSink(pub SharedHostKv);

impl DemotionSink for HostKvSink {
    fn demote(&mut self, block_id: BlockId, hash: BlockHash, meta: &BlockMeta) {
        if let Ok(mut rt) = self.0.lock() {
            rt.demote(block_id, hash, meta);
        }
    }

    fn reset(&mut self) {
        if let Ok(mut guard) = self.0.lock() {
            let rt = &mut *guard;
            let copier = &rt.copier;
            rt.tier.clear(&|| copier.sync());
        }
    }
}

/// Configuration for the block pool.
#[derive(Debug, Clone)]
pub struct BlockPoolConfig {
    /// Number of tokens per block.
    pub block_size: usize,
    /// Total number of physical blocks to allocate.
    pub num_blocks: usize,
    /// Whether to enable prefix caching.
    pub enable_prefix_cache: bool,
}

/// Manages a pool of physical KV cache blocks.
///
/// Provides allocation, freeing, and prefix cache operations.
/// All operations are O(1) amortized.
pub struct BlockPool {
    config: BlockPoolConfig,
    /// Free block queue with LRU eviction ordering.
    free_queue: FreeBlockQueue,
    /// Content hash → block ID mapping for prefix cache.
    hash_map: BlockHashMap,
    /// Number of prefix cache lookups that found at least one cached block.
    prefix_cache_hits: u64,
    /// Number of prefix cache lookups that found zero cached blocks.
    prefix_cache_misses: u64,
    /// Total prompt tokens served from the prefix cache (sum over hits).
    prefix_cache_hit_tokens: u64,
    /// Host KV tier demotion sink (None = no tier, behavior unchanged).
    demotion: Option<Box<dyn DemotionSink>>,
}

impl BlockPool {
    /// Create a new block pool.
    pub fn new(config: BlockPoolConfig) -> Self {
        let free_queue = FreeBlockQueue::new(config.num_blocks);
        Self {
            config,
            free_queue,
            hash_map: BlockHashMap::new(),
            prefix_cache_hits: 0,
            prefix_cache_misses: 0,
            prefix_cache_hit_tokens: 0,
            demotion: None,
        }
    }

    /// Install (or remove) the demotion sink.
    pub fn set_demotion_sink(&mut self, sink: Option<Box<dyn DemotionSink>>) {
        self.demotion = sink;
    }

    /// Whether a demotion sink is installed.
    pub fn has_demotion_sink(&self) -> bool {
        self.demotion.is_some()
    }

    /// Number of tokens per block.
    pub fn block_size(&self) -> usize {
        self.config.block_size
    }

    /// Total number of physical blocks in the pool.
    pub fn num_blocks(&self) -> usize {
        self.config.num_blocks
    }

    /// Number of free blocks available for allocation.
    pub fn num_free_blocks(&self) -> usize {
        self.free_queue.len()
    }

    /// Number of allocated (in-use) blocks.
    pub fn num_allocated_blocks(&self) -> usize {
        self.config.num_blocks - self.free_queue.len()
    }

    /// Whether we can allocate `n` blocks (possibly by evicting cached blocks).
    pub fn can_allocate(&self, n: usize) -> bool {
        self.free_queue.len() >= n
    }

    /// Allocate `n` new blocks from the free pool.
    ///
    /// Blocks are taken from the LRU end of the free queue. If a block has
    /// a cached hash (prefix cache entry), the hash is evicted before reuse;
    /// a block with a hash AND metadata is first offered to the demotion sink.
    ///
    /// Returns None if not enough free blocks are available.
    pub fn allocate(&mut self, n: usize) -> Option<Vec<BlockId>> {
        if self.free_queue.len() < n {
            return None;
        }

        let block_ids = self.free_queue.popleft_n(n);
        for &block_id in &block_ids {
            self.demote_then_evict(block_id);
            let block = self.free_queue.get_mut(block_id);
            block.ref_count = 1;
            block.num_tokens = 0;
        }
        Some(block_ids)
    }

    /// Free blocks, decrementing their reference count.
    ///
    /// Blocks with ref_count dropping to 0 are returned to the free queue.
    /// If prefix caching is enabled, freed blocks retain their hash for
    /// potential future reuse.
    ///
    /// Blocks are freed in reverse order so that tail blocks (most recently
    /// filled) are evicted first — head blocks (shared prefixes) survive longer.
    pub fn free(&mut self, block_ids: &[BlockId]) {
        for &block_id in block_ids.iter().rev() {
            let block = self.free_queue.get_mut(block_id);
            debug_assert!(block.ref_count > 0, "double-free of block {}", block_id);
            block.ref_count -= 1;

            if block.ref_count == 0 {
                // Return to free queue (at tail = most recently freed = last to evict)
                self.free_queue.append(block_id);
            }
        }
    }

    /// Increment reference count on blocks (e.g., when a prefix cache hit
    /// rescues blocks from the free queue for a new request).
    pub fn touch(&mut self, block_ids: &[BlockId]) {
        for &block_id in block_ids {
            let needs_rescue = self.free_queue.get(block_id).ref_count == 0;
            if needs_rescue {
                // Rescue from free queue
                self.free_queue.remove(block_id);
            }
            self.free_queue.get_mut(block_id).ref_count += 1;
        }
    }

    /// Register a full block's content hash for prefix caching.
    ///
    /// Called when a block has been completely filled with tokens and its
    /// content hash is known. The block can then be found by hash if freed.
    pub fn cache_block(&mut self, block_id: BlockId, hash: BlockHash) {
        if !self.config.enable_prefix_cache {
            return;
        }

        let block = self.free_queue.get_mut(block_id);
        // Remove old hash if present
        if let Some(old_hash) = block.block_hash {
            self.hash_map.remove(&old_hash, block_id);
        }
        block.block_hash = Some(hash);
        // Legacy registration carries no metadata: never demoted.
        block.meta = None;
        self.hash_map.insert(hash, block_id);
    }

    /// [`Self::cache_block`] plus the host-tier metadata (replaces any old meta).
    pub fn cache_block_with_meta(&mut self, block_id: BlockId, hash: BlockHash, meta: Arc<BlockMeta>) {
        if !self.config.enable_prefix_cache {
            return;
        }
        self.cache_block(block_id, hash);
        self.free_queue.get_mut(block_id).meta = Some(meta);
    }

    /// Host-tier metadata of a block, if registered with it.
    pub fn block_meta(&self, block_id: BlockId) -> Option<Arc<BlockMeta>> {
        self.free_queue.get(block_id).meta.clone()
    }

    /// Look up the longest prefix cache hit for a sequence of block hashes.
    ///
    /// Returns the block IDs for the longest consecutive prefix of cache hits,
    /// and the number of tokens those blocks cover.
    ///
    /// The returned blocks are NOT yet touched (ref_count not incremented).
    /// The caller must call `touch()` before using them.
    ///
    /// Updates the hit/miss counters (one lookup). The scheduler uses
    /// [`Self::lookup_prefix_cache_hit`] + [`Self::record_prefix_lookup`]
    /// instead so a waiting sequence that is retried is counted only once,
    /// on successful admission.
    pub fn find_prefix_cache_hit(&mut self, block_hashes: &[BlockHash]) -> (Vec<BlockId>, usize) {
        let (hit_blocks, num_tokens) = self.lookup_prefix_cache_hit(block_hashes);
        if hit_blocks.is_empty() {
            self.prefix_cache_misses += 1;
        } else {
            self.prefix_cache_hits += 1;
            self.prefix_cache_hit_tokens += num_tokens as u64;
        }
        (hit_blocks, num_tokens)
    }

    /// Same lookup as [`Self::find_prefix_cache_hit`] without touching the
    /// counters. Returns nothing when prefix caching is disabled.
    pub fn lookup_prefix_cache_hit(&self, block_hashes: &[BlockHash]) -> (Vec<BlockId>, usize) {
        if !self.config.enable_prefix_cache {
            return (Vec::new(), 0);
        }

        let mut hit_blocks = Vec::new();
        let mut num_tokens = 0;

        for hash in block_hashes {
            if let Some(block_ids) = self.hash_map.get(hash) {
                // Find a block that still has its content (not been overwritten)
                let valid_block = block_ids.iter().find(|&&bid| {
                    let block = self.free_queue.get(bid);
                    block.block_hash.as_ref() == Some(hash)
                });

                if let Some(&block_id) = valid_block {
                    let block = self.free_queue.get(block_id);
                    hit_blocks.push(block_id);
                    num_tokens += block.num_tokens;
                } else {
                    break; // Chain broken — prefix cache hit ends here
                }
            } else {
                break; // No cache hit for this block
            }
        }

        (hit_blocks, num_tokens)
    }

    /// Record one prefix cache lookup: a hit if `hit_tokens > 0` (adds to the
    /// hit-token total), otherwise a miss.
    pub fn record_prefix_lookup(&mut self, hit_tokens: usize) {
        if hit_tokens > 0 {
            self.prefix_cache_hits += 1;
            self.prefix_cache_hit_tokens += hit_tokens as u64;
        } else {
            self.prefix_cache_misses += 1;
        }
    }

    /// Whether prefix caching is enabled for this pool.
    pub fn prefix_cache_enabled(&self) -> bool {
        self.config.enable_prefix_cache
    }

    /// Total tokens served from the prefix cache across all recorded hits.
    pub fn prefix_cache_hit_tokens(&self) -> u64 {
        self.prefix_cache_hit_tokens
    }

    /// Number of prefix cache lookups that found cached blocks.
    pub fn prefix_cache_hits(&self) -> u64 {
        self.prefix_cache_hits
    }

    /// Number of prefix cache lookups that found no cached blocks.
    pub fn prefix_cache_misses(&self) -> u64 {
        self.prefix_cache_misses
    }

    /// Prefix cache hit rate (0.0–1.0). Returns 0.0 if no lookups yet.
    pub fn prefix_cache_hit_rate(&self) -> f64 {
        let total = self.prefix_cache_hits + self.prefix_cache_misses;
        if total == 0 {
            return 0.0;
        }
        self.prefix_cache_hits as f64 / total as f64
    }

    /// Return the content hashes of all actively allocated blocks.
    ///
    /// Iterates all blocks and collects the `block_hash` for blocks where
    /// `ref_count > 0` and `block_hash` is `Some`. This gives the set of
    /// content hashes currently active in this worker's cache, useful for
    /// cache-aware load balancing.
    pub fn active_block_hashes(&self) -> Vec<BlockHash> {
        self.free_queue
            .iter_all()
            .filter(|b| b.ref_count > 0)
            .filter_map(|b| b.block_hash)
            .collect()
    }

    /// Clear all prefix cache entries without freeing blocks.
    ///
    /// Used when model weights change (e.g., RLHF) and all cached KV values
    /// become invalid.
    pub fn reset_prefix_cache(&mut self) {
        for block in self.free_queue.iter_all() {
            if let Some(hash) = block.block_hash {
                self.hash_map.remove(&hash, block.block_id);
            }
        }
        // Clear hashes (and host-tier metadata) on all blocks
        for i in 0..self.config.num_blocks {
            let b = self.free_queue.get_mut(i);
            b.block_hash = None;
            b.meta = None;
        }
        self.hash_map.clear();
        if let Some(sink) = self.demotion.as_mut() {
            sink.reset();
        }
    }

    /// Increment the reference count on a block (for CoW sharing).
    ///
    /// Unlike `touch`, this does NOT rescue the block from the free queue —
    /// it is only valid for blocks that are already allocated (ref_count > 0).
    pub fn increment_ref(&mut self, block_id: BlockId) {
        let block = self.free_queue.get_mut(block_id);
        debug_assert!(block.ref_count > 0, "increment_ref on free block {}", block_id);
        block.ref_count += 1;
    }

    /// Get the reference count of a block.
    pub fn ref_count(&self, block_id: BlockId) -> u32 {
        self.free_queue.get(block_id).ref_count
    }

    /// Copy-on-write: if the block has refcount > 1, allocate a fresh block
    /// and decrement the old block's refcount.
    ///
    /// Returns `Some(new_block_id)` if a copy was needed (the caller must
    /// copy the KV data from `block_id` to the returned block via the kernel
    /// backend). Returns `None` if the block is already exclusively owned
    /// (refcount == 1), meaning no copy is needed.
    pub fn cow_allocate(&mut self, block_id: BlockId) -> Option<BlockId> {
        let ref_count = self.free_queue.get(block_id).ref_count;
        if ref_count <= 1 {
            return None; // Already exclusively owned
        }

        // Allocate a fresh block
        let new_block_id = self.allocate(1)?.into_iter().next()?;

        // Decrement refcount on the shared block
        let old_block = self.free_queue.get_mut(block_id);
        old_block.ref_count -= 1;
        if old_block.ref_count == 0 {
            self.free_queue.append(block_id);
        }

        // Copy metadata to the new block
        let num_tokens = self.free_queue.get(block_id).num_tokens;
        self.free_queue.get_mut(new_block_id).num_tokens = num_tokens;

        Some(new_block_id)
    }

    /// Update the number of tokens stored in a block.
    pub fn set_block_tokens(&mut self, block_id: BlockId, num_tokens: usize) {
        self.free_queue.get_mut(block_id).num_tokens = num_tokens;
    }

    /// Get a block by ID (read-only).
    pub fn get_block(&self, block_id: BlockId) -> &KVCacheBlock {
        self.free_queue.get(block_id)
    }

    /// Offer a popped block to the demotion sink (hash AND meta required), then
    /// drop its hash. The sink runs BEFORE the hash is dropped.
    fn demote_then_evict(&mut self, block_id: BlockId) {
        if let Some(sink) = self.demotion.as_mut() {
            let b = self.free_queue.get(block_id);
            if let (Some(hash), Some(meta)) = (b.block_hash, b.meta.clone()) {
                sink.demote(block_id, hash, &meta);
            }
        }
        self.evict_cached_block(block_id);
    }

    /// Evict a cached block's hash entry (and metadata) before reusing the physical block.
    fn evict_cached_block(&mut self, block_id: BlockId) {
        let block = self.free_queue.get_mut(block_id);
        block.meta = None;
        if let Some(hash) = block.block_hash.take() {
            self.hash_map.remove(&hash, block_id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_config(num_blocks: usize) -> BlockPoolConfig {
        BlockPoolConfig {
            block_size: 16,
            num_blocks,
            enable_prefix_cache: true,
        }
    }

    #[test]
    fn test_basic_allocate_free() {
        let mut pool = BlockPool::new(test_config(4));
        assert_eq!(pool.num_free_blocks(), 4);

        let blocks = pool.allocate(2).unwrap();
        assert_eq!(blocks.len(), 2);
        assert_eq!(pool.num_free_blocks(), 2);
        assert_eq!(pool.num_allocated_blocks(), 2);

        pool.free(&blocks);
        assert_eq!(pool.num_free_blocks(), 4);
        assert_eq!(pool.num_allocated_blocks(), 0);
    }

    #[test]
    fn test_allocate_insufficient() {
        let mut pool = BlockPool::new(test_config(2));
        assert!(pool.allocate(3).is_none());
        assert_eq!(pool.num_free_blocks(), 2);
    }

    #[test]
    fn test_allocate_all_then_free() {
        let mut pool = BlockPool::new(test_config(3));
        let all = pool.allocate(3).unwrap();
        assert_eq!(pool.num_free_blocks(), 0);
        assert!(pool.allocate(1).is_none());

        pool.free(&all);
        assert_eq!(pool.num_free_blocks(), 3);
    }

    #[test]
    fn test_ref_count_shared_blocks() {
        let mut pool = BlockPool::new(test_config(4));
        let blocks = pool.allocate(2).unwrap();

        // Simulate two sequences sharing prefix blocks
        pool.touch(&blocks); // ref_count: 1 → 2

        // Free from one sequence
        pool.free(&blocks);
        // Still allocated (ref_count: 2 → 1)
        assert_eq!(pool.num_free_blocks(), 2); // Only the 2 unallocated blocks

        // Free from second sequence
        pool.free(&blocks);
        assert_eq!(pool.num_free_blocks(), 4);
    }

    #[test]
    fn test_prefix_cache_hit() {
        let mut pool = BlockPool::new(test_config(4));

        // Allocate 2 blocks and fill them
        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        let hash1 = BlockHash::from_tokens(&[4, 5, 6], Some(hash0));
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 16);
        pool.cache_block(blocks[0], hash0);
        pool.cache_block(blocks[1], hash1);

        // Free the blocks
        pool.free(&blocks);
        assert_eq!(pool.num_free_blocks(), 4);

        // Look up prefix — should find both blocks
        let (hit_blocks, num_tokens) = pool.find_prefix_cache_hit(&[hash0, hash1]);
        assert_eq!(hit_blocks.len(), 2);
        assert_eq!(num_tokens, 32);
        assert_eq!(hit_blocks[0], blocks[0]);
        assert_eq!(hit_blocks[1], blocks[1]);
    }

    #[test]
    fn test_prefix_cache_partial_hit() {
        let mut pool = BlockPool::new(test_config(4));

        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        let hash1 = BlockHash::from_tokens(&[4, 5, 6], Some(hash0));
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 16);
        pool.cache_block(blocks[0], hash0);
        pool.cache_block(blocks[1], hash1);
        pool.free(&blocks);

        // Look up with a different second block hash — only first matches
        let hash1_different = BlockHash::from_tokens(&[7, 8, 9], Some(hash0));
        let (hit_blocks, num_tokens) = pool.find_prefix_cache_hit(&[hash0, hash1_different]);
        assert_eq!(hit_blocks.len(), 1);
        assert_eq!(num_tokens, 16);
    }

    #[test]
    fn test_prefix_cache_eviction() {
        let mut pool = BlockPool::new(test_config(2));

        // Fill both blocks
        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        pool.set_block_tokens(blocks[0], 16);
        pool.cache_block(blocks[0], hash0);
        pool.free(&blocks);

        // Allocate all blocks again — evicts the cached hash
        let _new_blocks = pool.allocate(2).unwrap();

        // Cache hit should fail now
        let (hit_blocks, _) = pool.find_prefix_cache_hit(&[hash0]);
        assert!(hit_blocks.is_empty());
    }

    #[test]
    fn test_prefix_cache_touch_rescues_from_free() {
        let mut pool = BlockPool::new(test_config(4));

        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        pool.set_block_tokens(blocks[0], 16);
        pool.cache_block(blocks[0], hash0);
        pool.free(&blocks);

        assert_eq!(pool.num_free_blocks(), 4);

        // Touch the cached block — rescues it from the free queue
        let (hit_blocks, _) = pool.find_prefix_cache_hit(&[hash0]);
        pool.touch(&hit_blocks);

        // One block is now allocated (rescued), so only 3 free
        assert_eq!(pool.num_free_blocks(), 3);
    }

    #[test]
    fn test_reset_prefix_cache() {
        let mut pool = BlockPool::new(test_config(4));

        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        pool.cache_block(blocks[0], hash0);
        pool.free(&blocks);

        pool.reset_prefix_cache();

        let (hit_blocks, _) = pool.find_prefix_cache_hit(&[hash0]);
        assert!(hit_blocks.is_empty());
    }

    #[test]
    fn test_can_allocate() {
        let mut pool = BlockPool::new(test_config(3));
        assert!(pool.can_allocate(3));
        assert!(!pool.can_allocate(4));

        let _blocks = pool.allocate(2).unwrap();
        assert!(pool.can_allocate(1));
        assert!(!pool.can_allocate(2));
    }

    #[test]
    fn test_increment_ref() {
        let mut pool = BlockPool::new(test_config(4));
        let blocks = pool.allocate(2).unwrap();
        assert_eq!(pool.ref_count(blocks[0]), 1);

        pool.increment_ref(blocks[0]);
        assert_eq!(pool.ref_count(blocks[0]), 2);

        // Freeing once should not return to free queue (refcount 2 → 1)
        pool.free(&[blocks[0]]);
        assert_eq!(pool.ref_count(blocks[0]), 1);
        assert_eq!(pool.num_free_blocks(), 2); // only the 2 unallocated blocks

        // Freeing again returns to free queue (refcount 1 → 0)
        pool.free(&[blocks[0]]);
        assert_eq!(pool.num_free_blocks(), 3);
    }

    #[test]
    fn test_cow_allocate_shared_block() {
        let mut pool = BlockPool::new(test_config(4));
        let blocks = pool.allocate(2).unwrap();
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 10);

        // Share block 1 (refcount 1 → 2)
        pool.increment_ref(blocks[1]);
        assert_eq!(pool.ref_count(blocks[1]), 2);

        // CoW on shared block — should allocate a new block
        let new_id = pool.cow_allocate(blocks[1]).unwrap();
        assert_ne!(new_id, blocks[1]);

        // Old block refcount decremented (2 → 1)
        assert_eq!(pool.ref_count(blocks[1]), 1);
        // New block has refcount 1 and inherited num_tokens
        assert_eq!(pool.ref_count(new_id), 1);
        assert_eq!(pool.get_block(new_id).num_tokens, 10);
    }

    #[test]
    fn test_cow_allocate_exclusive_block() {
        let mut pool = BlockPool::new(test_config(4));
        let blocks = pool.allocate(2).unwrap();

        // CoW on exclusively owned block — no copy needed
        assert!(pool.cow_allocate(blocks[0]).is_none());
    }

    #[test]
    fn test_cow_allocate_no_free_blocks() {
        let mut pool = BlockPool::new(test_config(2));
        let blocks = pool.allocate(2).unwrap();
        pool.increment_ref(blocks[0]);

        // All blocks allocated, CoW should fail
        assert!(pool.cow_allocate(blocks[0]).is_none());
    }

    #[test]
    fn test_lookup_does_not_count_and_record_tracks_hit_tokens() {
        let mut pool = BlockPool::new(test_config(8));
        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        let hash1 = BlockHash::from_tokens(&[4, 5, 6], Some(hash0));
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 16);
        pool.cache_block(blocks[0], hash0);
        pool.cache_block(blocks[1], hash1);
        pool.free(&blocks);

        // Uncounted lookup (retries of a waiting sequence must not count)
        for _ in 0..3 {
            let (hit, tokens) = pool.lookup_prefix_cache_hit(&[hash0, hash1]);
            assert_eq!(hit.len(), 2);
            assert_eq!(tokens, 32);
        }
        assert_eq!(pool.prefix_cache_hits(), 0);
        assert_eq!(pool.prefix_cache_misses(), 0);
        assert_eq!(pool.prefix_cache_hit_tokens(), 0);

        pool.record_prefix_lookup(32);
        pool.record_prefix_lookup(16);
        pool.record_prefix_lookup(0);
        assert_eq!(pool.prefix_cache_hits(), 2);
        assert_eq!(pool.prefix_cache_misses(), 1);
        assert_eq!(pool.prefix_cache_hit_tokens(), 48);

        // Counted lookup also accumulates hit tokens
        let _ = pool.find_prefix_cache_hit(&[hash0]);
        assert_eq!(pool.prefix_cache_hit_tokens(), 64);
    }

    #[test]
    fn test_lookup_disabled_returns_nothing() {
        let mut cfg = test_config(4);
        cfg.enable_prefix_cache = false;
        let pool = BlockPool::new(cfg);
        let h = BlockHash::from_tokens(&[1], None);
        assert!(pool.lookup_prefix_cache_hit(&[h]).0.is_empty());
        assert!(!pool.prefix_cache_enabled());
    }

    #[test]
    fn test_prefix_cache_hit_rate_tracking() {
        let mut pool = BlockPool::new(test_config(8));
        assert_eq!(pool.prefix_cache_hits(), 0);
        assert_eq!(pool.prefix_cache_misses(), 0);
        assert_eq!(pool.prefix_cache_hit_rate(), 0.0);

        // Allocate, cache, and free 2 blocks
        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        let hash1 = BlockHash::from_tokens(&[4, 5, 6], Some(hash0));
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 16);
        pool.cache_block(blocks[0], hash0);
        pool.cache_block(blocks[1], hash1);
        pool.free(&blocks);

        // Lookup with matching hashes → hit
        let (hit, _) = pool.find_prefix_cache_hit(&[hash0, hash1]);
        assert_eq!(hit.len(), 2);
        assert_eq!(pool.prefix_cache_hits(), 1);
        assert_eq!(pool.prefix_cache_misses(), 0);
        assert_eq!(pool.prefix_cache_hit_rate(), 1.0);

        // Lookup with non-matching hash → miss
        let unknown = BlockHash::from_tokens(&[99, 98, 97], None);
        let (hit, _) = pool.find_prefix_cache_hit(&[unknown]);
        assert!(hit.is_empty());
        assert_eq!(pool.prefix_cache_hits(), 1);
        assert_eq!(pool.prefix_cache_misses(), 1);
        assert_eq!(pool.prefix_cache_hit_rate(), 0.5);
    }

    #[test]
    fn test_prefix_cache_hit_rate_disabled() {
        let config = BlockPoolConfig {
            block_size: 16,
            num_blocks: 4,
            enable_prefix_cache: false,
        };
        let mut pool = BlockPool::new(config);

        // Lookups on disabled cache always miss
        let hash = BlockHash::from_tokens(&[1, 2, 3], None);
        let (hit, _) = pool.find_prefix_cache_hit(&[hash]);
        assert!(hit.is_empty());
        assert_eq!(pool.prefix_cache_misses(), 1);
        assert_eq!(pool.prefix_cache_hit_rate(), 0.0);
    }

    #[test]
    fn test_active_block_hashes_returns_allocated_only() {
        let mut pool = BlockPool::new(test_config(4));

        // Allocate 2 blocks and cache hashes on them
        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        let hash1 = BlockHash::from_tokens(&[4, 5, 6], Some(hash0));
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 16);
        pool.cache_block(blocks[0], hash0);
        pool.cache_block(blocks[1], hash1);

        // Both blocks are allocated (ref_count > 0) with hashes
        let active = pool.active_block_hashes();
        assert_eq!(active.len(), 2);
        assert!(active.contains(&hash0));
        assert!(active.contains(&hash1));
    }

    #[test]
    fn test_active_block_hashes_empty_after_free() {
        let mut pool = BlockPool::new(test_config(4));

        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        let hash1 = BlockHash::from_tokens(&[4, 5, 6], Some(hash0));
        pool.set_block_tokens(blocks[0], 16);
        pool.set_block_tokens(blocks[1], 16);
        pool.cache_block(blocks[0], hash0);
        pool.cache_block(blocks[1], hash1);

        // Free all -- ref_count drops to 0
        pool.free(&blocks);

        // No active blocks
        let active = pool.active_block_hashes();
        assert!(active.is_empty(), "active_block_hashes should be empty after freeing all sequences");
    }

    #[test]
    fn test_active_block_hashes_excludes_unhashed() {
        let mut pool = BlockPool::new(test_config(4));

        // Allocate 2 blocks but only hash one
        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        pool.set_block_tokens(blocks[0], 16);
        pool.cache_block(blocks[0], hash0);
        // blocks[1] has no hash

        let active = pool.active_block_hashes();
        assert_eq!(active.len(), 1);
        assert!(active.contains(&hash0));
    }

    #[test]
    fn test_no_prefix_cache() {
        let config = BlockPoolConfig {
            block_size: 16,
            num_blocks: 4,
            enable_prefix_cache: false,
        };
        let mut pool = BlockPool::new(config);

        let blocks = pool.allocate(2).unwrap();
        let hash0 = BlockHash::from_tokens(&[1, 2, 3], None);
        pool.cache_block(blocks[0], hash0); // should be a no-op
        pool.free(&blocks);

        let (hit_blocks, _) = pool.find_prefix_cache_hit(&[hash0]);
        assert!(hit_blocks.is_empty());
    }

    // ─── Demotion sink (16-09) ──────────────────────────────────────────

    use std::sync::Mutex;

    type Calls = Arc<Mutex<Vec<(BlockId, BlockHash, BlockMeta)>>>;

    struct Rec(Calls, Arc<Mutex<usize>>);
    impl DemotionSink for Rec {
        fn demote(&mut self, block_id: BlockId, hash: BlockHash, meta: &BlockMeta) {
            self.0.lock().unwrap().push((block_id, hash, meta.clone()));
        }
        fn reset(&mut self) {
            *self.1.lock().unwrap() += 1;
        }
    }

    fn rec_pool(n: usize) -> (BlockPool, Calls, Arc<Mutex<usize>>) {
        let mut pool = BlockPool::new(test_config(n));
        let calls: Calls = Arc::default();
        let resets = Arc::new(Mutex::new(0));
        pool.set_demotion_sink(Some(Box::new(Rec(calls.clone(), resets.clone()))));
        (pool, calls, resets)
    }

    fn m(i: u32) -> Arc<BlockMeta> {
        Arc::new(BlockMeta { salt_id: 0, parent: None, tokens: (0..16).map(|t| t + i * 100).collect() })
    }

    #[test]
    fn demotion_called_before_hash_drop() {
        let (mut pool, calls, _) = rec_pool(4);
        let b = pool.allocate(2).unwrap();
        assert_eq!(b, vec![0, 1]);
        let h1 = BlockHash::from_tokens(&[1, 2, 3], None);
        pool.set_block_tokens(1, 16);
        pool.cache_block_with_meta(1, h1, m(1));
        pool.free(&b);
        assert!(calls.lock().unwrap().is_empty(), "free never demotes");
        let all = pool.allocate(4).unwrap();
        assert_eq!(all.len(), 4);
        let c = calls.lock().unwrap();
        assert_eq!(c.len(), 1, "exactly the hashed+meta block");
        assert_eq!((c[0].0, c[0].1), (1, h1));
        assert_eq!(c[0].2, *m(1));
        drop(c);
        assert_eq!(pool.get_block(1).block_hash, None);
        assert!(pool.get_block(1).meta.is_none());
        assert!(pool.lookup_prefix_cache_hit(&[h1]).0.is_empty(), "hash_map has no h1");
    }

    #[test]
    fn demotion_skips_unhashed() {
        let (mut pool, calls, _) = rec_pool(4);
        let b = pool.allocate(3).unwrap();
        // Block 0: legacy cache_block (hash, no meta). Block 1: nothing. Block 2: meta
        // set then legacy re-cache (meta cleared).
        pool.cache_block(0, BlockHash(10));
        pool.cache_block_with_meta(2, BlockHash(12), m(2));
        pool.cache_block(2, BlockHash(13));
        assert!(pool.block_meta(2).is_none(), "legacy cache_block clears meta");
        pool.free(&b);
        pool.allocate(4).unwrap();
        assert!(calls.lock().unwrap().is_empty());
    }

    #[test]
    fn demotion_rescued_block_not_offered() {
        // A cached block rescued by touch() (prefix hit) is not popped, so not demoted.
        let (mut pool, calls, _) = rec_pool(4);
        let b = pool.allocate(1).unwrap();
        pool.cache_block_with_meta(b[0], BlockHash(7), m(7));
        pool.free(&b);
        pool.touch(&b);
        pool.allocate(3).unwrap();
        assert!(calls.lock().unwrap().is_empty());
        assert_eq!(pool.get_block(b[0]).block_hash, Some(BlockHash(7)));
    }

    #[test]
    fn demotion_cow_path() {
        let (mut pool, calls, _) = rec_pool(3);
        let b = pool.allocate(2).unwrap();
        pool.cache_block_with_meta(b[1], BlockHash(21), m(21));
        pool.free(&b[1..]);
        pool.touch(&b[..1]); // block 0 shared: ref 2
        // Free queue is [2, 1]: take 2 so the hashed block 1 is the LRU head.
        let other = pool.allocate(1).unwrap();
        assert_eq!(other, vec![2]);
        let new = pool.cow_allocate(b[0]).expect("cow copy");
        assert_eq!(new, 1);
        let c = calls.lock().unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].0, c[0].1), (1, BlockHash(21)));
    }

    #[test]
    fn cache_block_replaces_meta() {
        let (mut pool, calls, _) = rec_pool(2);
        let b = pool.allocate(1).unwrap();
        pool.cache_block_with_meta(b[0], BlockHash(1), m(1));
        pool.cache_block_with_meta(b[0], BlockHash(2), m(2));
        assert_eq!(*pool.block_meta(b[0]).unwrap(), *m(2));
        assert!(pool.lookup_prefix_cache_hit(&[BlockHash(1)]).0.is_empty());
        pool.free(&b);
        pool.allocate(2).unwrap();
        let c = calls.lock().unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!((c[0].1, c[0].2.clone()), (BlockHash(2), (*m(2)).clone()));
        drop(c);
        assert!(pool.block_meta(b[0]).is_none(), "evict clears meta");
        assert!(pool.get_block(b[0]).block_hash.is_none(), "evict clears hash");
    }

    #[test]
    fn cache_block_with_meta_disabled_prefix_cache() {
        let mut pool = BlockPool::new(BlockPoolConfig { block_size: 16, num_blocks: 2, enable_prefix_cache: false });
        let b = pool.allocate(1).unwrap();
        pool.cache_block_with_meta(b[0], BlockHash(1), m(1));
        assert!(pool.block_meta(b[0]).is_none());
        assert!(pool.get_block(b[0]).block_hash.is_none());
    }

    #[test]
    fn reset_clears_meta() {
        let (mut pool, calls, resets) = rec_pool(4);
        let b = pool.allocate(2).unwrap();
        pool.cache_block_with_meta(b[0], BlockHash(1), m(1));
        pool.cache_block_with_meta(b[1], BlockHash(2), m(2));
        pool.free(&b);
        pool.reset_prefix_cache();
        assert_eq!(*resets.lock().unwrap(), 1, "sink reset with the prefix cache");
        for i in 0..4 {
            assert!(pool.get_block(i).meta.is_none());
            assert!(pool.get_block(i).block_hash.is_none());
        }
        pool.allocate(4).unwrap();
        assert!(calls.lock().unwrap().is_empty(), "no stale meta reaches the sink");
    }

    #[test]
    fn host_kv_sink_roundtrip() {
        use crate::serving::host_kv::copier::RecordingCopier;
        let rt = test_support::cpu_host_runtime(4, 8);
        let mut pool = BlockPool::new(test_config(4));
        pool.set_demotion_sink(Some(Box::new(HostKvSink(rt.clone()))));
        assert!(pool.has_demotion_sink());
        let b = pool.allocate(2).unwrap();
        let h1 = BlockHash(0xABC);
        pool.cache_block_with_meta(b[1], h1, m(1));
        pool.free(&b);
        pool.allocate(4).unwrap();
        let mut g = rt.lock().unwrap();
        assert!(g.tier.contains(h1));
        let s = g.tier.slot(g.tier.slot_of(h1).unwrap());
        let host = unsafe { std::slice::from_raw_parts(s.ptr, s.len) }.to_vec();
        let any: &mut dyn std::any::Any = &mut *g.copier;
        let rc = any.downcast_mut::<RecordingCopier>().unwrap();
        assert_eq!(host, rc.device_blocks[b[1]], "fake device bytes demoted");
        assert_eq!(rc.d2h_calls, vec![vec![b[1]]]);
        assert_eq!(g.tier.stats().snapshot().demoted_blocks, 1);
        drop(g);
        // Prefix-cache reset clears the tier through the sink.
        pool.reset_prefix_cache();
        assert_eq!(rt.lock().unwrap().tier.len(), 0);
    }

    #[test]
    fn host_kv_sink_poisoned_lock_is_skip() {
        let rt = test_support::cpu_host_runtime(4, 8);
        let r2 = rt.clone();
        let _ = std::thread::spawn(move || {
            let _g = r2.lock().unwrap();
            panic!("poison");
        })
        .join();
        assert!(rt.is_poisoned());
        let mut pool = BlockPool::new(test_config(2));
        pool.set_demotion_sink(Some(Box::new(HostKvSink(rt))));
        let b = pool.allocate(1).unwrap();
        pool.cache_block_with_meta(b[0], BlockHash(5), m(5));
        pool.free(&b);
        assert_eq!(pool.allocate(2).unwrap().len(), 2, "allocation never fails");
    }
}

/// Test helpers shared with the kv_cache and scheduler tests.
#[cfg(test)]
pub(crate) mod test_support {
    use candle_core::Device;

    use crate::serving::host_kv::copier::RecordingCopier;
    use crate::serving::host_kv::{HostKvConfig, HostKvRuntime, HostKvTier, SharedHostKv, SlotLayout, TierNamespace};
    use crate::serving::host_ram::HostRamAccountant;

    /// Slot bytes of the test layout.
    pub const SLOT: u64 = 8192;

    pub fn layout() -> SlotLayout {
        SlotLayout::new(2, vec![2048, 2048])
    }

    /// CPU-heap tier of `budget_slots` 8 KiB slots (chunks of 4 slots) over a
    /// RecordingCopier with `num_blocks` fake device blocks.
    pub fn cpu_host_runtime(num_blocks: usize, budget_slots: u64) -> SharedHostKv {
        let cfg = HostKvConfig {
            budget_bytes: budget_slots * SLOT,
            chunk_bytes: 4 * SLOT,
            want_pinned: false,
            max_pinned_fraction: 0.25,
        };
        let acct = HostRamAccountant::shared_simulated(0, None, 1 << 40);
        let tier = HostKvTier::new(TierNamespace(16), layout(), cfg, acct, &Device::Cpu);
        let copier = RecordingCopier::new(layout(), num_blocks);
        HostKvRuntime::new(tier, Box::new(copier)).into_shared()
    }
}
