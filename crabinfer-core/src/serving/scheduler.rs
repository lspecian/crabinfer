//! Token-budget continuous batching scheduler.
//!
//! Follows vLLM V1's unified scheduling approach:
//! - No separate prefill/decode phases — a single token budget per step
//! - Running sequences get 1 token each (decode)
//! - New sequences consume remaining budget (prefill, possibly chunked)
//! - Supports SWAPPED state for GPU↔CPU KV cache block transfer (CUDA)
//! - Preemption either frees blocks (prefix cache recovery) or swaps to CPU

use std::collections::{HashMap, VecDeque};

use super::block::BlockHash;
use super::kv_cache::{KVCacheConfig, KVCacheManager};
use super::sequence::{FinishReason, SeqId, Sequence, SequenceStatus};

/// Scheduler configuration.
#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    /// Maximum number of tokens to schedule in a single step.
    /// This is the total budget for all sequences (prefill + decode).
    pub max_num_batched_tokens: usize,

    /// Maximum number of sequences that can be in RUNNING state simultaneously.
    pub max_num_seqs: usize,

    /// KV cache configuration (passed through to the KV cache manager).
    pub kv_cache: KVCacheConfig,

    /// Low watermark: fraction of total KV cache blocks (0.0–1.0).
    /// When usage exceeds this, stop admitting new prefills.
    pub watermark_low: f64,

    /// High watermark: fraction of total KV cache blocks (0.0–1.0).
    /// When usage exceeds this, begin aggressive preemption of newest sequences.
    pub watermark_high: f64,
}

impl SchedulerConfig {
    /// Create a config with sensible defaults for the given KV cache config.
    pub fn new(kv_cache: KVCacheConfig) -> Self {
        Self {
            max_num_batched_tokens: 2048,
            max_num_seqs: 64,
            kv_cache,
            watermark_low: 0.80,
            watermark_high: 0.95,
        }
    }
}

/// Per-sequence scheduling decision for a single step.
#[derive(Debug)]
pub struct ScheduledSequence {
    /// Sequence ID.
    pub seq_id: SeqId,
    /// Number of tokens to process for this sequence in this step.
    pub num_tokens: usize,
    /// Whether this is the first time this sequence is being scheduled.
    /// The engine loop uses this to know it needs the full input data.
    pub is_first_schedule: bool,
}

/// Output of a single scheduling step.
#[derive(Debug)]
pub struct SchedulerOutput {
    /// Sequences to run in this step, with their token counts.
    pub scheduled: Vec<ScheduledSequence>,

    /// Sequences that just finished (EOS, max tokens, stop, cancelled).
    pub finished: Vec<SeqId>,

    /// Sequences preempted to free memory.
    pub preempted: Vec<SeqId>,

    /// GPU block IDs to swap out to CPU (GPU→CPU copy needed before forward pass).
    pub blocks_to_swap_out: Vec<(SeqId, Vec<super::block::BlockId>)>,

    /// Sequences to swap in from CPU (CPU→GPU copy needed before forward pass).
    pub blocks_to_swap_in: Vec<(SeqId, Vec<super::block::BlockId>)>,

    /// Total number of tokens to process in this step.
    pub total_tokens: usize,
}

impl SchedulerOutput {
    fn empty() -> Self {
        Self {
            scheduled: Vec::new(),
            finished: Vec::new(),
            preempted: Vec::new(),
            blocks_to_swap_out: Vec::new(),
            blocks_to_swap_in: Vec::new(),
            total_tokens: 0,
        }
    }

    /// Whether there's anything to do in this step.
    pub fn is_empty(&self) -> bool {
        self.scheduled.is_empty()
    }

    /// Number of sequences scheduled.
    pub fn num_scheduled(&self) -> usize {
        self.scheduled.len()
    }
}

/// Salted hash chain for prompt blocks `[from_block, to_block)`.
///
/// The single hashing path shared by admission-time lookup and
/// `register_completed_blocks`, so both produce identical hashes. `prev` is the
/// hash of block `from_block - 1` (None when `from_block == 0`). `kv_tag` is
/// the KV-mode tag (`KvCacheSpec::hash_tag()`, 0 for float caches).
fn salted_block_hash_chain(
    prompt_tokens: &[u32],
    block_size: usize,
    salt: Option<&str>,
    kv_tag: u64,
    prev: Option<BlockHash>,
    from_block: usize,
    to_block: usize,
) -> Vec<BlockHash> {
    let mut prev = prev;
    let to_block = to_block.min(prompt_tokens.len() / block_size);
    (from_block..to_block)
        .map(|block_idx| {
            let start = block_idx * block_size;
            let hash = BlockHash::from_tokens_keyed(
                &prompt_tokens[start..start + block_size],
                prev,
                salt,
                kv_tag,
            );
            prev = Some(hash);
            hash
        })
        .collect()
}

/// Token-budget continuous batching scheduler.
///
/// Manages the lifecycle of sequences from arrival through completion,
/// coordinating KV cache allocation and the per-step token budget.
pub struct Scheduler {
    config: SchedulerConfig,

    /// KV cache manager for block allocation.
    kv_cache: KVCacheManager,

    /// Sequences waiting to be scheduled (FCFS queue).
    waiting: VecDeque<SeqId>,

    /// Currently running sequences.
    running: Vec<SeqId>,

    /// Sequences whose KV cache blocks are swapped out to CPU.
    swapped: Vec<SeqId>,

    /// All sequences by ID (includes waiting, running, swapped, and recently finished).
    sequences: HashMap<SeqId, Sequence>,

    /// Monotonic counter for arrival ordering.
    next_arrival_order: u64,

    /// Monotonic counter for sequence IDs.
    next_seq_id: SeqId,

    /// KV-mode tag mixed into block hashes (0 = float KV, legacy hashes).
    kv_hash_tag: u64,
}

impl Scheduler {
    /// Create a new scheduler.
    pub fn new(config: SchedulerConfig) -> Self {
        let kv_cache = KVCacheManager::new(&config.kv_cache);
        Self {
            config,
            kv_cache,
            waiting: VecDeque::new(),
            running: Vec::new(),
            swapped: Vec::new(),
            sequences: HashMap::new(),
            next_arrival_order: 0,
            next_seq_id: 1,
            kv_hash_tag: 0,
        }
    }

    /// Set the KV-mode block-hash tag (`KvCacheSpec::hash_tag()`). Must be set
    /// before any request is admitted; 0 keeps the legacy float-KV hashes.
    pub fn set_kv_hash_tag(&mut self, tag: u64) {
        self.kv_hash_tag = tag;
    }

    /// The KV-mode block-hash tag in use.
    pub fn kv_hash_tag(&self) -> u64 {
        self.kv_hash_tag
    }

    /// Add a new request to the scheduler.
    ///
    /// Returns the assigned sequence ID. The sequence is placed in the
    /// WAITING queue and will be scheduled when resources are available.
    pub fn add_request(
        &mut self,
        prompt_tokens: Vec<u32>,
        sampling_params: super::sequence::SamplingParams,
    ) -> SeqId {
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;

        let arrival_order = self.next_arrival_order;
        self.next_arrival_order += 1;

        let seq = Sequence::new(seq_id, prompt_tokens, sampling_params, arrival_order);
        self.sequences.insert(seq_id, seq);
        self.waiting.push_back(seq_id);

        seq_id
    }

    /// Cancel a sequence (client disconnected).
    ///
    /// If running, it will be finished at the next schedule() call.
    /// If waiting, it's removed from the queue immediately.
    pub fn cancel_request(&mut self, seq_id: SeqId) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            match seq.status {
                SequenceStatus::Waiting => {
                    seq.status = SequenceStatus::Finished(FinishReason::Cancelled);
                    self.waiting.retain(|&id| id != seq_id);
                }
                SequenceStatus::Running => {
                    seq.status = SequenceStatus::Finished(FinishReason::Cancelled);
                    // Will be cleaned up in the next schedule() call
                }
                SequenceStatus::Swapped => {
                    seq.status = SequenceStatus::Finished(FinishReason::Cancelled);
                    self.swapped.retain(|&id| id != seq_id);
                    // The engine loop should discard swap space via SwapManager::discard()
                }
                SequenceStatus::Finished(_) => {
                    // Already finished, nothing to do
                }
            }
        }
    }

    /// Get a reference to a sequence by ID.
    pub fn get_sequence(&self, seq_id: SeqId) -> Option<&Sequence> {
        self.sequences.get(&seq_id)
    }

    /// Get a mutable reference to a sequence by ID.
    pub fn get_sequence_mut(&mut self, seq_id: SeqId) -> Option<&mut Sequence> {
        self.sequences.get_mut(&seq_id)
    }

    /// Remove a finished sequence from the scheduler, returning it.
    ///
    /// This frees the sequence's memory. Call this after the engine loop
    /// has sent all pending output tokens to the client.
    pub fn remove_finished(&mut self, seq_id: SeqId) -> Option<Sequence> {
        if let Some(seq) = self.sequences.get(&seq_id) {
            if seq.is_finished() {
                return self.sequences.remove(&seq_id);
            }
        }
        None
    }

    /// Number of waiting sequences.
    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    /// Number of running sequences.
    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    /// Number of free KV cache blocks.
    pub fn num_free_blocks(&self) -> usize {
        self.kv_cache.num_free_blocks()
    }

    /// Total number of KV cache blocks.
    pub fn num_total_blocks(&self) -> usize {
        self.kv_cache.num_total_blocks()
    }

    /// Prefix cache hit rate (0.0–1.0).
    pub fn prefix_cache_hit_rate(&self) -> f64 {
        self.kv_cache.prefix_cache_hit_rate()
    }

    /// Return the content hashes of all actively allocated KV cache blocks.
    ///
    /// Used for cache-aware routing: external load balancers can compare
    /// a request's prefix hashes against each worker's active hashes.
    pub fn active_block_hashes(&self) -> Vec<super::block::BlockHash> {
        self.kv_cache.active_block_hashes()
    }

    /// Current KV cache usage ratio (0.0 = empty, 1.0 = full).
    pub fn kv_cache_usage_ratio(&self) -> f64 {
        let total = self.kv_cache.num_total_blocks();
        if total == 0 {
            return 0.0;
        }
        let used = total - self.kv_cache.num_free_blocks();
        used as f64 / total as f64
    }

    /// Whether KV cache usage is above the low watermark (stop new prefills).
    pub fn above_low_watermark(&self) -> bool {
        self.kv_cache_usage_ratio() >= self.config.watermark_low
    }

    /// Whether KV cache usage is above the high watermark (aggressive preemption).
    pub fn above_high_watermark(&self) -> bool {
        self.kv_cache_usage_ratio() >= self.config.watermark_high
    }

    /// Block size (tokens per block).
    pub fn block_size(&self) -> usize {
        self.kv_cache.block_size()
    }

    /// Number of swapped sequences.
    pub fn num_swapped(&self) -> usize {
        self.swapped.len()
    }

    /// Whether the scheduler has any work (waiting, running, or swapped sequences).
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty() || !self.swapped.is_empty()
    }

    /// Execute one scheduling step.
    ///
    /// Algorithm (vLLM V1 unified token-budget):
    /// 1. Collect finished sequences from RUNNING set
    /// 2. Schedule RUNNING sequences (1 token each for decode)
    /// 3. If allocation fails for a running sequence, preempt the newest
    /// 4. Schedule WAITING sequences with remaining token budget (prefill)
    /// 5. Return the scheduling decision
    pub fn schedule(&mut self) -> SchedulerOutput {
        let mut output = SchedulerOutput::empty();

        // Step 1: Collect finished sequences and free their blocks
        self.collect_finished(&mut output);

        // Step 2: Schedule running sequences (decode: 1 token each)
        let mut remaining_budget = self.config.max_num_batched_tokens;
        let mut remaining_seqs = self.config.max_num_seqs;
        self.schedule_running(&mut output, &mut remaining_budget, &mut remaining_seqs);

        // Step 3: Schedule waiting sequences (prefill) with remaining budget
        self.schedule_waiting(&mut output, &mut remaining_budget, &mut remaining_seqs);

        // Compute total tokens
        output.total_tokens = output.scheduled.iter().map(|s| s.num_tokens).sum();

        output
    }

    /// Collect finished sequences from the RUNNING set and free their blocks.
    fn collect_finished(&mut self, output: &mut SchedulerOutput) {
        let mut still_running = Vec::with_capacity(self.running.len());

        for &seq_id in &self.running {
            let is_finished = self
                .sequences
                .get(&seq_id)
                .map_or(true, |s| s.is_finished());

            if is_finished {
                // Free KV cache blocks
                if let Some(seq) = self.sequences.get_mut(&seq_id) {
                    self.kv_cache.free(&mut seq.blocks);
                }
                output.finished.push(seq_id);
            } else {
                still_running.push(seq_id);
            }
        }

        self.running = still_running;
    }

    /// Schedule running sequences for decode (1 token each).
    ///
    /// If a running sequence needs a new KV cache block and allocation
    /// fails, preempt the lowest-priority (highest numeric priority value)
    /// running sequence, breaking ties by newest arrival.
    /// When above the high watermark, aggressively preempt lowest-priority
    /// sequences to bring memory usage back below the threshold.
    fn schedule_running(
        &mut self,
        output: &mut SchedulerOutput,
        remaining_budget: &mut usize,
        remaining_seqs: &mut usize,
    ) {
        // Sort running by (priority ASC, arrival_order ASC).
        // Lower priority value = higher importance = scheduled first.
        // Oldest arrivals at same priority = scheduled first.
        self.running.sort_by_key(|&id| {
            self.sequences
                .get(&id)
                .map_or((i32::MAX, u64::MAX), |s| {
                    (s.sampling_params.priority, s.arrival_order)
                })
        });

        // High watermark: aggressively preempt lowest-priority sequences.
        // Work backwards (lowest priority / newest first) until we drop below threshold.
        if self.above_high_watermark() {
            let mut high_wm_preempted = Vec::new();
            // Iterate in reverse (lowest priority / newest arrivals preempted first)
            let running_rev: Vec<SeqId> = self.running.iter().copied().rev().collect();
            for seq_id in running_rev {
                if !self.above_high_watermark() {
                    break;
                }
                self.preempt_sequence(seq_id);
                high_wm_preempted.push(seq_id);
            }
            // Remove preempted sequences from running list
            self.running.retain(|id| !high_wm_preempted.contains(id));
            output.preempted.extend(high_wm_preempted);
        }

        let mut preempted = Vec::new();
        let running_snapshot: Vec<SeqId> = self.running.clone();

        // Two passes over the priority-ordered running set: decode sequences
        // first (1 token each), then sequences still in a chunked prefill, which
        // take min(uncomputed, remaining budget) tokens. Decode never starves
        // behind a long prompt.
        for pass_prefill in [false, true] {
            for &seq_id in &running_snapshot {
                if *remaining_budget == 0 || *remaining_seqs == 0 {
                    break;
                }
                if preempted.contains(&seq_id) {
                    continue;
                }

                let seq = match self.sequences.get_mut(&seq_id) {
                    Some(s) => s,
                    None => continue,
                };

                // Prefill continuation: uncomputed tokens beyond the one
                // pending decode token.
                let num_uncomputed = seq.num_uncomputed_tokens();
                let in_prefill = num_uncomputed > 1 || seq.is_prefill();
                if in_prefill != pass_prefill {
                    continue;
                }
                let num_tokens = if in_prefill {
                    num_uncomputed.min(*remaining_budget)
                } else {
                    1
                };
                if num_tokens == 0 {
                    continue;
                }

                // Try to allocate KV cache slots for the new tokens
                let alloc_result = self.kv_cache.allocate_slots(
                    &mut seq.blocks,
                    num_tokens,
                    None,
                );

                if alloc_result.is_some() {
                    output.scheduled.push(ScheduledSequence {
                        seq_id,
                        num_tokens,
                        is_first_schedule: false,
                    });
                    *remaining_budget = remaining_budget.saturating_sub(num_tokens);
                    *remaining_seqs = remaining_seqs.saturating_sub(1);
                } else {
                    // Cannot allocate — preempt this sequence.
                    // vLLM V1 preempts by freeing all blocks; prefix cache recovers.
                    self.preempt_sequence(seq_id);
                    preempted.push(seq_id);
                }
            }
        }

        // Running sequences not scheduled this step (budget / max_num_seqs
        // exhausted) stay RUNNING with their blocks; only preempted ones leave.
        self.running = running_snapshot
            .into_iter()
            .filter(|id| !preempted.contains(id))
            .collect();
        output.preempted.extend(preempted);
    }

    /// Schedule waiting sequences for prefill with the remaining token budget.
    ///
    /// Sorts the waiting queue by priority (lower value = higher importance)
    /// before scheduling, so high-priority requests are prefilled first.
    fn schedule_waiting(
        &mut self,
        output: &mut SchedulerOutput,
        remaining_budget: &mut usize,
        remaining_seqs: &mut usize,
    ) {
        // Watermark check: stop admitting new prefills when above low watermark
        if self.above_low_watermark() {
            return;
        }

        // Sort waiting queue by (priority ASC, arrival_order ASC)
        // so higher-priority requests are scheduled first.
        let waiting_vec: Vec<SeqId> = self.waiting.drain(..).collect();
        let mut sorted: Vec<SeqId> = waiting_vec;
        sorted.sort_by_key(|&id| {
            self.sequences
                .get(&id)
                .map_or((i32::MAX, u64::MAX), |s| {
                    (s.sampling_params.priority, s.arrival_order)
                })
        });
        self.waiting = sorted.into_iter().collect();

        let mut newly_running = Vec::new();

        while let Some(&seq_id) = self.waiting.front() {
            if *remaining_budget == 0 || *remaining_seqs == 0 {
                break;
            }

            let seq = match self.sequences.get(&seq_id) {
                Some(s) => s,
                None => {
                    self.waiting.pop_front();
                    continue;
                }
            };

            // Admission-time prefix cache lookup: a sequence with no computed KV
            // (new, or preempted and freed) reuses cached full prompt blocks.
            let fresh_admission = seq.num_computed_tokens() == 0;
            let (hit_blocks, hit_hashes) = if fresh_admission {
                self.lookup_prefix_cache(seq_id)
            } else {
                (Vec::new(), Vec::new())
            };
            let seq = &self.sequences[&seq_id];
            let block_size = self.kv_cache.block_size();
            let hit_tokens = hit_blocks.len() * block_size;

            // How many tokens does this sequence need to process?
            let num_uncomputed = seq.num_uncomputed_tokens().saturating_sub(hit_tokens);
            if num_uncomputed == 0 {
                self.waiting.pop_front();
                continue;
            }

            // Budget-limited: may do chunked prefill
            let num_tokens = num_uncomputed.min(*remaining_budget);

            // Calculate how many blocks we need
            let total_tokens_after = seq.num_computed_tokens() + hit_tokens + num_tokens;
            let blocks_needed = (total_tokens_after + block_size - 1) / block_size;
            let existing_blocks = seq.blocks.num_blocks() + hit_blocks.len();
            let new_blocks_needed = blocks_needed.saturating_sub(existing_blocks);
            // Cached blocks sitting in the free queue (ref_count 0) are taken out
            // of it when touched, so they consume free capacity too.
            let rescued_blocks = hit_blocks
                .iter()
                .filter(|&&b| self.kv_cache.block_ref_count(b) == 0)
                .count();

            // Check if we can allocate
            let free_needed = new_blocks_needed + rescued_blocks;
            if free_needed > 0 && !self.kv_cache.can_allocate(free_needed) {
                // Not enough blocks — stop scheduling new requests.
                // (Could preempt running sequences, but vLLM V1 just stops.)
                break;
            }

            // Pop from waiting queue and allocate
            self.waiting.pop_front();

            let seq = self.sequences.get_mut(&seq_id).unwrap();
            // Hit tokens count as computed before sizing the allocation, so
            // allocate_slots covers hit_tokens + num_tokens and the batch builder
            // starts positions/slots at hit_tokens.
            seq.blocks.num_computed_tokens += hit_tokens;
            let alloc_result = self.kv_cache.allocate_slots(
                &mut seq.blocks,
                num_tokens,
                if hit_blocks.is_empty() { None } else { Some(&hit_blocks) },
            );

            if alloc_result.is_none() {
                // Allocation failed despite the check: release touched cached
                // blocks, restore state, put back in queue.
                self.kv_cache.free(&mut seq.blocks);
                self.waiting.push_front(seq_id);
                break;
            }

            if fresh_admission {
                // `seq.block_hashes` (NOT seq.blocks.block_hashes) is the
                // register_completed_blocks cursor: the hit blocks are already
                // registered, the chain continues from the last hit hash.
                seq.block_hashes = hit_hashes;
                seq.num_prefix_cached_tokens = hit_tokens;
                self.kv_cache.record_prefix_lookup(hit_tokens);
            }

            seq.status = SequenceStatus::Running;
            newly_running.push(seq_id);

            output.scheduled.push(ScheduledSequence {
                seq_id,
                num_tokens,
                is_first_schedule: true,
            });
            *remaining_budget = remaining_budget.saturating_sub(num_tokens);
            *remaining_seqs = remaining_seqs.saturating_sub(1);
        }

        self.running.extend(newly_running);
    }

    /// Preempt a running sequence by freeing blocks, moving back to waiting.
    ///
    /// The prefix cache will retain block hashes, so when the sequence
    /// is re-scheduled, it can recover cached blocks without recomputation.
    ///
    /// This is the non-swap path (used when swap space is not configured).
    fn preempt_sequence(&mut self, seq_id: SeqId) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            self.kv_cache.free(&mut seq.blocks);
            seq.status = SequenceStatus::Waiting;
            seq.blocks.num_computed_tokens = 0;
            // Re-add to waiting queue (at front for quick re-scheduling)
            self.waiting.push_front(seq_id);
        }
    }

    /// Preempt a running sequence by swapping KV cache blocks to CPU.
    ///
    /// Returns the block IDs that need to be swapped out. The engine loop
    /// should call `SwapManager::prepare_swap_out()` and execute the copies.
    /// The sequence moves to SWAPPED state with its block list preserved.
    pub fn preempt_to_swap(&mut self, seq_id: SeqId) -> Option<Vec<super::block::BlockId>> {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            if seq.status != SequenceStatus::Running {
                return None;
            }
            let block_ids = seq.blocks.block_ids.clone();
            // Free GPU blocks in the KV cache manager
            self.kv_cache.free(&mut seq.blocks);
            // But remember the block IDs for swap tracking
            // (they're stored in the SwapManager's gpu_to_cpu map)
            seq.status = SequenceStatus::Swapped;
            self.swapped.push(seq_id);
            Some(block_ids)
        } else {
            None
        }
    }

    /// Resume a swapped sequence by allocating new GPU blocks and scheduling swap-in.
    ///
    /// Returns `(original_block_ids, new_gpu_block_ids)` if successful.
    /// The engine loop should call `SwapManager::prepare_swap_in()` and execute copies.
    pub fn resume_swapped(
        &mut self,
        seq_id: SeqId,
        original_block_ids: &[super::block::BlockId],
    ) -> Option<Vec<super::block::BlockId>> {
        let seq = self.sequences.get_mut(&seq_id)?;
        if seq.status != SequenceStatus::Swapped {
            return None;
        }

        // Allocate new GPU blocks for the swapped-in data
        let num_blocks_needed = original_block_ids.len();
        if !self.kv_cache.can_allocate(num_blocks_needed) {
            return None;
        }

        // Allocate slots — we need to set up the block state properly
        // The sequence had num_computed_tokens = 0 after free(), but we need
        // to restore it for the swap-in
        let total_tokens_needed = num_blocks_needed * self.kv_cache.block_size();
        let new_blocks = self.kv_cache.allocate_slots(
            &mut seq.blocks,
            total_tokens_needed,
            None,
        )?;

        seq.status = SequenceStatus::Running;
        self.swapped.retain(|&id| id != seq_id);
        self.running.push(seq_id);

        Some(new_blocks)
    }

    /// Admission-time prefix cache lookup for a sequence.
    ///
    /// Hashes the prompt's full blocks with the same salted chain as
    /// `register_completed_blocks` and returns the longest cached prefix as
    /// `(block_ids, hashes)`. At most `(num_tokens - 1) / block_size` blocks are
    /// reused so at least one token is always recomputed (logits for sampling).
    /// Does not touch the blocks or the hit/miss counters.
    fn lookup_prefix_cache(&self, seq_id: SeqId) -> (Vec<super::block::BlockId>, Vec<BlockHash>) {
        let seq = match self.sequences.get(&seq_id) {
            Some(s) => s,
            None => return (Vec::new(), Vec::new()),
        };
        if !self.kv_cache.prefix_cache_enabled() {
            return (Vec::new(), Vec::new());
        }
        let block_size = self.kv_cache.block_size();
        let max_blocks = (seq.prompt_tokens.len() / block_size)
            .min(seq.num_tokens().saturating_sub(1) / block_size);
        if max_blocks == 0 {
            return (Vec::new(), Vec::new());
        }
        let mut hashes = salted_block_hash_chain(
            &seq.prompt_tokens,
            block_size,
            seq.sampling_params.cache_salt.as_deref(),
            self.kv_hash_tag,
            None,
            0,
            max_blocks,
        );
        let (cached_blocks, _num_tokens) = self.kv_cache.lookup_computed_blocks(&hashes);
        hashes.truncate(cached_blocks.len());
        (cached_blocks, hashes)
    }

    /// Prefix cache lookups that reused at least one block (one per admission).
    pub fn prefix_cache_hits(&self) -> u64 {
        self.kv_cache.prefix_cache_hits()
    }

    /// Prefix cache lookups that reused nothing (one per admission).
    pub fn prefix_cache_misses(&self) -> u64 {
        self.kv_cache.prefix_cache_misses()
    }

    /// Total prompt tokens served from the prefix cache.
    pub fn prefix_cache_hit_tokens(&self) -> u64 {
        self.kv_cache.prefix_cache_hit_tokens()
    }

    /// Update a sequence after a forward pass completes.
    ///
    /// Called by the engine loop after each step to update computed token counts.
    pub fn update_after_step(&mut self, seq_id: SeqId, num_tokens_computed: usize) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.blocks.num_computed_tokens += num_tokens_computed;
        }
    }

    /// Register newly-completed prefill blocks in the KV cache and sequence hash list.
    ///
    /// This is the PCCH-01 implementation: after each forward pass that advances
    /// `num_computed_tokens`, call this to compute salted block hashes for any newly
    /// completed full blocks and register them with `KVCacheManager::cache_block`.
    ///
    /// # Idempotency
    /// Uses `seq.block_hashes.len()` as the "already registered" cursor, so repeated
    /// calls are safe: only blocks beyond that cursor are processed.
    ///
    /// # Partial blocks
    /// A block is only registered once all `block_size` of its tokens are computed.
    /// The `(block_idx + 1) * block_size > num_computed` guard skips partial blocks.
    ///
    /// # Salt semantics
    /// Delegates to `BlockHash::from_tokens_keyed` with the scheduler's KV-mode
    /// tag. With `cache_salt == None` and tag 0 it equals `BlockHash::from_tokens`.
    pub fn register_completed_blocks(&mut self, seq_id: SeqId) {
        let block_size = self.kv_cache.block_size();

        // Extract everything we need from the sequence before splitting the borrow.
        let (prompt_tokens, salt, already_registered, num_computed, block_ids, prev_hash) = {
            let seq = match self.sequences.get(&seq_id) {
                Some(s) => s,
                None => return,
            };
            let num_computed = seq.blocks.num_computed_tokens;
            let already_registered = seq.block_hashes.len();
            // During pure decode steps, all full prompt blocks are already registered.
            // Skip cheaply to avoid per-token hashmap scans. A block is complete when
            // block_end <= num_computed, so "all registerable blocks done" means
            // already_registered >= floor(min(num_computed, prompt_len) / block_size).
            let max_registerable = seq.prompt_tokens.len().min(num_computed) / block_size;
            if already_registered >= max_registerable {
                return;
            }
            let prev_hash = seq.block_hashes.last().copied();
            (
                seq.prompt_tokens.clone(),
                seq.sampling_params.cache_salt.clone(),
                already_registered,
                num_computed,
                seq.blocks.block_ids.clone(),
                prev_hash,
            )
        };

        // Compute hashes for all newly-complete unregistered full prompt blocks
        // (same chain as the admission-time lookup).
        let end_block = prompt_tokens.len().min(num_computed) / block_size;
        let hashes = salted_block_hash_chain(
            &prompt_tokens,
            block_size,
            salt.as_deref(),
            self.kv_hash_tag,
            prev_hash,
            already_registered,
            end_block,
        );
        let new_entries: Vec<(usize, BlockHash)> = hashes
            .into_iter()
            .enumerate()
            .map(|(i, hash)| (block_ids[already_registered + i], hash))
            .collect();

        // Register each new entry with the KV cache, then push to seq.block_hashes.
        for (block_id, hash) in new_entries {
            self.kv_cache.cache_block(block_id, hash, block_size);
            // Re-acquire seq after each cache_block call to satisfy borrow checker.
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                seq.block_hashes.push(hash);
            }
        }
    }

    /// Mark a sequence as finished with the given reason.
    pub fn finish_sequence(&mut self, seq_id: SeqId, reason: FinishReason) {
        if let Some(seq) = self.sequences.get_mut(&seq_id) {
            seq.status = SequenceStatus::Finished(reason);
        }
    }

    /// Get the KV cache manager (for building block tables in the engine loop).
    pub fn kv_cache(&self) -> &KVCacheManager {
        &self.kv_cache
    }

    /// Get a mutable reference to the KV cache manager.
    pub fn kv_cache_mut(&mut self) -> &mut KVCacheManager {
        &mut self.kv_cache
    }

    /// Fork a running sequence for beam search.
    ///
    /// Creates a new sequence that shares the parent's KV cache blocks via
    /// Copy-on-Write. The child inherits all prompt tokens, output tokens,
    /// and computed token state. Returns the new sequence ID.
    ///
    /// Returns `None` if the parent sequence doesn't exist or isn't running.
    pub fn fork_sequence(&mut self, parent_id: SeqId) -> Option<SeqId> {
        let parent = self.sequences.get(&parent_id)?;
        if !parent.is_running() {
            return None;
        }

        let child_id = self.next_seq_id;
        self.next_seq_id += 1;

        let arrival_order = self.next_arrival_order;
        self.next_arrival_order += 1;

        // Fork KV cache blocks (increments ref counts, no data copy)
        let child_blocks = self.kv_cache.fork_blocks(&parent.blocks);

        let child = Sequence {
            id: child_id,
            status: SequenceStatus::Running,
            prompt_tokens: parent.prompt_tokens.clone(),
            output_tokens: parent.output_tokens.clone(),
            blocks: child_blocks,
            block_hashes: parent.block_hashes.clone(),
            num_prefix_cached_tokens: parent.num_prefix_cached_tokens,
            sampling_params: parent.sampling_params.clone(),
            arrival_order,
            pending_output: VecDeque::new(),
        };

        self.sequences.insert(child_id, child);
        self.running.push(child_id);

        Some(child_id)
    }

    /// Ensure a sequence's last block is exclusively owned (CoW).
    ///
    /// Call this before writing new KV data to a sequence that may share
    /// blocks with sibling beams. Returns `Some((old, new))` if data needs
    /// to be copied by the kernel backend.
    pub fn cow_if_needed(
        &mut self,
        seq_id: SeqId,
    ) -> Option<(super::block::BlockId, super::block::BlockId)> {
        let seq = self.sequences.get_mut(&seq_id)?;
        self.kv_cache.cow_block_if_needed(&mut seq.blocks)
    }

    /// Allocate KV cache slots for a sequence.
    ///
    /// Convenience method that avoids borrow conflicts by accessing both
    /// the sequence and the KV cache manager internally.
    pub fn allocate_kv_slots(
        &mut self,
        seq_id: SeqId,
        num_tokens: usize,
    ) -> Option<Vec<super::block::BlockId>> {
        let seq = self.sequences.get_mut(&seq_id)?;
        self.kv_cache.allocate_slots(&mut seq.blocks, num_tokens, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::sequence::SamplingParams;

    fn test_kv_config(num_blocks: usize) -> KVCacheConfig {
        KVCacheConfig {
            block_size: 16,
            num_blocks,
            num_kv_heads: 8,
            head_size: 128,
            num_layers: 32,
            enable_prefix_cache: true,
            dtype_bytes: 2,
        }
    }

    fn test_scheduler(num_blocks: usize) -> Scheduler {
        let config = SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: test_kv_config(num_blocks),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        Scheduler::new(config)
    }

    fn default_params() -> SamplingParams {
        SamplingParams::default()
    }

    /// Admit `prompt` as a new request, run its full prefill (registering
    /// blocks), then finish it so its blocks return to the cache. Returns the
    /// physical block ids it used.
    fn run_and_finish(sched: &mut Scheduler, prompt: Vec<u32>, params: SamplingParams) -> Vec<usize> {
        let id = sched.add_request(prompt, params);
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id).unwrap();
        let n = s.num_tokens;
        sched.update_after_step(id, n);
        sched.register_completed_blocks(id);
        let blocks = sched.get_sequence(id).unwrap().blocks.block_ids.clone();
        sched.finish_sequence(id, FinishReason::MaxTokens);
        let out = sched.schedule();
        assert!(out.finished.contains(&id));
        sched.remove_finished(id);
        blocks
    }

    #[test]
    fn prefix_reuse_second_request() {
        let mut sched = test_scheduler(32);
        let prompt: Vec<u32> = (0u32..40).collect();
        let a_blocks = run_and_finish(&mut sched, prompt.clone(), default_params());
        assert_eq!(sched.prefix_cache_hit_tokens(), 0);
        assert_eq!(sched.prefix_cache_misses(), 1);

        let id_b = sched.add_request(prompt.clone(), default_params());
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
        assert_eq!(s.num_tokens, 8, "only the uncached tail is prefilled");
        assert!(s.is_first_schedule);
        let seq = sched.get_sequence(id_b).unwrap();
        assert_eq!(seq.num_computed_tokens(), 32);
        assert_eq!(seq.num_prefix_cached_tokens, 32);
        assert_eq!(seq.block_hashes.len(), 2);
        assert_eq!(&seq.blocks.block_ids[..2], &a_blocks[..2]);
        assert_eq!(seq.blocks.block_ids.len(), 3);
        // Batch builder input starts at the hit boundary
        assert_eq!(seq.get_input_tokens_owned(8), (32u32..40).collect::<Vec<_>>());
        assert_eq!(sched.prefix_cache_hits(), 1);
        assert_eq!(sched.prefix_cache_hit_tokens(), 32);
    }

    #[test]
    fn prefix_reuse_full_prompt_hit_backs_off() {
        let mut sched = test_scheduler(32);
        let prompt: Vec<u32> = (0u32..32).collect();
        run_and_finish(&mut sched, prompt.clone(), default_params());

        let id_b = sched.add_request(prompt, default_params());
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
        let seq = sched.get_sequence(id_b).unwrap();
        assert_eq!(seq.num_computed_tokens(), 16, "last block is recomputed for logits");
        assert_eq!(s.num_tokens, 16);
        assert_eq!(sched.prefix_cache_hit_tokens(), 16);
    }

    #[test]
    fn prefix_reuse_salt_isolation() {
        let mut sched = test_scheduler(32);
        let prompt: Vec<u32> = (0u32..40).collect();
        let mut pa = default_params();
        pa.cache_salt = Some("tenant-a".into());
        let mut pb = default_params();
        pb.cache_salt = Some("tenant-b".into());
        run_and_finish(&mut sched, prompt.clone(), pa);

        let id_b = sched.add_request(prompt, pb);
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
        assert_eq!(s.num_tokens, 40);
        assert_eq!(sched.get_sequence(id_b).unwrap().num_computed_tokens(), 0);
        assert_eq!(sched.prefix_cache_hit_tokens(), 0);
        assert_eq!(sched.prefix_cache_misses(), 2);
    }

    #[test]
    fn prefix_reuse_disabled() {
        let mut kv = test_kv_config(32);
        kv.enable_prefix_cache = false;
        let mut sched = Scheduler::new(SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: kv,
            watermark_low: 0.80,
            watermark_high: 0.95,
        });
        let prompt: Vec<u32> = (0u32..40).collect();
        run_and_finish(&mut sched, prompt.clone(), default_params());
        let id_b = sched.add_request(prompt, default_params());
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
        assert_eq!(s.num_tokens, 40);
        assert_eq!(sched.prefix_cache_hit_tokens(), 0);
        assert_eq!(sched.prefix_cache_hits(), 0);
        assert_eq!(sched.prefix_cache_misses(), 2);
    }

    #[test]
    fn prefix_counters_once_per_admission() {
        // 5 blocks total. A fills 3 (40 tokens) and stays running; B (same
        // prompt) hits A's 2 full blocks but cannot get its tail block while
        // a third sequence holds the rest, so it waits across several steps.
        // Watermarks disabled so a full pool blocks on allocation (the retry
        // path) instead of triggering watermark preemption.
        let mut sched = Scheduler::new(SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: test_kv_config(5),
            watermark_low: 2.0,
            watermark_high: 2.0,
        });
        let prompt: Vec<u32> = (0u32..40).collect();
        let id_a = sched.add_request(prompt.clone(), default_params());
        sched.schedule();
        sched.update_after_step(id_a, 40);
        sched.register_completed_blocks(id_a);
        // Filler takes the remaining 2 blocks.
        // 31 tokens so its decode slot (token 32) still fits in 2 blocks.
        let id_f = sched.add_request((1000u32..1031).collect(), default_params());
        sched.schedule();
        sched.update_after_step(id_f, 31);
        assert_eq!(sched.num_free_blocks(), 0);
        let misses_before = sched.prefix_cache_misses();

        let id_b = sched.add_request(prompt, default_params());
        for _ in 0..3 {
            let out = sched.schedule();
            assert!(out.scheduled.iter().all(|s| s.seq_id != id_b));
        }
        assert_eq!(sched.prefix_cache_hits(), 0, "retries are not counted");
        assert_eq!(sched.prefix_cache_misses(), misses_before);

        // Free the filler: B is admitted with a 32-token hit, counted once.
        sched.finish_sequence(id_f, FinishReason::MaxTokens);
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
        assert_eq!(s.num_tokens, 8);
        assert_eq!(sched.prefix_cache_hits(), 1);
        assert_eq!(sched.prefix_cache_hit_tokens(), 32);
        // A's blocks are shared with B
        let a0 = sched.get_sequence(id_a).unwrap().blocks.block_ids[0];
        assert_eq!(sched.kv_cache().block_ref_count(a0), 2);
    }

    #[test]
    fn kv_tag_scheduler_registers_keyed_hashes_and_admission_hits() {
        use crate::serving::quantization::KV_TAG_INT8_V1;
        let prompt: Vec<u32> = (0u32..40).collect(); // 2 full blocks + 8
        for (tag, salt) in [(KV_TAG_INT8_V1, None), (KV_TAG_INT8_V1, Some("t")), (0, None)] {
            let mut sched = test_scheduler(32);
            sched.set_kv_hash_tag(tag);
            assert_eq!(sched.kv_hash_tag(), tag);
            let mut params = default_params();
            params.cache_salt = salt.map(str::to_string);
            let id = sched.add_request(prompt.clone(), params.clone());
            let out = sched.schedule();
            let n = out.scheduled.iter().find(|s| s.seq_id == id).unwrap().num_tokens;
            sched.update_after_step(id, n);
            sched.register_completed_blocks(id);
            let h0 = BlockHash::from_tokens_keyed(&prompt[..16], None, salt, tag);
            let h1 = BlockHash::from_tokens_keyed(&prompt[16..32], Some(h0), salt, tag);
            assert_eq!(sched.get_sequence(id).unwrap().block_hashes, vec![h0, h1]);
            if tag == 0 {
                let legacy = BlockHash::from_tokens_salted(&prompt[..16], None, salt);
                assert_eq!(h0, legacy);
            } else {
                assert_ne!(h0, BlockHash::from_tokens_salted(&prompt[..16], None, salt));
            }
            sched.finish_sequence(id, FinishReason::MaxTokens);
            sched.schedule();
            sched.remove_finished(id);

            // Admission-time lookup uses the same tagged chain and hits.
            let id_b = sched.add_request(prompt.clone(), params);
            let out = sched.schedule();
            let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
            assert_eq!(s.num_tokens, 8, "tag {tag:#x}: 32 cached tokens reused");
            assert_eq!(sched.prefix_cache_hit_tokens(), 32);
        }
    }

    #[test]
    fn prefix_reuse_register_continues_chain() {
        let mut sched = test_scheduler(32);
        let prompt: Vec<u32> = (0u32..56).collect(); // 3 full blocks + 8
        // A only had the first 40 tokens (2 full blocks cached).
        run_and_finish(&mut sched, prompt[..40].to_vec(), default_params());

        let id_b = sched.add_request(prompt.clone(), default_params());
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_b).unwrap();
        assert_eq!(s.num_tokens, 24);
        sched.update_after_step(id_b, 24);
        sched.register_completed_blocks(id_b);
        let seq = sched.get_sequence(id_b).unwrap();
        // 2 hit hashes + 1 newly registered block, same chain as a cold run.
        let want = salted_block_hash_chain(&prompt, 16, None, 0, None, 0, 3);
        assert_eq!(seq.block_hashes, want);

        // A third request now hits all 3 blocks.
        let blocks_b = seq.blocks.block_ids.clone();
        sched.finish_sequence(id_b, FinishReason::MaxTokens);
        sched.schedule();
        let id_c = sched.add_request(prompt, default_params());
        let out = sched.schedule();
        let s = out.scheduled.iter().find(|s| s.seq_id == id_c).unwrap();
        assert_eq!(s.num_tokens, 8);
        assert_eq!(&sched.get_sequence(id_c).unwrap().blocks.block_ids[..3], &blocks_b[..3]);
    }

    #[test]
    fn test_add_request() {
        let mut sched = test_scheduler(16);
        let id = sched.add_request(vec![1, 2, 3, 4, 5], default_params());

        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.num_running(), 0);

        let seq = sched.get_sequence(id).unwrap();
        assert!(seq.is_waiting());
        assert_eq!(seq.prompt_tokens.len(), 5);
    }

    #[test]
    fn test_schedule_single_request() {
        let mut sched = test_scheduler(16);
        let prompt: Vec<u32> = (0..32).collect();
        let id = sched.add_request(prompt, default_params());

        // First schedule: should prefill the sequence
        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 1);
        assert_eq!(output.scheduled[0].seq_id, id);
        assert_eq!(output.scheduled[0].num_tokens, 32); // full prefill
        assert!(output.scheduled[0].is_first_schedule);
        assert_eq!(output.total_tokens, 32);
        assert_eq!(sched.num_waiting(), 0);
        assert_eq!(sched.num_running(), 1);

        // Simulate forward pass completion
        sched.update_after_step(id, 32);

        // Second schedule: should decode 1 token
        // First, append a generated token to make the sequence need computation
        sched.get_sequence_mut(id).unwrap().append_token(100);

        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 1);
        assert_eq!(output.scheduled[0].num_tokens, 1); // decode
        assert!(!output.scheduled[0].is_first_schedule);
    }

    #[test]
    fn test_schedule_multiple_requests() {
        let mut sched = test_scheduler(32);
        let id1 = sched.add_request(vec![1, 2, 3, 4, 5], default_params());
        let id2 = sched.add_request(vec![10, 20, 30], default_params());

        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 2);
        assert_eq!(output.total_tokens, 8); // 5 + 3

        // Both should now be running
        assert_eq!(sched.num_waiting(), 0);
        assert_eq!(sched.num_running(), 2);

        let seq1 = sched.get_sequence(id1).unwrap();
        let seq2 = sched.get_sequence(id2).unwrap();
        assert!(seq1.is_running());
        assert!(seq2.is_running());
    }

    #[test]
    fn test_token_budget_limits_prefill() {
        let config = SchedulerConfig {
            max_num_batched_tokens: 20,
            max_num_seqs: 8,
            kv_cache: test_kv_config(16),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);

        // First request fits in budget
        let id1 = sched.add_request(vec![1; 15], default_params());
        // Second request would exceed budget (15 + 10 = 25 > 20)
        let _id2 = sched.add_request(vec![2; 10], default_params());

        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 2);
        // id1 gets full 15, id2 gets remaining 5 (chunked prefill)
        assert_eq!(output.scheduled[0].seq_id, id1);
        assert_eq!(output.scheduled[0].num_tokens, 15);
        assert_eq!(output.scheduled[1].num_tokens, 5); // chunked
        assert_eq!(output.total_tokens, 20);
    }

    #[test]
    fn test_max_seqs_limit() {
        let config = SchedulerConfig {
            max_num_batched_tokens: 1000,
            max_num_seqs: 2,
            kv_cache: test_kv_config(32),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);

        sched.add_request(vec![1; 5], default_params());
        sched.add_request(vec![2; 5], default_params());
        sched.add_request(vec![3; 5], default_params());

        let output = sched.schedule();
        // Only 2 scheduled due to max_num_seqs limit
        assert_eq!(output.num_scheduled(), 2);
        assert_eq!(sched.num_waiting(), 1);
        assert_eq!(sched.num_running(), 2);
    }

    #[test]
    fn test_finish_sequence() {
        let mut sched = test_scheduler(16);
        let id = sched.add_request(vec![1, 2, 3], default_params());

        // Schedule and run
        sched.schedule();
        sched.update_after_step(id, 3);

        // Mark as finished
        sched.finish_sequence(id, FinishReason::EndOfSequence);

        // Next schedule should collect the finished sequence
        let output = sched.schedule();
        assert!(output.finished.contains(&id));
        assert_eq!(sched.num_running(), 0);

        // Can remove it
        let seq = sched.remove_finished(id).unwrap();
        assert!(seq.is_finished());
    }

    #[test]
    fn test_cancel_waiting() {
        let mut sched = test_scheduler(16);
        let id = sched.add_request(vec![1, 2, 3], default_params());
        assert_eq!(sched.num_waiting(), 1);

        sched.cancel_request(id);
        assert_eq!(sched.num_waiting(), 0);
        assert!(sched.get_sequence(id).unwrap().is_finished());
    }

    #[test]
    fn test_cancel_running() {
        let mut sched = test_scheduler(16);
        let id = sched.add_request(vec![1, 2, 3], default_params());
        sched.schedule(); // moves to running

        sched.cancel_request(id);
        // Still in running list until next schedule()
        assert_eq!(sched.num_running(), 1);

        let output = sched.schedule();
        assert!(output.finished.contains(&id));
        assert_eq!(sched.num_running(), 0);
    }

    #[test]
    fn test_preemption() {
        // 3 blocks: id1 will need 2 blocks after decode (17 tokens = ceil(17/16)),
        // id2 needs 1 block (10 tokens). All 3 blocks used, no preemption.
        let mut sched = test_scheduler(3);

        // First request: uses 1 block initially (16 tokens)
        let id1 = sched.add_request(vec![1; 16], default_params());
        sched.schedule();
        sched.update_after_step(id1, 16);

        // Generate a token — now id1 has 17 total tokens, needs 2 blocks
        sched.get_sequence_mut(id1).unwrap().append_token(100);

        // Second request: uses 1 block (10 tokens)
        let id2 = sched.add_request(vec![2; 10], default_params());

        let output = sched.schedule();

        // id1 decode (1 token, allocates 2nd block) + id2 prefill (10 tokens, 1 block)
        // = 3 blocks used total, fits exactly
        assert_eq!(output.num_scheduled(), 2);
        assert!(output.preempted.is_empty());

        let _ = (id1, id2);
    }

    #[test]
    fn test_preemption_when_out_of_blocks() {
        // Only 1 block = 16 tokens total
        let mut sched = test_scheduler(1);

        // Request that uses the single block
        let id1 = sched.add_request(vec![1; 10], default_params());
        sched.schedule();
        sched.update_after_step(id1, 10);

        // Generate tokens to fill the block
        for i in 0..5 {
            sched.get_sequence_mut(id1).unwrap().append_token(100 + i);
        }
        sched.update_after_step(id1, 5);

        // Now block is nearly full (15/16 tokens). Next token needs no new block.
        sched.get_sequence_mut(id1).unwrap().append_token(200);

        // Try to schedule: id1 decode (1 token, fits in existing block)
        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 1);
    }

    #[test]
    fn test_decode_then_prefill() {
        let mut sched = test_scheduler(16);

        // Start first request
        let id1 = sched.add_request(vec![1; 10], default_params());
        sched.schedule();
        sched.update_after_step(id1, 10);
        sched.get_sequence_mut(id1).unwrap().append_token(100);

        // Add second request
        let _id2 = sched.add_request(vec![2; 20], default_params());

        // Schedule: id1 decode (1 token) + id2 prefill (20 tokens)
        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 2);

        // First scheduled should be id1 (running, decode)
        assert_eq!(output.scheduled[0].seq_id, id1);
        assert_eq!(output.scheduled[0].num_tokens, 1);
        assert!(!output.scheduled[0].is_first_schedule);

        // Second should be id2 (new, prefill)
        assert!(output.scheduled[1].is_first_schedule);
        assert_eq!(output.scheduled[1].num_tokens, 20);
    }

    #[test]
    fn test_empty_schedule() {
        let mut sched = test_scheduler(16);
        let output = sched.schedule();
        assert!(output.is_empty());
        assert!(!sched.has_work());
    }

    #[test]
    fn test_has_work() {
        let mut sched = test_scheduler(16);
        assert!(!sched.has_work());

        sched.add_request(vec![1, 2, 3], default_params());
        assert!(sched.has_work());

        let output = sched.schedule();
        assert!(sched.has_work()); // still running

        let id = output.scheduled[0].seq_id;
        sched.finish_sequence(id, FinishReason::EndOfSequence);
        sched.schedule(); // collects finished

        assert!(!sched.has_work());
    }

    #[test]
    fn test_full_lifecycle() {
        let mut sched = test_scheduler(16);
        let params = SamplingParams {
            max_tokens: 3,
            stop_token_ids: vec![999],
            ..SamplingParams::default()
        };
        let id = sched.add_request(vec![10, 20, 30], params);

        // Step 1: Prefill
        let output = sched.schedule();
        assert_eq!(output.scheduled[0].num_tokens, 3);
        sched.update_after_step(id, 3);

        // Step 2: Decode token 1
        sched.get_sequence_mut(id).unwrap().append_token(40);
        let output = sched.schedule();
        assert_eq!(output.scheduled[0].num_tokens, 1);
        sched.update_after_step(id, 1);

        // Step 3: Decode token 2
        sched.get_sequence_mut(id).unwrap().append_token(50);
        let output = sched.schedule();
        assert_eq!(output.scheduled[0].num_tokens, 1);
        sched.update_after_step(id, 1);

        // Step 4: Decode token 3 (hits max_tokens)
        sched.get_sequence_mut(id).unwrap().append_token(60);
        let seq = sched.get_sequence(id).unwrap();
        if seq.reached_max_tokens() {
            sched.finish_sequence(id, FinishReason::MaxTokens);
        }

        let output = sched.schedule();
        assert!(output.finished.contains(&id));
        assert_eq!(sched.num_running(), 0);

        // Verify final state
        let seq = sched.get_sequence(id).unwrap();
        assert_eq!(seq.output_tokens, vec![40, 50, 60]);
        assert_eq!(
            seq.status,
            SequenceStatus::Finished(FinishReason::MaxTokens)
        );
    }

    #[test]
    fn test_multiple_requests_lifecycle() {
        let mut sched = test_scheduler(32);

        // Add 3 requests
        let id1 = sched.add_request(vec![1; 5], default_params());
        let id2 = sched.add_request(vec![2; 8], default_params());
        let id3 = sched.add_request(vec![3; 3], default_params());

        // All three should be scheduled
        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 3);
        assert_eq!(output.total_tokens, 16); // 5 + 8 + 3

        // Complete prefill for all
        sched.update_after_step(id1, 5);
        sched.update_after_step(id2, 8);
        sched.update_after_step(id3, 3);

        // Generate tokens for all
        for id in [id1, id2, id3] {
            sched.get_sequence_mut(id).unwrap().append_token(100);
        }

        // Decode step
        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 3);
        assert_eq!(output.total_tokens, 3); // 1 + 1 + 1

        // Finish id2
        sched.finish_sequence(id2, FinishReason::EndOfSequence);

        // Update remaining
        sched.update_after_step(id1, 1);
        sched.update_after_step(id3, 1);

        for id in [id1, id3] {
            sched.get_sequence_mut(id).unwrap().append_token(101);
        }

        let output = sched.schedule();
        assert!(output.finished.contains(&id2));
        assert_eq!(output.num_scheduled(), 2); // id1 and id3
        assert_eq!(sched.num_running(), 2);
    }

    #[test]
    fn test_chunked_prefill_completion() {
        // Budget of 10, request has 25 tokens: 10 + 10 + 5 over three steps,
        // then decode (1 token per step).
        let config = SchedulerConfig {
            max_num_batched_tokens: 10,
            max_num_seqs: 8,
            kv_cache: test_kv_config(16),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);

        let id = sched.add_request(vec![1; 25], default_params());

        let output = sched.schedule();
        assert_eq!(output.scheduled[0].num_tokens, 10);
        assert!(output.scheduled[0].is_first_schedule);
        sched.update_after_step(id, 10);
        assert!(sched.get_sequence(id).unwrap().is_prefill());

        // Running sequence still in prefill: continues with the next chunk.
        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 1);
        assert_eq!(output.scheduled[0].num_tokens, 10);
        assert!(!output.scheduled[0].is_first_schedule);
        sched.update_after_step(id, 10);

        let output = sched.schedule();
        assert_eq!(output.scheduled[0].num_tokens, 5, "final chunk");
        sched.update_after_step(id, 5);
        assert!(!sched.get_sequence(id).unwrap().is_prefill());
        assert_eq!(sched.get_sequence(id).unwrap().blocks.num_blocks(), 2);

        // First token sampled after the final chunk; now decode.
        sched.get_sequence_mut(id).unwrap().append_token(100);
        let output = sched.schedule();
        assert_eq!(output.scheduled[0].num_tokens, 1);
    }

    #[test]
    fn test_chunked_prefill_with_decode_mixed() {
        // A decoding sequence keeps its 1 token per step while a long prompt
        // is chunked through the remaining budget.
        let config = SchedulerConfig {
            max_num_batched_tokens: 8,
            max_num_seqs: 8,
            kv_cache: test_kv_config(16),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);
        let a = sched.add_request(vec![1; 4], default_params());
        sched.schedule();
        sched.update_after_step(a, 4);
        sched.get_sequence_mut(a).unwrap().append_token(7);

        let b = sched.add_request(vec![2; 20], default_params());
        let mut b_total = 0;
        for _ in 0..3 {
            let out = sched.schedule();
            let sa = out.scheduled.iter().find(|s| s.seq_id == a).expect("decode starved");
            assert_eq!(sa.num_tokens, 1);
            let sb = out.scheduled.iter().find(|s| s.seq_id == b).unwrap();
            assert_eq!(sb.num_tokens, (20 - b_total).min(7));
            assert!(out.total_tokens <= 8);
            sched.update_after_step(a, 1);
            sched.get_sequence_mut(a).unwrap().append_token(7);
            sched.update_after_step(b, sb.num_tokens);
            b_total += sb.num_tokens;
        }
        assert_eq!(b_total, 20);
        assert!(!sched.get_sequence(b).unwrap().is_prefill());
    }

    #[test]
    fn test_running_not_dropped_when_budget_exhausted() {
        let config = SchedulerConfig {
            max_num_batched_tokens: 4,
            max_num_seqs: 8,
            kv_cache: test_kv_config(16),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);
        let a = sched.add_request(vec![1; 10], default_params());
        sched.schedule();
        sched.update_after_step(a, 4);
        let b = sched.add_request(vec![1; 3], default_params());
        // a takes the whole budget; b waits. Both still tracked.
        let out = sched.schedule();
        assert_eq!(out.scheduled.len(), 1);
        assert_eq!(sched.num_running() + sched.num_waiting(), 2);
        sched.update_after_step(a, 4);
        let out = sched.schedule();
        assert!(out.scheduled.iter().any(|s| s.seq_id == a));
        let _ = b;
    }

    #[test]
    fn prefix_reuse_with_suffix_longer_than_budget() {
        // 60-token prompt with 32 tokens cached; budget 10, so the 28-token
        // uncached suffix spans three steps.
        let config = SchedulerConfig {
            max_num_batched_tokens: 10,
            max_num_seqs: 8,
            kv_cache: test_kv_config(32),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);
        let prompt: Vec<u32> = (0u32..60).collect();
        // Warm the cache with the first 32 tokens (2 full blocks), chunked.
        let a = sched.add_request(prompt[..33].to_vec(), default_params());
        let mut done = 0;
        while done < 33 {
            let out = sched.schedule();
            let n = out.scheduled.iter().find(|s| s.seq_id == a).unwrap().num_tokens;
            sched.update_after_step(a, n);
            sched.register_completed_blocks(a);
            done += n;
        }
        sched.finish_sequence(a, FinishReason::MaxTokens);
        sched.schedule();

        let b = sched.add_request(prompt.clone(), default_params());
        let out = sched.schedule();
        let sb = out.scheduled.iter().find(|s| s.seq_id == b).unwrap();
        assert_eq!(sched.get_sequence(b).unwrap().num_prefix_cached_tokens, 32);
        assert_eq!(sb.num_tokens, 10);
        assert_eq!(sched.prefix_cache_hit_tokens(), 32);
        let mut computed = 32 + sb.num_tokens;
        sched.update_after_step(b, sb.num_tokens);
        sched.register_completed_blocks(b);
        while computed < 60 {
            let out = sched.schedule();
            let sb = out.scheduled.iter().find(|s| s.seq_id == b).unwrap();
            assert_eq!(sb.num_tokens, (60 - computed).min(10));
            sched.update_after_step(b, sb.num_tokens);
            sched.register_completed_blocks(b);
            computed += sb.num_tokens;
        }
        let seq = sched.get_sequence(b).unwrap();
        assert_eq!(seq.num_computed_tokens(), 60);
        assert_eq!(seq.block_hashes, salted_block_hash_chain(&prompt, 16, None, 0, None, 0, 3));
        // Hit counted once despite multiple steps.
        assert_eq!(sched.prefix_cache_hits(), 1);
    }

    #[test]
    fn test_low_watermark_blocks_new_prefills() {
        // 4 blocks, low watermark at 0.50 → usage >= 2/4 blocks stops new prefills
        let config = SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: test_kv_config(4),
            watermark_low: 0.50,
            watermark_high: 0.95,
        };
        let mut sched = Scheduler::new(config);

        // First request: occupies 1 block (10 tokens, block_size=16)
        let id1 = sched.add_request(vec![1; 10], default_params());
        sched.schedule();
        sched.update_after_step(id1, 10);

        // Second request: occupies 1 block → 2/4 = 0.50 = at low watermark
        let id2 = sched.add_request(vec![2; 10], default_params());
        sched.get_sequence_mut(id1).unwrap().append_token(100);
        sched.schedule();
        sched.update_after_step(id2, 10);
        sched.update_after_step(id1, 1);

        // Now at 2/4 blocks used = 0.50. New prefills should be blocked.
        let _id3 = sched.add_request(vec![3; 5], default_params());
        sched.get_sequence_mut(id1).unwrap().append_token(101);
        sched.get_sequence_mut(id2).unwrap().append_token(200);

        let output = sched.schedule();
        // Only id1 and id2 (running decode) should be scheduled; id3 stays waiting
        assert_eq!(sched.num_waiting(), 1);
        assert!(output.scheduled.iter().all(|s| s.seq_id != _id3));
    }

    #[test]
    fn test_high_watermark_preempts_newest() {
        // 4 blocks, high watermark at 0.75 → usage >= 3/4 triggers aggressive preemption
        let config = SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: test_kv_config(4),
            watermark_low: 0.50,
            watermark_high: 0.75,
        };
        let mut sched = Scheduler::new(config);

        // Fill up 3 blocks with 3 sequences (1 block each)
        let id1 = sched.add_request(vec![1; 10], default_params());
        let id2 = sched.add_request(vec![2; 10], default_params());
        let id3 = sched.add_request(vec![3; 10], default_params());

        // Schedule all three (prefill)
        sched.schedule();
        sched.update_after_step(id1, 10);
        sched.update_after_step(id2, 10);
        sched.update_after_step(id3, 10);

        // Now 3/4 blocks used = 0.75, at high watermark.
        // Append tokens so they need decode.
        sched.get_sequence_mut(id1).unwrap().append_token(100);
        sched.get_sequence_mut(id2).unwrap().append_token(200);
        sched.get_sequence_mut(id3).unwrap().append_token(300);

        let output = sched.schedule();

        // id3 (newest) should be preempted to drop below high watermark
        assert!(
            output.preempted.contains(&id3),
            "newest sequence should be preempted: preempted={:?}",
            output.preempted
        );
        // id3 should be back in the waiting queue
        assert!(sched.num_waiting() > 0);
    }

    #[test]
    fn test_fork_sequence_shares_blocks() {
        let mut sched = test_scheduler(16);
        let id1 = sched.add_request(vec![1; 32], default_params());

        // Prefill
        sched.schedule();
        sched.update_after_step(id1, 32);

        // Fork
        let id2 = sched.fork_sequence(id1).unwrap();
        assert_ne!(id1, id2);
        assert_eq!(sched.num_running(), 2);

        let seq1 = sched.get_sequence(id1).unwrap();
        let seq2 = sched.get_sequence(id2).unwrap();

        // Child shares parent's blocks
        assert_eq!(seq1.blocks.block_ids, seq2.blocks.block_ids);
        assert_eq!(seq2.blocks.num_computed_tokens, 32);
        assert_eq!(seq2.prompt_tokens, seq1.prompt_tokens);

        // Refcounts should be 2
        for &block_id in &seq1.blocks.block_ids {
            assert_eq!(sched.kv_cache().block_ref_count(block_id), 2);
        }
    }

    #[test]
    fn test_fork_sequence_cow_on_write() {
        let mut sched = test_scheduler(16);
        let id1 = sched.add_request(vec![1; 16], default_params());

        // Prefill (1 block)
        sched.schedule();
        sched.update_after_step(id1, 16);

        let original_block = sched.get_sequence(id1).unwrap().blocks.block_ids[0];

        // Fork
        let id2 = sched.fork_sequence(id1).unwrap();
        assert_eq!(sched.kv_cache().block_ref_count(original_block), 2);

        // CoW on child — should get a new block since refcount > 1
        let cow_result = sched.cow_if_needed(id2);
        assert!(cow_result.is_some());
        let (old_id, new_id) = cow_result.unwrap();
        assert_eq!(old_id, original_block);
        assert_ne!(new_id, original_block);

        // Refcount on original block back to 1 (parent only)
        assert_eq!(sched.kv_cache().block_ref_count(original_block), 1);

        // Child now has its own exclusive block
        let child = sched.get_sequence(id2).unwrap();
        assert_eq!(child.blocks.block_ids[0], new_id);
        assert_eq!(sched.kv_cache().block_ref_count(new_id), 1);
    }

    #[test]
    fn test_fork_blocks_freed_correctly() {
        let mut sched = test_scheduler(16);
        let id1 = sched.add_request(vec![1; 16], default_params());
        sched.schedule();
        sched.update_after_step(id1, 16);

        // 1 block used, 15 free
        assert_eq!(sched.num_free_blocks(), 15);

        let id2 = sched.fork_sequence(id1).unwrap();
        // Fork doesn't allocate new blocks, just increments refcounts
        assert_eq!(sched.num_free_blocks(), 15);

        // Finish both sequences
        sched.finish_sequence(id1, FinishReason::EndOfSequence);
        sched.finish_sequence(id2, FinishReason::EndOfSequence);
        sched.schedule(); // collects both finished, frees blocks (refcount 2→1→0)

        // Now all 16 blocks should be free
        assert_eq!(sched.num_free_blocks(), 16);
    }

    #[test]
    fn test_priority_preemption_evicts_lowest_priority() {
        // 4 blocks, high watermark at 0.75 → usage >= 3/4 triggers preemption
        let config = SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: test_kv_config(4),
            watermark_low: 0.50,
            watermark_high: 0.75,
        };
        let mut sched = Scheduler::new(config);

        // High priority (priority=0)
        let mut p_high = SamplingParams::default();
        p_high.priority = 0;
        let id_high = sched.add_request(vec![1; 10], p_high);

        // Medium priority (priority=5)
        let mut p_med = SamplingParams::default();
        p_med.priority = 5;
        let id_med = sched.add_request(vec![2; 10], p_med);

        // Low priority (priority=10)
        let mut p_low = SamplingParams::default();
        p_low.priority = 10;
        let id_low = sched.add_request(vec![3; 10], p_low);

        // Schedule all three (prefill) — 3/4 blocks used = at high watermark
        sched.schedule();
        sched.update_after_step(id_high, 10);
        sched.update_after_step(id_med, 10);
        sched.update_after_step(id_low, 10);

        // Append tokens for decode
        sched.get_sequence_mut(id_high).unwrap().append_token(100);
        sched.get_sequence_mut(id_med).unwrap().append_token(200);
        sched.get_sequence_mut(id_low).unwrap().append_token(300);

        let output = sched.schedule();

        // Low-priority sequence should be preempted first
        assert!(
            output.preempted.contains(&id_low),
            "lowest priority should be preempted: preempted={:?}",
            output.preempted
        );
        // High-priority should NOT be preempted
        assert!(
            !output.preempted.contains(&id_high),
            "high priority should not be preempted"
        );

        let _ = id_med; // may or may not be preempted depending on block math
    }

    #[test]
    fn test_priority_waiting_queue_order() {
        // High budget, plenty of blocks — focus on scheduling order
        let mut sched = test_scheduler(32);

        // Add requests in arrival order, but with varying priorities
        let mut p_low = SamplingParams::default();
        p_low.priority = 10;
        let id_low = sched.add_request(vec![1; 5], p_low); // arrives first, low priority

        let mut p_high = SamplingParams::default();
        p_high.priority = -5;
        let id_high = sched.add_request(vec![2; 5], p_high); // arrives second, high priority

        let id_default = sched.add_request(vec![3; 5], default_params()); // arrives third, priority=0

        let output = sched.schedule();
        assert_eq!(output.num_scheduled(), 3);

        // High priority (-5) should be scheduled first, then default (0), then low (10)
        assert_eq!(output.scheduled[0].seq_id, id_high);
        assert_eq!(output.scheduled[1].seq_id, id_default);
        assert_eq!(output.scheduled[2].seq_id, id_low);
    }

    #[test]
    fn test_priority_same_priority_fcfs() {
        let mut sched = test_scheduler(32);

        // All same priority — should follow FCFS (arrival order)
        let id1 = sched.add_request(vec![1; 5], default_params());
        let id2 = sched.add_request(vec![2; 5], default_params());
        let id3 = sched.add_request(vec![3; 5], default_params());

        let output = sched.schedule();
        assert_eq!(output.scheduled[0].seq_id, id1);
        assert_eq!(output.scheduled[1].seq_id, id2);
        assert_eq!(output.scheduled[2].seq_id, id3);
    }

    #[test]
    fn test_kv_cache_usage_ratio() {
        let mut sched = test_scheduler(4);
        assert_eq!(sched.kv_cache_usage_ratio(), 0.0);

        let id1 = sched.add_request(vec![1; 10], default_params());
        sched.schedule();
        sched.update_after_step(id1, 10);

        // 1 block used out of 4
        assert!((sched.kv_cache_usage_ratio() - 0.25).abs() < 0.01);
    }

    // PCCH-01: Cache-salt block hash registration tests

    #[test]
    fn test_cache_salt_isolation() {
        // PCCH-01: Two sequences with identical prompts but different salts must
        // produce disjoint block_hashes — no KV sharing across tenants.
        use std::collections::HashSet;

        let mut sched_a = test_scheduler(32);
        let mut sched_b = test_scheduler(32);

        // 32 tokens = 2 full blocks at block_size 16
        let prompt: Vec<u32> = (0u32..32).collect();

        let mut params_a = SamplingParams::default();
        params_a.cache_salt = Some("tenant-a".into());

        let mut params_b = SamplingParams::default();
        params_b.cache_salt = Some("tenant-b".into());

        let id_a = sched_a.add_request(prompt.clone(), params_a);
        let id_b = sched_b.add_request(prompt.clone(), params_b);

        // Prefill both sequences
        sched_a.schedule();
        sched_b.schedule();
        sched_a.update_after_step(id_a, 32);
        sched_b.update_after_step(id_b, 32);

        // Register completed blocks for each
        sched_a.register_completed_blocks(id_a);
        sched_b.register_completed_blocks(id_b);

        let hashes_a: Vec<_> = sched_a.get_sequence(id_a).unwrap().block_hashes.clone();
        let hashes_b: Vec<_> = sched_b.get_sequence(id_b).unwrap().block_hashes.clone();

        // Both should have 2 blocks registered
        assert_eq!(hashes_a.len(), 2, "seq_a should have 2 block hashes");
        assert_eq!(hashes_b.len(), 2, "seq_b should have 2 block hashes");

        // No overlap between salted hash chains
        let set_a: HashSet<_> = hashes_a.iter().copied().collect();
        let set_b: HashSet<_> = hashes_b.iter().copied().collect();
        assert!(
            set_a.is_disjoint(&set_b),
            "tenant-a and tenant-b hashes must not overlap: a={:?} b={:?}",
            hashes_a,
            hashes_b
        );
    }

    #[test]
    fn test_cache_salt_shared_hit() {
        // PCCH-01: Same prompt + same salt → identical hashes → prefix cache hit.
        // Use two schedulers so seq A registers its blocks before seq B is run,
        // then verify seq B's hashes match and get_computed_blocks returns a hit.
        let mut sched_a = test_scheduler(32);
        let mut sched_b = test_scheduler(32);

        let prompt: Vec<u32> = (0u32..32).collect();

        let mut params_x = SamplingParams::default();
        params_x.cache_salt = Some("tenant-x".into());

        // Seq A: prefill + register
        let id_a = sched_a.add_request(prompt.clone(), params_x.clone());
        sched_a.schedule();
        sched_a.update_after_step(id_a, 32);
        sched_a.register_completed_blocks(id_a);
        let hashes_a = sched_a.get_sequence(id_a).unwrap().block_hashes.clone();

        // Seq B: prefill + register (independently, same prompt + same salt)
        let id_b = sched_b.add_request(prompt.clone(), params_x);
        sched_b.schedule();
        sched_b.update_after_step(id_b, 32);
        sched_b.register_completed_blocks(id_b);
        let hashes_b = sched_b.get_sequence(id_b).unwrap().block_hashes.clone();

        // Same prompt + same salt → identical hash chains
        assert_eq!(
            hashes_a, hashes_b,
            "same salt + same prompt must produce identical block hashes"
        );

        // Register seq A's blocks into sched_b's KV cache, then query for seq B's hashes.
        // This simulates cross-sequence prefix reuse: seq B would normally benefit from
        // seq A's already-cached blocks in a shared cache. Here we verify hash equality
        // proves they *would* match — and use sched_a's own cache as the shared store.
        let (cached_blocks, _) = sched_a.kv_cache_mut().get_computed_blocks(&hashes_b);
        assert!(
            !cached_blocks.is_empty(),
            "get_computed_blocks should return a non-empty prefix when hashes match registered blocks"
        );
        assert_eq!(
            cached_blocks.len(),
            hashes_b.len(),
            "all blocks should be found (full prefix hit): hashes_b={:?}, cached={:?}",
            hashes_b,
            cached_blocks
        );
    }

    #[test]
    fn test_cache_no_salt_backward_compat() {
        // PCCH-01: cache_salt = None → same hashes as the unsalted BlockHash::from_tokens helper.
        use super::super::block::BlockHash;

        let mut sched = test_scheduler(32);

        // 32 tokens = 2 full blocks at block_size 16
        let prompt: Vec<u32> = (100u32..132).collect();

        let id = sched.add_request(prompt.clone(), SamplingParams::default()); // cache_salt = None

        sched.schedule();
        sched.update_after_step(id, 32);
        sched.register_completed_blocks(id);

        // Compute expected hashes inline using the unsalted helper
        let block_size = 16;
        let hash0 = BlockHash::from_tokens(&prompt[..block_size], None);
        let hash1 = BlockHash::from_tokens(&prompt[block_size..2 * block_size], Some(hash0));
        let expected = vec![hash0, hash1];

        let actual = sched.get_sequence(id).unwrap().block_hashes.clone();
        assert_eq!(
            actual, expected,
            "no-salt register_completed_blocks must match BlockHash::from_tokens chain"
        );
    }

    #[test]
    fn test_register_completed_blocks_chunked() {
        // PCCH-01: Chunked prefill across 3 calls → 3 distinct blocks, no duplicates,
        // and the hash chain is correct.
        use super::super::block::BlockHash;
        use std::collections::HashSet;

        let mut sched = test_scheduler(32);

        // 48 tokens = 3 full blocks at block_size 16
        let prompt: Vec<u32> = (0u32..48).collect();

        let id = sched.add_request(prompt.clone(), SamplingParams::default());

        // Schedule initial batch
        sched.schedule();

        // Chunk 1: 16 tokens computed
        sched.update_after_step(id, 16);
        sched.register_completed_blocks(id);
        assert_eq!(
            sched.get_sequence(id).unwrap().block_hashes.len(),
            1,
            "after 16 tokens, exactly 1 block should be registered"
        );

        // Chunk 2: 16 more tokens computed (total 32)
        sched.update_after_step(id, 16);
        sched.register_completed_blocks(id);
        assert_eq!(
            sched.get_sequence(id).unwrap().block_hashes.len(),
            2,
            "after 32 tokens, exactly 2 blocks should be registered"
        );

        // Chunk 3: final 16 tokens computed (total 48)
        sched.update_after_step(id, 16);
        sched.register_completed_blocks(id);
        assert_eq!(
            sched.get_sequence(id).unwrap().block_hashes.len(),
            3,
            "after 48 tokens, exactly 3 blocks should be registered"
        );

        let hashes = sched.get_sequence(id).unwrap().block_hashes.clone();

        // No duplicates
        let unique: HashSet<_> = hashes.iter().copied().collect();
        assert_eq!(
            unique.len(),
            3,
            "all 3 block hashes must be distinct (no duplicates)"
        );

        // Verify chain: hash[1] must depend on hash[0] via from_tokens_salted
        let block_size = 16;
        let expected_hash1 = BlockHash::from_tokens_salted(
            &prompt[block_size..2 * block_size],
            Some(hashes[0]),
            None, // cache_salt = None
        );
        assert_eq!(
            hashes[1], expected_hash1,
            "hash[1] must be computed from tokens[16..32] chained on hash[0]"
        );
    }
}
