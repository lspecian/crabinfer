//! Token-budget continuous batching scheduler.
//!
//! Follows vLLM V1's unified scheduling approach:
//! - No separate prefill/decode phases — a single token budget per step
//! - Running sequences get 1 token each (decode)
//! - New sequences consume remaining budget (prefill, possibly chunked)
//! - Supports SWAPPED state for GPU↔CPU KV cache block transfer (CUDA)
//! - Preemption either frees blocks (prefix cache recovery) or swaps to CPU

use std::collections::{HashMap, VecDeque};

use std::sync::Arc;

use super::block::{prefix_hash_tag, BlockHash, BlockId};
use super::block_pool::{DemotionSink, HostKvSink};
use super::host_kv::pin::{PinDecision, PinEntry, PinRegistry};
use super::host_kv::{self, BlockMeta, RestorePolicy, SharedHostKv, SkipReason, SlotRef};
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
/// the per-sequence tag `prefix_hash_tag(KvCacheSpec::hash_tag(), lora_adapter)`
/// (0 for float caches without an adapter).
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
///
/// # Auto-pinned system prefix (HKV-04)
/// Part of the host tier feature: with no tier installed (`--host-kv-cache-mib 0`)
/// there is no [`PinRegistry`] and `SamplingParams::pin_prefix_tokens` is ignored.
/// With a tier, a request carrying the hint nominates its first
/// `k = min(hint, max_tokens, prompt blocks) / block_size` full blocks, keyed by the
/// chain hash of block `k - 1` (salt, KV tag and whole prefix included, so pins are
/// per tenant). When the prefix has been seen `min_sightings` times and all `k`
/// blocks are registered, it is pinned:
/// - **hard in the host tier:** missing chain blocks are demoted eagerly and marked
///   pinned (never LRU-evicted), within `host_max_fraction` of the tier budget;
/// - **soft on the GPU:** one extra ref per block (they never enter the free queue),
///   within `gpu_max_fraction` of the pool.
///
/// At most `max_entries` pins (LRU). Under allocation pressure (an admission or a
/// running sequence cannot get blocks, or a watermark is crossed) every GPU soft pin
/// is released once per `schedule()` call and the step retried; the host copy keeps
/// the prefix restorable, and the next sighting re-acquires the soft refs. The
/// release always runs outside an admission's host hold window (16-09 L1b..L2).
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

    /// Host KV tier (Phase 16). None = no tier, admission unchanged.
    host: Option<SharedHostKv>,

    /// Prompt tokens actually scheduled for compute (excludes prefix hits).
    prompt_tokens_computed: u64,

    /// Auto-pin registry (HKV-04). Some only with a host tier whose `PinConfig`
    /// is enabled.
    pins: Option<PinRegistry>,

    /// Pending pin nominations of admitted sequences (removed when they finish).
    pin_candidates: HashMap<SeqId, PinCandidate>,

    /// GPU soft pins were already released during the current `schedule()` call.
    pins_released_this_step: bool,
}

/// A sequence's pin nomination: chain hash of block `k - 1` and `k`.
#[derive(Debug, Clone, Copy)]
struct PinCandidate {
    key: BlockHash,
    k: usize,
    /// Already counted as a sighting (a preempted and readmitted sequence is
    /// not counted twice).
    observed: bool,
}

/// One block of an admission-time prefix plan, in chain order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixHit {
    /// Resident on the GPU (prefix cache).
    Gpu(BlockId),
    /// Only in the host tier: restored into a fresh GPU block.
    Host(SlotRef),
}

/// Result of [`Scheduler::lookup_prefix_plan`].
#[derive(Debug, Default)]
struct PrefixPlan {
    hits: Vec<PrefixHit>,
    hashes: Vec<BlockHash>,
    /// The GPU chain stopped short and a tier exists (counts one host lookup).
    consulted_host: bool,
    /// Copy of the tier's restore policy (read under the lookup lock).
    policy: Option<RestorePolicy>,
    slot_bytes: u64,
    /// Pin nomination `(chain hash of block k-1, k)` from the same chain (16-11).
    pin: Option<(BlockHash, usize)>,
}

impl PrefixPlan {
    fn num_host(&self) -> usize {
        self.hits.iter().filter(|h| matches!(h, PrefixHit::Host(_))).count()
    }

    fn first_host(&self) -> Option<usize> {
        self.hits.iter().position(|h| matches!(h, PrefixHit::Host(_)))
    }

    fn truncate(&mut self, n: usize) {
        self.hits.truncate(n);
        self.hashes.truncate(n);
    }

    fn host_hashes(&self) -> Vec<BlockHash> {
        self.hits
            .iter()
            .zip(&self.hashes)
            .filter(|(h, _)| matches!(h, PrefixHit::Host(_)))
            .map(|(_, &x)| x)
            .collect()
    }

    fn gpu_ids(&self) -> Vec<BlockId> {
        self.hits
            .iter()
            .filter_map(|h| match h {
                PrefixHit::Gpu(b) => Some(*b),
                PrefixHit::Host(_) => None,
            })
            .collect()
    }
}

/// Holds planned host entries for the duration of ONE admission attempt; the
/// entries cannot be evicted or their slots recycled (by demotions triggered by
/// this admission's own allocations) until released.
///
/// Released exactly once: explicitly via [`HeldGuard::release_locked`] inside the
/// restore critical section, or by `Drop` on every other exit path. `Drop` locks
/// the runtime briefly, so a `HeldGuard` must only be dropped while NO
/// `MutexGuard` of the same runtime is alive (std mutexes are not re-entrant).
struct HeldGuard {
    rt: SharedHostKv,
    hashes: Vec<BlockHash>,
    released: bool,
}

impl HeldGuard {
    /// Lock briefly and hold `hashes`; returns the guard and how many were present.
    fn hold(rt: &SharedHostKv, hashes: Vec<BlockHash>) -> (Self, usize) {
        let n = {
            let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
            g.tier.hold(&hashes)
        };
        (Self { rt: rt.clone(), hashes, released: false }, n)
    }

    /// Release inside an existing critical section.
    fn release_locked(&mut self, rt: &mut host_kv::HostKvRuntime) {
        if !std::mem::replace(&mut self.released, true) {
            rt.tier.release(&self.hashes);
        }
    }
}

impl Drop for HeldGuard {
    fn drop(&mut self) {
        if !std::mem::replace(&mut self.released, true) {
            let mut g = self.rt.lock().unwrap_or_else(|e| e.into_inner());
            g.tier.release(&self.hashes);
        }
    }
}

/// Block sizing of one admission for a given plan.
#[derive(Debug, Clone, Copy)]
struct AdmitSizing {
    hit_tokens: usize,
    num_tokens: usize,
    free_needed: usize,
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
            host: None,
            prompt_tokens_computed: 0,
            pins: None,
            pin_candidates: HashMap::new(),
            pins_released_this_step: false,
        }
    }

    /// Install (or remove) the host KV tier. Installs a [`HostKvSink`] on the
    /// block pool so evicted prefix blocks are demoted, and enables the
    /// GPU-then-host admission lookup. Block metadata is recorded for blocks
    /// registered from now on.
    ///
    /// Also (re)creates the auto-pin registry from `rt.pin` (HKV-04). Pins of a
    /// previously installed tier are dropped first: GPU soft refs released, host
    /// entries unpinned.
    pub fn set_host_tier(&mut self, rt: Option<SharedHostKv>) {
        self.drop_all_pins();
        let sink = rt.clone().map(|r| Box::new(HostKvSink(r)) as Box<dyn DemotionSink>);
        self.kv_cache.set_demotion_sink(sink);
        self.pins = rt.as_ref().and_then(|r| {
            let cfg = r.lock().unwrap_or_else(|e| e.into_inner()).pin.clone();
            cfg.enabled.then(|| PinRegistry::new(cfg))
        });
        self.pin_candidates.clear();
        self.host = rt;
    }

    /// The auto-pin registry (HKV-04), if a host tier with pins enabled is installed.
    pub fn pin_registry(&self) -> Option<&PinRegistry> {
        self.pins.as_ref()
    }

    /// The installed host KV tier, if any.
    pub fn host_tier(&self) -> Option<&SharedHostKv> {
        self.host.as_ref()
    }

    /// Prompt tokens scheduled for compute so far (prefix-cache and host-tier
    /// hits excluded; decode tokens never counted).
    pub fn prompt_tokens_computed(&self) -> u64 {
        self.prompt_tokens_computed
    }

    /// Invalidate the prefix cache: GPU hashes, block metadata and (through the
    /// demotion sink) the host tier. Auto-pins are dropped first (their GPU soft
    /// refs would otherwise hold blocks that no longer carry a hash).
    pub fn reset_prefix_cache(&mut self) {
        self.drop_all_pins();
        self.kv_cache.reset_prefix_cache();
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

    /// Block-hash tag for one sequence: the KV-mode tag with its LoRA adapter
    /// folded in (`block::prefix_hash_tag`). Same value at every hashing site.
    fn seq_hash_tag(&self, seq_id: SeqId) -> u64 {
        let lora = self.sequences.get(&seq_id).and_then(|s| s.sampling_params.lora_adapter.as_deref());
        prefix_hash_tag(self.kv_hash_tag, lora)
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
                    self.pin_candidates.remove(&seq_id);
                }
                SequenceStatus::Running => {
                    seq.status = SequenceStatus::Finished(FinishReason::Cancelled);
                    // Will be cleaned up in the next schedule() call
                }
                SequenceStatus::Swapped => {
                    seq.status = SequenceStatus::Finished(FinishReason::Cancelled);
                    self.swapped.retain(|&id| id != seq_id);
                    self.pin_candidates.remove(&seq_id);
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
                self.pin_candidates.remove(&seq_id);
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
        self.pins_released_this_step = false;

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
                self.pin_candidates.remove(&seq_id);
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

        // Pins never cause preemption: release GPU soft pins first (HKV-04).
        if self.above_high_watermark() {
            self.release_soft_pins_under_pressure("high watermark");
        }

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
                let mut alloc_result = self.kv_cache.allocate_slots(
                    &mut seq.blocks,
                    num_tokens,
                    None,
                );
                // A failed allocate_slots (no hits) changes nothing; release GPU
                // soft pins once and retry before preempting (HKV-04).
                if alloc_result.is_none() && self.release_soft_pins_under_pressure("running allocation") {
                    if let Some(seq) = self.sequences.get_mut(&seq_id) {
                        alloc_result = self.kv_cache.allocate_slots(&mut seq.blocks, num_tokens, None);
                    }
                }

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
        // (after releasing GPU soft pins once if that is what keeps us above it).
        if self.above_low_watermark()
            && (self.waiting.is_empty()
                || !self.release_soft_pins_under_pressure("low watermark")
                || self.above_low_watermark())
        {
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
            let plan = if fresh_admission {
                self.lookup_prefix_plan(seq_id)
            } else {
                PrefixPlan::default()
            };
            if plan.num_host() > 0 {
                // Host tier hits: restore path (16-09). Returns false to stop
                // admitting (the sequence stays at the front of the queue, and no
                // host hold is alive any more). Pin release + retry from L1 once.
                if self.admit_with_host_plan(seq_id, plan, output, remaining_budget, remaining_seqs, &mut newly_running) {
                    continue;
                }
                if self.release_soft_pins_under_pressure("admission") {
                    continue;
                }
                break;
            }
            let consulted_host = plan.consulted_host;
            let pin = plan.pin;
            let (hit_blocks, hit_hashes) = (plan.gpu_ids(), plan.hashes);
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
                // L1 stage: no host hold exists. Release GPU soft pins once and
                // re-run the whole admission (lookup + sizing) from scratch.
                if self.release_soft_pins_under_pressure("admission") {
                    continue;
                }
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
                if let Some((key, k)) = pin {
                    self.pin_candidates.entry(seq_id).or_insert(PinCandidate { key, k, observed: false });
                }
                if consulted_host {
                    if let Some(rt) = &self.host {
                        let stats = rt.lock().unwrap_or_else(|e| e.into_inner()).tier.stats();
                        stats.record_lookup(false);
                    }
                }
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
    /// Superseded by the host KV tier (Phase 16): preempted prompt blocks keep
    /// hashes, are demoted on eviction and restored on readmission. Kept for
    /// API compatibility; it has no callers.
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

    /// Admission-time prefix lookup for a sequence: the interleaved GPU-then-host
    /// plan over the single salted hash chain.
    ///
    /// Hashes the prompt's full blocks with the same salted chain as
    /// `register_completed_blocks` and walks it block by block: a GPU prefix-cache
    /// hit, else (with a host tier) a verified host hit (`lookup_verified` against
    /// salt id, parent hash and token ids), else stop. At most
    /// `(num_tokens - 1) / block_size` blocks are reused so at least one token is
    /// always recomputed (logits for sampling). Touches nothing, holds nothing and
    /// updates no counter. The host lock is taken once for the walk, after every
    /// kv_cache lookup (the lock is never held across a kv_cache call).
    fn lookup_prefix_plan(&self, seq_id: SeqId) -> PrefixPlan {
        let mut plan = PrefixPlan::default();
        let seq = match self.sequences.get(&seq_id) {
            Some(s) => s,
            None => return plan,
        };
        if !self.kv_cache.prefix_cache_enabled() {
            return plan;
        }
        let block_size = self.kv_cache.block_size();
        let max_blocks = (seq.prompt_tokens.len() / block_size)
            .min(seq.num_tokens().saturating_sub(1) / block_size);
        // Pin nomination (16-11): k may exceed max_blocks by one (prompt length a
        // multiple of the block size); the same chain call covers both.
        let pin_k = match (&self.pins, seq.sampling_params.pin_prefix_tokens) {
            (Some(r), Some(hint)) => r.blocks_for_hint(hint, seq.prompt_tokens.len() / block_size, block_size),
            _ => 0,
        };
        if max_blocks.max(pin_k) == 0 {
            return plan;
        }
        let mut hashes = salted_block_hash_chain(
            &seq.prompt_tokens,
            block_size,
            seq.sampling_params.cache_salt.as_deref(),
            prefix_hash_tag(self.kv_hash_tag, seq.sampling_params.lora_adapter.as_deref()),
            None,
            0,
            max_blocks.max(pin_k),
        );
        if pin_k > 0 && pin_k <= hashes.len() {
            plan.pin = Some((hashes[pin_k - 1], pin_k));
        }
        hashes.truncate(max_blocks);
        if max_blocks == 0 {
            return plan;
        }
        let Some(rt) = &self.host else {
            // No tier: the classic longest GPU prefix.
            let (cached_blocks, _num_tokens) = self.kv_cache.lookup_computed_blocks(&hashes);
            plan.hashes = hashes[..cached_blocks.len()].to_vec();
            plan.hits = cached_blocks.into_iter().map(PrefixHit::Gpu).collect();
            return plan;
        };
        // GPU hit per chain position (no lock held).
        let gpu: Vec<Option<BlockId>> = (0..hashes.len())
            .map(|i| self.kv_cache.lookup_computed_blocks(&hashes[i..=i]).0.first().copied())
            .collect();
        if gpu.iter().all(Option::is_some) {
            plan.hits = gpu.into_iter().flatten().map(PrefixHit::Gpu).collect();
            plan.hashes = hashes;
            return plan;
        }
        let sid = host_kv::salt_id(
            seq.sampling_params.cache_salt.as_deref(),
            seq.sampling_params.lora_adapter.as_deref(),
        );
        // (L1) one short critical section: verified host lookups, no hold.
        let Ok(g) = rt.lock() else {
            // Poisoned runtime: behave as if there were no tier.
            let n = gpu.iter().take_while(|b| b.is_some()).count();
            plan.hits = gpu.into_iter().take(n).flatten().map(PrefixHit::Gpu).collect();
            plan.hashes = hashes[..n].to_vec();
            return plan;
        };
        plan.consulted_host = true;
        plan.policy = Some(g.restore.clone());
        plan.slot_bytes = g.tier.layout().slot_bytes as u64;
        for (i, &h) in hashes.iter().enumerate() {
            let hit = match gpu[i] {
                Some(b) => PrefixHit::Gpu(b),
                None => {
                    let parent = i.checked_sub(1).map(|p| hashes[p]);
                    let toks = &seq.prompt_tokens[i * block_size..(i + 1) * block_size];
                    match g.tier.lookup_verified(h, sid, parent, toks) {
                        Some(slot) => PrefixHit::Host(slot),
                        None => break,
                    }
                }
            };
            plan.hits.push(hit);
            plan.hashes.push(h);
        }
        drop(g);
        plan
    }

    /// Sizing of an admission of `seq_id` with `plan` (see schedule_waiting).
    fn admit_sizing(&self, seq_id: SeqId, plan: &PrefixPlan, budget: usize) -> AdmitSizing {
        let seq = &self.sequences[&seq_id];
        let block_size = self.kv_cache.block_size();
        let hit_tokens = plan.hits.len() * block_size;
        let num_uncomputed = seq.num_uncomputed_tokens().saturating_sub(hit_tokens);
        let num_tokens = num_uncomputed.min(budget);
        let total_tokens_after = seq.num_computed_tokens() + hit_tokens + num_tokens;
        let blocks_needed = total_tokens_after.div_ceil(block_size);
        let existing_blocks = seq.blocks.num_blocks() + plan.hits.len();
        let new_blocks_needed = blocks_needed.saturating_sub(existing_blocks);
        let rescued = plan
            .hits
            .iter()
            .filter(|h| matches!(h, PrefixHit::Gpu(b) if self.kv_cache.block_ref_count(*b) == 0))
            .count();
        AdmitSizing { hit_tokens, num_tokens, free_needed: new_blocks_needed + rescued + plan.num_host() }
    }

    /// Drop plan entries from the tail while the admission does not fit and the
    /// plan still contains a host entry (a GPU-only plan sizes exactly as before
    /// the host tier). Returns the sizing if it fits.
    fn fit_plan(&self, seq_id: SeqId, plan: &mut PrefixPlan, budget: usize) -> Option<AdmitSizing> {
        loop {
            let sz = self.admit_sizing(seq_id, plan, budget);
            if sz.free_needed == 0 || self.kv_cache.can_allocate(sz.free_needed) {
                return Some(sz);
            }
            if plan.num_host() == 0 {
                return None;
            }
            let n = plan.hits.len() - 1;
            plan.truncate(n);
        }
    }

    /// Host restore policy gate: truncate at the first host entry if the
    /// restore is not worth it. Returns the skip reason.
    fn apply_restore_policy(plan: &mut PrefixPlan, block_size: usize) -> Option<SkipReason> {
        let n = plan.num_host();
        if n == 0 {
            return None;
        }
        let policy = plan.policy.clone().unwrap_or_default();
        match policy.should_restore(n, n as u64 * plan.slot_bytes, n * block_size) {
            Ok(()) => None,
            Err(r) => {
                let cut = plan.first_host().unwrap_or(plan.hits.len());
                plan.truncate(cut);
                Some(r)
            }
        }
    }

    /// Host metadata of block `i` of `seq_id`'s salted chain.
    fn block_meta_for(&self, seq_id: SeqId, i: usize, hashes: &[BlockHash]) -> Arc<BlockMeta> {
        let seq = &self.sequences[&seq_id];
        let bs = self.kv_cache.block_size();
        Arc::new(BlockMeta {
            salt_id: host_kv::salt_id(
                seq.sampling_params.cache_salt.as_deref(),
                seq.sampling_params.lora_adapter.as_deref(),
            ),
            parent: i.checked_sub(1).map(|p| hashes[p]),
            tokens: seq.prompt_tokens[i * bs..(i + 1) * bs].into(),
        })
    }

    /// Admission of the front waiting sequence with a plan that has host hits.
    ///
    /// Order (16-09): size + tail-truncate the plan and apply the restore policy
    /// (no hold yet, so `break` paths need no release); hold the FINAL host
    /// hashes (L1b); touch the GPU hits BEFORE allocating fresh blocks, so a
    /// restore allocation cannot evict a block this admission planned to reuse;
    /// allocate the fresh blocks (may demote other blocks: no lock is held);
    /// enqueue the restore and release the hold (L2); push hits in chain order and
    /// allocate the rest; register the restored hashes only after everything
    /// succeeded. On a restore failure the plan is cut at the first host entry and
    /// every GPU hit at or beyond the cut is freed again; the GPU-only prefix is
    /// admitted. Returns false if the sequence cannot be admitted now (it stays
    /// at the front of the waiting queue and nothing is held or leaked).
    fn admit_with_host_plan(
        &mut self,
        seq_id: SeqId,
        mut plan: PrefixPlan,
        output: &mut SchedulerOutput,
        remaining_budget: &mut usize,
        remaining_seqs: &mut usize,
        newly_running: &mut Vec<SeqId>,
    ) -> bool {
        let block_size = self.kv_cache.block_size();
        let rt = self.host.clone().expect("host plan without a tier");
        let consulted_host = plan.consulted_host;
        let mut skip = Self::apply_restore_policy(&mut plan, block_size);
        let Some(mut sz) = self.fit_plan(seq_id, &mut plan, *remaining_budget) else {
            return false;
        };
        if skip.is_none() {
            // Truncation may have shrunk the host part below the policy.
            if let Some(r) = Self::apply_restore_policy(&mut plan, block_size) {
                skip = Some(r);
                match self.fit_plan(seq_id, &mut plan, *remaining_budget) {
                    Some(s) => sz = s,
                    None => return false,
                }
            }
        }
        if sz.num_tokens == 0 {
            // Fully covered (cannot happen with the max_blocks cap); like today.
            self.waiting.pop_front();
            return true;
        }

        // (L1b) hold the final host hashes right before the GPU touch.
        let host_hashes = plan.host_hashes();
        let mut held = None;
        if !host_hashes.is_empty() {
            let (g, n) = HeldGuard::hold(&rt, host_hashes.clone());
            if n != host_hashes.len() {
                // Defensive: an entry vanished between L1 and L1b (nothing on this
                // thread mutates the tier in between). Fall back to the GPU prefix.
                drop(g);
                let cut = plan.first_host().unwrap_or(plan.hits.len());
                plan.truncate(cut);
                match self.fit_plan(seq_id, &mut plan, *remaining_budget) {
                    Some(s) => sz = s,
                    None => return false,
                }
            } else {
                held = Some(g);
            }
        }

        // From here on the sequence is admitted or pushed back.
        self.waiting.pop_front();

        // (b) touch GPU hits first.
        let gpu_ids = plan.gpu_ids();
        self.kv_cache.touch(&gpu_ids);

        // (c) fresh blocks for the host hits (no lock held: may demote).
        let n_host = plan.num_host();
        let mut fresh: Vec<BlockId> = Vec::new();
        if n_host > 0 {
            match self.kv_cache.allocate_blocks(n_host) {
                Some(f) => fresh = f,
                None => {
                    self.kv_cache.free_blocks(&gpu_ids);
                    drop(held);
                    self.waiting.push_front(seq_id);
                    return false;
                }
            }
        }

        // (d) restore + release in one critical section (L2).
        let mut restored_ok = true;
        if n_host > 0 {
            let items: Vec<(SlotRef, BlockHash, BlockId)> = {
                let mut k = 0;
                plan.hits
                    .iter()
                    .zip(&plan.hashes)
                    .filter_map(|(hit, &h)| match hit {
                        PrefixHit::Host(s) => {
                            let b = fresh[k];
                            k += 1;
                            Some((*s, h, b))
                        }
                        PrefixHit::Gpu(_) => None,
                    })
                    .collect()
            };
            let res = {
                let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
                let r = g.restore(&items, block_size);
                if let Some(h) = held.as_mut() {
                    h.release_locked(&mut g);
                }
                r
            };
            drop(held);
            if let Err(e) = res {
                tracing::debug!("host KV: restore at admission failed, recomputing: {e}");
                restored_ok = false;
                // Fresh blocks were never registered: back to the free queue.
                self.kv_cache.free_blocks(&fresh);
                fresh.clear();
                let cut = plan.first_host().unwrap_or(plan.hits.len());
                let beyond: Vec<BlockId> = plan.hits[cut..]
                    .iter()
                    .filter_map(|h| match h {
                        PrefixHit::Gpu(b) => Some(*b),
                        PrefixHit::Host(_) => None,
                    })
                    .collect();
                self.kv_cache.free_blocks(&beyond);
                plan.truncate(cut);
                sz = self.admit_sizing(seq_id, &plan, *remaining_budget);
            }
        } else {
            drop(held);
        }

        // (e) hit blocks in chain order, then the rest of the allocation.
        let hit_blocks: Vec<BlockId> = {
            let mut k = 0;
            plan.hits
                .iter()
                .map(|h| match h {
                    PrefixHit::Gpu(b) => *b,
                    PrefixHit::Host(_) => {
                        let b = fresh[k];
                        k += 1;
                        b
                    }
                })
                .collect()
        };
        let hit_tokens = sz.hit_tokens;
        let num_tokens = sz.num_tokens;
        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.blocks.num_computed_tokens += hit_tokens;
        if self
            .kv_cache
            .allocate_slots_with_restored(&mut seq.blocks, num_tokens, &hit_blocks)
            .is_none()
        {
            // Frees touched GPU hits and the (unregistered) fresh blocks.
            self.kv_cache.free(&mut seq.blocks);
            self.waiting.push_front(seq_id);
            return false;
        }

        // Register the restored blocks only now.
        let restored: Vec<(usize, BlockId)> = plan
            .hits
            .iter()
            .enumerate()
            .filter(|(_, h)| matches!(h, PrefixHit::Host(_)))
            .map(|(i, _)| i)
            .zip(fresh.iter().copied())
            .collect();
        for (i, b) in &restored {
            let meta = self.block_meta_for(seq_id, *i, &plan.hashes);
            self.kv_cache.cache_block_with_meta(*b, plan.hashes[*i], block_size, meta);
        }

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.block_hashes = plan.hashes.clone();
        seq.num_prefix_cached_tokens = hit_tokens;
        self.kv_cache.record_prefix_lookup(hit_tokens);
        if let Some((key, k)) = plan.pin {
            self.pin_candidates.entry(seq_id).or_insert(PinCandidate { key, k, observed: false });
        }
        {
            let stats = rt.lock().unwrap_or_else(|e| e.into_inner()).tier.stats();
            if consulted_host {
                stats.record_lookup(restored_ok && !restored.is_empty());
            }
            if let Some(r) = skip {
                stats.record_skip(r);
            }
        }

        let seq = self.sequences.get_mut(&seq_id).unwrap();
        seq.status = SequenceStatus::Running;
        newly_running.push(seq_id);
        output.scheduled.push(ScheduledSequence { seq_id, num_tokens, is_first_schedule: true });
        *remaining_budget = remaining_budget.saturating_sub(num_tokens);
        *remaining_seqs = remaining_seqs.saturating_sub(1);
        true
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
            let before = seq.blocks.num_computed_tokens;
            let p = seq.prompt_tokens.len();
            self.prompt_tokens_computed +=
                (p.min(before + num_tokens_computed) - p.min(before)) as u64;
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
    ///
    /// # Auto-pin (HKV-04)
    /// Once all `k` blocks of a sequence's pin nomination are registered (computed
    /// here or reused at admission), the prefix counts one sighting and may be
    /// pinned (see [`Scheduler`]).
    pub fn register_completed_blocks(&mut self, seq_id: SeqId) {
        self.register_completed_blocks_inner(seq_id);
        if self.pins.is_some() {
            self.observe_pin_candidate(seq_id);
        }
    }

    fn register_completed_blocks_inner(&mut self, seq_id: SeqId) {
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
            self.seq_hash_tag(seq_id),
            prev_hash,
            already_registered,
            end_block,
        );
        let new_entries: Vec<(usize, BlockHash)> = hashes
            .into_iter()
            .enumerate()
            .map(|(i, hash)| (block_ids[already_registered + i], hash))
            .collect();

        // Host-tier metadata (only with a tier installed: no overhead otherwise).
        let metas: Option<Vec<Arc<BlockMeta>>> = self.host.as_ref().map(|_| {
            let sid = self.sequences.get(&seq_id).map_or(0, |seq| {
                host_kv::salt_id(
                    seq.sampling_params.cache_salt.as_deref(),
                    seq.sampling_params.lora_adapter.as_deref(),
                )
            });
            let mut parent = prev_hash;
            new_entries
                .iter()
                .enumerate()
                .map(|(i, &(_, hash))| {
                    let start = (already_registered + i) * block_size;
                    let m = Arc::new(BlockMeta {
                        salt_id: sid,
                        parent,
                        tokens: prompt_tokens[start..start + block_size].into(),
                    });
                    parent = Some(hash);
                    m
                })
                .collect()
        });

        // Register each new entry with the KV cache, then push to seq.block_hashes.
        for (i, (block_id, hash)) in new_entries.into_iter().enumerate() {
            match &metas {
                Some(m) => self.kv_cache.cache_block_with_meta(block_id, hash, block_size, m[i].clone()),
                None => self.kv_cache.cache_block(block_id, hash, block_size),
            }
            // Re-acquire seq after each cache_block call to satisfy borrow checker.
            if let Some(seq) = self.sequences.get_mut(&seq_id) {
                seq.block_hashes.push(hash);
            }
        }
    }


    // ─── Auto-pinned system prefix (HKV-04, 16-11) ─────────────────────────

    /// Count a sighting once the sequence's nominated `k` blocks are registered;
    /// pin on the `min_sightings`-th, refresh an existing pin otherwise.
    fn observe_pin_candidate(&mut self, seq_id: SeqId) {
        let Some(c) = self.pin_candidates.get(&seq_id).copied() else { return };
        if c.observed || c.k == 0 {
            return;
        }
        let Some(seq) = self.sequences.get(&seq_id) else { return };
        if seq.block_hashes.len() < c.k || seq.blocks.block_ids.len() < c.k {
            return;
        }
        if seq.block_hashes[c.k - 1] != c.key {
            // Defensive: the registered chain differs from the nomination.
            self.pin_candidates.remove(&seq_id);
            return;
        }
        let hashes = seq.block_hashes[..c.k].to_vec();
        let blocks = seq.blocks.block_ids[..c.k].to_vec();
        if let Some(x) = self.pin_candidates.get_mut(&seq_id) {
            x.observed = true;
        }
        let Some(reg) = self.pins.as_mut() else { return };
        match reg.observe(c.key) {
            PinDecision::Ignore => {}
            PinDecision::Observed { .. } => {
                if reg.is_pinned(c.key) {
                    self.refresh_pin(seq_id, c.key, &hashes, &blocks);
                }
            }
            PinDecision::Pin => self.pin_prefix(seq_id, c.key, hashes, blocks),
        }
    }

    /// Host-pin `hashes[from..]` (demoting missing blocks eagerly from the sequence's
    /// own blocks) in ONE critical section; returns how many leading hashes are
    /// pinned in total. Stops at the first block the host bound or the tier refuses.
    fn pin_host_blocks(&self, seq_id: SeqId, hashes: &[BlockHash], blocks: &[BlockId], from: usize) -> usize {
        let Some(rt) = &self.host else { return 0 };
        let Some(reg) = &self.pins else { return 0 };
        let host_frac = reg.config().host_max_fraction;
        // Metadata first (kv_cache reads, no lock held).
        let metas: Vec<Arc<BlockMeta>> = (from..hashes.len())
            .map(|i| self.kv_cache.block_meta(blocks[i]).unwrap_or_else(|| self.block_meta_for(seq_id, i, hashes)))
            .collect();
        let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
        let sb = g.tier.layout().slot_bytes as u64;
        let bound = (host_frac * g.tier.config().budget_bytes as f64) as u64;
        let mut n = from;
        for (j, i) in (from..hashes.len()).enumerate() {
            let h = hashes[i];
            if !g.tier.is_pinned(h) {
                if g.tier.pinned_bytes() + sb > bound {
                    break;
                }
                if !g.tier.contains(h) {
                    // Eager D2H: the block is held by the running sequence and the
                    // copy is ordered before any later forward on the stream.
                    g.demote(blocks[i], h, &metas[j]);
                }
                if !g.tier.pin(h) {
                    break;
                }
            }
            n = i + 1;
        }
        n
    }

    /// GPU soft pin: one extra ref on the chain's registered blocks
    /// `[have..]`, within `gpu_max_fraction` of the pool. Returns the new refs.
    /// `current` must be the entry's existing refs (a chain-order prefix).
    fn pin_gpu_blocks(&mut self, hashes: &[BlockHash], current: &[BlockId]) -> Vec<BlockId> {
        let Some(reg) = &self.pins else { return Vec::new() };
        let limit = (reg.config().gpu_max_fraction * self.kv_cache.num_total_blocks() as f64).floor() as usize;
        let avail = limit.saturating_sub(reg.gpu_soft_blocks());
        // The blocks the prefix cache would hit (not necessarily the sequence's own
        // blocks if a duplicate was registered concurrently).
        let (canon, _) = self.kv_cache.lookup_computed_blocks(hashes);
        if canon.len() < current.len() || canon[..current.len()] != *current {
            return Vec::new();
        }
        let end = canon.len().min(current.len() + avail);
        let new: Vec<BlockId> = canon[current.len()..end].to_vec();
        self.kv_cache.touch(&new);
        new
    }

    /// Drop one entry's GPU refs and host pins (hashes still pinned by another
    /// entry stay pinned).
    fn drop_pin_entry(&mut self, ev: PinEntry) {
        self.kv_cache.free_blocks(&ev.gpu_blocks);
        let unpin: Vec<BlockHash> = match &self.pins {
            Some(r) => ev.host_hashes().iter().copied().filter(|h| !r.host_pinned_elsewhere(*h, Some(ev.key))).collect(),
            None => ev.host_hashes().to_vec(),
        };
        if let Some(rt) = &self.host {
            let mut g = rt.lock().unwrap_or_else(|e| e.into_inner());
            for h in unpin {
                g.tier.unpin(h);
            }
        }
        tracing::debug!("auto-pin: dropped prefix pin of {} tokens", ev.tokens);
    }

    /// Publish the `pinned_tokens` gauge (and count a pin event).
    fn publish_pin_stats(&self, pin_event: bool) {
        let (Some(rt), Some(reg)) = (&self.host, &self.pins) else { return };
        use std::sync::atomic::Ordering::Relaxed;
        let stats = rt.lock().unwrap_or_else(|e| e.into_inner()).tier.stats();
        stats.pinned_tokens.store(reg.pinned_tokens() as u64, Relaxed);
        if pin_event {
            stats.pin_events.fetch_add(1, Relaxed);
        }
    }

    /// New pin: make room (LRU), hard host pin, soft GPU pin, admit, stats.
    fn pin_prefix(&mut self, seq_id: SeqId, key: BlockHash, hashes: Vec<BlockHash>, blocks: Vec<BlockId>) {
        if let Some(ev) = self.pins.as_mut().and_then(PinRegistry::make_room) {
            self.drop_pin_entry(ev);
        }
        let k = hashes.len();
        let host_n = self.pin_host_blocks(seq_id, &hashes, &blocks, 0);
        let gpu = self.pin_gpu_blocks(&hashes, &[]);
        let (n_gpu, tokens) = (gpu.len(), k * self.kv_cache.block_size());
        let seen = self.pins.as_ref().map_or(0, |r| r.config().min_sightings);
        let entry = PinEntry {
            key,
            hashes,
            gpu_blocks: gpu,
            host_pinned: host_n > 0,
            host_pinned_blocks: host_n,
            tokens,
            seen,
            tick: 0,
        };
        if let Some(ev) = self.pins.as_mut().and_then(|r| r.admit(entry)) {
            self.drop_pin_entry(ev);
        }
        self.publish_pin_stats(true);
        tracing::info!(
            "auto-pinned system prefix: {tokens} tokens ({k} blocks), host {} ({host_n} blocks), gpu soft {n_gpu}",
            host_n > 0
        );
    }

    /// A pinned prefix seen again: re-acquire released GPU soft refs and re-pin
    /// host blocks that are missing (e.g. after a reset), within the bounds.
    fn refresh_pin(&mut self, seq_id: SeqId, key: BlockHash, hashes: &[BlockHash], blocks: &[BlockId]) {
        let Some(e) = self.pins.as_ref().and_then(|r| r.entry(key)) else { return };
        let current = e.gpu_blocks.clone();
        let all_host = {
            let Some(rt) = &self.host else { return };
            let g = rt.lock().unwrap_or_else(|e| e.into_inner());
            hashes.iter().all(|h| g.tier.is_pinned(*h))
        };
        let host_n = if all_host { hashes.len() } else { self.pin_host_blocks(seq_id, hashes, blocks, 0) };
        let new = if current.len() < hashes.len() { self.pin_gpu_blocks(hashes, &current) } else { Vec::new() };
        if let Some(e) = self.pins.as_mut().and_then(|r| r.entry_mut(key)) {
            e.gpu_blocks.extend(new);
            e.host_pinned_blocks = host_n;
            e.host_pinned = host_n > 0;
        }
    }

    /// Release every GPU soft pin, at most once per `schedule()` call. Returns true
    /// if refs were dropped (the caller retries). Never called inside an
    /// admission's host hold window.
    fn release_soft_pins_under_pressure(&mut self, why: &str) -> bool {
        if self.pins_released_this_step {
            return false;
        }
        let Some(reg) = self.pins.as_mut() else { return false };
        if reg.gpu_soft_blocks() == 0 {
            return false;
        }
        self.pins_released_this_step = true;
        let ids = reg.release_gpu_soft_pins();
        self.kv_cache.free_blocks(&ids);
        tracing::debug!("auto-pin: released {} GPU soft-pinned blocks ({why})", ids.len());
        true
    }

    /// Drop every pin (GPU refs and host pins); the registry (if any) stays.
    fn drop_all_pins(&mut self) {
        let Some(reg) = self.pins.as_mut() else { return };
        let entries = reg.clear();
        if entries.is_empty() {
            return;
        }
        for e in entries {
            self.drop_pin_entry(e);
        }
        self.publish_pin_stats(false);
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
            multimodal: parent.multimodal.clone(),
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

    /// GPU prefix cache keys on the LoRA adapter: a different adapter (same or no
    /// salt) never hits another adapter's blocks; the same adapter still hits.
    #[test]
    fn prefix_cache_lora_isolation() {
        let prompt: Vec<u32> = (0u32..40).collect(); // 2 full blocks + 8
        let p = |salt: Option<&str>, lora: Option<&str>| SamplingParams {
            cache_salt: salt.map(str::to_string),
            lora_adapter: lora.map(str::to_string),
            ..default_params()
        };
        let cases: [(Option<&str>, Option<&str>, Option<&str>, Option<&str>, usize); 6] = [
            (None, Some("x"), None, Some("y"), 40),
            (Some("t"), Some("x"), Some("t"), Some("y"), 40),
            (None, Some("x"), None, None, 40),
            (None, None, None, Some("x"), 40),
            (None, Some("x"), None, Some("x"), 8),
            (Some("t"), Some("x"), Some("t"), Some("x"), 8),
        ];
        for (sa, la, sb, lb, want) in cases {
            let mut sched = test_scheduler(32);
            run_and_finish(&mut sched, prompt.clone(), p(sa, la));
            let id = sched.add_request(prompt.clone(), p(sb, lb));
            let out = sched.schedule();
            let n = out.scheduled.iter().find(|s| s.seq_id == id).unwrap().num_tokens;
            assert_eq!(n, want, "A=({sa:?},{la:?}) B=({sb:?},{lb:?})");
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

    // ─── Host KV tier (16-09) ───────────────────────────────────────────

    use crate::serving::host_kv::copier::RecordingCopier;
    use crate::serving::host_kv::{
        HostKvConfig, HostKvRuntime, HostKvStatsSnapshot, HostKvTier, HostSlot, KvBlockCopier, SlotLayout,
        TierNamespace,
    };
    use crate::serving::host_ram::HostRamAccountant;

    /// RecordingCopier plus an h2d-only failure switch (RecordingCopier's
    /// `fail_next` would be consumed by demotions during the admission).
    struct TestCopier {
        rec: RecordingCopier,
        fail_h2d_next: bool,
    }

    impl KvBlockCopier for TestCopier {
        fn d2h(&mut self, items: &[(BlockId, HostSlot)]) -> candle_core::Result<u64> {
            self.rec.d2h(items)
        }
        fn h2d(&mut self, items: &[(HostSlot, BlockId)]) -> candle_core::Result<u64> {
            if std::mem::take(&mut self.fail_h2d_next) {
                candle_core::bail!("TestCopier: injected h2d failure");
            }
            self.rec.h2d(items)
        }
        fn sync(&self) -> candle_core::Result<()> {
            self.rec.sync()
        }
        fn layout(&self) -> &SlotLayout {
            self.rec.layout()
        }
        fn can_enqueue(&self) -> Result<(), SkipReason> {
            self.rec.can_enqueue()
        }
        fn name(&self) -> &'static str {
            "test"
        }
    }

    const SB: u64 = 8192;
    const NB: usize = 24;

    fn host_rt(budget_slots: u64, chunk_slots: u64) -> SharedHostKv {
        let layout = SlotLayout::new(2, vec![2048, 2048]);
        let cfg = HostKvConfig {
            budget_bytes: budget_slots * SB,
            chunk_bytes: chunk_slots * SB,
            want_pinned: false,
            max_pinned_fraction: 0.25,
        };
        let acct = HostRamAccountant::shared_simulated(0, None, 1 << 40);
        let tier = HostKvTier::new(TierNamespace(9), layout.clone(), cfg, acct, &candle_core::Device::Cpu);
        let copier = TestCopier { rec: RecordingCopier::new(layout, NB), fail_h2d_next: false };
        HostKvRuntime::new(tier, Box::new(copier)).into_shared()
    }

    fn host_sched_with(budget_slots: u64, chunk_slots: u64, max_batched: usize) -> (Scheduler, SharedHostKv) {
        let config = SchedulerConfig {
            max_num_batched_tokens: max_batched,
            max_num_seqs: 8,
            kv_cache: test_kv_config(NB),
            watermark_low: 0.80,
            watermark_high: 0.95,
        };
        let mut s = Scheduler::new(config);
        let rt = host_rt(budget_slots, chunk_slots);
        s.set_host_tier(Some(rt.clone()));
        assert!(s.host_tier().is_some());
        (s, rt)
    }

    fn host_sched() -> (Scheduler, SharedHostKv) {
        host_sched_with(64, 4, 256)
    }

    fn with_copier<R>(rt: &SharedHostKv, f: impl FnOnce(&mut TestCopier) -> R) -> R {
        let mut g = rt.lock().unwrap();
        let any: &mut dyn std::any::Any = &mut *g.copier;
        f(any.downcast_mut::<TestCopier>().expect("TestCopier"))
    }

    fn st(rt: &SharedHostKv) -> HostKvStatsSnapshot {
        rt.lock().unwrap().tier.stats().snapshot()
    }

    fn held(rt: &SharedHostKv) -> usize {
        rt.lock().unwrap().tier.held_count()
    }

    fn dev(rt: &SharedHostKv, b: BlockId) -> Vec<u8> {
        with_copier(rt, |c| c.rec.device_blocks[b].clone())
    }

    fn h2d_calls(rt: &SharedHostKv) -> Vec<Vec<BlockId>> {
        with_copier(rt, |c| c.rec.h2d_calls.clone())
    }

    fn toks(base: u32, n: usize) -> Vec<u32> {
        (base..base + n as u32).collect()
    }

    fn salted(salt: &str) -> SamplingParams {
        SamplingParams { cache_salt: Some(salt.into()), ..SamplingParams::default() }
    }

    fn chain(p: &[u32], salt: Option<&str>) -> Vec<BlockHash> {
        salted_block_hash_chain(p, 16, salt, 0, None, 0, p.len() / 16)
    }

    /// Admit `prompt`, run its whole (possibly chunked) prefill, register, finish.
    fn prefill_and_finish(s: &mut Scheduler, prompt: Vec<u32>, params: SamplingParams) -> Vec<BlockId> {
        let n = prompt.len();
        let id = s.add_request(prompt, params);
        for _ in 0..100 {
            let out = s.schedule();
            if let Some(x) = out.scheduled.iter().find(|x| x.seq_id == id) {
                s.update_after_step(id, x.num_tokens);
                s.register_completed_blocks(id);
            }
            if s.get_sequence(id).unwrap().num_computed_tokens() >= n {
                break;
            }
        }
        assert!(s.get_sequence(id).unwrap().num_computed_tokens() >= n, "prefill did not finish");
        let blocks = s.get_sequence(id).unwrap().blocks.block_ids.clone();
        s.finish_sequence(id, FinishReason::MaxTokens);
        let out = s.schedule();
        assert!(out.finished.contains(&id));
        s.remove_finished(id);
        blocks
    }

    /// B and C (180 tokens each) reuse every free block, evicting earlier prefixes.
    fn flood(s: &mut Scheduler) {
        prefill_and_finish(s, toks(2000, 180), SamplingParams::default());
        prefill_and_finish(s, toks(3000, 180), SamplingParams::default());
    }

    /// Admit `prompt` and run one schedule(); returns (id, tokens scheduled for it).
    fn admit(s: &mut Scheduler, prompt: Vec<u32>, params: SamplingParams) -> (SeqId, usize) {
        let id = s.add_request(prompt, params);
        let out = s.schedule();
        let n = out.scheduled.iter().find(|x| x.seq_id == id).map_or(0, |x| x.num_tokens);
        (id, n)
    }

    fn block_ids(s: &Scheduler, id: SeqId) -> Vec<BlockId> {
        s.get_sequence(id).unwrap().blocks.block_ids.clone()
    }

    #[test]
    fn host_tier_demote_on_flood() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        let a_blocks = prefill_and_finish(&mut s, a.clone(), default_params());
        assert_eq!(a_blocks.len(), 7);
        assert_eq!(st(&rt).demoted_blocks, 0);
        flood(&mut s);
        assert_eq!(st(&rt).demoted_blocks, 6, "A's 6 full blocks demoted (the partial one has no hash)");
        let g = rt.lock().unwrap();
        for h in chain(&a, None).iter().take(6) {
            assert!(g.tier.contains(*h));
        }
        assert_eq!(g.tier.held_count(), 0);
    }

    #[test]
    fn host_tier_restore_on_readmit() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        let a_blocks = prefill_and_finish(&mut s, a.clone(), default_params());
        let orig: Vec<Vec<u8>> = a_blocks[..6].iter().map(|&b| dev(&rt, b)).collect();
        flood(&mut s);
        let hits_before = s.prefix_cache_hit_tokens();
        // Cold A, B and C each consulted the (empty or missing) tier once.
        assert_eq!((st(&rt).lookups, st(&rt).hits), (3, 0));
        let (id, n) = admit(&mut s, a.clone(), default_params());
        assert_eq!(n, 4, "only the last 4 tokens are computed");
        let seq = s.get_sequence(id).unwrap();
        assert_eq!(seq.num_computed_tokens(), 96, "capped at (100-1)/16 = 6 blocks");
        assert_eq!(seq.num_prefix_cached_tokens, 96);
        let ids = block_ids(&s, id);
        assert_eq!(ids.len(), 7);
        let snap = st(&rt);
        assert_eq!((snap.restored_blocks, snap.restored_tokens), (6, 96));
        assert_eq!((snap.lookups, snap.hits), (4, 1));
        assert_eq!(h2d_calls(&rt).last().unwrap(), &ids[..6].to_vec(), "one restore, chain order");
        for i in 0..6 {
            assert_eq!(dev(&rt, ids[i]), orig[i], "restored block {i} == A's original bytes");
        }
        assert_eq!(s.prefix_cache_hit_tokens(), hits_before + 96);
        let ch = chain(&a, None);
        for i in 0..6 {
            assert_eq!(s.kv_cache().block_hash(ids[i]), Some(ch[i]), "restored hash registered");
            let m = s.kv_cache().block_meta(ids[i]).expect("restored meta");
            assert_eq!(m.parent, i.checked_sub(1).map(|p| ch[p]));
        }
        assert_eq!(held(&rt), 0);
        // Finish it; a third identical request hits on the GPU, no new h2d.
        s.update_after_step(id, 4);
        s.register_completed_blocks(id);
        s.finish_sequence(id, FinishReason::MaxTokens);
        s.schedule();
        s.remove_finished(id);
        let calls = h2d_calls(&rt).len();
        let (id3, n3) = admit(&mut s, a, default_params());
        assert_eq!(n3, 4);
        assert_eq!(&block_ids(&s, id3)[..6], &ids[..6], "GPU hits on the restored blocks");
        assert_eq!(h2d_calls(&rt).len(), calls, "no new h2d");
        assert_eq!(st(&rt).lookups, 4, "an all-GPU hit does not consult the tier");
    }

    #[test]
    fn host_tier_interleaved() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        let a_blocks = prefill_and_finish(&mut s, a.clone(), default_params());
        assert_eq!(a_blocks[..6], [0, 1, 2, 3, 4, 5]);
        let orig: Vec<Vec<u8>> = (0..6).map(|b| dev(&rt, b)).collect();
        // A running sequence holds blocks 0-2; evict the rest (3-5 go to the tier).
        s.kv_cache_mut().touch(&[0, 1, 2]);
        let holder = s.kv_cache_mut().allocate_blocks(21).unwrap();
        s.kv_cache_mut().free_blocks(&holder);
        assert_eq!(st(&rt).demoted_blocks, 3);
        let id = s.add_request(a, default_params());
        let plan = s.lookup_prefix_plan(id);
        assert!(plan.consulted_host);
        assert_eq!(plan.hits.len(), 6);
        assert_eq!(plan.hits[..3], [PrefixHit::Gpu(0), PrefixHit::Gpu(1), PrefixHit::Gpu(2)]);
        assert!(plan.hits[3..].iter().all(|h| matches!(h, PrefixHit::Host(_))));
        let out = s.schedule();
        assert_eq!(out.scheduled.iter().find(|x| x.seq_id == id).unwrap().num_tokens, 4);
        let ids = block_ids(&s, id);
        assert_eq!(ids[..3], [0, 1, 2], "chain order kept");
        assert_eq!(h2d_calls(&rt).last().unwrap(), &ids[3..6].to_vec());
        for i in 0..6 {
            assert_eq!(dev(&rt, ids[i]), orig[i], "block {i}");
        }
        assert_eq!(s.kv_cache().block_ref_count(0), 2, "holder + this sequence");
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_salt_isolation() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), salted("s1"));
        flood(&mut s);
        let before = st(&rt);
        let (id2, n2) = admit(&mut s, a.clone(), salted("s2"));
        assert_eq!(n2, 100, "s2 recomputes everything");
        let after = st(&rt);
        assert_eq!(after.lookups, before.lookups + 1);
        assert_eq!(after.hits, before.hits);
        assert_eq!(after.restored_blocks, before.restored_blocks);
        s.update_after_step(id2, 100);
        s.register_completed_blocks(id2);
        s.finish_sequence(id2, FinishReason::MaxTokens);
        s.schedule();
        s.remove_finished(id2);
        let (_id3, n3) = admit(&mut s, a, salted("s1"));
        assert_eq!(n3, 4, "s1 restores its own blocks");
        assert_eq!(st(&rt).restored_blocks, before.restored_blocks + 6);
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_lora_isolation() {
        // Both the GPU chain (prefix_hash_tag) and the host entry's salt id
        // include the adapter: a different adapter never restores another's blocks.
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        let lx = SamplingParams { lora_adapter: Some("x".into()), ..SamplingParams::default() };
        let ly = SamplingParams { lora_adapter: Some("y".into()), ..SamplingParams::default() };
        prefill_and_finish(&mut s, a.clone(), lx.clone());
        flood(&mut s);
        let (_id, n) = admit(&mut s, a.clone(), ly);
        assert_eq!(n, 100);
        assert_eq!(st(&rt).restored_blocks, 0);
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_lora_gpu_isolation() {
        // Blocks still resident on the GPU: a different adapter gets no GPU hit
        // (and no host restore); the same adapter hits on the GPU.
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        let lx = SamplingParams { lora_adapter: Some("x".into()), ..SamplingParams::default() };
        let ly = SamplingParams { lora_adapter: Some("y".into()), ..SamplingParams::default() };
        prefill_and_finish(&mut s, a.clone(), lx.clone());
        let (id_y, n_y) = admit(&mut s, a.clone(), ly);
        assert_eq!(n_y, 100, "adapter y must not reuse adapter x's GPU blocks");
        assert_eq!(st(&rt).restored_blocks, 0);
        s.finish_sequence(id_y, FinishReason::MaxTokens);
        s.schedule();
        s.remove_finished(id_y);
        let (_id_x, n_x) = admit(&mut s, a, lx);
        assert_eq!(n_x, 4, "adapter x reuses its own 6 GPU blocks");
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_verification_guard() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        flood(&mut s);
        let ch = chain(&a, None);
        {
            // Same hash, wrong tokens (a colliding or corrupted entry).
            let mut g = rt.lock().unwrap();
            g.tier.remove(ch[3]);
            let bad = BlockMeta { salt_id: 0, parent: Some(ch[2]), tokens: vec![7u32; 16].into() };
            assert!(matches!(g.tier.insert(ch[3], &bad), host_kv::InsertOutcome::Inserted(_)));
        }
        let (id, n) = admit(&mut s, a, default_params());
        assert_eq!(s.get_sequence(id).unwrap().num_computed_tokens(), 48, "stops at the bad block");
        assert_eq!(n, 52);
        assert_eq!(st(&rt).restored_blocks, 3);
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_capacity_truncation() {
        let (mut s, rt) = host_sched_with(64, 4, 32);
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        flood(&mut s);
        let holders = s.kv_cache_mut().allocate_blocks(19).unwrap();
        assert_eq!(s.num_free_blocks(), 5);
        let (id, n) = admit(&mut s, a, default_params());
        // 6 hits need 7 free blocks; 3 hits + 32 budgeted tokens need exactly 5.
        assert_eq!(s.get_sequence(id).unwrap().num_computed_tokens(), 48);
        assert_eq!(n, 32);
        assert_eq!(st(&rt).restored_blocks, 3);
        assert_eq!(block_ids(&s, id).len(), 5);
        assert_eq!(s.num_free_blocks() + holders.len() + block_ids(&s, id).len(), NB, "no leaked blocks");
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_no_evict_planned_gpu_hits() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        let orig: Vec<Vec<u8>> = (0..6).map(|b| dev(&rt, b)).collect();
        // Evict 6,5,4,3 (LRU order); 2,1,0 stay cached at the head of the free queue.
        let holder = s.kv_cache_mut().allocate_blocks(21).unwrap();
        assert!(!holder.contains(&0) && !holder.contains(&2));
        s.kv_cache_mut().free_blocks(&holder);
        for b in 0..3 {
            assert_eq!(s.kv_cache().block_ref_count(b), 0, "GPU hit {b} is free (ref 0)");
        }
        let (id, n) = admit(&mut s, a, default_params());
        assert_eq!(n, 4);
        let ids = block_ids(&s, id);
        assert_eq!(ids[..3], [0, 1, 2]);
        let fresh = h2d_calls(&rt).last().unwrap().clone();
        assert!(fresh.iter().all(|b| *b > 2), "restore blocks never reuse planned GPU hits: {fresh:?}");
        assert_eq!(fresh, ids[3..6].to_vec());
        for i in 0..6 {
            assert_eq!(dev(&rt, ids[i]), orig[i], "block {i}");
        }
    }

    #[test]
    fn host_tier_min_blocks() {
        let (mut s, rt) = host_sched();
        rt.lock().unwrap().restore.min_restore_blocks = 4;
        let a = toks(1000, 60); // 3 full blocks
        prefill_and_finish(&mut s, a.clone(), default_params());
        flood(&mut s);
        let (id, n) = admit(&mut s, a, default_params());
        assert_eq!(n, 60, "full recompute");
        assert_eq!(s.get_sequence(id).unwrap().num_computed_tokens(), 0);
        let snap = st(&rt);
        assert_eq!(snap.restored_blocks, 0);
        assert_eq!(snap.skipped(SkipReason::MinBlocks), 1);
        assert_eq!((snap.lookups, snap.hits), (4, 0), "A, B, C cold + this admission; no hit");
        assert_eq!(held(&rt), 0);
    }

    fn blocked_setup() -> (Scheduler, SharedHostKv, Vec<u32>, Vec<BlockId>) {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        flood(&mut s);
        let holders = s.kv_cache_mut().allocate_blocks(19).unwrap();
        (s, rt, a, holders)
    }

    #[test]
    fn host_tier_cannot_admit_break() {
        let (mut s, rt, a, _holders) = blocked_setup();
        let calls = h2d_calls(&rt).len();
        let id = s.add_request(a.clone(), default_params());
        let out = s.schedule();
        assert!(out.scheduled.is_empty());
        assert_eq!(s.num_waiting(), 1);
        assert_eq!(s.get_sequence(id).unwrap().status, SequenceStatus::Waiting);
        assert_eq!(held(&rt), 0);
        assert_eq!(h2d_calls(&rt).len(), calls, "no restore enqueued");
        let mut g = rt.lock().unwrap();
        let ch = chain(&a, None);
        for h in &ch[..6] {
            assert!(g.tier.contains(*h) && !g.tier.is_held(*h));
        }
        // Still evictable: a shrink to 0 frees every chunk.
        let rt2 = &mut *g;
        let copier = &rt2.copier;
        assert!(rt2.tier.shrink_to(0, &|| copier.sync()) > 0);
        assert_eq!(rt2.tier.len(), 0);
    }

    #[test]
    fn host_tier_repeated_schedule_while_waiting() {
        let (mut s, rt, a, holders) = blocked_setup();
        let before = st(&rt);
        let len = rt.lock().unwrap().tier.len();
        let id = s.add_request(a, default_params());
        for _ in 0..20 {
            assert!(s.schedule().scheduled.is_empty());
            assert_eq!(held(&rt), 0);
            assert_eq!(rt.lock().unwrap().tier.len(), len);
        }
        assert_eq!(st(&rt).lookups, before.lookups, "not counted while waiting");
        assert_eq!(s.prefix_cache_misses() + s.prefix_cache_hits(), 3, "GPU counters untouched too");
        s.kv_cache_mut().free_blocks(&holders);
        let out = s.schedule();
        assert_eq!(out.scheduled.iter().find(|x| x.seq_id == id).unwrap().num_tokens, 4);
        let after = st(&rt);
        assert_eq!(after.lookups, before.lookups + 1, "counted once, on admission");
        assert_eq!(after.restored_blocks, before.restored_blocks + 6);
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_failure_path() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        flood(&mut s);
        with_copier(&rt, |c| c.fail_h2d_next = true);
        let (id, n) = admit(&mut s, a, default_params());
        assert_eq!(n, 100, "falls back to recompute");
        let seq = s.get_sequence(id).unwrap();
        assert_eq!(seq.status, SequenceStatus::Running);
        assert_eq!(seq.num_computed_tokens(), 0);
        let ids = block_ids(&s, id);
        assert_eq!(ids.len(), 7);
        for b in &ids {
            assert_eq!(s.kv_cache().block_hash(*b), None, "nothing registered");
        }
        let snap = st(&rt);
        assert_eq!(snap.restored_blocks, 0);
        assert_eq!(snap.skipped(SkipReason::CopyError), 1);
        assert_eq!(s.num_free_blocks(), NB - 7, "fresh restore blocks returned");
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_interleaved_failure() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 90); // 5 full blocks
        let a_blocks = prefill_and_finish(&mut s, a.clone(), default_params());
        assert_eq!(a_blocks, vec![0, 1, 2, 3, 4, 5]);
        s.kv_cache_mut().touch(&[0, 1, 3]);
        let holder = s.kv_cache_mut().allocate_blocks(21).unwrap();
        s.kv_cache_mut().free_blocks(&holder);
        let id = s.add_request(a, default_params());
        let plan = s.lookup_prefix_plan(id);
        assert_eq!(plan.hits.len(), 5);
        assert!(matches!(
            plan.hits[..],
            [PrefixHit::Gpu(0), PrefixHit::Gpu(1), PrefixHit::Host(_), PrefixHit::Gpu(3), PrefixHit::Host(_)]
        ));
        with_copier(&rt, |c| c.fail_h2d_next = true);
        let out = s.schedule();
        assert_eq!(out.scheduled.iter().find(|x| x.seq_id == id).unwrap().num_tokens, 58);
        let ids = block_ids(&s, id);
        assert_eq!(ids[..2], [0, 1], "GPU prefix before the cut kept");
        assert_eq!(ids.len(), 6);
        assert_eq!(s.kv_cache().block_ref_count(3), 1, "touched g3 freed again");
        assert_eq!(s.kv_cache().block_ref_count(0), 2);
        // Distinct allocated blocks: holder-touched {0,1,3} + 4 new for the sequence.
        assert_eq!(s.num_free_blocks(), NB - 7);
        assert_eq!(held(&rt), 0);
        assert_eq!(st(&rt).skipped(SkipReason::CopyError), 1);
    }

    #[test]
    fn host_tier_planned_slots_not_recycled() {
        let (mut s, rt) = host_sched_with(6, 6, 256);
        let a = toks(1000, 100);
        let a_blocks = prefill_and_finish(&mut s, a.clone(), default_params());
        let orig: Vec<Vec<u8>> = a_blocks[..6].iter().map(|&b| dev(&rt, b)).collect();
        flood(&mut s);
        {
            let g = rt.lock().unwrap();
            assert_eq!(g.tier.len(), 6);
            assert_eq!(g.tier.capacity_bytes(), 6 * SB, "tier full with exactly A's blocks");
        }
        let before = st(&rt);
        let (id, n) = admit(&mut s, a, default_params());
        assert_eq!(n, 4);
        let after = st(&rt);
        // allocate_blocks(6) for the restore pops 18 (partial, unhashed) and B's
        // hashed 17..13: the tier is full of held entries, so those 5 demotions are
        // refused (Budget), never evictions of planned entries.
        assert_eq!(after.skipped(SkipReason::Budget) - before.skipped(SkipReason::Budget), 5);
        // The hold ends with the restore (L2). The remainder allocation afterwards
        // pops one more hashed block, which may evict an already restored entry
        // (its H2D was enqueued first, so stream order protects it).
        assert!(after.evictions - before.evictions <= 1);
        assert_eq!(after.restored_blocks, 6);
        let ids = block_ids(&s, id);
        for i in 0..6 {
            assert_eq!(dev(&rt, ids[i]), orig[i], "restored block {i} byte-for-byte");
        }
        assert_eq!(held(&rt), 0);
    }

    #[test]
    fn host_tier_demotion_during_admission() {
        let (tx, rx) = std::sync::mpsc::channel();
        let h = std::thread::spawn(move || {
            let (mut s, rt) = host_sched();
            let a = toks(1000, 100);
            prefill_and_finish(&mut s, a.clone(), default_params());
            flood(&mut s);
            let hashed: Vec<bool> =
                (0..NB).map(|b| s.kv_cache().block_hash(b).is_some() && s.kv_cache().block_meta(b).is_some()).collect();
            let before = st(&rt).demoted_blocks;
            let (id, n) = admit(&mut s, a, default_params());
            assert_eq!(n, 4);
            let popped = block_ids(&s, id).iter().filter(|&&b| hashed[b]).count();
            assert!(popped > 0, "the restore allocation popped hashed blocks");
            assert_eq!(st(&rt).demoted_blocks, before + popped as u64);
            assert_eq!(held(&rt), 0);
            tx.send(()).unwrap();
        });
        match rx.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(()) => h.join().unwrap(),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                h.join().unwrap(); // propagate the panic
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("deadlock: admission did not finish in 10 s"),
        }
    }

    #[test]
    fn reset_clears_tier() {
        let (mut s, rt) = host_sched();
        let a = toks(1000, 100);
        let a_blocks = prefill_and_finish(&mut s, a, default_params());
        flood(&mut s);
        assert!(rt.lock().unwrap().tier.len() > 0);
        s.reset_prefix_cache();
        assert_eq!(rt.lock().unwrap().tier.len(), 0);
        for b in 0..NB {
            assert!(s.kv_cache().block_hash(b).is_none() && s.kv_cache().block_meta(b).is_none());
        }
        let _ = a_blocks;
    }

    #[test]
    fn host_tier_uninstall() {
        let (mut s, rt) = host_sched();
        s.set_host_tier(None);
        assert!(s.host_tier().is_none());
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        assert!(s.kv_cache().block_meta(0).is_none(), "no meta without a tier");
        flood(&mut s);
        assert_eq!(st(&rt).demoted_blocks, 0);
        let (_id, n) = admit(&mut s, a, default_params());
        assert_eq!(n, 100);
    }

    #[test]
    fn prompt_tokens_computed() {
        let (mut s, _rt) = host_sched();
        let a = toks(1000, 100);
        prefill_and_finish(&mut s, a.clone(), default_params());
        assert_eq!(s.prompt_tokens_computed(), 100, "cold A");
        flood(&mut s);
        assert_eq!(s.prompt_tokens_computed(), 460);
        let (id, n) = admit(&mut s, a, default_params());
        assert_eq!(n, 4);
        s.update_after_step(id, 4);
        assert_eq!(s.prompt_tokens_computed(), 464, "restored A adds 100 - 96");
        s.update_after_step(id, 1);
        s.update_after_step(id, 1);
        assert_eq!(s.prompt_tokens_computed(), 464, "decode tokens not counted");
        // Without a tier, a GPU prefix hit also reduces it.
        let mut g = test_scheduler(32);
        let p: Vec<u32> = (0u32..40).collect();
        run_and_finish(&mut g, p.clone(), default_params());
        let id2 = g.add_request(p, default_params());
        let out = g.schedule();
        let n2 = out.scheduled.iter().find(|x| x.seq_id == id2).unwrap().num_tokens;
        g.update_after_step(id2, n2);
        assert_eq!(g.prompt_tokens_computed(), 40 + 8);
    }

    // ─── Auto-pinned system prefix (16-11) ──────────────────────────────

    use crate::serving::host_kv::PinConfig;

    fn pin_params(n: usize) -> SamplingParams {
        SamplingParams { pin_prefix_tokens: Some(n), ..SamplingParams::default() }
    }

    fn pin_salted(n: usize, salt: &str) -> SamplingParams {
        SamplingParams { pin_prefix_tokens: Some(n), cache_salt: Some(salt.into()), ..SamplingParams::default() }
    }

    /// Scheduler with a host tier (`budget_slots`, `chunk_slots`), batch budget,
    /// high watermark and a modified PinConfig.
    fn pin_sched_cfg(
        budget_slots: u64,
        chunk_slots: u64,
        max_batched: usize,
        watermark_high: f64,
        f: impl FnOnce(&mut PinConfig),
    ) -> (Scheduler, SharedHostKv) {
        let config = SchedulerConfig {
            max_num_batched_tokens: max_batched,
            max_num_seqs: 8,
            kv_cache: test_kv_config(NB),
            watermark_low: 0.80,
            watermark_high,
        };
        let mut s = Scheduler::new(config);
        let rt = host_rt(budget_slots, chunk_slots);
        f(&mut rt.lock().unwrap().pin);
        s.set_host_tier(Some(rt.clone()));
        (s, rt)
    }

    fn pin_sched() -> (Scheduler, SharedHostKv) {
        pin_sched_cfg(64, 4, 256, 0.95, |_| {})
    }

    /// System prefix S (96 tokens = 6 blocks) and distinct 20-token user parts.
    fn sys() -> Vec<u32> {
        toks(5000, 96)
    }

    fn convo(prefix: &[u32], i: u32) -> Vec<u32> {
        [prefix, &toks(20_000 + 100 * i, 20)[..]].concat()
    }

    /// Like `prefill_and_finish`, asserting that no host hold survives any
    /// `schedule()` call. Returns the tokens reused at admission (num_computed
    /// right after the first schedule).
    fn run_checked(s: &mut Scheduler, rt: Option<&SharedHostKv>, prompt: Vec<u32>, params: SamplingParams) -> usize {
        let n = prompt.len();
        let id = s.add_request(prompt, params);
        let mut hit = None;
        for _ in 0..100 {
            let out = s.schedule();
            if let Some(rt) = rt {
                assert_eq!(held(rt), 0, "no host hold survives schedule()");
            }
            if let Some(x) = out.scheduled.iter().find(|x| x.seq_id == id) {
                if hit.is_none() {
                    hit = Some(s.get_sequence(id).unwrap().num_computed_tokens());
                }
                s.update_after_step(id, x.num_tokens);
                s.register_completed_blocks(id);
            }
            if s.get_sequence(id).unwrap().num_computed_tokens() >= n {
                break;
            }
        }
        assert!(s.get_sequence(id).unwrap().num_computed_tokens() >= n, "prefill did not finish");
        s.finish_sequence(id, FinishReason::MaxTokens);
        let out = s.schedule();
        if let Some(rt) = rt {
            assert_eq!(held(rt), 0);
        }
        assert!(out.finished.contains(&id));
        s.remove_finished(id);
        hit.unwrap()
    }

    fn soft(s: &Scheduler) -> usize {
        s.pin_registry().map_or(0, |r| r.gpu_soft_blocks())
    }

    /// GPU blocks currently registered for `hashes` (longest prefix).
    fn gpu_chain(s: &Scheduler, hashes: &[BlockHash]) -> Vec<BlockId> {
        s.kv_cache().lookup_computed_blocks(hashes).0
    }

    fn pinned_hosts(rt: &SharedHostKv, hashes: &[BlockHash]) -> usize {
        let g = rt.lock().unwrap();
        hashes.iter().filter(|h| g.tier.is_pinned(**h)).count()
    }

    /// Two conversations with S: pinned after the second.
    fn pin_s(s: &mut Scheduler, rt: &SharedHostKv) {
        run_checked(s, Some(rt), convo(&sys(), 1), pin_params(96));
        assert_eq!(st(rt).pin_events, 0, "one sighting never pins");
        let hit = run_checked(s, Some(rt), convo(&sys(), 2), pin_params(96));
        assert_eq!(hit, 96, "second conversation reuses S from the GPU cache");
        assert_eq!(st(rt).pin_events, 1);
    }

    #[test]
    fn pin_after_second_sighting() {
        let (mut s, rt) = pin_sched();
        assert!(s.pin_registry().is_some());
        pin_s(&mut s, &rt);
        let snap = st(&rt);
        assert_eq!(snap.pinned_tokens, 96);
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 6 * SB);
        let hs = chain(&sys(), None);
        assert_eq!(pinned_hosts(&rt, &hs), 6, "hard host pin on every chain block");
        let blocks = gpu_chain(&s, &hs);
        assert_eq!(blocks.len(), 6);
        for b in &blocks {
            assert!(s.kv_cache().block_ref_count(*b) >= 1, "soft GPU pin keeps block {b} out of the free queue");
        }
        assert_eq!(soft(&s), 6, "25% of 24 blocks");
        let reg = s.pin_registry().unwrap();
        assert_eq!(reg.len(), 1);
        let e = &reg.entries()[0];
        assert_eq!((e.key, e.tokens, e.host_pinned, e.host_pinned_blocks), (hs[5], 96, true, 6));
        // A third sighting does not pin again.
        run_checked(&mut s, Some(&rt), convo(&sys(), 3), pin_params(96));
        assert_eq!(st(&rt).pin_events, 1);
        assert_eq!(soft(&s), 6);
        assert_eq!(s.pin_registry().unwrap().len(), 1);
    }

    #[test]
    fn pin_survives_flood() {
        let (mut s, rt) = pin_sched();
        pin_s(&mut s, &rt);
        for i in 0..3 {
            run_checked(&mut s, Some(&rt), toks(40_000 + 1000 * i, 180), SamplingParams::default());
        }
        let restored = st(&rt).restored_blocks;
        let hit = run_checked(&mut s, Some(&rt), convo(&sys(), 3), pin_params(96));
        assert!(hit >= 96, "S survives the flood (hit {hit})");
        assert_eq!(st(&rt).restored_blocks, restored, "served by the GPU soft pin, no restore needed");
        assert_eq!(soft(&s), 6);
    }

    #[test]
    fn pin_soft_release_under_pressure() {
        // Batch budget 512 so a 383-token flood (24 blocks = the whole pool) is
        // admitted in one step.
        let (mut s, rt) = pin_sched_cfg(64, 4, 512, 0.95, |_| {});
        pin_s(&mut s, &rt);
        assert_eq!(s.num_free_blocks(), NB - 6);
        let hit = run_checked(&mut s, Some(&rt), toks(60_000, 383), SamplingParams::default());
        assert_eq!(hit, 0);
        assert_eq!(soft(&s), 0, "soft pins released for the admission");
        let reg = s.pin_registry().unwrap();
        assert_eq!(reg.len(), 1, "the entry (host pin) stays");
        let hs = chain(&sys(), None);
        assert_eq!(pinned_hosts(&rt, &hs), 6);
        assert!(gpu_chain(&s, &hs).is_empty(), "S was evicted from the GPU by the flood");
        let restored = st(&rt).restored_blocks;
        let hit = run_checked(&mut s, Some(&rt), convo(&sys(), 4), pin_params(96));
        assert_eq!(hit, 96, "S restored from the hard host pin");
        assert_eq!(st(&rt).restored_blocks, restored + 6);
        assert_eq!(soft(&s), 6, "the next sighting re-acquires the GPU soft pin");
        assert_eq!(st(&rt).pin_events, 1);
        assert_eq!(st(&rt).pinned_tokens, 96);
    }

    #[test]
    fn pin_soft_release_before_preempt() {
        // A running 18-block sequence needs a 19th block for its first decode
        // token while 6 blocks are soft-pinned. Both the high-watermark path and
        // (watermark_high > 1) the allocation-failure path release the soft pins
        // instead of preempting.
        for wm_high in [0.95, 1.5] {
            let (mut s, rt) = pin_sched_cfg(64, 4, 512, wm_high, |_| {});
            pin_s(&mut s, &rt);
            let id = s.add_request(toks(70_000, 288), SamplingParams::default());
            let out = s.schedule();
            assert_eq!(out.scheduled.iter().find(|x| x.seq_id == id).unwrap().num_tokens, 288);
            s.update_after_step(id, 288);
            s.register_completed_blocks(id);
            s.get_sequence_mut(id).unwrap().append_token(1);
            assert_eq!(s.num_free_blocks(), 0);
            let out = s.schedule();
            assert_eq!(held(&rt), 0);
            assert!(out.preempted.is_empty(), "wm_high {wm_high}: soft pins released, nobody preempted");
            assert_eq!(out.scheduled.iter().find(|x| x.seq_id == id).unwrap().num_tokens, 1);
            assert_eq!(soft(&s), 0);
            assert_eq!(pinned_hosts(&rt, &chain(&sys(), None)), 6);
        }
    }

    #[test]
    fn pin_soft_release_host_plan_retry() {
        // A host-tier readmission that does not fit until the soft pins are
        // released: admit_with_host_plan returns false with nothing held, the soft
        // pins are released and the admission re-runs from L1 (lookup) once.
        let config = SchedulerConfig {
            max_num_batched_tokens: 512,
            max_num_seqs: 8,
            kv_cache: test_kv_config(NB),
            watermark_low: 1.5,
            watermark_high: 1.5,
        };
        let mut s = Scheduler::new(config);
        let rt = host_rt(64, 4);
        s.set_host_tier(Some(rt.clone()));
        let a = toks(1000, 100);
        run_checked(&mut s, Some(&rt), a.clone(), SamplingParams::default());
        pin_s(&mut s, &rt);
        // Evict A (and everything unpinned) from the GPU: A is demoted.
        run_checked(&mut s, Some(&rt), toks(90_000, 288), SamplingParams::default());
        let ha = chain(&a, None);
        assert!(gpu_chain(&s, &ha).is_empty());
        assert!(ha[..6].iter().all(|h| rt.lock().unwrap().tier.contains(*h)));
        // A running sequence holds 16 blocks: 24 - 6 soft - 16 = 2 free < 7.
        let busy = s.add_request(toks(95_000, 256), SamplingParams::default());
        s.schedule();
        s.update_after_step(busy, 256);
        s.register_completed_blocks(busy);
        assert_eq!(s.num_free_blocks(), 2);
        let restored = st(&rt).restored_blocks;
        let (id, n) = admit(&mut s, a.clone(), SamplingParams::default());
        assert_eq!(held(&rt), 0);
        assert_eq!(n, 4, "A admitted after the release with its 6 host blocks restored");
        assert_eq!(s.get_sequence(id).unwrap().num_computed_tokens(), 96);
        assert_eq!(st(&rt).restored_blocks, restored + 6);
        assert_eq!(soft(&s), 0);
        assert!(s.get_sequence(busy).unwrap().is_running());
    }

    #[test]
    fn pin_bounds_tokens() {
        let (mut s, rt) = pin_sched_cfg(64, 4, 256, 0.95, |c| c.max_tokens = 32);
        run_checked(&mut s, Some(&rt), convo(&sys(), 1), pin_params(96));
        run_checked(&mut s, Some(&rt), convo(&sys(), 2), pin_params(96));
        assert_eq!(st(&rt).pin_events, 1);
        assert_eq!(st(&rt).pinned_tokens, 32, "a longer prefix pins exactly its first max_tokens");
        assert_eq!(s.pin_registry().unwrap().pinned_tokens(), 32);
        let hs = chain(&sys(), None);
        assert_eq!(s.pin_registry().unwrap().entries()[0].key, hs[1]);
        assert_eq!(pinned_hosts(&rt, &hs), 2);
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 2 * SB);
        assert_eq!(soft(&s), 2);
    }

    #[test]
    fn pin_bounds_gpu_fraction() {
        let (mut s, rt) = pin_sched_cfg(64, 4, 256, 0.95, |c| c.gpu_max_fraction = 0.1);
        pin_s(&mut s, &rt);
        assert_eq!(soft(&s), 2, "floor(0.1 * 24) = 2 GPU soft refs");
        let hs = chain(&sys(), None);
        assert_eq!(pinned_hosts(&rt, &hs), 6, "the rest is host-only");
        let blocks = gpu_chain(&s, &hs);
        let refs: Vec<u32> = blocks.iter().map(|b| s.kv_cache().block_ref_count(*b)).collect();
        assert_eq!(refs.iter().filter(|&&r| r >= 1).count(), 2, "refs {refs:?}");
        assert!(refs[0] >= 1 && refs[1] >= 1, "the chain head is soft-pinned");
    }

    #[test]
    fn pin_bounds_host_fraction() {
        // Budget 16 slots: 25% = 4 slots < 6.
        let (mut s, rt) = pin_sched_cfg(16, 4, 256, 0.95, |_| {});
        pin_s(&mut s, &rt);
        let hs = chain(&sys(), None);
        assert_eq!(pinned_hosts(&rt, &hs), 4);
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 4 * SB);
        let e = s.pin_registry().unwrap().entries()[0].clone();
        assert!(e.host_pinned);
        assert_eq!(e.host_pinned_blocks, 4);
        assert_eq!(soft(&s), 6);

        // Budget 3 slots: 25% < 1 slot, nothing fits on the host.
        let (mut s, rt) = pin_sched_cfg(3, 1, 256, 0.95, |_| {});
        pin_s(&mut s, &rt);
        assert_eq!(pinned_hosts(&rt, &hs), 0);
        let e = s.pin_registry().unwrap().entries()[0].clone();
        assert!(!e.host_pinned);
        assert_eq!(e.host_pinned_blocks, 0);
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 0);
        assert_eq!(soft(&s), 6, "the GPU soft pin is independent of the host bound");
        assert_eq!(st(&rt).pinned_tokens, 96);

        // Host fraction from PinConfig (tighter than the tier's own 25%).
        let (mut s, rt) = pin_sched_cfg(64, 4, 256, 0.95, |c| c.host_max_fraction = 3.0 / 64.0);
        pin_s(&mut s, &rt);
        assert_eq!(pinned_hosts(&rt, &hs), 3);
    }

    #[test]
    fn pin_entries_lru() {
        let (mut s, rt) = pin_sched();
        let prefixes: Vec<Vec<u32>> = (0..3).map(|i| toks(80_000 + 1000 * i, 32)).collect();
        for (i, p) in prefixes.iter().enumerate() {
            run_checked(&mut s, Some(&rt), convo(p, 10 * i as u32), pin_params(32));
            run_checked(&mut s, Some(&rt), convo(p, 10 * i as u32 + 1), pin_params(32));
            assert_eq!(st(&rt).pin_events, i as u64 + 1);
            assert!(s.pin_registry().unwrap().len() <= 2);
        }
        let reg = s.pin_registry().unwrap();
        assert_eq!(reg.len(), 2);
        let h: Vec<Vec<BlockHash>> = prefixes.iter().map(|p| chain(p, None)).collect();
        assert!(!reg.is_pinned(h[0][1]), "the LRU entry was replaced");
        assert!(reg.is_pinned(h[1][1]) && reg.is_pinned(h[2][1]));
        assert_eq!(pinned_hosts(&rt, &h[0]), 0, "evicted entry's host blocks unpinned");
        assert_eq!(pinned_hosts(&rt, &h[1]), 2);
        assert_eq!(pinned_hosts(&rt, &h[2]), 2);
        for b in gpu_chain(&s, &h[0]) {
            assert_eq!(s.kv_cache().block_ref_count(b), 0, "evicted entry's GPU refs dropped");
        }
        assert_eq!(soft(&s), 4);
        assert_eq!(st(&rt).pinned_tokens, 64);
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 4 * SB);
    }

    #[test]
    fn pin_salt_isolated() {
        let (mut s, rt) = pin_sched();
        run_checked(&mut s, Some(&rt), convo(&sys(), 1), pin_salted(96, "s1"));
        run_checked(&mut s, Some(&rt), convo(&sys(), 2), pin_salted(96, "s1"));
        assert_eq!(st(&rt).pin_events, 1);
        let hit = run_checked(&mut s, Some(&rt), convo(&sys(), 3), pin_salted(96, "s2"));
        assert_eq!(hit, 0, "s2 never reuses s1's pinned blocks");
        assert_eq!(st(&rt).pin_events, 1, "one s2 sighting does not pin");
        let reg = s.pin_registry().unwrap();
        assert_eq!(reg.len(), 1);
        assert_eq!(reg.entries()[0].key, chain(&sys(), Some("s1"))[5]);
        assert_eq!(pinned_hosts(&rt, &chain(&sys(), Some("s2"))), 0);
    }

    #[test]
    fn pin_no_hint_no_pin() {
        let (mut s, rt) = pin_sched();
        for i in 0..4 {
            run_checked(&mut s, Some(&rt), convo(&sys(), i), SamplingParams::default());
        }
        assert_eq!(st(&rt).pin_events, 0);
        assert_eq!(st(&rt).pinned_tokens, 0);
        assert!(s.pin_registry().unwrap().is_empty());
        assert_eq!(soft(&s), 0);
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 0);
    }

    #[test]
    fn pin_no_tier_no_pin() {
        let mut s = test_scheduler(NB);
        assert!(s.pin_registry().is_none());
        for i in 0..3 {
            run_checked(&mut s, None, convo(&sys(), i), pin_params(96));
        }
        for b in gpu_chain(&s, &chain(&sys(), None)) {
            assert_eq!(s.kv_cache().block_ref_count(b), 0, "no soft pin without a tier");
        }
        // Pins disabled in the tier's config: no registry either.
        let (mut s, rt) = pin_sched_cfg(64, 4, 256, 0.95, |c| c.enabled = false);
        assert!(s.pin_registry().is_none());
        for i in 0..3 {
            run_checked(&mut s, Some(&rt), convo(&sys(), i), pin_params(96));
        }
        assert_eq!(st(&rt).pin_events, 0);
    }

    #[test]
    fn pin_uninstall_and_reset_release() {
        let (mut s, rt) = pin_sched();
        pin_s(&mut s, &rt);
        let hs = chain(&sys(), None);
        let blocks = gpu_chain(&s, &hs);
        s.reset_prefix_cache();
        assert!(s.pin_registry().unwrap().is_empty(), "reset drops pins");
        for b in &blocks {
            assert_eq!(s.kv_cache().block_ref_count(*b), 0);
        }
        assert_eq!(st(&rt).pinned_tokens, 0);
        assert_eq!(s.num_free_blocks(), NB);

        let (mut s, rt) = pin_sched();
        pin_s(&mut s, &rt);
        let blocks = gpu_chain(&s, &hs);
        s.set_host_tier(None);
        assert!(s.pin_registry().is_none());
        for b in &blocks {
            assert_eq!(s.kv_cache().block_ref_count(*b), 0, "uninstall releases soft refs");
        }
        assert_eq!(pinned_hosts(&rt, &hs), 0, "uninstall unpins the host entries");
        assert_eq!(rt.lock().unwrap().tier.pinned_bytes(), 0);
        assert_eq!(s.num_free_blocks(), NB);
    }

    #[test]
    fn pin_candidate_dropped_on_finish_and_cancel() {
        let (mut s, rt) = pin_sched();
        let id = s.add_request(convo(&sys(), 1), pin_params(96));
        s.cancel_request(id);
        assert!(s.pin_candidates.is_empty());
        let id = s.add_request(convo(&sys(), 1), pin_params(96));
        s.schedule();
        assert!(s.pin_candidates.contains_key(&id), "nominated at admission");
        s.finish_sequence(id, FinishReason::Cancelled);
        s.schedule();
        assert!(s.pin_candidates.is_empty(), "aborted before its blocks registered: dropped");
        assert_eq!(held(&rt), 0);
        // The aborted run was never a sighting: two more full runs are needed.
        run_checked(&mut s, Some(&rt), convo(&sys(), 2), pin_params(96));
        assert_eq!(st(&rt).pin_events, 0);
        run_checked(&mut s, Some(&rt), convo(&sys(), 3), pin_params(96));
        assert_eq!(st(&rt).pin_events, 1);
    }
}
