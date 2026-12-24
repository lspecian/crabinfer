//! Speculative drafting: draft sources, single-forward verify, policies and
//! metrics (Phase 15).
//!
//! A speculative step is "a decode batch with more rows plus bookkeeping":
//! every eligible sequence contributes `k + 1` decode rows (the pending
//! continuation token plus `k` draft tokens) to ONE target forward on the
//! paged decode kernel. See `verify.rs` for the row layout and the single
//! commit/rollback point.
//!
//! Every `ForwardContext` built by Phase 15 code goes through
//! [`RowsMeta::upload`] followed by `BatchInput::forward_context`; there are
//! no ForwardContext struct literals in this module tree.

pub mod gate;
pub mod metrics;
pub mod model_draft;
pub mod mtp;
pub mod ngram;
pub mod selector;
pub mod verify;

use std::sync::Arc;
use std::time::Instant;

use candle_core::{Device, Result, Tensor};

use super::engine_loop::{BatchInput, Sampled, TokenLogprob};
use super::scheduler::SchedulerOutput;
use super::kernels::KernelBackend;
use super::models::ModelRunner;
use super::ngram_draft::NgramDraftConfig;
use super::scheduler::Scheduler;
use super::sequence::{Sequence, SeqId};

pub use gate::SkipReason;
pub use metrics::{SpecMetrics, SpecMetricsSnapshot};
pub use selector::{DraftSelector, SelectorConfig};

// ─── Kinds and modes ─────────────────────────────────────────────────────

/// A draft source kind. `None` means "no draft this step" (k = 0).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DraftKind {
    None = 0,
    Ngram = 1,
    Mtp = 2,
    Model = 3,
}

impl DraftKind {
    /// The real sources, in metrics index order.
    pub const SOURCES: [DraftKind; 3] = [DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model];
    /// All kinds, in `switches_to` index order.
    pub const ALL: [DraftKind; 4] = [DraftKind::None, DraftKind::Ngram, DraftKind::Mtp, DraftKind::Model];

    /// Prometheus label value.
    pub fn label(self) -> &'static str {
        match self {
            DraftKind::None => "none",
            DraftKind::Ngram => "ngram",
            DraftKind::Mtp => "mtp",
            DraftKind::Model => "model",
        }
    }
}

/// Speculation mode (`--spec`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SpecMode {
    Off,
    Auto,
    Fixed(DraftKind),
}

impl std::str::FromStr for SpecMode {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Ok(SpecMode::Off),
            "auto" => Ok(SpecMode::Auto),
            "ngram" => Ok(SpecMode::Fixed(DraftKind::Ngram)),
            "mtp" => Ok(SpecMode::Fixed(DraftKind::Mtp)),
            "model" => Ok(SpecMode::Fixed(DraftKind::Model)),
            other => Err(format!(
                "invalid speculation mode '{other}': expected one of off, auto, ngram, mtp, model"
            )),
        }
    }
}

/// Speculation configuration.
#[derive(Clone, Debug)]
pub struct SpecConfig {
    pub mode: SpecMode,
    /// Draft tokens per step (k) requested from the chosen source.
    pub num_draft_tokens: usize,
    /// MTP depth (15-03).
    pub mtp_depth: usize,
    /// N-gram source config (15-02).
    pub ngram: NgramDraftConfig,
    /// Upper bound on verify rows `sum(k_i + 1)` per step.
    pub max_verify_rows: usize,
    /// Token budget; draft catch-up chunks and verify rows stay within it.
    pub max_num_batched_tokens: usize,
    /// Adaptive selector constants (`SpecMode::Auto`, 15-05).
    pub selector: SelectorConfig,
    /// Sources `SpecMode::Auto` never uses (dropped in [`SpecRuntime::new`]).
    /// Empty by default; the server sets `[Mtp]` on Metal, where MTP loses
    /// its A/B against no speculation (22-05). `Fixed(kind)` ignores it.
    pub auto_exclude: Vec<DraftKind>,
}

impl Default for SpecConfig {
    fn default() -> Self {
        Self {
            mode: SpecMode::Off,
            num_draft_tokens: 3,
            mtp_depth: 1,
            ngram: NgramDraftConfig::default(),
            max_verify_rows: 32,
            max_num_batched_tokens: 2048,
            selector: SelectorConfig::default(),
            auto_exclude: Vec::new(),
        }
    }
}

// ─── Proposals and row metadata ──────────────────────────────────────────

/// Draft tokens for one sequence. `probs` is `None` for deterministic
/// (one-hot) proposals; `Some` holds the draft distribution per token for
/// sampled draft-model requests.
#[derive(Clone, Debug, Default)]
pub struct DraftProposal {
    pub tokens: Vec<u32>,
    pub probs: Option<Vec<Vec<f32>>>,
}

/// Host-side row metadata of a forward pass. THE way Phase 15 builds
/// ForwardContexts: build a `RowsMeta`, [`upload`](Self::upload) it, then
/// call `BatchInput::forward_context`.
///
/// Per-sequence fields (`context_lens`, `block_tables`, `seq_lens`) have one
/// entry per sequence; in decode mode every row is its own "sequence".
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RowsMeta {
    pub input_ids: Vec<u32>,
    pub positions: Vec<u32>,
    pub slots: Vec<u32>,
    pub context_lens: Vec<u32>,
    pub block_tables: Vec<Vec<u32>>,
    pub query_start_loc: Vec<usize>,
    pub seq_lens: Vec<usize>,
    pub is_all_decode: bool,
    /// Engine sequence per sequence entry (`query_start_loc` order). Empty
    /// when the rows are not tied to engine sequences (draft-model batches);
    /// otherwise one per entry. Callers push into it directly.
    pub seq_ids: Vec<SeqId>,
}

impl RowsMeta {
    /// Number of token rows.
    pub fn num_rows(&self) -> usize {
        self.input_ids.len()
    }

    /// Append one decode row (one token attending to `0..=position`).
    pub fn push_decode_row(&mut self, token: u32, position: usize, slot: u32, table: Vec<u32>) {
        if self.query_start_loc.is_empty() {
            self.query_start_loc.push(0);
        }
        self.input_ids.push(token);
        self.positions.push(position as u32);
        self.slots.push(slot);
        self.context_lens.push(position as u32 + 1);
        self.seq_lens.push(position + 1);
        self.block_tables.push(table);
        let last = *self.query_start_loc.last().unwrap();
        self.query_start_loc.push(last + 1);
    }

    /// Append one sequence chunk of `tokens` starting at `start_pos`
    /// (context-aware prefill when `start_pos > 0`).
    pub fn push_chunk(&mut self, tokens: &[u32], start_pos: usize, slots: &[u32], table: Vec<u32>) {
        debug_assert_eq!(tokens.len(), slots.len());
        if self.query_start_loc.is_empty() {
            self.query_start_loc.push(0);
        }
        let n = tokens.len();
        self.input_ids.extend_from_slice(tokens);
        self.positions.extend((start_pos..start_pos + n).map(|p| p as u32));
        self.slots.extend_from_slice(slots);
        self.context_lens.push((start_pos + n) as u32);
        self.seq_lens.push(start_pos + n);
        self.block_tables.push(table);
        let last = *self.query_start_loc.last().unwrap();
        self.query_start_loc.push(last + n);
    }

    /// Upload to `device` in the engine's batch layout (ids/positions i64,
    /// slots/context_lens/block table i32, block table padded to
    /// `[num_seqs, max_blocks]`).
    pub(crate) fn upload(&self, device: &Device) -> Result<BatchInput> {
        let n_seqs = self.block_tables.len();
        if self.context_lens.len() != n_seqs
            || self.seq_lens.len() != n_seqs
            || self.query_start_loc.len() != n_seqs + 1
            || self.positions.len() != self.input_ids.len()
            || self.slots.len() != self.input_ids.len()
            || !(self.seq_ids.is_empty() || self.seq_ids.len() == n_seqs)
        {
            candle_core::bail!(
                "RowsMeta inconsistent: rows={} positions={} slots={} seqs={} ctx={} seq_lens={} qsl={} seq_ids={}",
                self.input_ids.len(),
                self.positions.len(),
                self.slots.len(),
                n_seqs,
                self.context_lens.len(),
                self.seq_lens.len(),
                self.query_start_loc.len(),
                self.seq_ids.len()
            );
        }
        let cpu = &Device::Cpu;
        let ids: Vec<i64> = self.input_ids.iter().map(|&x| x as i64).collect();
        let pos: Vec<i64> = self.positions.iter().map(|&x| x as i64).collect();
        let sm: Vec<i32> = self.slots.iter().map(|&x| x as i32).collect();
        let cl: Vec<i32> = self.context_lens.iter().map(|&x| x as i32).collect();
        let max_blocks = self.block_tables.iter().map(|t| t.len()).max().unwrap_or(1).max(1);
        let mut bt = vec![0i32; n_seqs * max_blocks];
        for (i, t) in self.block_tables.iter().enumerate() {
            for (j, &b) in t.iter().enumerate() {
                bt[i * max_blocks + j] = b as i32;
            }
        }
        Ok(BatchInput {
            input_ids: Tensor::new(ids.as_slice(), cpu)?.to_device(device)?,
            positions: Tensor::new(pos.as_slice(), cpu)?.to_device(device)?,
            slot_mapping: Tensor::new(sm.as_slice(), cpu)?.to_device(device)?,
            block_table: Tensor::new(bt.as_slice(), cpu)?
                .to_device(device)?
                .reshape((n_seqs, max_blocks))?,
            context_lens: Tensor::new(cl.as_slice(), cpu)?.to_device(device)?,
            query_start_loc: self.query_start_loc.clone(),
            seq_lens: self.seq_lens.clone(),
            max_context_len: self.seq_lens.iter().copied().max().unwrap_or(0),
            is_all_decode: self.is_all_decode,
            seq_ids: self.seq_ids.clone(),
            token_ids: self.input_ids.clone(),
        })
    }

    /// Decode-mode subset of rows (each chosen row becomes a 1-token
    /// sequence). Only meaningful for decode-mode metadata.
    pub fn subset(&self, rows: &[usize]) -> RowsMeta {
        debug_assert!(self.is_all_decode, "subset() needs decode-mode rows");
        let mut out = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
        for (i, &r) in rows.iter().enumerate() {
            out.input_ids.push(self.input_ids[r]);
            out.positions.push(self.positions[r]);
            out.slots.push(self.slots[r]);
            out.context_lens.push(self.context_lens[r]);
            out.seq_lens.push(self.seq_lens[r]);
            out.block_tables.push(self.block_tables[r].clone());
            out.query_start_loc.push(i + 1);
            if let Some(&id) = self.seq_ids.get(r) {
                out.seq_ids.push(id);
            }
        }
        if out.seq_ids.len() != rows.len() {
            out.seq_ids.clear();
        }
        out
    }
}

// ─── Observation ─────────────────────────────────────────────────────────

/// What a target forward committed for one sequence.
#[derive(Clone, Debug)]
pub struct ObservedSeq {
    pub seq_id: SeqId,
    /// Position of the first row computed for this sequence this step.
    pub first_pos: usize,
    /// This sequence's rows in the forward.
    pub row_range: std::ops::Range<usize>,
    /// For each committed position (from `first_pos`), the token that
    /// FOLLOWS it (the sampled / committed token). Empty for mid-prefill.
    pub next_tokens: Vec<u32>,
}

/// Passed to every source after each target forward (plain step or verify).
pub struct StepObservation<'a> {
    pub is_verify: bool,
    /// Rows of the target forward that just ran. For a CUDA-graph plain step
    /// this is still the host metadata of the batch.
    pub batch: &'a RowsMeta,
    pub committed: &'a [ObservedSeq],
    /// Pre-final-norm target hidden `[rows, hidden]`, present when a source
    /// `needs_hidden()` (MTP) and the forward ran eager.
    pub target_hidden: Option<&'a Tensor>,
    /// Wall time of the target forward including the host sync.
    pub forward_nanos: u64,
    /// Target rows in that forward.
    pub rows: usize,
}

/// Engine resources lent to draft sources.
pub struct DraftCx<'a> {
    pub device: &'a Device,
    pub backend: &'a dyn KernelBackend,
    pub target: &'a dyn ModelRunner,
    pub kv_caches: &'a [(Tensor, Tensor)],
    /// Quantized-KV view of `kv_caches` (Some under `--kv int8`). Only for
    /// forwards over the target KV (MTP); draft-model KV stays float.
    pub kv_quant: Option<crate::serving::quantization::KvQuantView<'a>>,
    pub scheduler: &'a Scheduler,
    pub max_num_batched_tokens: usize,
}

/// A source of draft tokens. Sources are batch-oriented: `propose` gets
/// every sequence routed to this source in one call.
pub trait DraftSource: Send {
    fn kind(&self) -> DraftKind;
    fn needs_hidden(&self) -> bool {
        false
    }
    fn max_k(&self) -> usize;
    /// Best effort; sources must also initialise lazily (preempted sequences
    /// are re-queued inside the scheduler without a new admission).
    fn on_admit(&mut self, _seq: &Sequence) {}
    /// Finish, cancel, error AND preempt.
    fn on_remove(&mut self, _seq_id: SeqId) {}
    /// Per-source invariant check, used by `spec_invariants`.
    fn debug_check(&self, _seq: &Sequence) -> std::result::Result<(), String> {
        Ok(())
    }
    fn observe(&mut self, cx: &mut DraftCx, obs: &StepObservation) -> Result<()>;
    /// One proposal per `(seq_id, k)` request, in order. A proposal may be
    /// shorter than `k` (including empty).
    fn propose(&mut self, cx: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>>;
}

// ─── Policies ────────────────────────────────────────────────────────────

/// Cost sample for adaptive policies (15-05).
///
/// - `kind == None`: a target forward. `is_verify == false` is a plain
///   all-decode step of `rows` sequences (`t_decode`). `is_verify == true` is
///   a verify forward over `rows` expanded rows (`t_verify`). Both use
///   `forward_nanos`.
/// - `kind != None`: one source's propose time this step (`draft_nanos`) for
///   `rows` sequences; `forward_nanos` is 0.
#[derive(Clone, Copy, Debug)]
pub struct CostSample {
    pub kind: DraftKind,
    pub rows: usize,
    pub draft_nanos: u64,
    pub forward_nanos: u64,
    pub is_verify: bool,
}

/// Chooses a source and k per sequence.
pub trait SourcePolicy: Send {
    fn choose(&mut self, seq_id: SeqId, available: &[DraftKind]) -> (DraftKind, usize);
    fn record(&mut self, seq_id: SeqId, kind: DraftKind, offered: usize, accepted: usize);
    fn record_cost(&mut self, _sample: CostSample) {}
    fn on_remove(&mut self, _seq_id: SeqId) {}
    /// `Some(previous)` only when this step's choice differs from a PREVIOUS
    /// choice for the same request. The first choice is never a switch.
    fn last_switch(&mut self, _seq_id: SeqId) -> Option<DraftKind> {
        None
    }
    /// Called once per speculative step before `choose`, with the number of
    /// sequences in the decode batch.
    fn begin_step(&mut self, _batch_rows: usize) {}
    /// The chosen source offered 0 tokens (n-gram no-match): the arm to use
    /// for this step only. `available` excludes gated sources.
    fn fallback(&mut self, _seq_id: SeqId, _failed: DraftKind, _available: &[DraftKind]) -> (DraftKind, usize) {
        (DraftKind::None, 0)
    }
    /// Batch-cap order: lower values shrink first. `None` (any sequence) means
    /// "later sequences first".
    fn cap_priority(&self, _seq_id: SeqId) -> Option<f64> {
        None
    }
    /// `Some(k)`: the policy wants a free n-gram shadow of depth k for this
    /// request when n-gram is not the selected source.
    fn shadow_k(&self, _seq_id: SeqId) -> Option<usize> {
        None
    }
    /// Result of a resolved n-gram shadow (never verified).
    fn record_shadow(&mut self, _seq_id: SeqId, _offered: usize, _accepted: usize) {}
    /// A registered source and its `max_k`.
    fn set_source_max_k(&mut self, _kind: DraftKind, _max_k: usize) {}
    /// `true`: `choose` gets only the sources the request is eligible for, and
    /// a skip is counted only when every source is gated. `false` (fixed
    /// policies): `choose` sees every source and the chosen one is gated.
    fn filters_eligible(&self) -> bool {
        false
    }
}

/// Always the same source and k (`SpecMode::Fixed`; `Auto` until 15-05).
pub struct FixedPolicy {
    kind: DraftKind,
    k: usize,
}

impl FixedPolicy {
    pub fn new(kind: DraftKind, k: usize) -> Self {
        Self { kind, k }
    }
}

impl SourcePolicy for FixedPolicy {
    fn choose(&mut self, _seq_id: SeqId, available: &[DraftKind]) -> (DraftKind, usize) {
        if self.kind != DraftKind::None && available.contains(&self.kind) {
            (self.kind, self.k)
        } else {
            (DraftKind::None, 0)
        }
    }
    fn record(&mut self, _: SeqId, _: DraftKind, _: usize, _: usize) {}
}

/// A source's usable depth: its `max_k`, but never more than one sequence's
/// verify can hold (`max_verify_rows - 1`). A depth that can never fit is a
/// per-model limit (e.g. the 4-row GGUF cap, 15-06), not a batch effect, so
/// it is clamped here instead of being counted as `skipped{batch_cap}`.
pub(crate) fn depth_cap(config: &SpecConfig, max_k: usize) -> usize {
    max_k.min(config.max_verify_rows.saturating_sub(1))
}

/// Shrink k from the LAST sequence backwards until `sum(k_i + 1)` fits both
/// `max_verify_rows` and `max_num_batched_tokens`. Returns the indices whose
/// k was reduced (each counts one `skipped{batch_cap}`). Shared with 15-05.
pub fn apply_batch_cap(ks: &mut [usize], max_verify_rows: usize, max_num_batched_tokens: usize) -> Vec<usize> {
    let order: Vec<usize> = (0..ks.len()).rev().collect();
    apply_batch_cap_ordered(ks, &order, max_verify_rows, max_num_batched_tokens)
}

/// [`apply_batch_cap`] with an explicit shrink order (first index shrinks
/// first). Returns the shrunk indices in ascending order.
pub fn apply_batch_cap_ordered(
    ks: &mut [usize],
    order: &[usize],
    max_verify_rows: usize,
    max_num_batched_tokens: usize,
) -> Vec<usize> {
    let cap = max_verify_rows.min(max_num_batched_tokens);
    let mut total: usize = ks.iter().map(|k| k + 1).sum();
    let mut shrunk = Vec::new();
    for &i in order {
        if total <= cap {
            break;
        }
        if ks[i] == 0 {
            continue;
        }
        let cut = (total - cap).min(ks[i]);
        ks[i] -= cut;
        total -= cut;
        shrunk.push(i);
    }
    shrunk.sort_unstable();
    shrunk
}

/// A pending n-gram shadow: what n-gram would have drafted when the request
/// had `anchor` tokens. Resolved against the tokens committed after `anchor`.
#[derive(Clone, Debug)]
struct Shadow {
    anchor: usize,
    tokens: Vec<u32>,
}

/// `Some(accepted)` once a shadow can be scored with `accept_greedy`
/// semantics against `got` (the tokens committed since its anchor): at the
/// first mismatch, or once every shadow token is covered.
pub fn resolve_shadow(shadow: &[u32], got: &[u32]) -> Option<usize> {
    let n = shadow.len().min(got.len());
    let m = shadow.iter().zip(got).take_while(|(a, b)| a == b).count();
    if m < n || got.len() >= shadow.len() {
        Some(m)
    } else {
        None
    }
}

/// Runtime that owns the sources, the policy and the metrics handle.
pub struct SpecRuntime {
    pub(crate) config: SpecConfig,
    pub(crate) sources: Vec<Box<dyn DraftSource>>,
    pub(crate) policy: Box<dyn SourcePolicy>,
    pub(crate) metrics: Arc<SpecMetrics>,
    shadows: std::collections::HashMap<SeqId, Shadow>,
}

impl SpecRuntime {
    /// `Fixed(kind)` -> `FixedPolicy(kind)`; `Auto` -> [`DraftSelector`]
    /// (adaptive per-request source and depth); `Off` -> a policy that never
    /// drafts.
    ///
    /// Under `Auto`, sources listed in `config.auto_exclude` are dropped
    /// first (no catch-up cost); if that removes MTP, the MTP gauge that
    /// `MtpDraft::new` set is cleared.
    pub fn new(config: SpecConfig, sources: Vec<Box<dyn DraftSource>>, metrics: Arc<SpecMetrics>) -> Self {
        let mut sources = sources;
        if config.mode == SpecMode::Auto && !config.auto_exclude.is_empty() {
            let had_mtp = sources.iter().any(|s| s.kind() == DraftKind::Mtp);
            sources.retain(|s| !config.auto_exclude.contains(&s.kind()));
            if had_mtp && !sources.iter().any(|s| s.kind() == DraftKind::Mtp) {
                metrics.set_mtp_enabled(false);
            }
        }
        let policy: Box<dyn SourcePolicy> = match config.mode {
            SpecMode::Off => Box::new(FixedPolicy::new(DraftKind::None, 0)),
            SpecMode::Fixed(k) => Box::new(FixedPolicy::new(k, config.num_draft_tokens)),
            SpecMode::Auto => Box::new(DraftSelector::new(config.selector.clone(), config.num_draft_tokens)),
        };
        Self::with_policy(config, sources, policy, metrics)
    }

    pub fn with_policy(
        config: SpecConfig,
        sources: Vec<Box<dyn DraftSource>>,
        policy: Box<dyn SourcePolicy>,
        metrics: Arc<SpecMetrics>,
    ) -> Self {
        let mut policy = policy;
        for s in &sources {
            policy.set_source_max_k(s.kind(), depth_cap(&config, s.max_k()));
        }
        Self { config, sources, policy, metrics, shadows: Default::default() }
    }

    pub fn add_source(&mut self, s: Box<dyn DraftSource>) {
        self.sources.retain(|x| x.kind() != s.kind());
        self.policy.set_source_max_k(s.kind(), depth_cap(&self.config, s.max_k()));
        self.sources.push(s);
    }

    /// The active source policy.
    pub fn policy(&self) -> &dyn SourcePolicy {
        self.policy.as_ref()
    }

    pub fn needs_hidden(&self) -> bool {
        self.sources.iter().any(|s| s.needs_hidden())
    }

    pub fn available(&self) -> Vec<DraftKind> {
        self.sources.iter().map(|s| s.kind()).collect()
    }

    pub fn source_mut(&mut self, kind: DraftKind) -> Option<&mut dyn DraftSource> {
        for s in self.sources.iter_mut() {
            if s.kind() == kind {
                return Some(s.as_mut());
            }
        }
        None
    }

    pub fn config(&self) -> &SpecConfig {
        &self.config
    }

    pub fn metrics(&self) -> &Arc<SpecMetrics> {
        &self.metrics
    }

    fn max_k_for(&self, kind: DraftKind) -> usize {
        self.sources.iter().find(|s| s.kind() == kind).map_or(0, |s| depth_cap(&self.config, s.max_k()))
    }

    /// Policy choice per sequence, clamped to the source's `max_k`, gated by
    /// `skip` (counted as `skipped{reason}`), then the batch cap (counted as
    /// `skipped{batch_cap}`). Selector switches are counted here
    /// (`source_switches_total{to}`).
    ///
    /// With a policy that `filters_eligible` (Auto), `choose` only sees the
    /// sources the request may use, and a skip is counted only when every
    /// source is gated for it.
    pub fn choose_ks(
        &mut self,
        seq_ids: &[SeqId],
        skip: &dyn Fn(SeqId, DraftKind) -> Option<SkipReason>,
    ) -> Vec<(DraftKind, usize)> {
        let available = self.available();
        let filters = self.policy.filters_eligible();
        self.policy.begin_step(seq_ids.len());
        let mut out: Vec<(DraftKind, usize)> = Vec::with_capacity(seq_ids.len());
        for &id in seq_ids {
            if filters {
                let mut gated = None;
                let eligible: Vec<DraftKind> = available
                    .iter()
                    .copied()
                    .filter(|&k| match skip(id, k) {
                        Some(r) => {
                            gated.get_or_insert(r);
                            false
                        }
                        None => true,
                    })
                    .collect();
                if eligible.is_empty() {
                    if let Some(r) = gated {
                        self.metrics.record_skip(r);
                    }
                    out.push((DraftKind::None, 0));
                    continue;
                }
                let (kind, k) = self.policy.choose(id, &eligible);
                if self.policy.last_switch(id).is_some() {
                    self.metrics.record_switch(kind);
                }
                if kind == DraftKind::None || k == 0 {
                    out.push((DraftKind::None, 0));
                } else {
                    out.push((kind, k.min(self.max_k_for(kind))));
                }
                continue;
            }
            let (kind, k) = self.policy.choose(id, &available);
            if self.policy.last_switch(id).is_some() {
                self.metrics.record_switch(kind);
            }
            if kind == DraftKind::None || k == 0 {
                out.push((DraftKind::None, 0));
                continue;
            }
            if let Some(reason) = skip(id, kind) {
                self.metrics.record_skip(reason);
                out.push((DraftKind::None, 0));
                continue;
            }
            out.push((kind, k.min(self.max_k_for(kind))));
        }
        let mut ks: Vec<usize> = out.iter().map(|x| x.1).collect();
        let prios: Option<Vec<f64>> = seq_ids.iter().map(|&id| self.policy.cap_priority(id)).collect();
        let order: Vec<usize> = match prios {
            // Lowest score first; ties: later sequences first.
            Some(p) => {
                let mut o: Vec<usize> = (0..ks.len()).rev().collect();
                o.sort_by(|&a, &b| p[a].partial_cmp(&p[b]).unwrap_or(std::cmp::Ordering::Equal));
                o
            }
            None => (0..ks.len()).rev().collect(),
        };
        for _ in apply_batch_cap_ordered(&mut ks, &order, self.config.max_verify_rows, self.config.max_num_batched_tokens) {
            self.metrics.record_skip(SkipReason::BatchCap);
        }
        for (o, k) in out.iter_mut().zip(ks) {
            o.1 = k;
        }
        out
    }
}

// ─── Engine coupling ─────────────────────────────────────────────────────

/// What the spec runtime needs from the engine. Implemented by the serving
/// engine; the runtime is taken out of the engine for the duration of a step.
pub(crate) trait SpecEngineCx {
    fn scheduler(&self) -> &Scheduler;
    fn scheduler_mut(&mut self) -> &mut Scheduler;
    fn draft_cx(&self, max_num_batched_tokens: usize) -> DraftCx<'_>;
    fn is_guided(&self, seq_id: SeqId) -> bool;
    /// The single verify target forward call site (12-06 swaps in its wrapper).
    /// `want_hidden`: run `forward_with_hidden` (MTP) and return the hidden.
    fn spec_target_forward(&mut self, meta: &RowsMeta, want_hidden: bool) -> Result<(Tensor, Option<Tensor>)>;
    /// The single block-registration call site (12-06: guarded variant).
    fn spec_register_blocks(&mut self, seq_id: SeqId);
    /// Full-semantics sampling of one logits row (guided mask, logprobs).
    fn sample_row(&mut self, seq_id: SeqId, row: &Tensor) -> Result<Option<Sampled>>;
    /// Shared commit helper (guided advance, append, stop/EOS/max, send).
    fn commit_token(
        &mut self,
        seq_id: SeqId,
        token: u32,
        logprob: Option<f32>,
        top_logprobs: Option<Vec<TokenLogprob>>,
    ) -> bool;
}

/// Outcome of [`SpecRuntime::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// Every sequence ended up with k = 0: the engine runs the plain step
    /// (graphs preserved) and then calls `observe`.
    NoDrafts,
    /// One verify forward ran and all state was committed.
    Verified,
}

/// Engine invariant for a running, decoding sequence:
/// `num_computed == all_tokens.len() - 1` and its blocks cover `num_computed`.
pub(crate) fn seq_invariant(seq: &Sequence, block_size: usize) -> std::result::Result<(), String> {
    let n = seq.num_computed_tokens();
    let total = seq.num_tokens();
    if n + 1 != total {
        return Err(format!("seq {}: num_computed {n} != all_tokens {total} - 1", seq.id));
    }
    let cap = seq.blocks.block_ids.len() * block_size;
    if cap < n {
        return Err(format!("seq {}: blocks cover {cap} < num_computed {n}", seq.id));
    }
    Ok(())
}

impl SpecRuntime {
    pub fn on_admit(&mut self, seq: &Sequence) {
        for s in self.sources.iter_mut() {
            s.on_admit(seq);
        }
    }

    /// Finish, cancel, error and preempt.
    pub fn on_remove(&mut self, seq_id: SeqId) {
        for s in self.sources.iter_mut() {
            s.on_remove(seq_id);
        }
        self.policy.on_remove(seq_id);
        self.shadows.remove(&seq_id);
    }

    /// What the n-gram source would propose now for each `(seq, k)`, without
    /// verifying it (the selector's free shadow). Empty without an n-gram
    /// source.
    pub(crate) fn ngram_shadow(&mut self, eng: &dyn SpecEngineCx, req: &[(SeqId, usize)]) -> Vec<Vec<u32>> {
        let mbt = self.config.max_num_batched_tokens;
        let Some(src) = self.sources.iter_mut().find(|s| s.kind() == DraftKind::Ngram) else {
            return vec![Vec::new(); req.len()];
        };
        let mut cx = eng.draft_cx(mbt);
        match src.propose(&mut cx, req) {
            Ok(props) => {
                let mut out: Vec<Vec<u32>> = props.into_iter().map(|p| p.tokens).collect();
                out.resize(req.len(), Vec::new());
                for (o, &(_, k)) in out.iter_mut().zip(req) {
                    o.truncate(k);
                }
                out
            }
            Err(_) => vec![Vec::new(); req.len()],
        }
    }

    /// Score pending n-gram shadows against what was committed.
    fn resolve_shadows(&mut self, eng: &dyn SpecEngineCx, obs: &StepObservation) {
        if self.shadows.is_empty() {
            return;
        }
        for o in obs.committed {
            let Some(sh) = self.shadows.get(&o.seq_id).cloned() else { continue };
            let Some(seq) = eng.scheduler().get_sequence(o.seq_id) else {
                self.shadows.remove(&o.seq_id);
                continue;
            };
            let p = seq.prompt_tokens.len();
            let got: &[u32] = if sh.anchor >= p {
                seq.output_tokens.get(sh.anchor - p..).unwrap_or(&[])
            } else {
                // Defensive: a shadow anchored inside the prompt is dropped.
                self.shadows.remove(&o.seq_id);
                continue;
            };
            let finished = !seq.is_running();
            match resolve_shadow(&sh.tokens, got) {
                Some(acc) => {
                    let offered = sh.tokens.len();
                    self.policy.record_shadow(o.seq_id, offered, acc);
                    self.shadows.remove(&o.seq_id);
                }
                None if finished => {
                    self.shadows.remove(&o.seq_id);
                }
                None => {}
            }
        }
    }

    pub fn debug_check(&self, seq: &Sequence) -> std::result::Result<(), String> {
        for s in &self.sources {
            s.debug_check(seq)?;
        }
        Ok(())
    }

    /// Feed a target forward's outcome to every source (and the policy).
    pub(crate) fn observe(&mut self, eng: &mut dyn SpecEngineCx, obs: &StepObservation) {
        let mbt = self.config.max_num_batched_tokens;
        for s in self.sources.iter_mut() {
            let mut cx = eng.draft_cx(mbt);
            if let Err(e) = s.observe(&mut cx, obs) {
                tracing::warn!("draft source {:?} observe failed: {e}", s.kind());
            }
        }
        self.resolve_shadows(eng, obs);
        if !obs.is_verify && obs.batch.is_all_decode && obs.rows > 0 {
            self.policy.record_cost(CostSample {
                kind: DraftKind::None,
                rows: obs.rows,
                draft_nanos: 0,
                forward_nanos: obs.forward_nanos,
                is_verify: false,
            });
        }
    }

    /// Request a free n-gram shadow for every sequence the policy wants one
    /// for, that is not on n-gram this step, is n-gram eligible and has no
    /// pending shadow.
    fn take_shadows(&mut self, eng: &dyn SpecEngineCx, ids: &[SeqId], plan: &[(DraftKind, usize)]) {
        if !self.available().contains(&DraftKind::Ngram) {
            return;
        }
        let mut req: Vec<(SeqId, usize)> = Vec::new();
        let mut anchors: Vec<usize> = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            if plan[i].0 == DraftKind::Ngram || self.shadows.contains_key(&id) {
                continue;
            }
            let Some(k) = self.policy.shadow_k(id) else { continue };
            let Some(seq) = eng.scheduler().get_sequence(id) else { continue };
            if gate::eligibility(DraftKind::Ngram, &seq.sampling_params, eng.is_guided(id)).is_some() {
                continue;
            }
            req.push((id, k.max(1)));
            anchors.push(seq.num_tokens());
        }
        if req.is_empty() {
            return;
        }
        let props = self.ngram_shadow(eng, &req);
        for ((&(id, _), anchor), tokens) in req.iter().zip(anchors).zip(props) {
            if !tokens.is_empty() {
                self.shadows.insert(id, Shadow { anchor, tokens });
            }
        }
    }

    /// N-gram offered 0 tokens for sequence `i`: ask the policy for this
    /// step's next-best source, with k bounded by the allocated lookahead.
    fn ngram_fallthrough(
        &mut self,
        eng: &dyn SpecEngineCx,
        ids: &[SeqId],
        idxs: &[usize],
        plan: &mut [(DraftKind, usize)],
        budget: &[usize],
    ) {
        let available = self.available();
        for &i in idxs {
            if plan[i].1 > 0 {
                continue;
            }
            let id = ids[i];
            let Some(seq) = eng.scheduler().get_sequence(id) else { continue };
            let guided = eng.is_guided(id);
            let eligible: Vec<DraftKind> = available
                .iter()
                .copied()
                .filter(|&k| k != DraftKind::Ngram && gate::eligibility(k, &seq.sampling_params, guided).is_none())
                .collect();
            let (kind, k) = self.policy.fallback(id, DraftKind::Ngram, &eligible);
            let k = k.min(budget[i]).min(self.max_k_for(kind));
            plan[i] = if kind == DraftKind::None || k == 0 { (DraftKind::None, 0) } else { (kind, k) };
        }
    }

    /// One speculative step over an all-decode batch: gate + choose k, lookahead
    /// allocation, propose per source, ONE verify forward, commit, observe.
    pub(crate) fn step(&mut self, eng: &mut dyn SpecEngineCx, output: &SchedulerOutput) -> Result<StepOutcome> {
        let ids: Vec<SeqId> = output.scheduled.iter().map(|s| s.seq_id).collect();
        let n = ids.len();

        // a. Gate + policy + batch cap.
        let mut plan = {
            let e: &dyn SpecEngineCx = &*eng;
            let skip = |id: SeqId, kind: DraftKind| -> Option<SkipReason> {
                let seq = e.scheduler().get_sequence(id)?;
                gate::eligibility(kind, &seq.sampling_params, e.is_guided(id))
            };
            self.choose_ks(&ids, &skip)
        };

        // a2. Free n-gram shadows for requests on another source.
        self.take_shadows(eng, &ids, &plan);

        // b. Lookahead slots for k+1 tokens, before any forward. Never fall
        //    back mid-step: a failure means k = 0 for that sequence. A later
        //    n-gram fall-through uses at most the k allocated here.
        for (i, &id) in ids.iter().enumerate() {
            let k = plan[i].1;
            if k > 0 && eng.scheduler_mut().allocate_kv_slots(id, k + 1).is_none() {
                plan[i] = (DraftKind::None, 0);
                self.metrics.record_skip(SkipReason::LookaheadAlloc);
            }
        }
        let budget: Vec<usize> = plan.iter().map(|p| p.1).collect();

        // c. Propose, once per source, timed. N-gram is CPU-only and runs first
        //    so a no-match can fall through to another source this step.
        let mut proposals: Vec<DraftProposal> = vec![DraftProposal::default(); n];
        let mut src_nanos: Vec<(DraftKind, u64, usize)> = Vec::new();
        let mbt = self.config.max_num_batched_tokens;
        let mut order: Vec<usize> = (0..self.sources.len()).collect();
        order.sort_by_key(|&si| self.sources[si].kind() != DraftKind::Ngram);
        for si in order {
            let kind = self.sources[si].kind();
            let idxs: Vec<usize> = (0..n).filter(|&i| plan[i].0 == kind && plan[i].1 > 0).collect();
            if idxs.is_empty() {
                continue;
            }
            let req: Vec<(SeqId, usize)> = idxs.iter().map(|&i| (ids[i], plan[i].1)).collect();
            let t = Instant::now();
            let res = {
                let mut cx = eng.draft_cx(mbt);
                self.sources[si].propose(&mut cx, &req)
            };
            let nanos = t.elapsed().as_nanos() as u64;
            self.metrics.record_draft_nanos(kind, nanos);
            src_nanos.push((kind, nanos, idxs.len()));
            match res {
                Ok(props) => {
                    for (j, &i) in idxs.iter().enumerate() {
                        let mut p = props.get(j).cloned().unwrap_or_default();
                        p.tokens.truncate(plan[i].1);
                        if let Some(pr) = &mut p.probs {
                            pr.truncate(p.tokens.len());
                        }
                        if p.probs.as_ref().is_some_and(|pr| pr.len() != p.tokens.len()) {
                            p.probs = None;
                        }
                        plan[i].1 = p.tokens.len();
                        proposals[i] = p;
                    }
                }
                Err(e) => {
                    tracing::warn!("draft source {kind:?} propose failed: {e}; k=0 this step");
                    for &i in &idxs {
                        plan[i].1 = 0;
                    }
                }
            }
            if kind == DraftKind::Ngram {
                self.ngram_fallthrough(eng, &ids, &idxs, &mut plan, &budget);
            }
        }

        // d. Nothing to verify: plain step.
        if plan.iter().all(|p| p.1 == 0) {
            return Ok(StepOutcome::NoDrafts);
        }

        // e. ONE target forward over the expanded rows.
        let mut triples = Vec::with_capacity(n);
        for (i, &id) in ids.iter().enumerate() {
            let seq = eng
                .scheduler()
                .get_sequence(id)
                .ok_or_else(|| candle_core::Error::Msg(format!("spec: sequence {id} vanished")))?;
            let t0 = *seq
                .get_input_tokens_owned(1)
                .first()
                .ok_or_else(|| candle_core::Error::Msg(format!("spec: seq {id} has no pending token")))?;
            triples.push((id, t0, proposals[i].tokens.clone()));
        }
        let (meta, ranges) = verify::build_expanded_rows(&triples, eng.scheduler())?;
        let t = Instant::now();
        let (logits, hidden) = verify::run_verify(eng, &meta, self.needs_hidden())?;
        // On-device argmax; copying R u32s is also the host sync.
        let argmax: Vec<u32> = logits.argmax(candle_core::D::Minus1)?.to_vec1()?;
        let forward_nanos = t.elapsed().as_nanos() as u64;
        self.metrics.record_verify(forward_nanos);

        // f + g. Accept and commit (the single commit/rollback point).
        let committed = verify::apply_verify(
            eng,
            self.policy.as_mut(),
            &self.metrics,
            &verify::VerifyBatch { ids: &ids, plan: &plan, proposals: &proposals, ranges: &ranges },
            &logits,
            &argmax,
        )?;

        // h. Observe + cost samples.
        let obs = StepObservation {
            is_verify: true,
            batch: &meta,
            committed: &committed,
            target_hidden: hidden.as_ref(),
            forward_nanos,
            rows: meta.num_rows(),
        };
        self.observe(eng, &obs);
        self.policy.record_cost(CostSample {
            kind: DraftKind::None,
            rows: meta.num_rows(),
            draft_nanos: 0,
            forward_nanos,
            is_verify: true,
        });
        for (kind, draft_nanos, nseq) in src_nanos {
            self.policy.record_cost(CostSample { kind, rows: nseq, draft_nanos, forward_nanos: 0, is_verify: true });
        }

        // i. Invariants.
        #[cfg(debug_assertions)]
        {
            let bs = eng.scheduler().block_size();
            for o in &committed {
                if let Some(seq) = eng.scheduler().get_sequence(o.seq_id) {
                    if seq.is_running() {
                        if let Err(e) = seq_invariant(seq, bs).and_then(|_| self.debug_check(seq)) {
                            debug_assert!(false, "spec invariant violated: {e}");
                        }
                    }
                }
            }
        }
        Ok(StepOutcome::Verified)
    }
}

#[cfg(test)]
mod engine_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_mode_from_str() {
        assert_eq!("off".parse::<SpecMode>().unwrap(), SpecMode::Off);
        assert_eq!("auto".parse::<SpecMode>().unwrap(), SpecMode::Auto);
        assert_eq!("ngram".parse::<SpecMode>().unwrap(), SpecMode::Fixed(DraftKind::Ngram));
        assert_eq!("mtp".parse::<SpecMode>().unwrap(), SpecMode::Fixed(DraftKind::Mtp));
        assert_eq!("model".parse::<SpecMode>().unwrap(), SpecMode::Fixed(DraftKind::Model));
        let e = "eagle".parse::<SpecMode>().unwrap_err();
        assert!(e.contains("off, auto, ngram, mtp, model"), "{e}");
    }

    #[test]
    fn kind_labels() {
        let l: Vec<_> = DraftKind::ALL.iter().map(|k| k.label()).collect();
        assert_eq!(l, ["none", "ngram", "mtp", "model"]);
    }

    fn meta2() -> RowsMeta {
        let mut m = RowsMeta { is_all_decode: true, ..Default::default() };
        m.push_decode_row(7, 5, 21, vec![1, 2]);
        m.push_decode_row(8, 6, 22, vec![1, 2]);
        m.push_decode_row(9, 3, 40, vec![4]);
        m
    }

    #[test]
    fn rows_meta_upload_roundtrip() {
        let m = meta2();
        let b = m.upload(&Device::Cpu).unwrap();
        assert_eq!(b.positions.to_vec1::<i64>().unwrap(), vec![5, 6, 3]);
        assert_eq!(b.slot_mapping.to_vec1::<i32>().unwrap(), vec![21, 22, 40]);
        assert_eq!(b.context_lens.to_vec1::<i32>().unwrap(), vec![6, 7, 4]);
        assert_eq!(b.input_ids.to_vec1::<i64>().unwrap(), vec![7, 8, 9]);
        assert_eq!(b.block_table.to_vec2::<i32>().unwrap(), vec![vec![1, 2], vec![1, 2], vec![4, 0]]);
        assert_eq!(b.query_start_loc, vec![0, 1, 2, 3]);
        assert_eq!(b.max_context_len, 7);
        assert!(b.is_all_decode);

        let s = m.subset(&[0, 2]);
        assert!(s.is_all_decode);
        assert_eq!(s.positions, vec![5, 3]);
        assert_eq!(s.slots, vec![21, 40]);
        assert_eq!(s.context_lens, vec![6, 4]);
        assert_eq!(s.query_start_loc, vec![0, 1, 2]);
        assert_eq!(s.block_tables, vec![vec![1, 2], vec![4]]);
        s.upload(&Device::Cpu).unwrap();
    }

    #[test]
    fn rows_meta_chunk_and_inconsistency() {
        let mut m = RowsMeta::default();
        m.push_chunk(&[1, 2, 3], 4, &[4, 5, 6], vec![0]);
        assert_eq!(m.positions, vec![4, 5, 6]);
        assert_eq!(m.context_lens, vec![7]);
        assert_eq!(m.query_start_loc, vec![0, 3]);
        m.upload(&Device::Cpu).unwrap();
        m.slots.pop();
        assert!(m.upload(&Device::Cpu).is_err());
    }

    #[test]
    fn batch_cap_shrinks_later_first() {
        let mut ks = vec![5, 5, 5];
        let shrunk = apply_batch_cap(&mut ks, 8, 2048);
        assert!(ks.iter().map(|k| k + 1).sum::<usize>() <= 8);
        assert_eq!(ks, vec![5, 0, 0]);
        assert_eq!(shrunk, vec![1, 2]);

        let mut ks = vec![2, 2, 2];
        assert!(apply_batch_cap(&mut ks, 32, 2048).is_empty());
        assert_eq!(ks, vec![2, 2, 2]);

        // Token budget also caps.
        let mut ks = vec![3, 3];
        apply_batch_cap(&mut ks, 32, 6);
        assert_eq!(ks, vec![3, 1]);
    }

    struct Fake(DraftKind, usize);
    impl DraftSource for Fake {
        fn kind(&self) -> DraftKind {
            self.0
        }
        fn max_k(&self) -> usize {
            self.1
        }
        fn observe(&mut self, _: &mut DraftCx, _: &StepObservation) -> Result<()> {
            Ok(())
        }
        fn propose(&mut self, _: &mut DraftCx, req: &[(SeqId, usize)]) -> Result<Vec<DraftProposal>> {
            Ok(req.iter().map(|_| DraftProposal::default()).collect())
        }
    }

    /// A 4-row verify cap (GGUF on CUDA, 15-06) clamps one sequence's depth
    /// to 3 without counting skipped{batch_cap}; the batch cap still counts
    /// when several sequences do not fit.
    #[test]
    fn verify_row_cap_clamps_depth_without_skip() {
        for mode in [SpecMode::Fixed(DraftKind::Ngram), SpecMode::Auto] {
            let metrics = Arc::new(SpecMetrics::new());
            let cfg = SpecConfig { mode, num_draft_tokens: 5, max_verify_rows: 4, ..SpecConfig::default() };
            let mut rt = SpecRuntime::new(cfg, vec![Box::new(Fake(DraftKind::Ngram, 5))], metrics.clone());
            if mode == SpecMode::Auto {
                // Give n-gram a strong estimate so Auto picks it.
                for _ in 0..4 {
                    rt.policy.record_shadow(1, 5, 5);
                }
            }
            let ks = rt.choose_ks(&[1], &|_, _| None);
            if ks[0].0 == DraftKind::Ngram {
                assert!(ks[0].1 <= 3, "{mode:?}: {ks:?}");
            }
            assert_eq!(metrics.snapshot().skipped(SkipReason::BatchCap), 0, "{mode:?}");
            let ks = rt.choose_ks(&[1, 2], &|_, _| None);
            assert!(ks.iter().map(|(_, k)| k + 1).sum::<usize>() <= 4, "{mode:?}: {ks:?}");
        }
        let cfg = SpecConfig { max_verify_rows: 4, ..SpecConfig::default() };
        assert_eq!(depth_cap(&cfg, 5), 3);
        assert_eq!(depth_cap(&cfg, 2), 2);
    }

    #[test]
    fn fixed_policy_batch_cap_counts_skips() {
        let metrics = Arc::new(SpecMetrics::new());
        let cfg = SpecConfig {
            mode: SpecMode::Fixed(DraftKind::Model),
            num_draft_tokens: 5,
            max_verify_rows: 8,
            ..SpecConfig::default()
        };
        let mut rt = SpecRuntime::new(cfg, vec![Box::new(Fake(DraftKind::Model, 8))], metrics.clone());
        let ks = rt.choose_ks(&[1, 2, 3], &|_, _| None);
        let rows: usize = ks.iter().map(|(_, k)| k + 1).sum();
        assert!(rows <= 8, "{ks:?}");
        assert_eq!(ks[0], (DraftKind::Model, 5));
        assert_eq!(ks[1].1, 0);
        assert_eq!(ks[2].1, 0);
        assert_eq!(metrics.snapshot().skipped(SkipReason::BatchCap), 2);

        // max_k clamps.
        let cfg = SpecConfig { mode: SpecMode::Fixed(DraftKind::Model), num_draft_tokens: 5, ..SpecConfig::default() };
        let mut rt = SpecRuntime::new(cfg, vec![Box::new(Fake(DraftKind::Model, 2))], metrics.clone());
        assert_eq!(rt.choose_ks(&[1], &|_, _| None), vec![(DraftKind::Model, 2)]);

        // Unavailable fixed source -> None.
        let cfg = SpecConfig { mode: SpecMode::Fixed(DraftKind::Mtp), ..SpecConfig::default() };
        let mut rt = SpecRuntime::new(cfg, vec![Box::new(Fake(DraftKind::Model, 2))], metrics.clone());
        assert_eq!(rt.choose_ks(&[1], &|_, _| None), vec![(DraftKind::None, 0)]);

        // Auto picks the best available; registry helpers.
        let cfg = SpecConfig { mode: SpecMode::Auto, ..SpecConfig::default() };
        let mut rt = SpecRuntime::new(cfg, vec![Box::new(Fake(DraftKind::Model, 2))], metrics);
        assert_eq!(rt.choose_ks(&[1], &|_, _| None), vec![(DraftKind::Model, 2)]);
        rt.add_source(Box::new(Fake(DraftKind::Ngram, 4)));
        assert_eq!(rt.available(), vec![DraftKind::Model, DraftKind::Ngram]);
        assert!(rt.source_mut(DraftKind::Ngram).is_some());
        assert!(rt.source_mut(DraftKind::Mtp).is_none());
        assert!(!rt.needs_hidden());
    }

    #[test]
    fn resolve_shadow_cases() {
        assert_eq!(resolve_shadow(&[1, 2, 3], &[]), None);
        assert_eq!(resolve_shadow(&[1, 2, 3], &[1]), None);
        assert_eq!(resolve_shadow(&[1, 2, 3], &[1, 9]), Some(1));
        assert_eq!(resolve_shadow(&[1, 2, 3], &[5]), Some(0));
        assert_eq!(resolve_shadow(&[1, 2, 3], &[1, 2, 3]), Some(3));
        assert_eq!(resolve_shadow(&[1, 2, 3], &[1, 2, 3, 4]), Some(3));
    }

    #[test]
    fn auto_uses_selector_and_caps_lowest_score_first() {
        let metrics = Arc::new(SpecMetrics::new());
        let cfg = SpecConfig { mode: SpecMode::Auto, num_draft_tokens: 5, max_verify_rows: 8, ..SpecConfig::default() };
        let mut rt = SpecRuntime::new(cfg, vec![Box::new(Fake(DraftKind::Model, 8))], metrics.clone());
        assert!(rt.policy().filters_eligible());
        // Equal priors: later sequences shrink first.
        let ks = rt.choose_ks(&[1, 2, 3], &|_, _| None);
        assert_eq!(ks, vec![(DraftKind::Model, 5), (DraftKind::Model, 0), (DraftKind::Model, 0)]);
        assert_eq!(metrics.snapshot().skipped(SkipReason::BatchCap), 2);
        // Acceptance (depth unchanged, all in [0.5, 0.8]): 2 > 3 > 1.
        rt.policy.record(1, DraftKind::Model, 10, 5);
        rt.policy.record(2, DraftKind::Model, 10, 8);
        rt.policy.record(3, DraftKind::Model, 10, 6);
        rt.choose_ks(&[1, 2, 3], &|_, _| None); // refresh scores
        let ks = rt.choose_ks(&[1, 2, 3], &|_, _| None);
        assert_eq!(ks.iter().map(|x| x.1).collect::<Vec<_>>(), vec![0, 5, 0], "{ks:?}");
        assert!(ks.iter().map(|(_, k)| k + 1).sum::<usize>() <= 8);
        assert_eq!(metrics.snapshot().skipped(SkipReason::BatchCap), 6);
        // No switches were counted (initial picks only).
        assert_eq!(metrics.snapshot().switches_to(DraftKind::Model), 0);
        rt.on_remove(1);
    }

    #[test]
    fn auto_gating_counts_skip_only_when_all_gated() {
        let metrics = Arc::new(SpecMetrics::new());
        let cfg = SpecConfig { mode: SpecMode::Auto, ..SpecConfig::default() };
        let srcs: Vec<Box<dyn DraftSource>> = vec![Box::new(Fake(DraftKind::Model, 4)), Box::new(Fake(DraftKind::Mtp, 1))];
        let mut rt = SpecRuntime::new(cfg, srcs, metrics.clone());
        // Sampled request: MTP gated, Model eligible -> Model, no skip.
        let gate = |_: SeqId, k: DraftKind| (k == DraftKind::Mtp).then_some(SkipReason::Sampling);
        assert_eq!(rt.choose_ks(&[1], &gate)[0].0, DraftKind::Model);
        assert_eq!(metrics.snapshot().skipped(SkipReason::Sampling), 0);
        // Everything gated -> skip counted.
        let all = |_: SeqId, _: DraftKind| Some(SkipReason::Logprobs);
        assert_eq!(rt.choose_ks(&[2], &all), vec![(DraftKind::None, 0)]);
        assert_eq!(metrics.snapshot().skipped(SkipReason::Logprobs), 1);
    }

    /// `--spec auto` with `auto_exclude = [Mtp]` (Metal, 22-05) drops the
    /// MTP source before the policy sees it, and clears the gauge that
    /// `MtpDraft::new` set. An explicit `--spec mtp` ignores the exclusion.
    #[test]
    fn auto_exclude_drops_mtp_source() {
        let srcs = || -> Vec<Box<dyn DraftSource>> {
            vec![Box::new(Fake(DraftKind::Ngram, 4)), Box::new(Fake(DraftKind::Mtp, 1))]
        };
        let metrics = Arc::new(SpecMetrics::new());
        metrics.set_mtp_enabled(true); // as MtpDraft::new does in engine_loop
        let cfg = SpecConfig { mode: SpecMode::Auto, auto_exclude: vec![DraftKind::Mtp], ..SpecConfig::default() };
        let mut rt = SpecRuntime::new(cfg, srcs(), metrics.clone());
        assert_eq!(rt.available(), vec![DraftKind::Ngram]);
        assert!(rt.source_mut(DraftKind::Mtp).is_none());
        assert!(!metrics.snapshot().mtp_enabled);
        assert_ne!(rt.choose_ks(&[1], &|_, _| None)[0].0, DraftKind::Mtp);

        // Explicit opt-in keeps MTP (and its gauge).
        let metrics = Arc::new(SpecMetrics::new());
        metrics.set_mtp_enabled(true);
        let cfg = SpecConfig {
            mode: SpecMode::Fixed(DraftKind::Mtp),
            auto_exclude: vec![DraftKind::Mtp],
            ..SpecConfig::default()
        };
        let mut rt = SpecRuntime::new(cfg, srcs(), metrics.clone());
        assert_eq!(rt.available(), vec![DraftKind::Ngram, DraftKind::Mtp]);
        assert!(metrics.snapshot().mtp_enabled);
        assert_eq!(rt.choose_ks(&[1], &|_, _| None), vec![(DraftKind::Mtp, 1)]);

        // Default config excludes nothing.
        assert!(SpecConfig::default().auto_exclude.is_empty());
        let metrics = Arc::new(SpecMetrics::new());
        metrics.set_mtp_enabled(true);
        let cfg = SpecConfig { mode: SpecMode::Auto, ..SpecConfig::default() };
        let rt = SpecRuntime::new(cfg, srcs(), metrics.clone());
        assert_eq!(rt.available(), vec![DraftKind::Ngram, DraftKind::Mtp]);
        assert!(metrics.snapshot().mtp_enabled);
    }
}
