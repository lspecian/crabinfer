//! Per-sequence recurrent state of the Qwen4 (`qwen4exp`) runner (QWN4-04).
//!
//! 30 of the 40 real layers carry fixed-size Gated DeltaNet state, layer 1
//! carries the PLE conv history and an n-gram token history, and the 10
//! attention layers carry the QSA indexer key pool. None of it is paged: the
//! model owns a [`Qwen4StatePool`] of `capacity` slots keyed by engine
//! [`SeqId`] (research Pattern 2).
//!
//! Lifecycle rules:
//! - a chunk whose first position is 0 resets (or allocates) the slot: new
//!   admits and recompute-preemption restarts need no scheduler hook;
//! - an unknown id at a position > 0, or a known id whose chunk does not
//!   start where its state ends, is an error ("state lost"), never garbage;
//! - `release` (engine `release_sequence`: finish, abort, preemption) drops
//!   the slot; it is idempotent;
//! - a full pool is an error naming the capacity (23-08 clamps
//!   `max_num_seqs` to it);
//! - images (23-12): [`Qwen4StatePool::attach_mm`] allocates the slot (as a
//!   position-0 acquire) and stores the request's image data; a later reset
//!   at position 0 keeps it (the engine re-attaches on every restart
//!   anyway), `release` drops it with the slot.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use candle_core::{DType, Device, Result, Tensor};

use std::sync::Arc;

use super::qwen4::{Qwen4Config, Qwen4LayerKind, Qwen4MmSeq};
use super::qwen4_qsa::IndexerLayerState;
use crate::serving::sequence::SeqId;

/// Env override of the slot count.
pub const STATE_SLOTS_ENV: &str = "CRABINFER_QWEN4_STATE_SLOTS";
/// Default slot count.
pub const DEFAULT_STATE_SLOTS: usize = 16;

/// Slot count: `CRABINFER_QWEN4_STATE_SLOTS` if set to a positive integer,
/// else [`DEFAULT_STATE_SLOTS`].
pub fn state_slots_from_env() -> Result<usize> {
    match std::env::var(STATE_SLOTS_ENV) {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if n > 0 => Ok(n),
            _ => Err(candle_core::Error::Msg(format!("{STATE_SLOTS_ENV}={v:?}: expected a positive integer"))),
        },
        Err(_) => Ok(DEFAULT_STATE_SLOTS),
    }
}

/// Shapes of one slot (from the config).
#[derive(Debug, Clone)]
pub struct StateLayout {
    pub kinds: Vec<Qwen4LayerKind>,
    /// GDN conv history rows (`ssm.conv_kernel - 1`).
    pub gdn_conv_rows: usize,
    /// GDN conv channels (`2 * key_dim + value_dim`).
    pub gdn_conv_dim: usize,
    pub gdn_v_heads: usize,
    pub gdn_head_dim: usize,
    /// PLE conv history rows (`(ple.conv_kernel - 1) * ngram_size`).
    pub ple_hist_rows: usize,
    /// PLE conv channels (`hc_count * hidden`).
    pub ple_conv_dim: usize,
    /// Tokens of n-gram history (`ngram_size - 1`).
    pub ple_token_hist: usize,
    pub attn_layers: usize,
    pub idx_head_dim: usize,
    /// QSA block (0 = no pooling).
    pub compress_ratio: usize,
}

impl StateLayout {
    pub fn new(c: &Qwen4Config) -> Self {
        Self {
            kinds: c.layer_kinds.clone(),
            gdn_conv_rows: c.ssm_conv_kernel - 1,
            gdn_conv_dim: c.gdn_conv_dim(),
            gdn_v_heads: c.ssm_time_step_rank,
            gdn_head_dim: c.ssm_state_size,
            ple_hist_rows: (c.ple.conv_kernel - 1) * c.ple.ngram_size,
            ple_conv_dim: c.hc_dim(),
            ple_token_hist: c.ple.ngram_size - 1,
            attn_layers: c.attn_layers.len(),
            idx_head_dim: c.indexer_head_dim,
            compress_ratio: c.qsa_block(),
        }
    }

    fn gdn_layers(&self) -> usize {
        self.kinds.iter().filter(|k| **k == Qwen4LayerKind::GatedDeltaNet).count()
    }

    /// Bytes of one slot for sequences of up to `max_model_len` tokens (f32):
    ///
    /// ```text
    /// fixed   = gdn_layers * ((K-1) * conv_dim + v_heads * d * d) * 4      GDN conv + delta state
    ///         + ple_hist_rows * hc_dim * 4 + ple_token_hist * 4            PLE conv + token history
    /// indexer = attn_layers * ceil(max_model_len / ratio) * d_idx * 4      pooled keys (worst case)
    ///         + attn_layers * (ratio - 1) * d_idx * 4                      raw tail
    /// ```
    ///
    /// Real file (30 GDN: K-1 = 3, conv_dim 8192, 32 V heads x 128;
    /// PLE 9 x 8192; 10 attention layers, d_idx 128, ratio 4):
    /// fixed = 30 * (98,304 + 2,097,152) + 294,912 + 8 = 66,158,600 B (~66 MB,
    /// as the research says); indexer at 32k = 10 * 8,192 * 512 + 15,360 =
    /// 41,958,400 B (~42 MB; the research's "about 10 MB at 32k" undercounts
    /// by 4x: one 512-byte pooled key per 4 tokens per layer). Total at 32k
    /// = 108,117,000 B. 23-08 multiplies this by the slot count when it sizes
    /// memory.
    pub fn bytes_per_slot(&self, max_model_len: usize) -> u64 {
        let f = 4u64;
        let gdn = self.gdn_layers() as u64
            * (self.gdn_conv_rows as u64 * self.gdn_conv_dim as u64
                + self.gdn_v_heads as u64 * self.gdn_head_dim as u64 * self.gdn_head_dim as u64)
            * f;
        let ple = self.ple_hist_rows as u64 * self.ple_conv_dim as u64 * f + self.ple_token_hist as u64 * f;
        let idx = if self.compress_ratio == 0 {
            0
        } else {
            let r = self.compress_ratio as u64;
            let d = self.idx_head_dim as u64 * f;
            self.attn_layers as u64 * ((max_model_len as u64).div_ceil(r) * d + (r - 1) * d)
        };
        gdn + ple + idx
    }
}

/// GDN state of one layer.
#[derive(Clone)]
pub(crate) struct GdnLayerState {
    /// `[K - 1, conv_dim]`.
    pub conv: Tensor,
    /// `[v_heads, d_v, d_k]` f32 (the ggml kernel's transposed layout, see
    /// `qwen4_layers::gdn_scan_reference`).
    pub ssm: Tensor,
}

/// Per-layer state.
#[derive(Clone)]
pub(crate) enum LayerState {
    Gdn(GdnLayerState),
    Attn(IndexerLayerState),
}

/// PLE state (one PLE layer).
#[derive(Clone)]
pub(crate) struct PleState {
    /// `[(K - 1) * ngram, hc * hidden]` conv history.
    pub conv: Tensor,
    /// The last `ngram_size - 1` tokens, oldest first; empty = at the
    /// sequence start (missing predecessors read as EOS).
    pub history: Vec<u32>,
}

/// One sequence's state.
#[derive(Clone)]
pub(crate) struct SeqState {
    pub layers: Vec<LayerState>,
    pub ple: PleState,
    /// Tokens processed (the position the next chunk must start at).
    pub next_pos: usize,
    /// The sequence's images (embeddings, spans, M-RoPE layout), if any.
    pub mm: Option<Arc<Qwen4MmSeq>>,
}

impl SeqState {
    fn zeros(l: &StateLayout, device: &Device) -> Result<Self> {
        let z = |r: usize, c: usize| Tensor::zeros((r, c), DType::F32, device);
        let layers = l
            .kinds
            .iter()
            .map(|k| {
                Ok(match k {
                    Qwen4LayerKind::GatedDeltaNet => LayerState::Gdn(GdnLayerState {
                        conv: z(l.gdn_conv_rows, l.gdn_conv_dim)?,
                        ssm: Tensor::zeros((l.gdn_v_heads, l.gdn_head_dim, l.gdn_head_dim), DType::F32, device)?,
                    }),
                    Qwen4LayerKind::Attention => LayerState::Attn(IndexerLayerState::default()),
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self { layers, ple: PleState { conv: z(l.ple_hist_rows, l.ple_conv_dim)?, history: Vec::new() }, next_pos: 0, mm: None })
    }

    pub(crate) fn gdn_mut(&mut self, il: usize) -> Result<&mut GdnLayerState> {
        match self.layers.get_mut(il) {
            Some(LayerState::Gdn(g)) => Ok(g),
            _ => Err(candle_core::Error::Msg(format!("qwen4 state: layer {il} has no GDN state"))),
        }
    }

    pub(crate) fn indexer_mut(&mut self, il: usize) -> Result<&mut IndexerLayerState> {
        match self.layers.get_mut(il) {
            Some(LayerState::Attn(a)) => Ok(a),
            _ => Err(candle_core::Error::Msg(format!("qwen4 state: layer {il} has no indexer state"))),
        }
    }
}

/// The slots behind the pool's mutex.
pub(crate) struct PoolSlots {
    map: HashMap<SeqId, usize>,
    slots: Vec<Option<SeqState>>,
    capacity: usize,
}

impl PoolSlots {
    /// Slot of `seq_id` for a chunk starting at `first_pos` (see module docs).
    pub(crate) fn acquire(&mut self, seq_id: SeqId, first_pos: usize, layout: &StateLayout, device: &Device) -> Result<usize> {
        if let Some(&slot) = self.map.get(&seq_id) {
            if first_pos == 0 {
                let mm = self.slots[slot].as_mut().and_then(|s| s.mm.take());
                let mut fresh = SeqState::zeros(layout, device)?;
                fresh.mm = mm;
                self.slots[slot] = Some(fresh);
                return Ok(slot);
            }
            let have = self.slots[slot].as_ref().map(|s| s.next_pos).unwrap_or(0);
            if have != first_pos {
                return Err(candle_core::Error::Msg(format!(
                    "qwen4exp: sequence {seq_id} chunk starts at position {first_pos} but its recurrent state ends at {have} \
                     (state lost or out of sync; hybrid models cannot reuse cached prefixes)"
                )));
            }
            return Ok(slot);
        }
        if first_pos > 0 {
            return Err(candle_core::Error::Msg(format!(
                "qwen4exp: sequence {seq_id} has no recurrent state but its chunk starts at position {first_pos} \
                 (state lost: released, or a cached prefix was reused)"
            )));
        }
        let slot = match self.slots.iter().position(|s| s.is_none()) {
            Some(i) => i,
            None if self.slots.len() < self.capacity => {
                self.slots.push(None);
                self.slots.len() - 1
            }
            None => {
                return Err(candle_core::Error::Msg(format!(
                    "qwen4exp: recurrent state pool is full ({} slots, {STATE_SLOTS_ENV}); cannot admit sequence {seq_id}",
                    self.capacity
                )))
            }
        };
        self.slots[slot] = Some(SeqState::zeros(layout, device)?);
        self.map.insert(seq_id, slot);
        Ok(slot)
    }

    /// Mutable states of distinct `slots`, in order.
    pub(crate) fn states_mut(&mut self, slots: &[usize]) -> Result<Vec<&mut SeqState>> {
        let mut by_slot: Vec<Option<&mut SeqState>> = self.slots.iter_mut().map(|s| s.as_mut()).collect();
        slots
            .iter()
            .map(|&s| {
                by_slot.get_mut(s).and_then(|o| o.take()).ok_or_else(|| {
                    candle_core::Error::Msg(format!("qwen4 state: slot {s} is empty or appears twice in one batch"))
                })
            })
            .collect()
    }

    fn release(&mut self, seq_id: SeqId) {
        if let Some(slot) = self.map.remove(&seq_id) {
            self.slots[slot] = None;
        }
    }
}

/// The model-owned state pool.
pub struct Qwen4StatePool {
    layout: StateLayout,
    device: Device,
    capacity: usize,
    inner: Mutex<PoolSlots>,
}

impl Qwen4StatePool {
    pub fn new(layout: StateLayout, device: Device, capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            layout,
            device,
            capacity,
            inner: Mutex::new(PoolSlots { map: HashMap::new(), slots: Vec::new(), capacity }),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }
    pub fn layout(&self) -> &StateLayout {
        &self.layout
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
    /// Sequences holding a slot.
    pub fn len(&self) -> usize {
        self.lock().map.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn contains(&self, seq_id: SeqId) -> bool {
        self.lock().map.contains_key(&seq_id)
    }

    /// See [`StateLayout::bytes_per_slot`].
    pub fn bytes_per_slot(&self, max_model_len: usize) -> u64 {
        self.layout.bytes_per_slot(max_model_len)
    }

    /// Slot of `seq_id` for a chunk starting at `first_pos`.
    pub fn acquire(&self, seq_id: SeqId, first_pos: usize) -> Result<usize> {
        self.lock().acquire(seq_id, first_pos, &self.layout, &self.device)
    }

    /// Allocate (or reset, as a position-0 chunk) `seq_id`'s slot and store
    /// its image data for the forward.
    pub(crate) fn attach_mm(&self, seq_id: SeqId, mm: Arc<Qwen4MmSeq>) -> Result<()> {
        let mut g = self.lock();
        let slot = g.acquire(seq_id, 0, &self.layout, &self.device)?;
        if let Some(st) = g.slots[slot].as_mut() {
            st.mm = Some(mm);
        }
        Ok(())
    }

    /// Whether `seq_id` holds image data (tests).
    pub fn has_mm(&self, seq_id: SeqId) -> bool {
        let g = self.lock();
        g.map.get(&seq_id).and_then(|&s| g.slots[s].as_ref()).is_some_and(|s| s.mm.is_some())
    }

    /// Drop `seq_id`'s state (idempotent).
    pub fn release(&self, seq_id: SeqId) {
        self.lock().release(seq_id);
    }

    /// An empty pool with the same layout and capacity (for `clone_model`:
    /// every worker engine has its own `SeqId` space).
    pub fn fresh(&self) -> Self {
        Self::new(self.layout.clone(), self.device.clone(), self.capacity)
    }

    pub(crate) fn lock(&self) -> MutexGuard<'_, PoolSlots> {
        // A panic mid-forward leaves states that the position checks reject.
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }
}
