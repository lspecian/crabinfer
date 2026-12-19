//! Expanded-row verify: ONE target forward checks every sequence's drafts.
//!
//! For a sequence at `num_computed = p` with continuation `t0` and drafts
//! `d0..d(k-1)`, row j (0..=k) is a decode row:
//!
//! | row j | input | position | slot | context_len | block table |
//! |---|---|---|---|---|---|
//! | j | j==0 ? t0 : d(j-1) | p+j | slot(p+j) | p+j+1 | the sequence's |
//!
//! `attention.rs` writes all rows' K/V (`reshape_and_cache`) before the
//! paged decode kernel runs, and that kernel treats rows independently, so
//! row j sees exactly the context a sequential decode at `p+j` would.

use std::ops::Range;

use candle_core::Result;

use crate::serving::scheduler::Scheduler;
use crate::serving::sequence::SeqId;

use super::RowsMeta;

/// Greedy acceptance: accept while `drafts[j] == argmax_rows[j]`; the final
/// token is the target argmax after the last accepted draft.
/// `argmax_rows.len()` must be `drafts.len() + 1`.
pub fn accept_greedy(argmax_rows: &[u32], drafts: &[u32]) -> (usize, u32) {
    let n = drafts.iter().zip(argmax_rows).take_while(|(d, t)| d == t).count();
    (n, argmax_rows[n])
}

/// Build the expanded decode rows for `(seq_id, t0, drafts)` triples.
/// Lookahead slots for `drafts.len() + 1` tokens must already be allocated.
/// Returns the row metadata and each sequence's row range.
pub fn build_expanded_rows(
    seqs: &[(SeqId, u32, Vec<u32>)],
    scheduler: &Scheduler,
) -> Result<(RowsMeta, Vec<Range<usize>>)> {
    let kv = scheduler.kv_cache();
    let mut meta = RowsMeta { is_all_decode: true, query_start_loc: vec![0], ..Default::default() };
    let mut ranges = Vec::with_capacity(seqs.len());
    for (seq_id, t0, drafts) in seqs {
        let seq = scheduler
            .get_sequence(*seq_id)
            .ok_or_else(|| candle_core::Error::Msg(format!("verify: sequence {seq_id} vanished")))?;
        let p = seq.num_computed_tokens();
        let table = kv.block_table(&seq.blocks);
        let start = meta.num_rows();
        for (j, tok) in std::iter::once(*t0).chain(drafts.iter().copied()).enumerate() {
            let slot = kv.compute_slot(&seq.blocks, p + j).ok_or_else(|| {
                candle_core::Error::Msg(format!("verify: no KV slot for seq {seq_id} pos {}", p + j))
            })?;
            meta.push_decode_row(tok, p + j, slot as u32, table.clone());
        }
        ranges.push(start..meta.num_rows());
    }
    Ok((meta, ranges))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::kv_cache::KVCacheConfig;
    use crate::serving::scheduler::SchedulerConfig;
    use crate::serving::sequence::SamplingParams;

    #[test]
    fn accept_greedy_cases() {
        assert_eq!(accept_greedy(&[5, 6, 7, 9], &[5, 6, 7]), (3, 9));
        assert_eq!(accept_greedy(&[2, 3], &[1]), (0, 2));
        assert_eq!(accept_greedy(&[5, 6, 7, 9], &[5, 8, 7]), (1, 6));
        assert_eq!(accept_greedy(&[4], &[]), (0, 4));
    }

    pub(crate) fn scheduler(num_blocks: usize, layers: usize, kv_heads: usize, head: usize) -> Scheduler {
        Scheduler::new(SchedulerConfig {
            max_num_batched_tokens: 256,
            max_num_seqs: 8,
            kv_cache: KVCacheConfig {
                block_size: 16,
                num_blocks,
                num_kv_heads: kv_heads,
                head_size: head,
                num_layers: layers,
                enable_prefix_cache: false,
                dtype_bytes: 4,
            },
            watermark_low: 2.0,
            watermark_high: 2.0,
        })
    }

    /// Admit + "prefill" a prompt in scheduler bookkeeping, then append t0.
    fn admitted(s: &mut Scheduler, prompt: Vec<u32>, t0: u32) -> SeqId {
        let id = s.add_request(prompt.clone(), SamplingParams { temperature: 0.0, ..Default::default() });
        let out = s.schedule();
        assert!(out.scheduled.iter().any(|x| x.seq_id == id));
        s.update_after_step(id, prompt.len());
        s.get_sequence_mut(id).unwrap().append_token(t0);
        id
    }

    #[test]
    fn build_expanded_rows_layout() {
        let mut s = scheduler(16, 1, 1, 16);
        let a = admitted(&mut s, (1..=15).collect(), 100);
        let b = admitted(&mut s, vec![1, 2, 3], 50);
        assert!(s.allocate_kv_slots(a, 3).is_some());
        assert!(s.allocate_kv_slots(b, 1).is_some());
        let (meta, ranges) = build_expanded_rows(&[(a, 100, vec![101, 102]), (b, 50, vec![])], &s).unwrap();
        assert_eq!(meta.num_rows(), 4);
        assert_eq!(ranges, vec![0..3, 3..4]);
        assert_eq!(meta.input_ids, vec![100, 101, 102, 50]);
        assert_eq!(meta.positions, vec![15, 16, 17, 3]);
        assert_eq!(meta.context_lens, vec![16, 17, 18, 4]);
        assert_eq!(meta.query_start_loc, vec![0, 1, 2, 3, 4]);
        let kv = s.kv_cache();
        let sa = s.get_sequence(a).unwrap();
        for j in 0..3 {
            assert_eq!(meta.slots[j] as usize, kv.compute_slot(&sa.blocks, 15 + j).unwrap());
            assert_eq!(meta.block_tables[j], kv.block_table(&sa.blocks));
        }
        assert!(meta.is_all_decode);
        // Missing lookahead slot is an error, not a panic.
        assert!(build_expanded_rows(&[(b, 50, vec![1; 20])], &s).is_err());
    }

    /// One forward over k+1 expanded rows == k+1 sequential 1-row decode
    /// forwards (tiny Llama, CPU F32).
    #[test]
    fn expanded_matches_sequential() {
        use crate::serving::engine_loop::allocate_kv_caches;
        use crate::serving::kernels::{detect_backend, BLOCK_SIZE};
        use crate::serving::quantization::QuantizationMethod;
        use crate::serving::safetensors_loader::load_model_from_safetensors;
        use crate::serving::testing::tiny_llama::{self, write_tiny_llama};
        use candle_core::{DType, Device};

        let dev = Device::Cpu;
        let d = tempfile::tempdir().unwrap();
        write_tiny_llama(d.path()).unwrap();
        let model = load_model_from_safetensors(d.path(), &dev, QuantizationMethod::None, DType::F32).unwrap();
        let backend = detect_backend(Some(&dev));
        let nblocks = 8;
        let kv = allocate_kv_caches(
            tiny_llama::NUM_LAYERS,
            nblocks,
            tiny_llama::NUM_KV_HEADS,
            tiny_llama::HEAD_SIZE,
            BLOCK_SIZE,
            DType::F32,
            &dev,
        )
        .unwrap();
        let mut s = scheduler(nblocks, tiny_llama::NUM_LAYERS, tiny_llama::NUM_KV_HEADS, tiny_llama::HEAD_SIZE);
        let prompt: Vec<u32> = (10..31).collect(); // 21 tokens: crosses a block
        let id = s.add_request(prompt.clone(), SamplingParams { temperature: 0.0, ..Default::default() });
        s.schedule();
        // Prefill through RowsMeta.
        let (pre_meta, pre_logits) = {
            let seq = s.get_sequence(id).unwrap();
            let kvm = s.kv_cache();
            let slots: Vec<u32> =
                kvm.compute_slot_mapping(&seq.blocks, 0, prompt.len()).iter().map(|&x| x as u32).collect();
            let mut m = RowsMeta::default();
            m.push_chunk(&prompt, 0, &slots, kvm.block_table(&seq.blocks));
            let b = m.upload(&dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
            (m, l)
        };
        assert_eq!(pre_meta.num_rows(), prompt.len());
        let t0 = pre_logits.get(prompt.len() - 1).unwrap().argmax(0).unwrap().to_scalar::<u32>().unwrap();
        s.update_after_step(id, prompt.len());
        s.get_sequence_mut(id).unwrap().append_token(t0);

        let drafts = vec![3u32, 77, 12];
        assert!(s.allocate_kv_slots(id, drafts.len() + 1).is_some());
        let (meta, ranges) = build_expanded_rows(&[(id, t0, drafts.clone())], &s).unwrap();
        assert_eq!(ranges, vec![0..4]);

        // (b) sequential oracle on a deep copy of the cache.
        let kv_copy: Vec<_> = kv.iter().map(|(k, v)| (k.copy().unwrap(), v.copy().unwrap())).collect();
        let mut seq_rows: Vec<Vec<f32>> = Vec::new();
        for j in 0..4 {
            let b = meta.subset(&[j]).upload(&dev).unwrap();
            let l = model.forward(&b.input_ids, &b.forward_context(&kv_copy, backend.as_ref())).unwrap();
            seq_rows.push(l.get(0).unwrap().to_vec1().unwrap());
        }
        // (a) one expanded forward.
        let b = meta.upload(&dev).unwrap();
        let l = model.forward(&b.input_ids, &b.forward_context(&kv, backend.as_ref())).unwrap();
        assert_eq!(l.dims(), &[4, tiny_llama::VOCAB]);
        for j in 0..4 {
            let row: Vec<f32> = l.get(j).unwrap().to_vec1().unwrap();
            let diff = row.iter().zip(&seq_rows[j]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "row {j}: max|diff|={diff}");
            let am = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            assert_eq!(am(&row), am(&seq_rows[j]), "row {j} argmax");
        }
    }
}
