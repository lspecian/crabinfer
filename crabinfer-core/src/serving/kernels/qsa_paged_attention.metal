// qsa_paged_attention.metal - Qwen4 QSA decode attention over the paged KV
// cache, restricted to the selected key blocks (CrabInfer 23-10b).
//
// This is pass 1 of the V2 paged attention kernel in paged_attention.metal
// (vLLM's algorithm), with one change: a token is attended only when its
// QSA block is selected or it lies in the incomplete tail block. The V2
// reduce kernel of paged_attention.metal combines the partitions unchanged.
//
// Selection input: `block_mask` [num_seqs, mask_stride] f32, > 0 = the
// complete QSA block (ratio tokens) is selected. For a decode row at
// position p = context_len - 1 the tail is [(context_len / ratio) * ratio,
// context_len), always attended (llama.cpp qwen4exp.cpp build_qsa_sel).
//
// Masked tokens get logit -inf and weight 0; a partition with no selected
// token writes max_logit = -inf, exp_sum = 0 and a zero output, which the
// reduce weights by exp(-inf - global_max) = 0.

#include <metal_stdlib>
using namespace metal;

#define QSA_NUM_SIMD_GROUPS 8 // 256 threads / 32
constant constexpr int QSA_PARTITION_SIZE = 512; // == V2_PARTITION_SIZE

inline float qsa_simd_max(float val) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        val = max(val, simd_shuffle_xor(val, offset));
    }
    return val;
}

inline float qsa_simd_sum(float val) {
    for (ushort offset = 16; offset > 0; offset >>= 1) {
        val += simd_shuffle_xor(val, offset);
    }
    return val;
}

float qsa_threadgroup_max(float val, uint simd_lane, uint simd_group, threadgroup float* scratch) {
    val = qsa_simd_max(val);
    if (simd_lane == 0) {
        scratch[simd_group] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        val = (simd_lane < QSA_NUM_SIMD_GROUPS) ? scratch[simd_lane] : -INFINITY;
        val = qsa_simd_max(val);
    }
    return val;
}

float qsa_threadgroup_sum(float val, uint simd_lane, uint simd_group, threadgroup float* scratch) {
    val = qsa_simd_sum(val);
    if (simd_lane == 0) {
        scratch[simd_group] = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        val = (simd_lane < QSA_NUM_SIMD_GROUPS) ? scratch[simd_lane] : 0.0f;
        val = qsa_simd_sum(val);
    }
    return val;
}

template <typename T, int HEAD_SIZE, int BLOCK_SIZE, int NUM_THREADS>
[[kernel]] void qsa_paged_attention(
    device T             *output         [[buffer(0)]],   // [num_seqs, num_heads, max_partitions, head_size]
    const device T       *query          [[buffer(1)]],   // [num_seqs, num_heads, head_size]
    const device T       *key_cache      [[buffer(2)]],   // [num_blocks, num_kv_heads, head_size/x, block_size, x]
    const device T       *value_cache    [[buffer(3)]],   // [num_blocks, num_kv_heads, head_size, block_size]
    const device int     *block_tables   [[buffer(4)]],   // [num_seqs, max_blocks_per_seq]
    const device int     *context_lens   [[buffer(5)]],   // [num_seqs]
    constant int         &num_kv_heads   [[buffer(6)]],
    constant float       &scale          [[buffer(7)]],
    constant int         &max_blocks_per_seq [[buffer(8)]],
    constant int         &q_stride       [[buffer(9)]],   // num_heads * head_size
    constant int         &kv_block_stride [[buffer(10)]],
    constant int         &kv_head_stride [[buffer(11)]],
    device float         *exp_sums       [[buffer(12)]],  // [num_seqs, num_heads, max_partitions]
    device float         *max_logits     [[buffer(13)]],  // [num_seqs, num_heads, max_partitions]
    constant int         &max_num_partitions [[buffer(14)]],
    const device float   *block_mask     [[buffer(15)]],  // [num_seqs, mask_stride]
    constant int         &mask_stride    [[buffer(16)]],
    constant int         &ratio          [[buffer(17)]],  // QSA block size (tokens)
    uint3 tgid [[threadgroup_position_in_grid]],           // (head_idx, seq_idx, partition_idx)
    uint tid   [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]],
    threadgroup float *shared_mem [[threadgroup(0)]])
{
    constexpr int VEC_SZ = 16 / sizeof(T);
    constexpr int X = 16 / sizeof(T);
    constexpr int THREAD_GROUP_SIZE = (32 / BLOCK_SIZE > 1) ? (32 / BLOCK_SIZE) : 1;
    constexpr int NUM_THREAD_GROUPS = NUM_THREADS / THREAD_GROUP_SIZE;
    constexpr int NUM_VECS_PER_THREAD = HEAD_SIZE / THREAD_GROUP_SIZE / VEC_SZ;
    static_assert(NUM_VECS_PER_THREAD >= 1, "head size too small for the K vector split");
    static_assert(NUM_VECS_PER_THREAD * VEC_SZ * THREAD_GROUP_SIZE == HEAD_SIZE,
                  "the thread group must cover the head exactly");

    const uint head_idx = tgid.x;
    const uint seq_idx = tgid.y;
    const uint partition_idx = tgid.z;

    const int context_len = context_lens[seq_idx];
    if (context_len == 0) return;

    const int num_heads = q_stride / HEAD_SIZE;
    const int num_queries_per_kv = num_heads / num_kv_heads;
    const int kv_head_idx = head_idx / num_queries_per_kv;

    const int start_token = (int)partition_idx * QSA_PARTITION_SIZE;
    if (start_token >= context_len) return;
    const int start_block_idx = start_token / BLOCK_SIZE;
    const int end_token = min(start_token + QSA_PARTITION_SIZE, context_len);
    const int end_block_idx = (end_token + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Tokens at or past the tail start are always attended.
    const int tail_start = (context_len / ratio) * ratio;
    const device float *seq_mask = block_mask + (ulong)seq_idx * mask_stride;

    const device int *seq_block_table = block_tables + seq_idx * max_blocks_per_seq;

    const int thread_group_idx = tid / THREAD_GROUP_SIZE;
    const int thread_group_offset = tid % THREAD_GROUP_SIZE;
    const device T *q_ptr = query + seq_idx * q_stride + head_idx * HEAD_SIZE;
    threadgroup float *logits = shared_mem;

    float q_vals[NUM_VECS_PER_THREAD * VEC_SZ];
    for (int i = 0; i < NUM_VECS_PER_THREAD; i++) {
        int q_offset = thread_group_offset * NUM_VECS_PER_THREAD * VEC_SZ + i * VEC_SZ;
        for (int j = 0; j < VEC_SZ; j++) {
            if (q_offset + j < HEAD_SIZE) {
                q_vals[i * VEC_SZ + j] = float(q_ptr[q_offset + j]);
            }
        }
    }

    // ── QK dot products (selected tokens only) ──
    float qk_max = -INFINITY;
    for (int block_i = start_block_idx + thread_group_idx; block_i < end_block_idx; block_i += NUM_THREAD_GROUPS) {
        const int physical_block = seq_block_table[block_i];
        const int tokens_in_block = min(BLOCK_SIZE, context_len - block_i * BLOCK_SIZE);
        const device T *k_base = key_cache
            + physical_block * kv_block_stride
            + kv_head_idx * kv_head_stride;

        for (int tok = 0; tok < tokens_in_block; tok++) {
            const int token_idx = block_i * BLOCK_SIZE + tok;
            // Uniform across the thread group (same token), so the
            // partner of every shuffle below takes the same branch.
            const bool keep = token_idx >= tail_start || seq_mask[token_idx / ratio] > 0.0f;
            if (!keep) {
                if (thread_group_offset == 0) {
                    logits[token_idx - start_block_idx * BLOCK_SIZE] = -INFINITY;
                }
                continue;
            }
            float qk = 0.0f;
            for (int i = 0; i < NUM_VECS_PER_THREAD; i++) {
                int offset = thread_group_offset * NUM_VECS_PER_THREAD * VEC_SZ + i * VEC_SZ;
                for (int j = 0; j < VEC_SZ; j++) {
                    int head_offset = offset + j;
                    if (head_offset < HEAD_SIZE) {
                        int x_idx = head_offset / X;
                        int x_off = head_offset % X;
                        int k_idx = x_idx * BLOCK_SIZE * X + tok * X + x_off;
                        qk += q_vals[i * VEC_SZ + j] * float(k_base[k_idx]);
                    }
                }
            }
            for (ushort offset = THREAD_GROUP_SIZE / 2; offset > 0; offset >>= 1) {
                qk += simd_shuffle_xor(qk, offset);
            }
            if (thread_group_offset == 0) {
                qk *= scale;
                logits[token_idx - start_block_idx * BLOCK_SIZE] = qk;
                qk_max = max(qk_max, qk);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ── Softmax ──
    threadgroup float scratch[QSA_NUM_SIMD_GROUPS];
    qk_max = qsa_threadgroup_max(qk_max, simd_lane, simd_group, scratch);
    if (simd_group == 0 && simd_lane == 0) {
        scratch[0] = qk_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qk_max = scratch[0];
    // scratch is reused by the sum below: every simdgroup must have read
    // the max first (same race as the 20-04 reduce fix).
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int num_context_tokens = min(QSA_PARTITION_SIZE, context_len - start_token);
    const int padded_context = ((num_context_tokens + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;

    float exp_sum = 0.0f;
    for (int i = tid; i < padded_context; i += NUM_THREADS) {
        float val = 0.0f;
        if (i < num_context_tokens) {
            const float l = logits[i];
            val = (l == -INFINITY) ? 0.0f : exp(l - qk_max);
        }
        logits[i] = val;
        exp_sum += val;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    exp_sum = qsa_threadgroup_sum(exp_sum, simd_lane, simd_group, scratch);
    if (simd_group == 0 && simd_lane == 0) {
        scratch[0] = exp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    exp_sum = scratch[0];
    const float inv_exp_sum = exp_sum > 0.0f ? 1.0f / exp_sum : 0.0f;

    // ── V accumulation (skips the zero-weight masked tokens) ──
    constexpr int ELEMS_PER_THREAD = HEAD_SIZE / NUM_THREADS;
    constexpr int ACTIVE_THREADS = (HEAD_SIZE < NUM_THREADS) ? HEAD_SIZE : NUM_THREADS;
    constexpr int ELEMS_PER = (ELEMS_PER_THREAD > 0) ? ELEMS_PER_THREAD : 1;
    float accs[ELEMS_PER] = {};

    if (tid < ACTIVE_THREADS) {
        for (int block_i = start_block_idx; block_i < end_block_idx; block_i++) {
            const int physical_block = seq_block_table[block_i];
            const int tokens_in_block = min(BLOCK_SIZE, context_len - block_i * BLOCK_SIZE);
            const device T *v_base = value_cache
                + physical_block * num_kv_heads * HEAD_SIZE * BLOCK_SIZE
                + kv_head_idx * HEAD_SIZE * BLOCK_SIZE;
            for (int tok = 0; tok < tokens_in_block; tok++) {
                const int logit_idx = block_i * BLOCK_SIZE + tok - start_block_idx * BLOCK_SIZE;
                const float p = logits[logit_idx];
                if (p == 0.0f) continue;
                const float attn_weight = p * inv_exp_sum;
                for (int e = 0; e < ELEMS_PER; e++) {
                    int head_dim = tid * ELEMS_PER + e;
                    if (head_dim < HEAD_SIZE) {
                        accs[e] += attn_weight * float(v_base[head_dim * BLOCK_SIZE + tok]);
                    }
                }
            }
        }
    }

    // ── Partitioned output + stats for the V2 reduce ──
    if (tid < ACTIVE_THREADS) {
        const ulong row = ((ulong)seq_idx * num_heads + head_idx) * max_num_partitions;
        device T *out_ptr = output + (row + partition_idx) * HEAD_SIZE;
        for (int e = 0; e < ELEMS_PER; e++) {
            int head_dim = tid * ELEMS_PER + e;
            if (head_dim < HEAD_SIZE) {
                out_ptr[head_dim] = T(accs[e]);
            }
        }
        if (tid == 0) {
            const ulong idx = row + partition_idx;
            exp_sums[idx] = exp_sum;
            max_logits[idx] = qk_max;
        }
    }
}

#define INSTANTIATE_QSA_PA(T, HS, NAME) \
template [[host_name(NAME)]] \
[[kernel]] void qsa_paged_attention<T, HS, 16, 256>( \
    device T*, const device T*, const device T*, const device T*, \
    const device int*, const device int*, \
    constant int&, constant float&, constant int&, constant int&, \
    constant int&, constant int&, \
    device float*, device float*, constant int&, \
    const device float*, constant int&, constant int&, \
    uint3, uint, uint, uint, threadgroup float*);

// head 16: the tiny qsa fixture; head 256: Qwen4-35B-A3B
INSTANTIATE_QSA_PA(float, 16,  "qsa_paged_attention_float_hs16")
INSTANTIATE_QSA_PA(half,  16,  "qsa_paged_attention_half_hs16")
INSTANTIATE_QSA_PA(float, 256, "qsa_paged_attention_float_hs256")
INSTANTIATE_QSA_PA(half,  256, "qsa_paged_attention_half_hs256")
