// gather_kv.metal — gather each sequence's cached context out of the paged
// KV cache into contiguous [total, num_kv_heads, head_size] tensors.
//
// Port of gather_kv_kernel in paged_attention.cu. One threadgroup per
// gathered token t; tok_seq[t] / tok_pos[t] (host-built) give its sequence
// and position. The block table stays on the device (no host readback).
//
// KV cache layout (same as paged_attention.metal):
//   K: [num_blocks, num_kv_heads, head_size/x, block_size, x]  (x = 16/sizeof(T))
//   V: [num_blocks, num_kv_heads, head_size, block_size]

#include <metal_stdlib>
using namespace metal;

template <typename T>
[[kernel]] void gather_kv(
    device T             *k_out        [[buffer(0)]],   // [total, num_kv_heads, head_size]
    device T             *v_out        [[buffer(1)]],   // [total, num_kv_heads, head_size]
    const device T       *key_cache    [[buffer(2)]],
    const device T       *value_cache  [[buffer(3)]],
    const device int     *block_table  [[buffer(4)]],   // [num_seqs, bt_stride]
    const device int     *tok_seq      [[buffer(5)]],   // [total]
    const device int     *tok_pos      [[buffer(6)]],   // [total]
    constant int         &bt_stride    [[buffer(7)]],
    constant int         &num_kv_heads [[buffer(8)]],
    constant int         &head_size    [[buffer(9)]],
    constant int         &block_size   [[buffer(10)]],
    constant int         &x            [[buffer(11)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    const ulong t = tgid;
    const int seq = tok_seq[t];
    const int pos = tok_pos[t];
    const ulong blk = (ulong)block_table[(ulong)seq * bt_stride + pos / block_size];
    const ulong off = pos % block_size;
    const int n = num_kv_heads * head_size;
    const ulong head_stride = (ulong)head_size * block_size;
    const ulong block_stride = (ulong)num_kv_heads * head_stride;
    for (int i = tid; i < n; i += tg_size) {
        const int h = i / head_size;
        const int d = i % head_size;
        const ulong base = blk * block_stride + (ulong)h * head_stride;
        k_out[t * n + i] = key_cache[base + (ulong)(d / x) * block_size * x + off * x + d % x];
        v_out[t * n + i] = value_cache[base + (ulong)d * block_size + off];
    }
}

#define INSTANTIATE_GATHER_KV(T, NAME) \
template [[host_name(NAME)]] \
[[kernel]] void gather_kv<T>( \
    device T*, device T*, const device T*, const device T*, \
    const device int*, const device int*, const device int*, \
    constant int&, constant int&, constant int&, constant int&, constant int&, \
    uint, uint, uint);

INSTANTIATE_GATHER_KV(float, "gather_kv_float")
INSTANTIATE_GATHER_KV(half,  "gather_kv_half")
