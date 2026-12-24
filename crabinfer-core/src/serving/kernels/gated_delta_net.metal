// Gated DeltaNet recurrent scan (Qwen4 / qwen4exp linear-attention layers).
//
// Ported from llama.cpp ggml-metal gated_delta_net.metal @ 74e7f446
// (`kernel_gated_delta_net_impl`, the `#if 1` variant, G == 1, K == 1, no
// replay). The arithmetic and its order are unchanged; the ggml argument
// struct and function constants are replaced by `GdnParams` and a template
// on the head size, and per-sequence token ranges replace ggml's fixed
// `n_seq_tokens` so sequences of different lengths share one dispatch.
//
// ---------------------------------------------------------------------------
// MIT License
//
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
// ---------------------------------------------------------------------------
//
// Layouts (all f32, contiguous; element strides passed in GdnParams):
//   q, k   [T, k_heads, D]   (L2-normed by the caller)
//   v      [T, v_heads, D]
//   g      [T, v_heads]      log decay (<= 0)
//   beta   [T, v_heads]      sigmoided
//   state  [n_seqs, v_heads, D, D], updated in place. state[s, h, i, j] is
//          HF's S[j, i] (row i = value index, contiguous over the key index
//          j): ggml's transposed per-head matrix M[i20][is] = S[is][i20].
//   out    [T, v_heads, D]
//   seq_off [n_seqs + 1]     sequence s owns tokens seq_off[s] .. seq_off[s+1]
//
// Grid: threadgroups (D / NSG, v_heads, n_seqs), threads (32, NSG, 1) with
// NSG = D / 32. Each simdgroup (one ty) owns one state row i20; lane tx holds
// the NSG key entries tx*NSG .. tx*NSG+NSG-1 of that row in registers.
// v-head h reads k-head h % k_heads (tiled GGUF heads).
//
// Per token (kernel order): M *= exp(g); s_k = M k; d = (v - s_k) * beta;
// M += d k^T; o = (M q) * scale.

#include <metal_stdlib>
using namespace metal;

struct GdnParams {
    uint  n_seqs;
    uint  v_heads;
    uint  k_heads;
    uint  q_tok_stride;   // elements between tokens of q
    uint  k_tok_stride;   // ... of k
    uint  v_tok_stride;   // ... of v
    uint  gb_tok_stride;  // ... of g and beta
    uint  out_tok_stride; // ... of out
    float scale;          // 1 / sqrt(D)
};

template<short D>
kernel void gated_delta_net_impl(
        constant GdnParams & p      [[buffer(0)]],
        device const float * q      [[buffer(1)]],
        device const float * k      [[buffer(2)]],
        device const float * v      [[buffer(3)]],
        device const float * g      [[buffer(4)]],
        device const float * beta   [[buffer(5)]],
        device       float * state  [[buffer(6)]],
        device       float * out    [[buffer(7)]],
        constant uint     * seq_off[[buffer(8)]],
        uint3 tgpig [[threadgroup_position_in_grid]],
        uint3 tpitg [[thread_position_in_threadgroup]]) {
    constexpr short NSG = D / 32;

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint seq = tgpig.z;              // sequence
    const uint h   = tgpig.y;              // v-head
    const uint i20 = tgpig.x * NSG + ty;   // state row (value index)

    const uint kh = h % p.k_heads;

    device float * s_ptr = state + ((seq * p.v_heads + h) * D + i20) * D;

    float ls[NSG];
    for (short j = 0; j < NSG; j++) {
        ls[j] = s_ptr[tx * NSG + j];
    }

    const uint t0 = seq_off[seq];
    const uint t1 = seq_off[seq + 1];

    for (uint t = t0; t < t1; t++) {
        device const float * q_ptr = q + t * p.q_tok_stride + kh * D;
        device const float * k_ptr = k + t * p.k_tok_stride + kh * D;
        const float v_t    = v[t * p.v_tok_stride + h * D + i20];
        const float g_exp  = exp(g[t * p.gb_tok_stride + h]);
        const float beta_t = beta[t * p.gb_tok_stride + h];

        float s_k = 0.0f;
        for (short j = 0; j < NSG; j++) {
            const short is = tx * NSG + j;
            ls[j] *= g_exp;
            s_k += ls[j] * k_ptr[is];
        }
        s_k = simd_sum(s_k);

        const float d = (v_t - s_k) * beta_t;

        float y = 0.0f;
        for (short j = 0; j < NSG; j++) {
            const short is = tx * NSG + j;
            ls[j] += k_ptr[is] * d;
            y += ls[j] * q_ptr[is];
        }
        y = simd_sum(y);

        if (tx == 0) {
            out[t * p.out_tok_stride + h * D + i20] = y * p.scale;
        }
    }

    for (short j = 0; j < NSG; j++) {
        s_ptr[tx * NSG + j] = ls[j];
    }
}

typedef decltype(gated_delta_net_impl<32>) gated_delta_net_t;

template [[host_name("gated_delta_net_f32_d32")]]  kernel gated_delta_net_t gated_delta_net_impl<32>;
template [[host_name("gated_delta_net_f32_d128")]] kernel gated_delta_net_t gated_delta_net_impl<128>;
