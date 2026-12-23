// kv_quant_int8.metal — int8 KV-cache kernels for Metal (Phase 22, MKV-01).
//
// Port of the CUDA int8 path in paged_attention.cu (13-04 / 13-06b) and,
// operation for operation, of the CPU oracle kv_quant_ref.rs:
//   v' = sanitize(v)              NaN -> 0, clamp to +-65504
//   k' = v' / k_smooth[h, d]      K only, when a smoothing plane is bound
//   s  = absmax / 127             0 if not a normal float (all codes 0)
//   q  = clamp(rint(v * (1 / s)), -127, 127)   (rint = ties to even)
//
// Planes (one layer):
//   K       U8 [N, H, D/16, B, 16]   (bytes are int8, reinterpreted)
//   V       U8 [N, H, D, B]
//   k_scale F32 [N, H, B], v_scale F32 [N, H, B]
//   k_smooth F32 [H, D] (optional)
//
// The write and gather paths must be bit-exact with the CPU reference. This
// library is compiled with fast math OFF (metal_kv_quant.rs), so isnan() and
// the +-Inf clamp are not folded away, and every division uses
// precise::divide. Only decode (tolerance-checked) uses fast::exp.
//
// Codes are always read through as_type<char>(uchar): a bit reinterpretation,
// exactly kv_quant_ref's `as i8`.

#include <metal_stdlib>
using namespace metal;

constant constexpr float KVQ_FINITE_MAX = 65504.0f;
constant constexpr float KVQ_QMAX = 127.0f;
constant constexpr int KVQ_X = 16;              // inner K-layout width (bytes)
constant constexpr int KVQ_WRITE_THREADS = 128; // reshape_and_cache threads (4 simdgroups)
constant constexpr int KVQ_DECODE_SIMDS = 8;    // decode: 256 threads
constant constexpr int KVQ_MAX_HEAD = 256;
constant constexpr int KVQ_MAX_DIMS_PER_LANE = KVQ_MAX_HEAD / 32;

inline float kvq_sanitize(float v) {
    return isnan(v) ? 0.0f : clamp(v, -KVQ_FINITE_MAX, KVQ_FINITE_MAX);
}

// Scale for a sanitized absmax: subnormal or zero collapses to 0.
inline float kvq_scale(float absmax) {
    float s = precise::divide(absmax, KVQ_QMAX);
    if (!(s >= FLT_MIN)) s = 0.0f;
    return s;
}

inline uchar kvq_code(float v, float inv) {
    const float r = clamp(rint(v * inv), -KVQ_QMAX, KVQ_QMAX);
    return as_type<uchar>((char)(int)r);
}

inline float kvq_val(uchar code) {
    return (float)as_type<char>(code);
}

// ─── Subnormal-exact quantization ────────────────────────────────────────
//
// Apple GPUs flush subnormal f32 operands to zero, but kv_quant_ref keeps
// them (gradual underflow). That matters in one corner: a token whose absmax
// is a little above 127 * FLT_MIN (so the scale is normal) and whose other
// entries are subnormal: there v * inv is ~0.1..1 and rint gives +-1 on the
// CPU but 0 on the GPU (observed in metal_int8_outliers_bit_exact). The same
// happens when k / k_smooth underflows. Those values are handled here with
// normal-range arithmetic only, as an integer count `n` of 2^-149 units:
//   code = rint(RNE(n * 2^-149 * inv)) = rint(RNE(n * (inv * 2^-100)) * 2^-49)
// Both scalings by powers of two are exact (inv >= 1/516, n < 2^24), so the
// one rounding is the CPU's rounding of v * inv. If the product is itself
// subnormal both sides give code 0. F16 activations never reach this path
// (the smallest f16 subnormal is a normal f32), except through smoothing.

inline float kvq_pow2(int e) {               // 2^e for -126 <= e <= 127
    return as_type<float>((uint)(e + 127) << 23);
}

inline bool kvq_is_subnormal(float x) {
    const uint b = as_type<uint>(x);
    return ((b >> 23) & 0xffu) == 0u && (b & 0x7fffffu) != 0u;
}

// Signed value of a subnormal in 2^-149 units (exact, |n| < 2^23).
inline float kvq_subnormal_units(float x) {
    const uint b = as_type<uint>(x);
    const float m = (float)(b & 0x7fffffu);
    return (b >> 31) != 0u ? -m : m;
}

inline uchar kvq_code_units(float n, float inv) {
    const float p = n * (inv * kvq_pow2(-100));
    const float r = clamp(rint(p * kvq_pow2(-49)), -KVQ_QMAX, KVQ_QMAX);
    return as_type<uchar>((char)(int)r);
}

// round-half-even(a / s) for a / s < 2^24 (s >= FLT_MIN, a normal or 0): the
// quotient rounded once, corrected with the exact FMA remainder.
inline float kvq_div_round_even(float a, float s) {
    float q = rint(precise::divide(a, s));
    const float r = fma(-q, s, a);     // exact: |r| <= (0.5 + eps) * s
    const float h = 2.0f * fabs(r);
    if (h > s || (h == s && (((int)q) & 1) != 0)) q += r > 0.0f ? 1.0f : -1.0f;
    return q;
}

// Code of one V entry (or unsmoothed K entry).
inline uchar kvq_quant(float x, float inv) {
    if (kvq_is_subnormal(x)) return kvq_code_units(kvq_subnormal_units(x), inv);
    return kvq_code(kvq_sanitize(x), inv);
}

// Code of one smoothed K entry: quantize(sanitize(x) / f) with the
// quotient rounded exactly as the CPU does, including gradual underflow.
inline uchar kvq_quant_smooth(float x, float f, float inv) {
    if (kvq_is_subnormal(x)) {
        // x / f underflows (f >= 1): units of the quotient = round(m / f).
        return kvq_code_units(kvq_div_round_even(kvq_subnormal_units(x), f), inv);
    }
    const float v = kvq_sanitize(x);
    if (fabs(v) < f * FLT_MIN) {
        // Normal x, subnormal (or FLT_MIN after rounding) quotient.
        const float a = (v * kvq_pow2(100)) * kvq_pow2(49);   // v in 2^-149 units, exact
        return kvq_code_units(kvq_div_round_even(a, f), inv);
    }
    return kvq_code(precise::divide(v, f), inv);
}

// ─── Quantize-on-write ───────────────────────────────────────────────────
//
// Grid (num_tokens, num_kv_heads), KVQ_WRITE_THREADS threads.

template <typename T>
[[kernel]] void reshape_and_cache_int8(
    const device T       *key          [[buffer(0)]],   // [num_tokens, H, D]
    const device T       *value        [[buffer(1)]],   // [num_tokens, H, D]
    device uchar         *key_cache    [[buffer(2)]],
    device uchar         *value_cache  [[buffer(3)]],
    device float         *k_scale      [[buffer(4)]],
    device float         *v_scale      [[buffer(5)]],
    const device int     *slot_mapping [[buffer(6)]],
    const device float   *k_smooth     [[buffer(7)]],   // [H, D]; dummy when has_smooth == 0
    constant int         &num_heads    [[buffer(8)]],
    constant int         &head_size    [[buffer(9)]],
    constant int         &block_size   [[buffer(10)]],
    constant int         &has_smooth   [[buffer(11)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint  tid       [[thread_index_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_id   [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_kmax[KVQ_WRITE_THREADS / 32];
    threadgroup float s_vmax[KVQ_WRITE_THREADS / 32];

    const ulong token = tgid.x;
    const int head = (int)tgid.y;
    const int slot = slot_mapping[token];
    if (slot < 0) return;  // padding; uniform across the threadgroup
    const ulong blk = (ulong)(slot / block_size);
    const ulong off = (ulong)(slot % block_size);
    const ulong row = (token * (ulong)num_heads + (ulong)head) * (ulong)head_size;
    const device T *k_src = key + row;
    const device T *v_src = value + row;
    const device float *sm = k_smooth + (ulong)head * (ulong)head_size;
    const bool smooth = has_smooth != 0;

    float kmax = 0.0f, vmax = 0.0f;
    for (int d = tid; d < head_size; d += KVQ_WRITE_THREADS) {
        float k = kvq_sanitize((float)k_src[d]);
        if (smooth) k = precise::divide(k, sm[d]);
        kmax = max(kmax, fabs(k));
        vmax = max(vmax, fabs(kvq_sanitize((float)v_src[d])));
    }
    kmax = simd_max(kmax);
    vmax = simd_max(vmax);
    if (simd_lane == 0) {
        s_kmax[simd_id] = kmax;
        s_vmax[simd_id] = vmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Read-only from here on: the slots are never reused, so no second barrier.
    kmax = max(max(s_kmax[0], s_kmax[1]), max(s_kmax[2], s_kmax[3]));
    vmax = max(max(s_vmax[0], s_vmax[1]), max(s_vmax[2], s_vmax[3]));

    const float ks = kvq_scale(kmax);
    const float vs = kvq_scale(vmax);
    const float kinv = ks > 0.0f ? precise::divide(1.0f, ks) : 0.0f;
    const float vinv = vs > 0.0f ? precise::divide(1.0f, vs) : 0.0f;

    const ulong head_stride = (ulong)head_size * (ulong)block_size;
    const ulong base = (blk * (ulong)num_heads + (ulong)head) * head_stride;
    for (int d = tid; d < head_size; d += KVQ_WRITE_THREADS) {
        const float k = (float)k_src[d];
        const uchar kc = smooth ? kvq_quant_smooth(k, sm[d], kinv) : kvq_quant(k, kinv);
        key_cache[base + (ulong)(d / KVQ_X) * (ulong)block_size * KVQ_X + off * KVQ_X + (ulong)(d % KVQ_X)] = kc;
        value_cache[base + (ulong)d * (ulong)block_size + off] = kvq_quant((float)v_src[d], vinv);
    }
    if (tid == 0) {
        const ulong si = (blk * (ulong)num_heads + (ulong)head) * (ulong)block_size + off;
        k_scale[si] = ks;
        v_scale[si] = vs;
    }
}

// ─── Dequantizing gather ─────────────────────────────────────────────────
//
// One threadgroup per gathered token (tok_seq / tok_pos built on the host).
// Suffix = OUTPUT dtype. k = (q * ks) [* k_smooth], v = q * vs, then a
// round-to-nearest-even cast to T.

template <typename T>
[[kernel]] void gather_kv_int8(
    device T             *k_out        [[buffer(0)]],   // [total, H, D]
    device T             *v_out        [[buffer(1)]],
    const device uchar   *key_cache    [[buffer(2)]],
    const device uchar   *value_cache  [[buffer(3)]],
    const device float   *k_scale      [[buffer(4)]],
    const device float   *v_scale      [[buffer(5)]],
    const device int     *block_table  [[buffer(6)]],   // [num_seqs, bt_stride]
    const device int     *tok_seq      [[buffer(7)]],
    const device int     *tok_pos      [[buffer(8)]],
    const device float   *k_smooth     [[buffer(9)]],   // [H, D]; dummy when has_smooth == 0
    constant int         &bt_stride    [[buffer(10)]],
    constant int         &num_kv_heads [[buffer(11)]],
    constant int         &head_size    [[buffer(12)]],
    constant int         &block_size   [[buffer(13)]],
    constant int         &has_smooth   [[buffer(14)]],
    uint tgid    [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    const ulong t = tgid;
    const int seq = tok_seq[t];
    const int pos = tok_pos[t];
    const ulong blk = (ulong)block_table[(ulong)seq * (ulong)bt_stride + (ulong)(pos / block_size)];
    const ulong off = (ulong)(pos % block_size);
    const int n = num_kv_heads * head_size;
    const ulong head_stride = (ulong)head_size * (ulong)block_size;
    const bool smooth = has_smooth != 0;
    for (int i = tid; i < n; i += tg_size) {
        const int h = i / head_size;
        const int d = i % head_size;
        const ulong base = (blk * (ulong)num_kv_heads + (ulong)h) * head_stride;
        const ulong si = (blk * (ulong)num_kv_heads + (ulong)h) * (ulong)block_size + off;
        const uchar kc = key_cache[base + (ulong)(d / KVQ_X) * (ulong)block_size * KVQ_X + off * KVQ_X + (ulong)(d % KVQ_X)];
        const uchar vc = value_cache[base + (ulong)d * (ulong)block_size + off];
        float k = kvq_val(kc) * k_scale[si];
        if (smooth) k = k * k_smooth[i];
        const float v = kvq_val(vc) * v_scale[si];
        k_out[t * (ulong)n + (ulong)i] = T(k);
        v_out[t * (ulong)n + (ulong)i] = T(v);
    }
}

// ─── Decode attention over int8 pages ────────────────────────────────────
//
// Grid (num_heads, num_seqs), 256 threads = 8 simdgroups. No per-token
// barriers and no context-length limit: simdgroup w walks tokens
// t = w, w + 8, ... with its own online softmax (running max m, sum l and
// per-lane accumulators); lane l owns dims d = l + 32 i (lanes with d >= D
// contribute 0, which covers D = 16). The 8 partial states are merged once
// through threadgroup memory at the end.
//
//   q'[d]  = q[d] * k_smooth[kvh, d]        (smoothing on)
//   score  = (sum_d q'[d] * k_i8[d]) * ks * scale
//   out[d] = sum_t softmax(score)_t * vs_t * v_i8[t, d]
//
// Summation order differs from the CPU reference, so decode is checked
// against tolerances (13-04 / CUDA); fast::exp is fine here and only here.

template <typename T>
[[kernel]] void paged_attention_int8(
    device T             *output             [[buffer(0)]],   // [num_seqs, num_heads, D]
    const device T       *query              [[buffer(1)]],   // [num_seqs, num_heads, D]
    const device uchar   *key_cache          [[buffer(2)]],
    const device uchar   *value_cache        [[buffer(3)]],
    const device float   *k_scale            [[buffer(4)]],
    const device float   *v_scale            [[buffer(5)]],
    const device int     *block_tables       [[buffer(6)]],   // [num_seqs, max_blocks_per_seq]
    const device int     *context_lens       [[buffer(7)]],   // [num_seqs]
    const device float   *k_smooth           [[buffer(8)]],   // [Hkv, D]; dummy when has_smooth == 0
    constant int         &num_heads          [[buffer(9)]],
    constant int         &num_kv_heads       [[buffer(10)]],
    constant int         &head_size          [[buffer(11)]],
    constant int         &block_size         [[buffer(12)]],
    constant int         &max_blocks_per_seq [[buffer(13)]],
    constant float       &scale              [[buffer(14)]],
    constant int         &has_smooth         [[buffer(15)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint  tid       [[thread_index_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_id   [[simdgroup_index_in_threadgroup]])
{
    // 8 * (2 + 256) floats = 8256 bytes, static (no host-set length).
    threadgroup float s_m[KVQ_DECODE_SIMDS];
    threadgroup float s_l[KVQ_DECODE_SIMDS];
    threadgroup float s_acc[KVQ_DECODE_SIMDS * KVQ_MAX_HEAD];

    const int D = head_size;
    const uint head = tgid.x;
    const uint seq = tgid.y;
    device T *out = output + ((ulong)seq * (ulong)num_heads + head) * (ulong)D;
    const int ctx = context_lens[seq];
    if (ctx <= 0) {
        // Uniform per threadgroup: exact zeros, no barrier reached.
        for (int d = tid; d < D; d += KVQ_DECODE_SIMDS * 32) out[d] = T(0.0f);
        return;
    }
    const int kvh = (int)head / (num_heads / num_kv_heads);
    const bool smooth = has_smooth != 0;
    const int ni = (D + 31) / 32;

    float qv[KVQ_MAX_DIMS_PER_LANE];
    const device T *q = query + ((ulong)seq * (ulong)num_heads + head) * (ulong)D;
    for (int i = 0; i < KVQ_MAX_DIMS_PER_LANE; i++) {
        const int d = (int)simd_lane + 32 * i;
        float x = 0.0f;
        if (i < ni && d < D) {
            x = (float)q[d];
            if (smooth) x = x * k_smooth[(ulong)kvh * (ulong)D + (ulong)d];
        }
        qv[i] = x;
    }

    float m = -FLT_MAX;
    float l = 0.0f;
    float acc[KVQ_MAX_DIMS_PER_LANE];
    for (int i = 0; i < KVQ_MAX_DIMS_PER_LANE; i++) acc[i] = 0.0f;

    const device int *bt = block_tables + (ulong)seq * (ulong)max_blocks_per_seq;
    const ulong head_stride = (ulong)D * (ulong)block_size;
    for (int t = (int)simd_id; t < ctx; t += KVQ_DECODE_SIMDS) {
        const ulong blk = (ulong)bt[t / block_size];
        const ulong off = (ulong)(t % block_size);
        const ulong hb = blk * (ulong)num_kv_heads + (ulong)kvh;
        const ulong base = hb * head_stride;
        const ulong si = hb * (ulong)block_size + off;

        float partial = 0.0f;
        for (int i = 0; i < KVQ_MAX_DIMS_PER_LANE; i++) {
            const int d = (int)simd_lane + 32 * i;
            if (i < ni && d < D) {
                const uchar c = key_cache[base + (ulong)(d / KVQ_X) * (ulong)block_size * KVQ_X + off * KVQ_X + (ulong)(d % KVQ_X)];
                partial += qv[i] * kvq_val(c);
            }
        }
        const float dot = simd_sum(partial);
        const float score = dot * k_scale[si] * scale;
        const float vs = v_scale[si];

        // Online softmax (all lanes hold the same score, m and l).
        float corr, p;
        if (l == 0.0f) {
            corr = 0.0f; p = 1.0f; m = score;
        } else if (score > m) {
            corr = fast::exp(m - score); p = 1.0f; m = score;
        } else {
            corr = 1.0f; p = fast::exp(score - m);
        }
        l = l * corr + p;
        const float pv = p * vs;
        for (int i = 0; i < KVQ_MAX_DIMS_PER_LANE; i++) {
            const int d = (int)simd_lane + 32 * i;
            if (i < ni && d < D) {
                const uchar c = value_cache[base + (ulong)d * (ulong)block_size + off];
                acc[i] = acc[i] * corr + pv * kvq_val(c);
            }
        }
    }

    // Merge the 8 simdgroup states. Each slot is written once and only read
    // after the barrier, so one barrier suffices (no slot reuse).
    if (simd_lane == 0) {
        s_m[simd_id] = m;
        s_l[simd_id] = l;
    }
    for (int i = 0; i < KVQ_MAX_DIMS_PER_LANE; i++) {
        const int d = (int)simd_lane + 32 * i;
        if (i < ni && d < D) s_acc[simd_id * KVQ_MAX_HEAD + d] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float M = -FLT_MAX;
    for (int w = 0; w < KVQ_DECODE_SIMDS; w++) {
        if (s_l[w] > 0.0f) M = max(M, s_m[w]);
    }
    float wts[KVQ_DECODE_SIMDS];
    float L = 0.0f;
    for (int w = 0; w < KVQ_DECODE_SIMDS; w++) {
        wts[w] = s_l[w] > 0.0f ? fast::exp(s_m[w] - M) : 0.0f;
        L += s_l[w] * wts[w];
    }
    const float inv_l = 1.0f / L;
    for (int d = tid; d < D; d += KVQ_DECODE_SIMDS * 32) {
        float o = 0.0f;
        for (int w = 0; w < KVQ_DECODE_SIMDS; w++) o += s_acc[w * KVQ_MAX_HEAD + d] * wts[w];
        out[d] = T(o * inv_l);
    }
}

// ─── copy_blocks for quantized planes ────────────────────────────────────
//
// Copies `words_per_block` 4-byte words per [src, dst] pair of one plane
// (the U8 data planes and the F32 scale planes are all whole words per
// block). Pairs with an out-of-range block are skipped (no host readback to
// report them; the engine never produces them).

[[kernel]] void copy_blocks_bytes(
    device uint          *plane           [[buffer(0)]],
    const device int     *block_mapping   [[buffer(1)]],   // flat [src, dst] pairs
    constant int         &words_per_block [[buffer(2)]],
    constant int         &num_blocks      [[buffer(3)]],
    uint pair    [[threadgroup_position_in_grid]],
    uint tid     [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]])
{
    const int src = block_mapping[2 * pair];
    const int dst = block_mapping[2 * pair + 1];
    if (src < 0 || dst < 0 || src >= num_blocks || dst >= num_blocks) return;
    const ulong n = (ulong)words_per_block;
    const ulong s = (ulong)src * n;
    const ulong d = (ulong)dst * n;
    for (ulong i = tid; i < n; i += tg_size) {
        plane[d + i] = plane[s + i];
    }
}

// ─── Instantiations ──────────────────────────────────────────────────────

#define INSTANTIATE_RESHAPE_INT8(T, NAME) \
template [[host_name(NAME)]] \
[[kernel]] void reshape_and_cache_int8<T>( \
    const device T*, const device T*, device uchar*, device uchar*, \
    device float*, device float*, const device int*, const device float*, \
    constant int&, constant int&, constant int&, constant int&, \
    uint2, uint, uint, uint);

#define INSTANTIATE_GATHER_INT8(T, NAME) \
template [[host_name(NAME)]] \
[[kernel]] void gather_kv_int8<T>( \
    device T*, device T*, const device uchar*, const device uchar*, \
    const device float*, const device float*, const device int*, \
    const device int*, const device int*, const device float*, \
    constant int&, constant int&, constant int&, constant int&, constant int&, \
    uint, uint, uint);

#define INSTANTIATE_PA_INT8(T, NAME) \
template [[host_name(NAME)]] \
[[kernel]] void paged_attention_int8<T>( \
    device T*, const device T*, const device uchar*, const device uchar*, \
    const device float*, const device float*, const device int*, const device int*, \
    const device float*, \
    constant int&, constant int&, constant int&, constant int&, constant int&, \
    constant float&, constant int&, \
    uint2, uint, uint, uint);

INSTANTIATE_PA_INT8(float, "paged_attention_int8_float")
INSTANTIATE_PA_INT8(half,  "paged_attention_int8_half")
INSTANTIATE_RESHAPE_INT8(float, "reshape_and_cache_int8_float")
INSTANTIATE_RESHAPE_INT8(half,  "reshape_and_cache_int8_half")
INSTANTIATE_GATHER_INT8(float, "gather_kv_int8_float")
INSTANTIATE_GATHER_INT8(half,  "gather_kv_int8_half")
