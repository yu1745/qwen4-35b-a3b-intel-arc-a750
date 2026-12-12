#pragma once
// Prefill dense matmul on the XMX engines (joint_matrix, fp16 x fp16 -> fp32).
//
// y[t][r] = sum_k W[r][k] * x[t][k] for a batch of tokens. W stays in its ggml block format;
// every work-group decodes a 64-row x 64-k slice of it to fp16 in SLM (VNNI packed for the B
// operand) and dequantizes the q8_1 activations of its 128 tokens to fp16 next to it, then 16
// sub-groups of 8 run the 8x8x16 XMX mads over a 32-token x 16-row tile each.
//
// The dp4a kernels (launch_matmul_q8_1_tiled) re-read the weights once per 8-token tile and pay a
// cross-lane reduction per output; here a weight slice serves 128 tokens and an activation
// slice 64 rows, and the multiply-adds run on the matrix engines. The result differs from the
// dp4a path by the fp16 rounding of the decoded weights (2^-11 relative) and the summation
// order; the activations are the same q8_1 values (d * q is exact in fp16 up to |x| < 65504).

#include "gpu_kernels.hpp"

#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <cstdlib>

namespace qwen4::gpu {

namespace xmx_detail {

inline float f16_at(const uint8_t * p) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t *>(p)));
}

// Decode the 32 weights of sub-block kb32 (k = kb32*32 .. +31) of one row to float.
template <GGMLType WType>
inline void decode_sub32(const uint8_t * row_ptr, int32_t kb32, float (&w)[32]) {
    if constexpr (WType == GGMLType::Q8_0) {
        const uint8_t * blk = row_ptr + static_cast<size_t>(kb32) * 36;
        const float d = f16_at(blk);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = *reinterpret_cast<const uint32_t *>(blk + 4 + i * 4);
            #pragma unroll
            for (int b = 0; b < 4; ++b) w[i * 4 + b] = d * static_cast<float>(static_cast<int8_t>((q >> (8 * b)) & 0xFFu));
        }
    } else if constexpr (WType == GGMLType::Q4_K || WType == GGMLType::Q5_K) {
        constexpr int BB = (WType == GGMLType::Q4_K) ? 144 : 176;
        constexpr int QS = (WType == GGMLType::Q4_K) ? 16 : 48;
        const int32_t sb = kb32 >> 3;
        const int j  = kb32 & 7;
        const int c  = j >> 1;
        const int hi = j & 1;
        const uint8_t * blk = row_ptr + static_cast<size_t>(sb) * BB;
        const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
        const float d    = load_f16_from_u32(dd, 0);
        const float dmin = load_f16_from_u32(dd, 16);
        const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
        const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
        const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);
        float d1, min1, d2, min2;
        unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);
        const float dl = hi ? d2 : d1;
        const float ml = hi ? min2 : min1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = *reinterpret_cast<const uint32_t *>(blk + QS + c * 32 + i * 4) >> (4 * hi);
            uint32_t h = 0;
            if constexpr (WType == GGMLType::Q5_K) {
                h = *reinterpret_cast<const uint32_t *>(blk + 16 + i * 4) >> (2 * c + hi);
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint32_t v = (q >> (8 * b)) & 0x0Fu;
                if constexpr (WType == GGMLType::Q5_K) v |= ((h >> (8 * b)) & 1u) << 4;
                w[i * 4 + b] = sycl::fma(dl, static_cast<float>(v), -ml);
            }
        }
    } else if constexpr (WType == GGMLType::Q6_K) {
        const int32_t sb = kb32 >> 3;
        const int j  = kb32 & 7;
        const int nh = j >> 2;
        const int r  = j & 3;
        const uint8_t * blk = row_ptr + static_cast<size_t>(sb) * 212;
        const float d = f16_at(blk + 208);
        const uint8_t * ql = blk + nh * 64 + (r & 1) * 32;
        const uint8_t * qh = blk + 128 + nh * 32;
        const float sc0 = d * static_cast<float>(static_cast<int8_t>(blk[192 + nh * 8 + 0 + 2 * r]));
        const float sc1 = d * static_cast<float>(static_cast<int8_t>(blk[192 + nh * 8 + 1 + 2 * r]));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t lq = *reinterpret_cast<const uint32_t *>(ql + i * 4) >> (4 * (r >> 1));
            const uint32_t hq = *reinterpret_cast<const uint32_t *>(qh + i * 4) >> (2 * r);
            const float sc = (i < 4) ? sc0 : sc1;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int v = static_cast<int>(((lq >> (8 * b)) & 0x0Fu) | (((hq >> (8 * b)) & 3u) << 4)) - 32;
                w[i * 4 + b] = sc * static_cast<float>(v);
            }
        }
    } else if constexpr (WType == GGMLType::IQ4_XS) {
        static constexpr int8_t KV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const int32_t sb = kb32 >> 3;
        const int ib = kb32 & 7;
        const uint8_t * blk = row_ptr + static_cast<size_t>(sb) * 136;
        const uint32_t hdr0 = *reinterpret_cast<const uint32_t *>(blk);
        const uint32_t hdr1 = *reinterpret_cast<const uint32_t *>(blk + 4);
        const float d = load_f16_from_u32(hdr0, 0);
        const uint32_t sc_h = hdr0 >> 16;
        const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = *reinterpret_cast<const uint32_t *>(blk + 8 + ib * 16 + i * 4);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                w[i * 4 + b]      = dl * static_cast<float>(KV[(q >> (8 * b)) & 0x0Fu]);
                w[16 + i * 4 + b] = dl * static_cast<float>(KV[(q >> (8 * b + 4)) & 0x0Fu]);
            }
        }
    }
}

} // namespace xmx_detail

inline constexpr int XMX_KS   = 64;  // k per SLM step
inline constexpr int XMX_PREFILL_MIN_ROWS = 256;

// Batched (prefill) launches of launch_matmul_q8_1_batch take this path for chunks of at least
// XMX_PREFILL_MIN_ROWS tokens whose grid fills the GPU; short chunks and narrow outputs (few work-groups over a
// long k loop) are faster on the dp4a kernel. A token's result therefore depends slightly on the
// size of its chunk, as the CPU/GPU placement of its experts already does. QWEN4_NO_XMX=1 keeps
// every launch on dp4a.
inline bool xmx_disabled() {
    static const bool off = std::getenv("QWEN4_NO_XMX") != nullptr;
    return off;
}

template <GGMLType WType>
inline bool xmx_matmul_wanted(int32_t n_out, int32_t n_tokens) {
    if constexpr (WType == GGMLType::Q8_0 || WType == GGMLType::Q4_K || WType == GGMLType::Q5_K ||
                  WType == GGMLType::Q6_K || WType == GGMLType::IQ4_XS) {
        if (n_tokens < XMX_PREFILL_MIN_ROWS || xmx_disabled()) return false;
        const int64_t wgs = static_cast<int64_t>((n_out + 63) / 64) * ((n_tokens + 127) / 128);
        return wgs >= 64;
    } else {
        return false;
    }
}

namespace xmx_detail {

// One work-group: NSG_M x NSG_N sub-groups of 8, each a (TM * 8)-token x 16-row tile (TM x 2
// accumulators). The k loop, and therefore every output's sequence of XMX mads, is the same for
// any tiling, so all variants give bit-identical results.
// The activations are q8_1 blocks (x_q8), or, when x_f32 is given, float rows of n_in values.
template <GGMLType WType, int NSG_M, int NSG_N, int TM>
inline void matmul_xmx_impl(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        const float * x_f32,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int SG = 8;
    constexpr int WG = SG * NSG_M * NSG_N;            // work-items
    constexpr int SG_M = TM * 8, SG_N = 16;           // tokens x rows per sub-group
    constexpr int TN = SG_N / 8;
    constexpr int WG_M = NSG_M * SG_M;
    constexpr int WG_N = NSG_N * SG_N;
    constexpr int A_LD = XMX_KS;                      // halves per token row in SLM
    constexpr int B_LD = WG_N * 2;                    // packed B: [k/2][n][2]

    const int32_t nb32 = n_in / 32;
    const size_t n_row_wgs = static_cast<size_t>((n_out + WG_N - 1) / WG_N);
    const size_t n_tok_wgs = static_cast<size_t>((n_tokens + WG_M - 1) / WG_M);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_a(sycl::range<1>(WG_M * A_LD), h);
        sycl::local_accessor<sycl::half, 1> slm_b(sycl::range<1>(XMX_KS * WG_N), h);
        sycl::local_accessor<float, 1> slm_c(sycl::range<1>(NSG_M * NSG_N * 64), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_row_wgs, n_tok_wgs * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int tid   = static_cast<int>(item.get_local_id(1));
                const int sg_id = tid / SG;
                const int lane  = tid % SG;
                const int sg_m  = sg_id / NSG_N;
                const int sg_n  = sg_id % NSG_N;
                const int32_t r_base = static_cast<int32_t>(item.get_group(0)) * WG_N;
                const int32_t t_base = static_cast<int32_t>(item.get_group(1)) * WG_M;

                sycl::half * a_slm = slm_a.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::half * b_slm = slm_b.template get_multi_ptr<sycl::access::decorated::no>().get();

                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 8> acc[TM][TN];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);

                for (int32_t k0 = 0; k0 < nb32; k0 += XMX_KS / 32) {
                    // A: job u is q8_1 block (u & 1) of token row (u >> 1) -> 32 halves.
                    for (int u = tid; u < 2 * WG_M; u += WG) {
                        const int m = u >> 1, s = u & 1;
                        const int32_t tok = sycl::min(t_base + m, n_tokens - 1);
                        if (x_f32) {
                            const float * src = x_f32 + static_cast<size_t>(tok) * n_in + static_cast<size_t>(k0 + s) * 32;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(src + i * 4);
                                sycl::vec<sycl::half, 4> hv;
                                hv[0] = static_cast<sycl::half>(f.x()); hv[1] = static_cast<sycl::half>(f.y());
                                hv[2] = static_cast<sycl::half>(f.z()); hv[3] = static_cast<sycl::half>(f.w());
                                *reinterpret_cast<sycl::vec<sycl::half, 4> *>(a_slm + m * A_LD + s * 32 + i * 4) = hv;
                            }
                            continue;
                        }
                        const BlockQ8_1 & xb = x_q8[static_cast<size_t>(tok) * nb32 + k0 + s];
                        const float d = xb.d;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const uint32_t qv = static_cast<uint32_t>(xb.qs[i]);
                            sycl::vec<sycl::half, 4> hv;
                            #pragma unroll
                            for (int b = 0; b < 4; ++b)
                                hv[b] = static_cast<sycl::half>(d * static_cast<float>(static_cast<int8_t>((qv >> (8 * b)) & 0xFFu)));
                            *reinterpret_cast<sycl::vec<sycl::half, 4> *>(a_slm + m * A_LD + s * 32 + i * 4) = hv;
                        }
                    }
                    // B: job u is the 32-weight sub-block (u & 1) of row (u >> 1), VNNI-packed pairs.
                    for (int u = tid; u < 2 * WG_N; u += WG) {
                        const int row_l = u >> 1, sub = u & 1;
                        const int32_t row = r_base + row_l;
                        const bool valid = row < n_out;
                        const uint8_t * src = w_data + static_cast<size_t>(sycl::min(row, n_out - 1)) * row_bytes;
                        float w[32];
                        decode_sub32<WType>(src, k0 + sub, w);
                        #pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            sycl::vec<sycl::half, 2> hv;
                            hv[0] = static_cast<sycl::half>(valid ? w[2 * p] : 0.0f);
                            hv[1] = static_cast<sycl::half>(valid ? w[2 * p + 1] : 0.0f);
                            *reinterpret_cast<sycl::vec<sycl::half, 2> *>(b_slm + (sub * 16 + p) * B_LD + row_l * 2) = hv;
                        }
                    }
                    sycl::group_barrier(item.get_group());
                    auto a_mp = slm_a.template get_multi_ptr<sycl::access::decorated::no>();
                    auto b_mp = slm_b.template get_multi_ptr<sycl::access::decorated::no>();
                    #pragma unroll
                    for (int kk = 0; kk < XMX_KS / 16; ++kk) {
                        jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b, 16, 8, jm::layout::ext_intel_packed> tb[TN];
                        #pragma unroll
                        for (int j = 0; j < TN; ++j)
                            jm::joint_matrix_load(sg, tb[j], b_mp + (kk * 8) * B_LD + (sg_n * SG_N + j * 8) * 2, B_LD);
                        #pragma unroll
                        for (int i = 0; i < TM; ++i) {
                            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> ta;
                            jm::joint_matrix_load(sg, ta, a_mp + (sg_m * SG_M + i * 8) * A_LD + kk * 16, A_LD);
                            #pragma unroll
                            for (int j = 0; j < TN; ++j) jm::joint_matrix_mad(sg, acc[i][j], ta, tb[j], acc[i][j]);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                auto c_mp = slm_c.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * 64;
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int32_t tok0 = t_base + sg_m * SG_M + i * 8;
                    if (tok0 >= n_tokens) continue;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int32_t row0 = r_base + sg_n * SG_N + j * 8;
                        if (row0 >= n_out) continue;
                        if (tok0 + 8 <= n_tokens && row0 + 8 <= n_out) {
                            auto gp = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                               sycl::access::decorated::no>(
                                y + static_cast<size_t>(tok0) * y_stride + row0);
                            jm::joint_matrix_store(sg, acc[i][j], gp, static_cast<size_t>(y_stride), jm::layout::row_major);
                        } else {
                            jm::joint_matrix_store(sg, acc[i][j], c_mp, 8, jm::layout::row_major);
                            sycl::group_barrier(sg);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int32_t t = tok0 + e;
                                const int32_t r = row0 + lane;
                                if (t < n_tokens && r < n_out) y[static_cast<size_t>(t) * y_stride + r] = c_mp[e * 8 + lane];
                            }
                            sycl::group_barrier(sg);
                        }
                    }
                }
            });
    });
}

} // namespace xmx_detail

template <GGMLType WType>
inline void launch_matmul_q8_1_xmx(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    // 128 tokens x 64 rows per work-group.
    xmx_detail::matmul_xmx_impl<WType, 4, 4, 4>(q, w_data, row_bytes, n_in, n_out, x_q8, nullptr, y, y_stride, n_tokens);
}

// The same product for float activations (rows of n_in values, rounded to fp16 on the way into
// the matrix engines instead of quantized to q8_1); any row count.
template <GGMLType WType>
inline void launch_matmul_f32_xmx(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        float * y,
        int32_t y_stride,
        int32_t n_rows) {
    const size_t row_bytes = gpu_dense_row_bytes(WType, n_in);
    if (n_rows >= 128) {
        xmx_detail::matmul_xmx_impl<WType, 4, 4, 4>(q, w_data, row_bytes, n_in, n_out, nullptr, x, y, y_stride, n_rows);
    } else {
        xmx_detail::matmul_xmx_impl<WType, 1, 4, 4>(q, w_data, row_bytes, n_in, n_out, nullptr, x, y, y_stride, n_rows);
    }
}

} // namespace qwen4::gpu
