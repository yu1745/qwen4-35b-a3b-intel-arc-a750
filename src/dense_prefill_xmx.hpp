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
inline void decode_sub32(const uint8_t * row_ptr, int32_t kb32, sycl::half (&w)[32]) {
    if constexpr (WType == GGMLType::Q8_0) {
        const uint8_t * blk = row_ptr + static_cast<size_t>(kb32) * 36;
        const float d = f16_at(blk);
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            const uint32_t q = *reinterpret_cast<const uint32_t *>(blk + 4 + i * 4);
            #pragma unroll
            for (int b = 0; b < 4; ++b) w[i * 4 + b] = static_cast<sycl::half>(d * static_cast<float>(static_cast<int8_t>((q >> (8 * b)) & 0xFFu)));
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
                w[i * 4 + b] = static_cast<sycl::half>(sycl::fma(dl, static_cast<float>(v), -ml));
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
                w[i * 4 + b]      = static_cast<sycl::half>(dl * static_cast<float>(KV[(q >> (8 * b)) & 0x0Fu]));
                w[16 + i * 4 + b] = static_cast<sycl::half>(dl * static_cast<float>(KV[(q >> (8 * b + 4)) & 0x0Fu]));
            }
        }
    } else if constexpr (WType == GGMLType::BF16) {
        const uint16_t * bw = reinterpret_cast<const uint16_t *>(row_ptr) + static_cast<size_t>(kb32) * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            w[i] = static_cast<sycl::half>(sycl::bit_cast<float>(static_cast<uint32_t>(bw[i]) << 16));
        }
    } else if constexpr (WType == GGMLType::F32) {
        const float * fw = reinterpret_cast<const float *>(row_ptr) + static_cast<size_t>(kb32) * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            w[i] = static_cast<sycl::half>(fw[i]);
        }
    }
}

} // namespace xmx_detail

inline constexpr int XMX_KS   = 64;  // k per SLM step

// Batched (prefill) launches of launch_matmul_q8_1_batch take this path for chunks of at least
// 128 tokens whose grid fills the GPU; short chunks and narrow outputs (few work-groups over a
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
        if (n_tokens < 128 || xmx_disabled()) return false;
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
template <GGMLType WType, int NSG_M, int NSG_N, int TM, typename OutT = float>
inline void matmul_xmx_impl(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        const float * x_f32,
        OutT * y,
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

                #pragma unroll 1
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
                        sycl::half w[32];
                        decode_sub32<WType>(src, k0 + sub, w);
                        const sycl::half zero_h = static_cast<sycl::half>(0.0f);
                        #pragma unroll
                        for (int p = 0; p < 16; ++p) {
                            sycl::vec<sycl::half, 2> hv;
                            hv[0] = valid ? w[2 * p] : zero_h;
                            hv[1] = valid ? w[2 * p + 1] : zero_h;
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
                        if constexpr (std::is_same_v<OutT, float>) {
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
                        } else {
                            jm::joint_matrix_store(sg, acc[i][j], c_mp, 8, jm::layout::row_major);
                            sycl::group_barrier(sg);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const int32_t t = tok0 + e;
                                const int32_t r = row0 + lane;
                                if (t < n_tokens && r < n_out) y[static_cast<size_t>(t) * y_stride + r] = static_cast<OutT>(c_mp[e * 8 + lane]);
                            }
                            sycl::group_barrier(sg);
                        }
                    }
                }
            });
    });
}


// INT8 XMX (8x8x32 DPAS, 234 TOPS on Arc A750) dense prefill matmul for Q8_0, Q5_K, Q4_K.
// 128 tokens x 64 rows per work-group (4x4 sub-groups of 8, TM=4, TN=2).
// Keeps weights and BlockQ8_1 activations in native int8x4 VNNI-4 format with zero fp16 conversion.
template <GGMLType WType, bool IS_SOA = false>
inline void matmul_xmx_i8_impl(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int BM = 128;                        // 4 * 4 * 8 tokens per WG
    constexpr int BN = 64;                         // 4 * 2 * 8 rows per WG
    constexpr int TM = 4;                          // 32 tokens per sub-group
    constexpr int WG = 128;                        // 16 sub-groups of 8
    constexpr bool HAS_MIN = (WType == GGMLType::Q4_K || WType == GGMLType::Q5_K);
    const int32_t nb32 = n_in / 32;
    const size_t n_t = static_cast<size_t>((n_tokens + BM - 1) / BM);
    const size_t n_r = static_cast<size_t>((n_out + BN - 1) / BN);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int8_t, 1> slm_a(sycl::range<1>(2 * BM * 32), h);
        sycl::local_accessor<float, 1>  slm_xd(sycl::range<1>(2 * BM), h);
        sycl::local_accessor<float, 1>  slm_xs(sycl::range<1>(HAS_MIN ? 2 * BM : 1), h);
        sycl::local_accessor<int8_t, 1> slm_b(sycl::range<1>(2 * 8 * BN * 4), h);
        sycl::local_accessor<float, 1>  slm_dl(sycl::range<1>(2 * BN), h);
        sycl::local_accessor<float, 1>  slm_ml(sycl::range<1>(HAS_MIN ? 2 * BN : 1), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_t, n_r * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(8)]] {
                const int32_t t_base = static_cast<int32_t>(item.get_group(0)) * BM;
                const int32_t r_base = static_cast<int32_t>(item.get_group(1)) * BN;
                const int lid = static_cast<int>(item.get_local_id(1));
                auto sg = item.get_sub_group();
                const int sg_id = lid >> 3;
                const int lane  = lid & 7;
                const int sg_m  = sg_id >> 2;      // 0..3 (32 tokens each)
                const int sg_n  = sg_id & 3;       // 0..3 (16 rows each)

                auto a_mp = slm_a.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_mp = slm_b.template get_multi_ptr<sycl::access::decorated::no>();
                int32_t * a_i32 = reinterpret_cast<int32_t *>(a_mp.get());
                int32_t * b_i32 = reinterpret_cast<int32_t *>(b_mp.get());
                float * xd_ptr  = slm_xd.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * xs_ptr  = slm_xs.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * dl_ptr  = slm_dl.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * ml_ptr  = slm_ml.template get_multi_ptr<sycl::access::decorated::no>().get();

                float acc0[TM][8] = {}, acc1[TM][8] = {};

                const int b_row_l = lid >> 1;      // 0..63
                const int b_sub   = lid & 1;       // 0..1
                const int32_t row = r_base + b_row_l;
                const bool row_valid = (row < n_out);
                const uint8_t * row_ptr = row_valid ? (w_data + static_cast<size_t>(row) * row_bytes) : nullptr;

                // 128 threads load 2*128 = 256 Q8_1 blocks (2 blocks per thread)
                const int a_t_lo = lid;            // 0..127

                #pragma unroll 1
                for (int32_t k0 = 0; k0 < nb32; k0 += 2) {
                    // 1. Load 2 sub-blocks x 128 tokens of BlockQ8_1 directly to SLM
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int32_t tok = t_base + a_t_lo;
                        const int32_t kb = k0 + sub;
                        if (tok < n_tokens && kb < nb32) {
                            const BlockQ8_1 * xb = x_q8 + static_cast<size_t>(tok) * nb32 + kb;
                            const sycl::int4 v0 = *reinterpret_cast<const sycl::int4 *>(xb->qs);
                            const sycl::int4 v1 = *reinterpret_cast<const sycl::int4 *>(xb->qs + 4);
                            *reinterpret_cast<sycl::int4 *>(a_i32 + (sub * BM + a_t_lo) * 8)     = v0;
                            *reinterpret_cast<sycl::int4 *>(a_i32 + (sub * BM + a_t_lo) * 8 + 4) = v1;
                            xd_ptr[sub * BM + a_t_lo] = xb->d;
                            if constexpr (HAS_MIN) xs_ptr[sub * BM + a_t_lo] = xb->s;
                        } else {
                            *reinterpret_cast<sycl::int4 *>(a_i32 + (sub * BM + a_t_lo) * 8)     = sycl::int4(0);
                            *reinterpret_cast<sycl::int4 *>(a_i32 + (sub * BM + a_t_lo) * 8 + 4) = sycl::int4(0);
                            xd_ptr[sub * BM + a_t_lo] = 0.0f;
                            if constexpr (HAS_MIN) xs_ptr[sub * BM + a_t_lo] = 0.0f;
                        }
                    }

                    // 2. Decode 64 rows x 2 sub-blocks directly to VNNI-4 int8x4 SLM
                    {
                        const int32_t kb32 = k0 + b_sub;
                        int32_t * bdst = b_i32 + b_sub * (8 * BN) + b_row_l;
                        if (row_valid && kb32 < nb32) {
                            if constexpr (WType == GGMLType::Q8_0) {
                                if constexpr (IS_SOA) {
                                    const size_t d_off = (static_cast<size_t>(n_out) * static_cast<size_t>(n_in) + 63u) & ~size_t(63u);
                                    const uint8_t * qs_ptr = w_data + static_cast<size_t>(row) * static_cast<size_t>(n_in) + static_cast<size_t>(kb32) * 32;
                                    const sycl::half * d_row = reinterpret_cast<const sycl::half *>(w_data + d_off) + static_cast<size_t>(row) * nb32;
                                    dl_ptr[b_sub * BN + b_row_l] = static_cast<float>(d_row[kb32]);
                                    const sycl::int4 v0 = *reinterpret_cast<const sycl::int4 *>(qs_ptr);
                                    const sycl::int4 v1 = *reinterpret_cast<const sycl::int4 *>(qs_ptr + 16);
                                    bdst[0 * BN] = v0.x(); bdst[1 * BN] = v0.y(); bdst[2 * BN] = v0.z(); bdst[3 * BN] = v0.w();
                                    bdst[4 * BN] = v1.x(); bdst[5 * BN] = v1.y(); bdst[6 * BN] = v1.z(); bdst[7 * BN] = v1.w();
                                } else {
                                    const uint8_t * blk = row_ptr + static_cast<size_t>(kb32) * 36;
                                    dl_ptr[b_sub * BN + b_row_l] = f16_at(blk);
                                    #pragma unroll
                                    for (int p = 0; p < 8; ++p) {
                                        bdst[p * BN] = *reinterpret_cast<const int32_t *>(blk + 4 + p * 4);
                                    }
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
                                dl_ptr[b_sub * BN + b_row_l] = hi ? d2 : d1;
                                ml_ptr[b_sub * BN + b_row_l] = hi ? min2 : min1;
                                const int qshift = 4 * hi;
                                const int hshift = 2 * c + hi;
                                #pragma unroll
                                for (int p = 0; p < 8; ++p) {
                                    uint32_t qv = (*reinterpret_cast<const uint32_t *>(blk + QS + c * 32 + p * 4) >> qshift) & 0x0F0F0F0Fu;
                                    if constexpr (WType == GGMLType::Q5_K) {
                                        const uint32_t hv = (*reinterpret_cast<const uint32_t *>(blk + 16 + p * 4) >> hshift) & 0x01010101u;
                                        qv |= (hv << 4);
                                    }
                                    bdst[p * BN] = static_cast<int32_t>(qv);
                                }
                            }
                        } else {
                            dl_ptr[b_sub * BN + b_row_l] = 0.0f;
                            if constexpr (HAS_MIN) ml_ptr[b_sub * BN + b_row_l] = 0.0f;
                            #pragma unroll
                            for (int p = 0; p < 8; ++p) bdst[p * BN] = 0;
                        }
                    }

                    sycl::group_barrier(item.get_group());

                    // 3. INT8 XMX 8x8x32 DPAS + in-register per-block scaling
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        jm::joint_matrix<sycl::sub_group, int8_t, jm::use::b, 32, 8, jm::layout::ext_intel_packed> tb0, tb1;
                        jm::joint_matrix_load(sg, tb0, b_mp + sub * (8 * BN * 4) + (sg_n * 16) * 4, BN * 4);
                        jm::joint_matrix_load(sg, tb1, b_mp + sub * (8 * BN * 4) + (sg_n * 16 + 8) * 4, BN * 4);
                        const float dl0 = dl_ptr[sub * BN + sg_n * 16 + lane];
                        const float dl1 = dl_ptr[sub * BN + sg_n * 16 + 8 + lane];
                        float ml0 = 0.0f, ml1 = 0.0f;
                        if constexpr (HAS_MIN) {
                            ml0 = ml_ptr[sub * BN + sg_n * 16 + lane];
                            ml1 = ml_ptr[sub * BN + sg_n * 16 + 8 + lane];
                        }
                        #pragma unroll
                        for (int mi = 0; mi < TM; ++mi) {
                            const int t_off = (sg_m * TM + mi) * 8;
                            jm::joint_matrix<sycl::sub_group, int8_t, jm::use::a, 8, 32, jm::layout::row_major> ta;
                            jm::joint_matrix<sycl::sub_group, int32_t, jm::use::accumulator, 8, 8> tc0, tc1;
                            jm::joint_matrix_fill(sg, tc0, 0);
                            jm::joint_matrix_fill(sg, tc1, 0);
                            jm::joint_matrix_load(sg, ta, a_mp + (sub * BM + t_off) * 32, 32);
                            jm::joint_matrix_mad(sg, tc0, ta, tb0, tc0);
                            jm::joint_matrix_mad(sg, tc1, ta, tb1, tc1);
                            auto d0 = sycl::ext::oneapi::detail::get_wi_data(sg, tc0);
                            auto d1 = sycl::ext::oneapi::detail::get_wi_data(sg, tc1);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                const float xd = xd_ptr[sub * BM + t_off + e];
                                if constexpr (HAS_MIN) {
                                    const float xs = xs_ptr[sub * BM + t_off + e];
                                    acc0[mi][e] = sycl::fma(dl0 * xd, static_cast<float>(d0[e]), sycl::fma(-ml0, xs, acc0[mi][e]));
                                    acc1[mi][e] = sycl::fma(dl1 * xd, static_cast<float>(d1[e]), sycl::fma(-ml1, xs, acc1[mi][e]));
                                } else {
                                    acc0[mi][e] = sycl::fma(dl0 * xd, static_cast<float>(d0[e]), acc0[mi][e]);
                                    acc1[mi][e] = sycl::fma(dl1 * xd, static_cast<float>(d1[e]), acc1[mi][e]);
                                }
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                // Direct register -> global store (zero slm_c)
                const int32_t row0 = r_base + sg_n * 16 + lane;
                const int32_t row1 = row0 + 8;
                #pragma unroll
                for (int mi = 0; mi < TM; ++mi) {
                    const int32_t tok_off = t_base + (sg_m * TM + mi) * 8;
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int32_t tok = tok_off + e;
                        if (tok < n_tokens) {
                            if (row0 < n_out) y[static_cast<size_t>(tok) * y_stride + row0] = acc0[mi][e];
                            if (row1 < n_out) y[static_cast<size_t>(tok) * y_stride + row1] = acc1[mi][e];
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
    // 128 tokens x 64 rows per work-group. Use INT8 XMX for Q8_0/Q5_K/Q4_K unless disabled.
    static const bool i8_off = std::getenv("QWEN4_NO_DENSE_I8_XMX") != nullptr;
    if constexpr (WType == GGMLType::Q8_0 || WType == GGMLType::Q5_K || WType == GGMLType::Q4_K) {
        if (!i8_off) {
            xmx_detail::matmul_xmx_i8_impl<WType>(q, w_data, row_bytes, n_in, n_out, x_q8, y, y_stride, n_tokens);
            return;
        }
    }
    xmx_detail::matmul_xmx_impl<WType, 4, 4, 4>(q, w_data, row_bytes, n_in, n_out, x_q8, nullptr, y, y_stride, n_tokens);
}

inline void launch_matmul_q8_soa_xmx(
        sycl::queue & q,
        const uint8_t * w_soa,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    xmx_detail::matmul_xmx_i8_impl<GGMLType::Q8_0, true>(q, w_soa, 0, n_in, n_out, x_q8, y, y_stride, n_tokens);
}

template <GGMLType WType>
inline void launch_matmul_q8_1_xmx_f16(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        sycl::half * y,
        int32_t y_stride,
        int32_t n_tokens) {
    xmx_detail::matmul_xmx_impl<WType, 4, 4, 4, sycl::half>(q, w_data, row_bytes, n_in, n_out, x_q8, nullptr, y, y_stride, n_tokens);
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



// FP16 XMX (8x16x8 DPAS) accelerated QSA Lightning Indexer scoring for prefill.
// Computes scores_out[t, b] = sum_{h=0..3} max(0, dot(idx_q[t, h], pooled_k[b])) / sqrt(128).
// Loads pooled_k (already FP16) ONCE per 32x64 tile across all 4 heads (32x less K reads, 64x less Q reads).
// Total SLM = 16 KB (K) + 8 KB (Q) + 2 KB (C) = 26 KB -> 2 WGs/Xe-core on DG2, zero spills.
inline void launch_qsa_indexer_score_xmx(
        sycl::queue & q,
        const float * idx_q_chunk,
        const uint16_t * pooled_k,
        float * scores_out,
        int32_t n_tok_chunk,
        int32_t max_nv) {
    if (n_tok_chunk <= 0 || max_nv <= 0) return;
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int SG    = 8;
    constexpr int NSG_M = 2;
    constexpr int NSG_N = 4;
    constexpr int TM    = 2;                  // 16 tokens per sub-group
    constexpr int TN    = 2;                  // 16 blocks per sub-group
    constexpr int WG    = SG * NSG_M * NSG_N; // 64 work-items
    constexpr int SG_M  = TM * 8;             // 16
    constexpr int SG_N  = TN * 8;             // 16
    constexpr int WG_M  = NSG_M * SG_M;       // 32 tokens/WG
    constexpr int WG_N  = NSG_N * SG_N;       // 64 blocks/WG
    constexpr int A_LD  = IDX_DIM;            // 128 halves
    constexpr int B_LD  = WG_N * 2;           // 128 halves (VNNI-2 packed [k/2][n][2])
    const float idx_scale = 1.0f / sycl::sqrt(static_cast<float>(IDX_DIM));

    const size_t n_b_wgs = static_cast<size_t>((max_nv + WG_N - 1) / WG_N);
    const size_t n_t_wgs = static_cast<size_t>((n_tok_chunk + WG_M - 1) / WG_M);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_k(sycl::range<1>(IDX_DIM * WG_N), h);   // 16 KB
        sycl::local_accessor<sycl::half, 1> slm_q(sycl::range<1>(WG_M * IDX_DIM), h);   // 8 KB
        sycl::local_accessor<float, 1>      slm_c(sycl::range<1>(NSG_M * NSG_N * 64), h); // 2 KB

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_b_wgs, n_t_wgs * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int tid   = static_cast<int>(item.get_local_id(1));
                const int sg_id = tid / SG;
                const int lane  = tid % SG;
                const int sg_m  = sg_id / NSG_N;
                const int sg_n  = sg_id % NSG_N;
                const int32_t b_base = static_cast<int32_t>(item.get_group(0)) * WG_N;
                const int32_t t_base = static_cast<int32_t>(item.get_group(1)) * WG_M;

                sycl::half * k_slm = slm_k.template get_multi_ptr<sycl::access::decorated::no>().get();
                sycl::half * q_slm = slm_q.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto a_mp = slm_q.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_mp = slm_k.template get_multi_ptr<sycl::access::decorated::no>();
                auto c_mp = slm_c.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * 64;

                // 1. Load pooled_k (64 blocks x 128 FP16) ONCE into VNNI-2 slm_k
                {
                    const int b_l = tid; // 0..63
                    const int32_t b = sycl::min(b_base + b_l, max_nv - 1);
                    const sycl::half * pk = reinterpret_cast<const sycl::half *>(pooled_k + static_cast<size_t>(b) * IDX_DIM);
                    #pragma unroll 1
                    for (int p = 0; p < IDX_DIM / 2; p += 4) {
                        const sycl::vec<sycl::half, 8> v = *reinterpret_cast<const sycl::vec<sycl::half, 8> *>(pk + p * 2);
                        *reinterpret_cast<sycl::vec<sycl::half, 2> *>(k_slm + (p + 0) * B_LD + b_l * 2) = sycl::vec<sycl::half, 2>(v[0], v[1]);
                        *reinterpret_cast<sycl::vec<sycl::half, 2> *>(k_slm + (p + 1) * B_LD + b_l * 2) = sycl::vec<sycl::half, 2>(v[2], v[3]);
                        *reinterpret_cast<sycl::vec<sycl::half, 2> *>(k_slm + (p + 2) * B_LD + b_l * 2) = sycl::vec<sycl::half, 2>(v[4], v[5]);
                        *reinterpret_cast<sycl::vec<sycl::half, 2> *>(k_slm + (p + 3) * B_LD + b_l * 2) = sycl::vec<sycl::half, 2>(v[6], v[7]);
                    }
                }

                float score[TM][TN][8] = {};
                const int q_m   = tid >> 1; // 0..31
                const int q_hlf = tid & 1;  // 0..1 (64 floats each)
                const int32_t q_tok = sycl::min(t_base + q_m, n_tok_chunk - 1);

                #pragma unroll 1
                for (int hd = 0; hd < IDX_HEADS; ++hd) {
                    // 2. Load idx_q[t, hd, 0..127] -> slm_q as FP16
                    const float * qsrc = idx_q_chunk + (static_cast<size_t>(q_tok) * IDX_HEADS + hd) * IDX_DIM + q_hlf * 64;
                    sycl::half * qdst  = q_slm + q_m * A_LD + q_hlf * 64;
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const sycl::float4 f = *reinterpret_cast<const sycl::float4 *>(qsrc + i * 4);
                        sycl::vec<sycl::half, 4> hv;
                        hv[0] = static_cast<sycl::half>(f.x());
                        hv[1] = static_cast<sycl::half>(f.y());
                        hv[2] = static_cast<sycl::half>(f.z());
                        hv[3] = static_cast<sycl::half>(f.w());
                        *reinterpret_cast<sycl::vec<sycl::half, 4> *>(qdst + i * 4) = hv;
                    }
                    sycl::group_barrier(item.get_group());

                    jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 8> acc[TM][TN];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) jm::joint_matrix_fill(sg, acc[i][j], 0.0f);

                    #pragma unroll 1
                    for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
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

                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            jm::joint_matrix_store(sg, acc[i][j], c_mp, 8, jm::layout::row_major);
                            sycl::group_barrier(sg);
                            #pragma unroll
                            for (int e = 0; e < 8; ++e) {
                                score[i][j][e] += sycl::fmax(c_mp[e * 8 + lane], 0.0f);
                            }
                            sycl::group_barrier(sg);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    const int32_t tok0 = t_base + sg_m * SG_M + i * 8;
                    if (tok0 >= n_tok_chunk) continue;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int32_t b = b_base + sg_n * SG_N + j * 8 + lane;
                        if (b >= max_nv) continue;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int32_t t = tok0 + e;
                            if (t < n_tok_chunk) {
                                scores_out[static_cast<size_t>(t) * max_nv + b] = score[i][j][e] * idx_scale;
                            }
                        }
                    }
                }
            });
    });
}

} // namespace qwen4::gpu
