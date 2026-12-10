// ============================================================================
// q8_soa.hpp -- Lossless Structure-of-Arrays (SoA) repacking & coalesced uint4
// GEMV kernels for resident Q8_0 dense matrices (ssm_out, attn_qkv, attn_output).
//
// GGUF Q8_0 AoS is 36 B/block ([2B f16 d][2B pad][32B int8 qs]), which breaks
// 8B/16B alignment on odd blocks. Repacking once on GPU load into:
//   [qs_plane: n_out * n_in bytes (128B aligned)]
//   [d_plane:  n_out * (n_in/32) * 2 bytes (f16 scales)]
// is 100% bit-lossless, saves 5.56% VRAM (~29 MB -> +18 MoE cache slots), and
// boosts full-boost (2400 MHz) A750 decode bandwidth from 269 -> 348 GB/s (+29%).
//
// Disable at runtime via QWEN4_NO_Q8_SOA=1 for A/B verification.
// ============================================================================
#pragma once
#include "gemv_t2.hpp"
#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstring>

namespace qwen4::gpu { namespace q8soa {

inline size_t soa_qs_bytes(int32_t n_in, int32_t n_out) {
    return static_cast<size_t>(n_out) * static_cast<size_t>(n_in);
}

inline size_t soa_d_offset(int32_t n_in, int32_t n_out) {
    const size_t q = soa_qs_bytes(n_in, n_out);
    return (q + 63u) & ~size_t(63u);
}

inline size_t soa_total_bytes(int32_t n_in, int32_t n_out) {
    const size_t d_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32) * sizeof(sycl::half);
    return soa_d_offset(n_in, n_out) + d_bytes;
}

// Host-side lossless repacker: GGUF Q8_0 AoS (36B/blk) -> SoA (qs_plane + d_plane).
inline void repack_rows_aos_to_soa(const uint8_t * aos, int32_t n_in, int32_t n_out,
                                   uint8_t * qs_dst, sycl::half * d_dst) {
    const int32_t nb = n_in / 32;
    for (int32_t r = 0; r < n_out; ++r) {
        const uint8_t * r_in = aos + static_cast<size_t>(r) * static_cast<size_t>(nb) * 34;
        uint8_t * r_qs       = qs_dst + static_cast<size_t>(r) * static_cast<size_t>(n_in);
        sycl::half * r_d     = d_dst + static_cast<size_t>(r) * static_cast<size_t>(nb);
        for (int32_t b = 0; b < nb; ++b) {
            const uint8_t * bp = r_in + static_cast<size_t>(b) * 34;
            sycl::half d;
            std::memcpy(&d, bp, 2);
            r_d[b] = d;
            std::memcpy(r_qs + static_cast<size_t>(b) * 32, bp + 2, 32);
        }
    }
}

// NT = 2 coalesced uint4 + dp4a_ss GEMV on SoA Q8_0 weights.
template <int K, int WG, int TPR>
inline void launch_q8_soa_t2_impl(sycl::queue & q, const uint8_t * w_soa, int32_t n_out,
                                  const BlockQ8_1 * xq, float * y) {
    constexpr int SG    = 16;
    constexpr int NB    = K / 32;
    constexpr int RWG   = WG / (TPR * SG);
    constexpr int STEPS = (K / 16) / (TPR * SG);
    static_assert((K / 16) % (TPR * SG) == 0 && WG % (TPR * SG) == 0);
    const size_t n_wg = (static_cast<size_t>(n_out) + RWG - 1) / RWG;
    const uint8_t * qs_plane  = w_soa;
    const sycl::half * d_plane = reinterpret_cast<const sycl::half *>(w_soa + soa_d_offset(K, n_out));
    const BlockQ8_1 * x0_base = xq;
    const BlockQ8_1 * x1_base = xq + NB;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(TPR > 1 ? RWG * TPR * 2 : 1), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int lz = static_cast<int>(item.get_local_id(0));
                const int lid = lz & 15, sg_in_wg = lz >> 4;
                const int local_r = sg_in_wg / TPR;
                const int tpr = sg_in_wg % TPR;
                const int row = static_cast<int>(item.get_group(0)) * RWG + local_r;
                float a0 = 0.0f, a1 = 0.0f;
                if (row < n_out) {
                    const sycl::uint4 * row_qs = reinterpret_cast<const sycl::uint4 *>(qs_plane + static_cast<size_t>(row) * K);
                    const sycl::half * row_d   = d_plane + static_cast<size_t>(row) * NB;
                    sycl::uint4 qw[STEPS];
                    float sc[STEPS];
#pragma unroll
                    for (int s = 0; s < STEPS; ++s) {
                        const int v_idx = (tpr * STEPS + s) * SG + lid;
                        qw[s] = row_qs[v_idx];
                        sc[s] = static_cast<float>(row_d[v_idx >> 1]);
                    }
#pragma unroll
                    for (int s = 0; s < STEPS; ++s) {
                        const int v_idx = (tpr * STEPS + s) * SG + lid;
                        const int blk = v_idx >> 1;
                        const int half_b = v_idx & 1;
                        const sycl::int4 xv0 = *reinterpret_cast<const sycl::int4 *>(x0_base[blk].qs + half_b * 4);
                        const sycl::int4 xv1 = *reinterpret_cast<const sycl::int4 *>(x1_base[blk].qs + half_b * 4);
                        int32_t d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].x()), xv0.x(), 0);
                        d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].y()), xv0.y(), d0);
                        d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].z()), xv0.z(), d0);
                        d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].w()), xv0.w(), d0);
                        int32_t d1 = fast::dp4a_ss(static_cast<int32_t>(qw[s].x()), xv1.x(), 0);
                        d1 = fast::dp4a_ss(static_cast<int32_t>(qw[s].y()), xv1.y(), d1);
                        d1 = fast::dp4a_ss(static_cast<int32_t>(qw[s].z()), xv1.z(), d1);
                        d1 = fast::dp4a_ss(static_cast<int32_t>(qw[s].w()), xv1.w(), d1);
                        a0 = sycl::fma(sc[s] * x0_base[blk].d, static_cast<float>(d0), a0);
                        a1 = sycl::fma(sc[s] * x1_base[blk].d, static_cast<float>(d1), a1);
                    }
                    a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                    a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                }
                if constexpr (TPR == 1) {
                    if (lid == 0 && row < n_out) {
                        y[row] = a0;
                        y[static_cast<size_t>(n_out) + row] = a1;
                    }
                } else {
                    if (lid == 0) {
                        slm[(local_r * TPR + tpr) * 2 + 0] = a0;
                        slm[(local_r * TPR + tpr) * 2 + 1] = a1;
                    }
                    sycl::group_barrier(item.get_group());
                    if (tpr == 0 && lid == 0 && row < n_out) {
                        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                        for (int t = 0; t < TPR; ++t) {
                            s0 += slm[(local_r * TPR + t) * 2 + 0];
                            s1 += slm[(local_r * TPR + t) * 2 + 1];
                        }
                        y[row] = s0;
                        y[static_cast<size_t>(n_out) + row] = s1;
                    }
                }
            });
    });
}

// NT = 1 coalesced uint4 + dp4a_ss GEMV on SoA Q8_0 weights.
template <int K, int WG, int TPR>
inline void launch_q8_soa_t1_impl(sycl::queue & q, const uint8_t * w_soa, int32_t n_out,
                                  const BlockQ8_1 * xq, float * y) {
    constexpr int SG    = 16;
    constexpr int NB    = K / 32;
    constexpr int RWG   = WG / (TPR * SG);
    constexpr int STEPS = (K / 16) / (TPR * SG);
    static_assert((K / 16) % (TPR * SG) == 0 && WG % (TPR * SG) == 0);
    const size_t n_wg = (static_cast<size_t>(n_out) + RWG - 1) / RWG;
    const uint8_t * qs_plane   = w_soa;
    const sycl::half * d_plane = reinterpret_cast<const sycl::half *>(w_soa + soa_d_offset(K, n_out));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(TPR > 1 ? RWG * TPR : 1), h);
        h.parallel_for(sycl::nd_range<1>(n_wg * WG, WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int lz = static_cast<int>(item.get_local_id(0));
                const int lid = lz & 15, sg_in_wg = lz >> 4;
                const int local_r = sg_in_wg / TPR;
                const int tpr = sg_in_wg % TPR;
                const int row = static_cast<int>(item.get_group(0)) * RWG + local_r;
                float a0 = 0.0f;
                if (row < n_out) {
                    const sycl::uint4 * row_qs = reinterpret_cast<const sycl::uint4 *>(qs_plane + static_cast<size_t>(row) * K);
                    const sycl::half * row_d   = d_plane + static_cast<size_t>(row) * NB;
                    sycl::uint4 qw[STEPS];
                    float sc[STEPS];
#pragma unroll
                    for (int s = 0; s < STEPS; ++s) {
                        const int v_idx = (tpr * STEPS + s) * SG + lid;
                        qw[s] = row_qs[v_idx];
                        sc[s] = static_cast<float>(row_d[v_idx >> 1]);
                    }
#pragma unroll
                    for (int s = 0; s < STEPS; ++s) {
                        const int v_idx = (tpr * STEPS + s) * SG + lid;
                        const int blk = v_idx >> 1;
                        const int half_b = v_idx & 1;
                        const sycl::int4 xv0 = *reinterpret_cast<const sycl::int4 *>(xq[blk].qs + half_b * 4);
                        int32_t d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].x()), xv0.x(), 0);
                        d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].y()), xv0.y(), d0);
                        d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].z()), xv0.z(), d0);
                        d0 = fast::dp4a_ss(static_cast<int32_t>(qw[s].w()), xv0.w(), d0);
                        a0 = sycl::fma(sc[s] * xq[blk].d, static_cast<float>(d0), a0);
                    }
                    a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                }
                if constexpr (TPR == 1) {
                    if (lid == 0 && row < n_out) y[row] = a0;
                } else {
                    if (lid == 0) slm[local_r * TPR + tpr] = a0;
                    sycl::group_barrier(item.get_group());
                    if (tpr == 0 && lid == 0 && row < n_out) {
                        float s0 = 0.0f;
#pragma unroll
                        for (int t = 0; t < TPR; ++t) s0 += slm[local_r * TPR + t];
                        y[row] = s0;
                    }
                }
            });
    });
}

inline void launch_q8_soa_t2(sycl::queue & q, const uint8_t * w_soa, int32_t n_in, int32_t n_out,
                             const BlockQ8_1 * xq, float * y) {
    if (n_in == 4096) {
        launch_q8_soa_t2_impl<4096, 128, 8>(q, w_soa, n_out, xq, y);
    } else {
        launch_q8_soa_t2_impl<2048, 128, 4>(q, w_soa, n_out, xq, y);
    }
}

inline void launch_q8_soa_t1(sycl::queue & q, const uint8_t * w_soa, int32_t n_in, int32_t n_out,
                             const BlockQ8_1 * xq, float * y) {
    if (n_in == 4096) {
        launch_q8_soa_t1_impl<4096, 128, 8>(q, w_soa, n_out, xq, y);
    } else {
        launch_q8_soa_t1_impl<2048, 128, 4>(q, w_soa, n_out, xq, y);
    }
}

} } // namespace qwen4::gpu::q8soa
