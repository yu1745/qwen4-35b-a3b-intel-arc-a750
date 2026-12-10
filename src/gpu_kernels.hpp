#pragma once

#include "gguf_loader.hpp"
#include "gpu_bridge.hpp"
#include "qwen4_config.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>

#include <cstdint>
#include <cstring>
#include <cmath>

namespace qwen4::gpu {

inline constexpr int SG_SIZE = 16;
inline constexpr int WG_SIZE = 128;
inline constexpr int SGS_PER_WG = WG_SIZE / SG_SIZE; // 8

struct HitExpertBatch {
    const uint8_t * gate_ptrs[N_EXPERTS_USED]{};
    const uint8_t * up_ptrs[N_EXPERTS_USED]{};
    const uint8_t * down_ptrs[N_EXPERTS_USED]{};
    float weights[N_EXPERTS_USED]{};
    int32_t count = 0;
};

struct PrefillBucketTile {
    const uint8_t * exp_ptr = nullptr;
    int32_t offset = 0;
    int32_t count  = 0;
};

inline constexpr int MOE_PREFILL_TM = 4;

struct BlockQ8_1 {
    float   d;     // max(|x|) / 127.0f
    float   s;     // d * sum(qs[0..31])
    int32_t qs[8]; // 32 packed int8_t (-127..127)
};
static_assert(sizeof(BlockQ8_1) == 40, "BlockQ8_1 must be 40 bytes");

struct DeviceHitPlan {
    const uint8_t * gate_ptrs[N_EXPERTS_USED];
    const uint8_t * up_ptrs[N_EXPERTS_USED];
    const uint8_t * down_ptrs[N_EXPERTS_USED];
    float           weights[N_EXPERTS_USED];
    int32_t         hit_count;
    int32_t         miss_count;
    int32_t         miss_ids[N_EXPERTS_USED];
    float           miss_weights[N_EXPERTS_USED];
};

struct SlotPtrUpdates {
    int32_t   count = 0;
    int32_t   flat_idx[16]{};
    uint8_t * ptrs[16]{};
};

inline constexpr size_t CTRL_PKG_HDR_BYTES = 144; // 16-byte aligned before float hc_mixed[2048]
// Layout of d_moe_ctrl_pkg (CTRL_PKG_HDR_BYTES + D_MODEL * 4 = 8336 B):
//   [0..31]    : int32_t all_idx[8]
//   [32..63]   : float   all_w[8]
//   [64..67]   : int32_t hit_count
//   [68..71]   : int32_t miss_count
//   [72..103]  : int32_t miss_ids[8]
//   [104..135] : float   miss_weights[8]
//   [136..143] : padding (8 B)
//   [144..8335]: float   hc_mixed[2048]

// ============================================================================
// Device-aligned Pool 1 packing helpers (Q8_0: 34->36 B, Q6_K: 210->212 B)
// ============================================================================

inline size_t gpu_dense_row_bytes(GGMLType t, int32_t n_in) {
    const size_t nb = static_cast<size_t>(n_in) / ggml_type_block_size(t);
    if (t == GGMLType::Q8_0) return nb * 36;
    if (t == GGMLType::Q6_K) return nb * 212;
    return nb * ggml_type_byte_size(t);
}

inline size_t gpu_dense_tensor_bytes(const TensorRef & tr) {
    return gpu_dense_row_bytes(tr.type, static_cast<int32_t>(tr.ne[0])) *
           static_cast<size_t>(tr.ne[1]) * static_cast<size_t>(tr.ne[2]);
}

inline void pack_q8_0_padded(const uint8_t * src, uint8_t * dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * s = src + b * 34;
        uint8_t * d = dst + b * 36;
        d[0] = s[0];
        d[1] = s[1];
        d[2] = 0;
        d[3] = 0;
        std::memcpy(d + 4, s + 2, 32);
    }
}

inline void pack_q6_k_padded(const uint8_t * src, uint8_t * dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * s = src + b * 210;
        uint8_t * d = dst + b * 212;
        std::memcpy(d, s, 210);
        d[210] = 0;
        d[211] = 0;
    }
}

// ============================================================================
// Device helpers
// ============================================================================

inline uint16_t float_to_f16_bits(float x) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(x));
}

inline float load_f16_from_u32(uint32_t word, int shift) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>((word >> shift) & 0xFFFFu)));
}

inline float sigmoid_dev(float x) {
    return 1.0f / (1.0f + sycl::exp(-x));
}

inline float silu_dev(float x) {
    return x / (1.0f + sycl::exp(-x));
}

inline void unpack_k4_scales(
        int c,
        uint32_t s0,
        uint32_t s1,
        uint32_t s2,
        float d,
        float dmin,
        float & d1,
        float & min1,
        float & d2,
        float & min2) {
    uint32_t sc1, m1, sc2, m2;
    if (c < 2) {
        const int sh = c * 16;
        sc1 = (s0 >> sh) & 63u;
        m1  = (s1 >> sh) & 63u;
        sc2 = (s0 >> (sh + 8)) & 63u;
        m2  = (s1 >> (sh + 8)) & 63u;
    } else {
        const int sh = (c & 1) * 16;
        sc1 = ((s2 >> sh) & 0x0Fu)       | (((s0 >> (sh + 6)) & 3u) << 4);
        m1  = ((s2 >> (sh + 4)) & 0x0Fu) | (((s1 >> (sh + 6)) & 3u) << 4);
        sc2 = ((s2 >> (sh + 8)) & 0x0Fu) | (((s0 >> (sh + 14)) & 3u) << 4);
        m2  = ((s2 >> (sh + 12)) & 0x0Fu)| (((s1 >> (sh + 14)) & 3u) << 4);
    }
    d1   = d * static_cast<float>(sc1);
    min1 = dmin * static_cast<float>(m1);
    d2   = d * static_cast<float>(sc2);
    min2 = dmin * static_cast<float>(m2);
}

// DP4A integer dot product helper matching IGC s8x4 peephole pattern
inline int32_t dp4a_ss(int32_t a, int32_t b, int32_t c) {
    const auto va = sycl::vec<int32_t, 1>(a).as<sycl::vec<int8_t, 4>>().convert<int32_t>();
    const auto vb = sycl::vec<int32_t, 1>(b).as<sycl::vec<int8_t, 4>>().convert<int32_t>();
    return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
}

inline int32_t byte_sub_4(uint32_t a, uint32_t b) {
    return static_cast<int32_t>(((a | 0x80808080u) - b) ^ 0x80808080u);
}

template <typename Q8Ptr>
inline void quantize_block_q8_1_sg16(
        sycl::sub_group sg, int lid, float v0, float v1, Q8Ptr dst_blk) {
    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int32_t q0 = static_cast<int32_t>(sycl::rint(v0 * inv_d));
    const int32_t q1 = static_cast<int32_t>(sycl::rint(v1 * inv_d));
    const int32_t sum_q = sycl::reduce_over_group(sg, q0 + q1, sycl::plus<int32_t>());
    const uint32_t p16 = (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8);
    const uint32_t next_p16 = sycl::shift_group_left(sg, p16, 1);
    if ((lid & 1) == 0) {
        dst_blk->qs[lid >> 1] = static_cast<int32_t>(p16 | (next_p16 << 16));
    }
    if (lid == 0) {
        dst_blk->d = d;
        dst_blk->s = d * static_cast<float>(sum_q);
    }
}

inline void quantize_row_q8_1_host(const float * src, BlockQ8_1 * dst, int32_t n) {
    const int32_t nb = n / 32;
    for (int32_t b = 0; b < nb; ++b) {
        const float * xb = src + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            const float ax = std::fabs(xb[i]);
            if (ax > amax) amax = ax;
        }
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t sum_q = 0;
        for (int j = 0; j < 8; ++j) {
            const int32_t q0 = static_cast<int32_t>(std::nearbyintf(xb[j * 4 + 0] * inv_d));
            const int32_t q1 = static_cast<int32_t>(std::nearbyintf(xb[j * 4 + 1] * inv_d));
            const int32_t q2 = static_cast<int32_t>(std::nearbyintf(xb[j * 4 + 2] * inv_d));
            const int32_t q3 = static_cast<int32_t>(std::nearbyintf(xb[j * 4 + 3] * inv_d));
            sum_q += q0 + q1 + q2 + q3;
            const uint32_t w =
                (static_cast<uint32_t>(q0) & 0xFFu) |
                ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) |
                ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
            dst[b].qs[j] = static_cast<int32_t>(w);
        }
        dst[b].d = d;
        dst[b].s = d * static_cast<float>(sum_q);
    }
}

inline void launch_quantize_q8_1_t1(
        sycl::queue & q,
        const float * x,
        BlockQ8_1 * out,
        int32_t n) {
    const int32_t nb = n / 32;
    const size_t n_wgs = static_cast<size_t>((nb + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t b = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (b >= nb) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(x + static_cast<size_t>(b) * 32 + lid * 2);
            quantize_block_q8_1_sg16(sg, lid, xv.x(), xv.y(), out + b);
        });
}

inline void launch_quantize_q8_1_batch(
        sycl::queue & q,
        const float * x,
        int32_t x_stride,
        BlockQ8_1 * out_q8,
        int32_t n_in,
        int32_t n_tokens) {
    const int32_t nb_per_tok = n_in / 32;
    const int32_t total_blks = n_tokens * nb_per_tok;
    const size_t n_wgs = static_cast<size_t>((total_blks + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gb = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gb >= total_blks) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t = gb / nb_per_tok;
            const int32_t b = gb % nb_per_tok;
            const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(
                x + static_cast<size_t>(t) * x_stride + b * 32 + lid * 2);
            quantize_block_q8_1_sg16(sg, lid, xv.x(), xv.y(), out_q8 + gb);
        });
}

// ============================================================================
// Vectorized D32/uint2 + sycl::float4 dot kernel across all 7 GGUF formats
// ============================================================================

template <GGMLType WType, int TM>
inline void row_dot_quant_sg16(
        sycl::sub_group sg,
        const uint8_t * __restrict__ row_ptr,
        const float * __restrict__ x_base,
        int32_t x_stride,
        int32_t n_in,
        int32_t t0,
        int32_t n_tokens,
        int lid,
        int sg_sub_id,
        int sg_sub_cnt,
        float acc[TM]) {
    for (int m = 0; m < TM; ++m) acc[m] = 0.0f;

    if constexpr (WType == GGMLType::F32) {
        const sycl::float4 * wf = reinterpret_cast<const sycl::float4 *>(row_ptr);
        const int32_t n4 = n_in / 4;
        for (int32_t v = sg_sub_id * SG_SIZE + lid; v < n4; v += sg_sub_cnt * SG_SIZE) {
            const sycl::float4 w = wf[v];
            const int32_t k0 = v * 4;
            for (int m = 0; m < TM; ++m) {
                if (t0 + m < n_tokens) {
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x_base + (t0 + m) * x_stride + k0);
                    acc[m] = sycl::fma(w.x(), xv.x(), sycl::fma(w.y(), xv.y(), sycl::fma(w.z(), xv.z(), sycl::fma(w.w(), xv.w(), acc[m]))));
                }
            }
        }
    } else if constexpr (WType == GGMLType::BF16) {
        const sycl::uint2 * wb = reinterpret_cast<const sycl::uint2 *>(row_ptr);
        const int32_t n4 = n_in / 4;
        for (int32_t v = sg_sub_id * SG_SIZE + lid; v < n4; v += sg_sub_cnt * SG_SIZE) {
            const sycl::uint2 bw = wb[v];
            const float w0 = sycl::bit_cast<float>((bw.x() & 0xFFFFu) << 16);
            const float w1 = sycl::bit_cast<float>(bw.x() & 0xFFFF0000u);
            const float w2 = sycl::bit_cast<float>((bw.y() & 0xFFFFu) << 16);
            const float w3 = sycl::bit_cast<float>(bw.y() & 0xFFFF0000u);
            const int32_t k0 = v * 4;
            for (int m = 0; m < TM; ++m) {
                if (t0 + m < n_tokens) {
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x_base + (t0 + m) * x_stride + k0);
                    acc[m] = sycl::fma(w0, xv.x(), sycl::fma(w1, xv.y(), sycl::fma(w2, xv.z(), sycl::fma(w3, xv.w(), acc[m]))));
                }
            }
        }
    } else if constexpr (WType == GGMLType::Q8_0) {
        // Padded 36-byte Q8_0 block: [d(2B), pad(2B), qs[32]] -> 2 blocks (64 elems) per SG step
        const int32_t nb = n_in / 32;
        const int32_t nb2 = nb >> 1;
        const int half_sg = lid >> 3;
        const int lane8   = lid & 7;
        for (int32_t b2 = sg_sub_id; b2 < nb2; b2 += sg_sub_cnt) {
            const int32_t b = b2 * 2 + half_sg;
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 36;
            const uint32_t dw = *reinterpret_cast<const uint32_t *>(blk);
            const float d = load_f16_from_u32(dw, 0);
            const uint32_t q4 = *reinterpret_cast<const uint32_t *>(blk + 4 + lane8 * 4);
            const float q0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu));
            const float q1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu));
            const float q2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
            const float q3 = static_cast<float>(static_cast<int8_t>(q4 >> 24));
            const int32_t k0 = b * 32 + lane8 * 4;
            for (int m = 0; m < TM; ++m) {
                if (t0 + m < n_tokens) {
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4 *>(x_base + (t0 + m) * x_stride + k0);
                    const float qx = sycl::fma(q0, xv.x(), sycl::fma(q1, xv.y(), sycl::fma(q2, xv.z(), q3 * xv.w())));
                    acc[m] = sycl::fma(d, qx, acc[m]);
                }
            }
        }
    } else if constexpr (WType == GGMLType::Q4_K) {
        const int32_t nb = n_in / 256;
        const int c  = lid >> 2;
        const int l8 = lid & 3;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 144;
            const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
            const float d    = load_f16_from_u32(dd, 0);
            const float dmin = load_f16_from_u32(dd, 16);
            const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
            const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);

            float d1, min1, d2, min2;
            unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);

            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
            const uint32_t ql_words[2] = {q8.x(), q8.y()};
            const int32_t base_k = b * 256 + c * 64 + l8 * 8;

            if constexpr (TM == 1) {
                float qx_lo = 0.0f, sx_lo = 0.0f, qx_hi = 0.0f, sx_hi = 0.0f;
                for (int part = 0; part < 2; ++part) {
                    const uint32_t qw = ql_words[part];
                    const float qlo0 = static_cast<float>((qw >>  0) & 0x0Fu);
                    const float qlo1 = static_cast<float>((qw >>  8) & 0x0Fu);
                    const float qlo2 = static_cast<float>((qw >> 16) & 0x0Fu);
                    const float qlo3 = static_cast<float>((qw >> 24) & 0x0Fu);
                    const float qhi0 = static_cast<float>((qw >>  4) & 0x0Fu);
                    const float qhi1 = static_cast<float>((qw >> 12) & 0x0Fu);
                    const float qhi2 = static_cast<float>((qw >> 20) & 0x0Fu);
                    const float qhi3 = static_cast<float>((qw >> 28) & 0x0Fu);

                    const float * xm = x_base + t0 * x_stride + base_k + part * 4;
                    const sycl::float4 xlo = *reinterpret_cast<const sycl::float4 *>(xm);
                    const sycl::float4 xhi = *reinterpret_cast<const sycl::float4 *>(xm + 32);
                    qx_lo = sycl::fma(qlo0, xlo.x(), sycl::fma(qlo1, xlo.y(), sycl::fma(qlo2, xlo.z(), sycl::fma(qlo3, xlo.w(), qx_lo))));
                    sx_lo += (xlo.x() + xlo.y()) + (xlo.z() + xlo.w());
                    qx_hi = sycl::fma(qhi0, xhi.x(), sycl::fma(qhi1, xhi.y(), sycl::fma(qhi2, xhi.z(), sycl::fma(qhi3, xhi.w(), qx_hi))));
                    sx_hi += (xhi.x() + xhi.y()) + (xhi.z() + xhi.w());
                }
                acc[0] = sycl::fma(d1, qx_lo, sycl::fma(-min1, sx_lo, acc[0]));
                acc[0] = sycl::fma(d2, qx_hi, sycl::fma(-min2, sx_hi, acc[0]));
            } else {
                for (int part = 0; part < 2; ++part) {
                    const uint32_t qw = ql_words[part];
                    const float wlo0 = d1 * static_cast<float>((qw >>  0) & 0x0Fu) - min1;
                    const float wlo1 = d1 * static_cast<float>((qw >>  8) & 0x0Fu) - min1;
                    const float wlo2 = d1 * static_cast<float>((qw >> 16) & 0x0Fu) - min1;
                    const float wlo3 = d1 * static_cast<float>((qw >> 24) & 0x0Fu) - min1;
                    const float whi0 = d2 * static_cast<float>((qw >>  4) & 0x0Fu) - min2;
                    const float whi1 = d2 * static_cast<float>((qw >> 12) & 0x0Fu) - min2;
                    const float whi2 = d2 * static_cast<float>((qw >> 20) & 0x0Fu) - min2;
                    const float whi3 = d2 * static_cast<float>((qw >> 28) & 0x0Fu) - min2;

                    const int32_t ko = base_k + part * 4;
                    for (int m = 0; m < TM; ++m) {
                        if (t0 + m < n_tokens) {
                            const float * xm = x_base + (t0 + m) * x_stride + ko;
                            const sycl::float4 xlo = *reinterpret_cast<const sycl::float4 *>(xm);
                            const sycl::float4 xhi = *reinterpret_cast<const sycl::float4 *>(xm + 32);
                            acc[m] = sycl::fma(wlo0, xlo.x(), sycl::fma(wlo1, xlo.y(), sycl::fma(wlo2, xlo.z(), sycl::fma(wlo3, xlo.w(), acc[m]))));
                            acc[m] = sycl::fma(whi0, xhi.x(), sycl::fma(whi1, xhi.y(), sycl::fma(whi2, xhi.z(), sycl::fma(whi3, xhi.w(), acc[m]))));
                        }
                    }
                }
            }
        }
    } else if constexpr (WType == GGMLType::Q5_K) {
        const int32_t nb = n_in / 256;
        const int c    = lid >> 2;
        const int l8   = lid & 3;
        const int c_sh = 2 * c;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 176;
            const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
            const float d    = load_f16_from_u32(dd, 0);
            const float dmin = load_f16_from_u32(dd, 16);
            const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
            const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);

            float d1, min1, d2, min2;
            unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);

            const sycl::uint2 h8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + l8 * 8);
            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 48 + c * 32 + l8 * 8);
            const uint32_t hw_words[2] = {h8.x(), h8.y()};
            const uint32_t ql_words[2] = {q8.x(), q8.y()};
            const int32_t base_k = b * 256 + c * 64 + l8 * 8;

            if constexpr (TM == 1) {
                float qx_lo = 0.0f, sx_lo = 0.0f, qx_hi = 0.0f, sx_hi = 0.0f;
                for (int part = 0; part < 2; ++part) {
                    const uint32_t qw  = ql_words[part];
                    const uint32_t hb  = hw_words[part] >> c_sh;
                    const uint32_t qlo = (qw & 0x0F0F0F0Fu)        | ((hb & 0x01010101u) << 4);
                    const uint32_t qhi = ((qw >> 4) & 0x0F0F0F0Fu) | ((hb & 0x02020202u) << 3);

                    const float f_lo0 = static_cast<float>((qlo >>  0) & 0xFFu);
                    const float f_lo1 = static_cast<float>((qlo >>  8) & 0xFFu);
                    const float f_lo2 = static_cast<float>((qlo >> 16) & 0xFFu);
                    const float f_lo3 = static_cast<float>((qlo >> 24) & 0xFFu);
                    const float f_hi0 = static_cast<float>((qhi >>  0) & 0xFFu);
                    const float f_hi1 = static_cast<float>((qhi >>  8) & 0xFFu);
                    const float f_hi2 = static_cast<float>((qhi >> 16) & 0xFFu);
                    const float f_hi3 = static_cast<float>((qhi >> 24) & 0xFFu);

                    const float * xm = x_base + t0 * x_stride + base_k + part * 4;
                    const sycl::float4 xlo = *reinterpret_cast<const sycl::float4 *>(xm);
                    const sycl::float4 xhi = *reinterpret_cast<const sycl::float4 *>(xm + 32);
                    qx_lo = sycl::fma(f_lo0, xlo.x(), sycl::fma(f_lo1, xlo.y(), sycl::fma(f_lo2, xlo.z(), sycl::fma(f_lo3, xlo.w(), qx_lo))));
                    sx_lo += (xlo.x() + xlo.y()) + (xlo.z() + xlo.w());
                    qx_hi = sycl::fma(f_hi0, xhi.x(), sycl::fma(f_hi1, xhi.y(), sycl::fma(f_hi2, xhi.z(), sycl::fma(f_hi3, xhi.w(), qx_hi))));
                    sx_hi += (xhi.x() + xhi.y()) + (xhi.z() + xhi.w());
                }
                acc[0] = sycl::fma(d1, qx_lo, sycl::fma(-min1, sx_lo, acc[0]));
                acc[0] = sycl::fma(d2, qx_hi, sycl::fma(-min2, sx_hi, acc[0]));
            } else {
                for (int part = 0; part < 2; ++part) {
                    const uint32_t qw  = ql_words[part];
                    const uint32_t hb  = hw_words[part] >> c_sh;
                    const uint32_t qlo = (qw & 0x0F0F0F0Fu)        | ((hb & 0x01010101u) << 4);
                    const uint32_t qhi = ((qw >> 4) & 0x0F0F0F0Fu) | ((hb & 0x02020202u) << 3);

                    const float wlo0 = d1 * static_cast<float>((qlo >>  0) & 0xFFu) - min1;
                    const float wlo1 = d1 * static_cast<float>((qlo >>  8) & 0xFFu) - min1;
                    const float wlo2 = d1 * static_cast<float>((qlo >> 16) & 0xFFu) - min1;
                    const float wlo3 = d1 * static_cast<float>((qlo >> 24) & 0xFFu) - min1;
                    const float whi0 = d2 * static_cast<float>((qhi >>  0) & 0xFFu) - min2;
                    const float whi1 = d2 * static_cast<float>((qhi >>  8) & 0xFFu) - min2;
                    const float whi2 = d2 * static_cast<float>((qhi >> 16) & 0xFFu) - min2;
                    const float whi3 = d2 * static_cast<float>((qhi >> 24) & 0xFFu) - min2;

                    const int32_t ko = base_k + part * 4;
                    for (int m = 0; m < TM; ++m) {
                        if (t0 + m < n_tokens) {
                            const float * xm = x_base + (t0 + m) * x_stride + ko;
                            const sycl::float4 xlo = *reinterpret_cast<const sycl::float4 *>(xm);
                            const sycl::float4 xhi = *reinterpret_cast<const sycl::float4 *>(xm + 32);
                            acc[m] = sycl::fma(wlo0, xlo.x(), sycl::fma(wlo1, xlo.y(), sycl::fma(wlo2, xlo.z(), sycl::fma(wlo3, xlo.w(), acc[m]))));
                            acc[m] = sycl::fma(whi0, xhi.x(), sycl::fma(whi1, xhi.y(), sycl::fma(whi2, xhi.z(), sycl::fma(whi3, xhi.w(), acc[m]))));
                        }
                    }
                }
            }
        }
    } else if constexpr (WType == GGMLType::Q6_K) {
        // Padded 212-byte Q6_K block: 16 lanes cover ALL 256 elems in 1 step
        const int32_t nb = n_in / 256;
        const int nh     = lid >> 3;
        const int is     = (lid >> 2) & 1;
        const int l4     = lid & 3;
        const int l_base = is * 16 + l4 * 4;
        const int sc_sh  = is * 8;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 212;
            const uint32_t dw = *reinterpret_cast<const uint32_t *>(blk + 208);
            const float d = load_f16_from_u32(dw, 0);

            const uint32_t sc03 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8);
            const uint32_t sc47 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8 + 4);
            const float s0 = d * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh +  0)) & 0xFFu));
            const float s1 = d * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh + 16)) & 0xFFu));
            const float s2 = d * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh +  0)) & 0xFFu));
            const float s3 = d * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh + 16)) & 0xFFu));

            const uint32_t qla4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base);
            const uint32_t qlb4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base + 32);
            const uint32_t qhc4 = *reinterpret_cast<const uint32_t *>(blk + 128 + nh * 32 + l_base);

            auto dec4 = [&](uint32_t qla_w, uint32_t qlb_w, uint32_t qhc_w, int sh,
                            float & w0, float & w1, float & w2, float & w3) {
                const uint32_t qla = (qla_w >> sh) & 0xFFu;
                const uint32_t qlb = (qlb_w >> sh) & 0xFFu;
                const uint32_t qhc = (qhc_w >> sh) & 0xFFu;
                w0 = s0 * static_cast<float>(static_cast<int>((qla & 0x0Fu) | (((qhc >> 0) & 3u) << 4)) - 32);
                w1 = s1 * static_cast<float>(static_cast<int>((qlb & 0x0Fu) | (((qhc >> 2) & 3u) << 4)) - 32);
                w2 = s2 * static_cast<float>(static_cast<int>((qla >> 4)    | (((qhc >> 4) & 3u) << 4)) - 32);
                w3 = s3 * static_cast<float>(static_cast<int>((qlb >> 4)    | (((qhc >> 6) & 3u) << 4)) - 32);
            };

            float w00, w01, w02, w03, w10, w11, w12, w13, w20, w21, w22, w23, w30, w31, w32, w33;
            dec4(qla4, qlb4, qhc4,  0, w00, w01, w02, w03);
            dec4(qla4, qlb4, qhc4,  8, w10, w11, w12, w13);
            dec4(qla4, qlb4, qhc4, 16, w20, w21, w22, w23);
            dec4(qla4, qlb4, qhc4, 24, w30, w31, w32, w33);

            const int32_t base_k = b * 256 + nh * 128 + l_base;
            for (int m = 0; m < TM; ++m) {
                if (t0 + m < n_tokens) {
                    const float * xm = x_base + (t0 + m) * x_stride + base_k;
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4 *>(xm +  0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4 *>(xm + 32);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4 *>(xm + 64);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4 *>(xm + 96);
                    acc[m] = sycl::fma(w00, x0.x(), sycl::fma(w10, x0.y(), sycl::fma(w20, x0.z(), sycl::fma(w30, x0.w(), acc[m]))));
                    acc[m] = sycl::fma(w01, x1.x(), sycl::fma(w11, x1.y(), sycl::fma(w21, x1.z(), sycl::fma(w31, x1.w(), acc[m]))));
                    acc[m] = sycl::fma(w02, x2.x(), sycl::fma(w12, x2.y(), sycl::fma(w22, x2.z(), sycl::fma(w32, x2.w(), acc[m]))));
                    acc[m] = sycl::fma(w03, x3.x(), sycl::fma(w13, x3.y(), sycl::fma(w23, x3.z(), sycl::fma(w33, x3.w(), acc[m]))));
                }
            }
        }
    } else if constexpr (WType == GGMLType::IQ4_XS) {
        static constexpr float KVAL_F[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
               1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
        };
        const int32_t nb = n_in / 256;
        const int ib   = lid >> 1;
        const int half = lid & 1;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 136;
            const uint32_t hdr0 = *reinterpret_cast<const uint32_t *>(blk);
            const uint32_t hdr1 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const float d       = load_f16_from_u32(hdr0, 0);
            const uint32_t sc_h = hdr0 >> 16;
            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);

            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 8 + ib * 16 + half * 8);
            const uint32_t qw_arr[2] = {q8.x(), q8.y()};
            const int32_t base_k = b * 256 + ib * 32 + half * 8;

            if constexpr (TM == 1) {
                float qx = 0.0f;
                for (int part = 0; part < 2; ++part) {
                    const uint32_t qw = qw_arr[part];
                    const float wlo0 = KVAL_F[(qw >>  0) & 0x0Fu];
                    const float wlo1 = KVAL_F[(qw >>  8) & 0x0Fu];
                    const float wlo2 = KVAL_F[(qw >> 16) & 0x0Fu];
                    const float wlo3 = KVAL_F[(qw >> 24) & 0x0Fu];
                    const float whi0 = KVAL_F[(qw >>  4) & 0x0Fu];
                    const float whi1 = KVAL_F[(qw >> 12) & 0x0Fu];
                    const float whi2 = KVAL_F[(qw >> 20) & 0x0Fu];
                    const float whi3 = KVAL_F[(qw >> 28) & 0x0Fu];

                    const float * xm = x_base + t0 * x_stride + base_k + part * 4;
                    const sycl::float4 xlo = *reinterpret_cast<const sycl::float4 *>(xm);
                    const sycl::float4 xhi = *reinterpret_cast<const sycl::float4 *>(xm + 16);
                    qx = sycl::fma(wlo0, xlo.x(), sycl::fma(wlo1, xlo.y(), sycl::fma(wlo2, xlo.z(), sycl::fma(wlo3, xlo.w(), qx))));
                    qx = sycl::fma(whi0, xhi.x(), sycl::fma(whi1, xhi.y(), sycl::fma(whi2, xhi.z(), sycl::fma(whi3, xhi.w(), qx))));
                }
                acc[0] = sycl::fma(dl, qx, acc[0]);
            } else {
                for (int part = 0; part < 2; ++part) {
                    const uint32_t qw = qw_arr[part];
                    const float wlo0 = dl * KVAL_F[(qw >>  0) & 0x0Fu];
                    const float wlo1 = dl * KVAL_F[(qw >>  8) & 0x0Fu];
                    const float wlo2 = dl * KVAL_F[(qw >> 16) & 0x0Fu];
                    const float wlo3 = dl * KVAL_F[(qw >> 24) & 0x0Fu];
                    const float whi0 = dl * KVAL_F[(qw >>  4) & 0x0Fu];
                    const float whi1 = dl * KVAL_F[(qw >> 12) & 0x0Fu];
                    const float whi2 = dl * KVAL_F[(qw >> 20) & 0x0Fu];
                    const float whi3 = dl * KVAL_F[(qw >> 28) & 0x0Fu];

                    const int32_t ko = base_k + part * 4;
                    for (int m = 0; m < TM; ++m) {
                        if (t0 + m < n_tokens) {
                            const float * xm = x_base + (t0 + m) * x_stride + ko;
                            const sycl::float4 xlo = *reinterpret_cast<const sycl::float4 *>(xm);
                            const sycl::float4 xhi = *reinterpret_cast<const sycl::float4 *>(xm + 16);
                            acc[m] = sycl::fma(wlo0, xlo.x(), sycl::fma(wlo1, xlo.y(), sycl::fma(wlo2, xlo.z(), sycl::fma(wlo3, xlo.w(), acc[m]))));
                            acc[m] = sycl::fma(whi0, xhi.x(), sycl::fma(whi1, xhi.y(), sycl::fma(whi2, xhi.z(), sycl::fma(whi3, xhi.w(), acc[m]))));
                        }
                    }
                }
            }
        }
    }
}

// ============================================================================
// Matmul dispatch (Split-K=16/8/2 for full-wave decode occupancy, 1-SG/row, or TM=4 GEMM)
// ============================================================================

template <GGMLType WType, int SPLIT_K>
inline void launch_gemv_splitk(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        int32_t x_stride,
        float * y) {
    constexpr int K_WG = (SPLIT_K > SGS_PER_WG) ? (SPLIT_K * SG_SIZE) : WG_SIZE;
    constexpr int K_SGS = K_WG / SG_SIZE;
    constexpr int ROWS_PER_WG = K_SGS / SPLIT_K; // 1 for SPLIT_K=16/8, 2 for 4, 4 for 2
    const size_t n_wgs = static_cast<size_t>((n_out + ROWS_PER_WG - 1) / ROWS_PER_WG);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * K_WG, K_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;

                float acc[1]{0.0f};
                if (row < n_out) {
                    const uint8_t * rp = w_data + static_cast<size_t>(row) * row_bytes;
                    row_dot_quant_sg16<WType, 1>(sg, rp, x, x_stride, n_in, 0, 1, lid, k_split, SPLIT_K, acc);
                }
                const float sg_sum = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0 && row < n_out) {
                    float tot = 0.0f;
                    for (int s = 0; s < SPLIT_K; ++s) tot += slm[local_r * SPLIT_K + s];
                    y[row] = tot;
                }
            });
    });
}

template <GGMLType WType, int TM>
inline void launch_matmul_typed_tm(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        int32_t x_stride,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    const int32_t n_t_tiles = (n_tokens + TM - 1) / TM;
    const size_t n_row_wgs  = static_cast<size_t>((n_out + SGS_PER_WG - 1) / SGS_PER_WG);
    const sycl::range<2> global_rng(static_cast<size_t>(n_t_tiles), n_row_wgs * WG_SIZE);
    const sycl::range<2> local_rng(1, WG_SIZE);

    q.parallel_for(
        sycl::nd_range<2>(global_rng, local_rng),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t t0  = static_cast<int32_t>(item.get_global_id(0)) * TM;
            const int32_t row = static_cast<int32_t>(item.get_global_id(1)) / SG_SIZE;
            if (row >= n_out) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const uint8_t * rp = w_data + static_cast<size_t>(row) * row_bytes;

            float acc[TM]{};
            row_dot_quant_sg16<WType, TM>(sg, rp, x, x_stride, n_in, t0, n_tokens, lid, 0, 1, acc);
            for (int m = 0; m < TM; ++m) {
                const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lid == 0 && (t0 + m < n_tokens)) {
                    y[(t0 + m) * y_stride + row] = s;
                }
            }
        });
}

template <GGMLType WType>
inline void launch_matmul_typed(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        int32_t x_stride,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    if (n_tokens == 1) {
        if (n_out <= 260 && n_in >= 4096) {
            launch_gemv_splitk<WType, 16>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y);
            return;
        }
        if (n_out <= 260 && n_in >= 2048) {
            launch_gemv_splitk<WType, 8>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y);
            return;
        }
        if (n_out <= 512 && n_in >= 2048) {
            launch_gemv_splitk<WType, 8>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y);
            return;
        }
        if (n_out <= 2048 && n_in >= 4096) {
            launch_gemv_splitk<WType, 2>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y);
            return;
        }

        const size_t n_wgs = static_cast<size_t>((n_out + SGS_PER_WG - 1) / SGS_PER_WG);
        const size_t global_threads = n_wgs * WG_SIZE;
        q.parallel_for(
            sycl::nd_range<1>(global_threads, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t row = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
                if (row >= n_out) return;
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                const uint8_t * rp = w_data + static_cast<size_t>(row) * row_bytes;
                float acc[1]{0.0f};
                row_dot_quant_sg16<WType, 1>(sg, rp, x, x_stride, n_in, 0, 1, lid, 0, 1, acc);
                const float sg_sum = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                if (lid == 0) {
                    y[row] = sg_sum;
                }
            });
        return;
    }

    if constexpr (WType == GGMLType::F32 || WType == GGMLType::BF16) {
        if (n_tokens >= 8) {
            launch_matmul_typed_tm<WType, 8>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens);
            return;
        }
    }
    launch_matmul_typed_tm<WType, 4>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens);
}

// Streaming 4-deep unrolled F32 GEMV for NT = 1 or 2 (router matmul: 257 x 2048 F32).
// NT = 1 uses SPLIT_K = 2 (65 WGs, bit-exact with launch_gemv_splitk<F32, 2>);
// NT = 2 uses SPLIT_K = 1 (zero SLM/barrier, bit-exact with launch_matmul_typed_tm<F32, 4>).
template <int NT, int SPLIT_K = (NT == 1 ? 2 : 1)>
inline void launch_matmul_f32_fast(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        float * y) {
    constexpr int U = 4;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K;
    const int32_t n4 = n_in / 4;
    const size_t n_wgs = static_cast<size_t>((n_out + ROWS_PER_WG - 1) / ROWS_PER_WG);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(SPLIT_K > 1 ? (NT * ROWS_PER_WG * SPLIT_K) : 1), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;
                float acc[NT]{};
                if (row < n_out) {
                    const sycl::float4 * wf = reinterpret_cast<const sycl::float4 *>(
                        w_data + static_cast<size_t>(row) * static_cast<size_t>(n_in) * sizeof(float));
                    constexpr int STEP = SPLIT_K * SG_SIZE;
                    int32_t v = k_split * SG_SIZE + lid;
                    for (; v + STEP * (U - 1) < n4; v += STEP * U) {
                        sycl::float4 wv[U];
                        #pragma unroll
                        for (int k = 0; k < U; ++k) wv[k] = wf[v + STEP * k];
                        #pragma unroll
                        for (int k = 0; k < U; ++k) {
                            const int32_t k0 = (v + STEP * k) * 4;
                            #pragma unroll
                            for (int t = 0; t < NT; ++t) {
                                const sycl::float4 xt = *reinterpret_cast<const sycl::float4 *>(
                                    x + static_cast<size_t>(t) * n_in + k0);
                                acc[t] = sycl::fma(wv[k].x(), xt.x(), sycl::fma(wv[k].y(), xt.y(),
                                         sycl::fma(wv[k].z(), xt.z(), sycl::fma(wv[k].w(), xt.w(), acc[t]))));
                            }
                        }
                    }
                    for (; v < n4; v += STEP) {
                        const sycl::float4 w = wf[v];
                        const int32_t k0 = v * 4;
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const sycl::float4 xt = *reinterpret_cast<const sycl::float4 *>(
                                x + static_cast<size_t>(t) * n_in + k0);
                            acc[t] = sycl::fma(w.x(), xt.x(), sycl::fma(w.y(), xt.y(),
                                     sycl::fma(w.z(), xt.z(), sycl::fma(w.w(), xt.w(), acc[t]))));
                        }
                    }
                }
                if constexpr (SPLIT_K == 1) {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float st = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                        if (lid == 0 && row < n_out) y[static_cast<size_t>(t) * n_out + row] = st;
                    }
                } else {
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float st = sycl::reduce_over_group(sg, acc[t], sycl::plus<float>());
                        if (lid == 0) slm[(t * ROWS_PER_WG + local_r) * SPLIT_K + k_split] = st;
                    }
                    sycl::group_barrier(item.get_group());
                    if (k_split == 0 && lid == 0 && row < n_out) {
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            float sum = 0.0f;
                            for (int s = 0; s < SPLIT_K; ++s) sum += slm[(t * ROWS_PER_WG + local_r) * SPLIT_K + s];
                            y[static_cast<size_t>(t) * n_out + row] = sum;
                        }
                    }
                }
            });
    });
}

inline void launch_matmul(
        sycl::queue & q,
        GGMLType w_type,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const float * x,
        int32_t x_stride,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    const size_t row_bytes = gpu_dense_row_bytes(w_type, n_in);
    switch (w_type) {
        case GGMLType::F32:    launch_matmul_typed<GGMLType::F32>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        case GGMLType::BF16:   launch_matmul_typed<GGMLType::BF16>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        case GGMLType::Q8_0:   launch_matmul_typed<GGMLType::Q8_0>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        case GGMLType::Q4_K:   launch_matmul_typed<GGMLType::Q4_K>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        case GGMLType::Q5_K:   launch_matmul_typed<GGMLType::Q5_K>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        case GGMLType::Q6_K:   launch_matmul_typed<GGMLType::Q6_K>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        case GGMLType::IQ4_XS: launch_matmul_typed<GGMLType::IQ4_XS>(q, w_data, row_bytes, n_in, n_out, x, x_stride, y, y_stride, n_tokens); break;
        default: break;
    }
}

// ============================================================================
// BlockQ8_1 + Hardware DP4A Quantized Dot & Split-K Decode GEMV Kernels
// ============================================================================

template <GGMLType WType, typename Q8Ptr>
inline float row_dot_quant_q8_1_sg16(
        const uint8_t * __restrict__ row_ptr,
        Q8Ptr x_q8,
        int32_t n_in,
        int lid,
        int sg_sub_id,
        int sg_sub_cnt) {
    float acc = 0.0f;

    if constexpr (WType == GGMLType::Q8_0) {
        // Padded 36 B block, 4 blocks (128 elems) per SG step
        const int32_t nb4       = (n_in / 32) >> 2;
        const int     blk_in_sg = lid >> 2; // 0..3
        const int     q_pair    = lid & 3;  // 0..3
        for (int32_t b4 = sg_sub_id; b4 < nb4; b4 += sg_sub_cnt) {
            const int32_t b = b4 * 4 + blk_in_sg;
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 36;
            const float dw = load_f16_from_u32(*reinterpret_cast<const uint32_t *>(blk), 0);
            const int32_t w0 = *reinterpret_cast<const int32_t *>(blk + 4 + q_pair * 8 + 0);
            const int32_t w1 = *reinterpret_cast<const int32_t *>(blk + 4 + q_pair * 8 + 4);
            const BlockQ8_1 & xb = x_q8[b];
            const int32_t sumi = dp4a_ss(w1, xb.qs[q_pair * 2 + 1], dp4a_ss(w0, xb.qs[q_pair * 2 + 0], 0));
            acc = sycl::fma(dw * xb.d, static_cast<float>(sumi), acc);
        }
    } else if constexpr (WType == GGMLType::Q4_K) {
        const int32_t nb = n_in / 256;
        const int c  = lid >> 2;
        const int l8 = lid & 3;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 144;
            const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
            const float d    = load_f16_from_u32(dd, 0);
            const float dmin = load_f16_from_u32(dd, 16);
            const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
            const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);

            float d1, min1, d2, min2;
            unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);

            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
            const uint32_t vlo0 = q8.x() & 0x0F0F0F0Fu;
            const uint32_t vlo1 = q8.y() & 0x0F0F0F0Fu;
            const uint32_t vhi0 = (q8.x() >> 4) & 0x0F0F0F0Fu;
            const uint32_t vhi1 = (q8.y() >> 4) & 0x0F0F0F0Fu;

            const BlockQ8_1 & xlo = x_q8[b * 8 + c * 2 + 0];
            const BlockQ8_1 & xhi = x_q8[b * 8 + c * 2 + 1];
            const int32_t sl = dp4a_ss(static_cast<int32_t>(vlo1), xlo.qs[l8 * 2 + 1],
                                       dp4a_ss(static_cast<int32_t>(vlo0), xlo.qs[l8 * 2 + 0], 0));
            const int32_t sh = dp4a_ss(static_cast<int32_t>(vhi1), xhi.qs[l8 * 2 + 1],
                                       dp4a_ss(static_cast<int32_t>(vhi0), xhi.qs[l8 * 2 + 0], 0));

            acc = sycl::fma(d1 * xlo.d, static_cast<float>(sl), sycl::fma(d2 * xhi.d, static_cast<float>(sh), acc));
            acc = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s), acc);
        }
    } else if constexpr (WType == GGMLType::Q5_K) {
        const int32_t nb = n_in / 256;
        const int c    = lid >> 2;
        const int l8   = lid & 3;
        const int c_sh = 2 * c;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 176;
            const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
            const float d    = load_f16_from_u32(dd, 0);
            const float dmin = load_f16_from_u32(dd, 16);
            const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
            const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);

            float d1, min1, d2, min2;
            unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);

            const sycl::uint2 h8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + l8 * 8);
            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 48 + c * 32 + l8 * 8);
            const uint32_t hb0 = h8.x() >> c_sh;
            const uint32_t hb1 = h8.y() >> c_sh;
            const uint32_t vlo0 = (q8.x() & 0x0F0F0F0Fu)        | ((hb0 & 0x01010101u) << 4);
            const uint32_t vlo1 = (q8.y() & 0x0F0F0F0Fu)        | ((hb1 & 0x01010101u) << 4);
            const uint32_t vhi0 = ((q8.x() >> 4) & 0x0F0F0F0Fu) | ((hb0 & 0x02020202u) << 3);
            const uint32_t vhi1 = ((q8.y() >> 4) & 0x0F0F0F0Fu) | ((hb1 & 0x02020202u) << 3);

            const BlockQ8_1 & xlo = x_q8[b * 8 + c * 2 + 0];
            const BlockQ8_1 & xhi = x_q8[b * 8 + c * 2 + 1];
            const int32_t sl = dp4a_ss(static_cast<int32_t>(vlo1), xlo.qs[l8 * 2 + 1],
                                       dp4a_ss(static_cast<int32_t>(vlo0), xlo.qs[l8 * 2 + 0], 0));
            const int32_t sh = dp4a_ss(static_cast<int32_t>(vhi1), xhi.qs[l8 * 2 + 1],
                                       dp4a_ss(static_cast<int32_t>(vhi0), xhi.qs[l8 * 2 + 0], 0));

            acc = sycl::fma(d1 * xlo.d, static_cast<float>(sl), sycl::fma(d2 * xhi.d, static_cast<float>(sh), acc));
            acc = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s), acc);
        }
    } else if constexpr (WType == GGMLType::Q6_K) {
        const int32_t nb = n_in / 256;
        const int nh     = lid >> 3;
        const int is     = (lid >> 2) & 1;
        const int l4     = lid & 3;
        const int l_base = is * 16 + l4 * 4;
        const int sc_sh  = is * 8;
        const int q_idx  = is * 4 + l4;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 212;
            const float d = load_f16_from_u32(*reinterpret_cast<const uint32_t *>(blk + 208), 0);

            const uint32_t sc03 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8);
            const uint32_t sc47 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8 + 4);
            const float s0 = d * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh +  0)) & 0xFFu));
            const float s1 = d * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh + 16)) & 0xFFu));
            const float s2 = d * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh +  0)) & 0xFFu));
            const float s3 = d * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh + 16)) & 0xFFu));

            const uint32_t qla4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base);
            const uint32_t qlb4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base + 32);
            const uint32_t qhc4 = *reinterpret_cast<const uint32_t *>(blk + 128 + nh * 32 + l_base);

            const int32_t v0 = byte_sub_4((qla4 & 0x0F0F0F0Fu)        | ((qhc4 & 0x03030303u) << 4), 0x20202020u);
            const int32_t v1 = byte_sub_4((qlb4 & 0x0F0F0F0Fu)        | ((qhc4 & 0x0C0C0C0Cu) << 2), 0x20202020u);
            const int32_t v2 = byte_sub_4(((qla4 >> 4) & 0x0F0F0F0Fu) | ((qhc4 & 0x30303030u)     ), 0x20202020u);
            const int32_t v3 = byte_sub_4(((qlb4 >> 4) & 0x0F0F0F0Fu) | ((qhc4 >> 2) & 0x30303030u), 0x20202020u);

            const BlockQ8_1 & xb0 = x_q8[b * 8 + nh * 4 + 0];
            const BlockQ8_1 & xb1 = x_q8[b * 8 + nh * 4 + 1];
            const BlockQ8_1 & xb2 = x_q8[b * 8 + nh * 4 + 2];
            const BlockQ8_1 & xb3 = x_q8[b * 8 + nh * 4 + 3];

            acc = sycl::fma(s0 * xb0.d, static_cast<float>(dp4a_ss(v0, xb0.qs[q_idx], 0)), acc);
            acc = sycl::fma(s1 * xb1.d, static_cast<float>(dp4a_ss(v1, xb1.qs[q_idx], 0)), acc);
            acc = sycl::fma(s2 * xb2.d, static_cast<float>(dp4a_ss(v2, xb2.qs[q_idx], 0)), acc);
            acc = sycl::fma(s3 * xb3.d, static_cast<float>(dp4a_ss(v3, xb3.qs[q_idx], 0)), acc);
        }
    } else if constexpr (WType == GGMLType::IQ4_XS) {
        static constexpr uint8_t KVAL_U8[16] = {
            0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
            1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
        };
        const int32_t nb = n_in / 256;
        const int ib   = lid >> 1;
        const int half = lid & 1;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 136;
            const uint32_t hdr0 = *reinterpret_cast<const uint32_t *>(blk);
            const uint32_t hdr1 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const float d       = load_f16_from_u32(hdr0, 0);
            const uint32_t sc_h = hdr0 >> 16;
            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);

            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 8 + ib * 16 + half * 8);
            const uint32_t qw_arr[2] = {q8.x(), q8.y()};
            const BlockQ8_1 & xb = x_q8[b * 8 + ib];

            int32_t sumi = 0;
            for (int part = 0; part < 2; ++part) {
                const uint32_t qw = qw_arr[part];
                const uint32_t vlo =
                    static_cast<uint32_t>(KVAL_U8[(qw >>  0) & 0x0Fu]) |
                    (static_cast<uint32_t>(KVAL_U8[(qw >>  8) & 0x0Fu]) << 8) |
                    (static_cast<uint32_t>(KVAL_U8[(qw >> 16) & 0x0Fu]) << 16) |
                    (static_cast<uint32_t>(KVAL_U8[(qw >> 24) & 0x0Fu]) << 24);
                const uint32_t vhi =
                    static_cast<uint32_t>(KVAL_U8[(qw >>  4) & 0x0Fu]) |
                    (static_cast<uint32_t>(KVAL_U8[(qw >> 12) & 0x0Fu]) << 8) |
                    (static_cast<uint32_t>(KVAL_U8[(qw >> 20) & 0x0Fu]) << 16) |
                    (static_cast<uint32_t>(KVAL_U8[(qw >> 28) & 0x0Fu]) << 24);
                sumi = dp4a_ss(static_cast<int32_t>(vlo), xb.qs[half * 2 + part], sumi);
                sumi = dp4a_ss(static_cast<int32_t>(vhi), xb.qs[4 + half * 2 + part], sumi);
            }
            acc = sycl::fma(dl * xb.d, static_cast<float>(sumi), acc);
        }
    }
    return acc;
}

template <GGMLType WType, typename Q8Ptr>
inline void row_dot_quant_q8_1_2row_sg16(
        const uint8_t * __restrict__ row_ptr0,
        const uint8_t * __restrict__ row_ptr1,
        Q8Ptr x_q8,
        int32_t n_in,
        int lid,
        int sg_sub_id,
        int sg_sub_cnt,
        float & acc0,
        float & acc1) {
    acc0 = 0.0f;
    acc1 = 0.0f;

    if constexpr (WType == GGMLType::Q8_0) {
        const int32_t nb4       = (n_in / 32) >> 2;
        const int     blk_in_sg = lid >> 2;
        const int     q_pair    = lid & 3;
        for (int32_t b4 = sg_sub_id; b4 < nb4; b4 += sg_sub_cnt) {
            const int32_t b = b4 * 4 + blk_in_sg;
            const BlockQ8_1 & xb = x_q8[b];
            const int32_t xq0 = xb.qs[q_pair * 2 + 0];
            const int32_t xq1 = xb.qs[q_pair * 2 + 1];
            const float xd = xb.d;

            const uint8_t * blk0 = row_ptr0 + static_cast<size_t>(b) * 36;
            const float dw0 = load_f16_from_u32(*reinterpret_cast<const uint32_t *>(blk0), 0);
            const int32_t w00 = *reinterpret_cast<const int32_t *>(blk0 + 4 + q_pair * 8 + 0);
            const int32_t w01 = *reinterpret_cast<const int32_t *>(blk0 + 4 + q_pair * 8 + 4);
            acc0 = sycl::fma(dw0 * xd, static_cast<float>(dp4a_ss(w01, xq1, dp4a_ss(w00, xq0, 0))), acc0);

            const uint8_t * blk1 = row_ptr1 + static_cast<size_t>(b) * 36;
            const float dw1 = load_f16_from_u32(*reinterpret_cast<const uint32_t *>(blk1), 0);
            const int32_t w10 = *reinterpret_cast<const int32_t *>(blk1 + 4 + q_pair * 8 + 0);
            const int32_t w11 = *reinterpret_cast<const int32_t *>(blk1 + 4 + q_pair * 8 + 4);
            acc1 = sycl::fma(dw1 * xd, static_cast<float>(dp4a_ss(w11, xq1, dp4a_ss(w10, xq0, 0))), acc1);
        }
    } else if constexpr (WType == GGMLType::Q4_K) {
        const int32_t nb = n_in / 256;
        const int c  = lid >> 2;
        const int l8 = lid & 3;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const BlockQ8_1 & xlo = x_q8[b * 8 + c * 2 + 0];
            const BlockQ8_1 & xhi = x_q8[b * 8 + c * 2 + 1];
            const int32_t xlo_q0 = xlo.qs[l8 * 2 + 0], xlo_q1 = xlo.qs[l8 * 2 + 1];
            const int32_t xhi_q0 = xhi.qs[l8 * 2 + 0], xhi_q1 = xhi.qs[l8 * 2 + 1];
            const float xlo_d = xlo.d, xlo_s = xlo.s;
            const float xhi_d = xhi.d, xhi_s = xhi.s;

            auto eval_q4k_row = [&](const uint8_t * blk, float & acc) {
                const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
                const float d    = load_f16_from_u32(dd, 0);
                const float dmin = load_f16_from_u32(dd, 16);
                const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
                const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
                const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);
                float d1, min1, d2, min2;
                unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);
                const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
                const int32_t sl = dp4a_ss(static_cast<int32_t>(q8.y() & 0x0F0F0F0Fu), xlo_q1,
                                           dp4a_ss(static_cast<int32_t>(q8.x() & 0x0F0F0F0Fu), xlo_q0, 0));
                const int32_t sh = dp4a_ss(static_cast<int32_t>((q8.y() >> 4) & 0x0F0F0F0Fu), xhi_q1,
                                           dp4a_ss(static_cast<int32_t>((q8.x() >> 4) & 0x0F0F0F0Fu), xhi_q0, 0));
                acc = sycl::fma(d1 * xlo_d, static_cast<float>(sl), sycl::fma(d2 * xhi_d, static_cast<float>(sh), acc));
                acc = sycl::fma(-0.25f, sycl::fma(min1, xlo_s, min2 * xhi_s), acc);
            };
            eval_q4k_row(row_ptr0 + static_cast<size_t>(b) * 144, acc0);
            eval_q4k_row(row_ptr1 + static_cast<size_t>(b) * 144, acc1);
        }
    } else if constexpr (WType == GGMLType::Q5_K) {
        const int32_t nb = n_in / 256;
        const int c    = lid >> 2;
        const int l8   = lid & 3;
        const int c_sh = 2 * c;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const BlockQ8_1 & xlo = x_q8[b * 8 + c * 2 + 0];
            const BlockQ8_1 & xhi = x_q8[b * 8 + c * 2 + 1];
            const int32_t xlo_q0 = xlo.qs[l8 * 2 + 0], xlo_q1 = xlo.qs[l8 * 2 + 1];
            const int32_t xhi_q0 = xhi.qs[l8 * 2 + 0], xhi_q1 = xhi.qs[l8 * 2 + 1];
            const float xlo_d = xlo.d, xlo_s = xlo.s;
            const float xhi_d = xhi.d, xhi_s = xhi.s;

            auto eval_q5k_row = [&](const uint8_t * blk, float & acc) {
                const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
                const float d    = load_f16_from_u32(dd, 0);
                const float dmin = load_f16_from_u32(dd, 16);
                const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
                const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
                const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);
                float d1, min1, d2, min2;
                unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);
                const sycl::uint2 h8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + l8 * 8);
                const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 48 + c * 32 + l8 * 8);
                const uint32_t hb0 = h8.x() >> c_sh;
                const uint32_t hb1 = h8.y() >> c_sh;
                const uint32_t vlo0 = (q8.x() & 0x0F0F0F0Fu)        | ((hb0 & 0x01010101u) << 4);
                const uint32_t vlo1 = (q8.y() & 0x0F0F0F0Fu)        | ((hb1 & 0x01010101u) << 4);
                const uint32_t vhi0 = ((q8.x() >> 4) & 0x0F0F0F0Fu) | ((hb0 & 0x02020202u) << 3);
                const uint32_t vhi1 = ((q8.y() >> 4) & 0x0F0F0F0Fu) | ((hb1 & 0x02020202u) << 3);
                const int32_t sl = dp4a_ss(static_cast<int32_t>(vlo1), xlo_q1,
                                           dp4a_ss(static_cast<int32_t>(vlo0), xlo_q0, 0));
                const int32_t sh = dp4a_ss(static_cast<int32_t>(vhi1), xhi_q1,
                                           dp4a_ss(static_cast<int32_t>(vhi0), xhi_q0, 0));
                acc = sycl::fma(d1 * xlo_d, static_cast<float>(sl), sycl::fma(d2 * xhi_d, static_cast<float>(sh), acc));
                acc = sycl::fma(-0.25f, sycl::fma(min1, xlo_s, min2 * xhi_s), acc);
            };
            eval_q5k_row(row_ptr0 + static_cast<size_t>(b) * 176, acc0);
            eval_q5k_row(row_ptr1 + static_cast<size_t>(b) * 176, acc1);
        }
    } else if constexpr (WType == GGMLType::IQ4_XS) {
        static constexpr uint8_t KVAL_U8[16] = {
            0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
            1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
        };
        const int32_t nb = n_in / 256;
        const int ib   = lid >> 1;
        const int half = lid & 1;
        for (int32_t b = sg_sub_id; b < nb; b += sg_sub_cnt) {
            const BlockQ8_1 & xb = x_q8[b * 8 + ib];
            const int32_t xq0 = xb.qs[half * 2 + 0];
            const int32_t xq1 = xb.qs[half * 2 + 1];
            const int32_t xq2 = xb.qs[4 + half * 2 + 0];
            const int32_t xq3 = xb.qs[4 + half * 2 + 1];
            const float xd = xb.d;

            auto eval_iq4_row = [&](const uint8_t * blk, float & acc) {
                const uint32_t hdr0 = *reinterpret_cast<const uint32_t *>(blk);
                const uint32_t hdr1 = *reinterpret_cast<const uint32_t *>(blk + 4);
                const float d       = load_f16_from_u32(hdr0, 0);
                const uint32_t sc_h = hdr0 >> 16;
                const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
                const float dl = d * static_cast<float>(ls - 32);

                const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 8 + ib * 16 + half * 8);
                const uint32_t vlo0 =
                    static_cast<uint32_t>(KVAL_U8[(q8.x() >>  0) & 0x0Fu]) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.x() >>  8) & 0x0Fu]) << 8) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 16) & 0x0Fu]) << 16) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 24) & 0x0Fu]) << 24);
                const uint32_t vhi0 =
                    static_cast<uint32_t>(KVAL_U8[(q8.x() >>  4) & 0x0Fu]) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 12) & 0x0Fu]) << 8) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 20) & 0x0Fu]) << 16) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 28) & 0x0Fu]) << 24);
                const uint32_t vlo1 =
                    static_cast<uint32_t>(KVAL_U8[(q8.y() >>  0) & 0x0Fu]) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.y() >>  8) & 0x0Fu]) << 8) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 16) & 0x0Fu]) << 16) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 24) & 0x0Fu]) << 24);
                const uint32_t vhi1 =
                    static_cast<uint32_t>(KVAL_U8[(q8.y() >>  4) & 0x0Fu]) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 12) & 0x0Fu]) << 8) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 20) & 0x0Fu]) << 16) |
                    (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 28) & 0x0Fu]) << 24);
                int32_t sumi = dp4a_ss(static_cast<int32_t>(vlo0), xq0, 0);
                sumi = dp4a_ss(static_cast<int32_t>(vhi0), xq2, sumi);
                sumi = dp4a_ss(static_cast<int32_t>(vlo1), xq1, sumi);
                sumi = dp4a_ss(static_cast<int32_t>(vhi1), xq3, sumi);
                acc = sycl::fma(dl * xd, static_cast<float>(sumi), acc);
            };
            eval_iq4_row(row_ptr0 + static_cast<size_t>(b) * 136, acc0);
            eval_iq4_row(row_ptr1 + static_cast<size_t>(b) * 136, acc1);
        }
    }
}

template <GGMLType WType, int SPLIT_K>
inline void launch_gemv_q8_1_splitk(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y) {
    constexpr int K_WG = (SPLIT_K > SGS_PER_WG) ? (SPLIT_K * SG_SIZE) : WG_SIZE;
    constexpr int K_SGS = K_WG / SG_SIZE;
    constexpr int ROWS_PER_WG = K_SGS / SPLIT_K;
    const size_t n_wgs = static_cast<size_t>((n_out + ROWS_PER_WG - 1) / ROWS_PER_WG);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * K_WG, K_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;

                float acc = 0.0f;
                if (row < n_out) {
                    const uint8_t * rp = w_data + static_cast<size_t>(row) * row_bytes;
                    acc = row_dot_quant_q8_1_sg16<WType>(rp, x_q8, n_in, lid, k_split, SPLIT_K);
                }
                const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0 && row < n_out) {
                    float tot = 0.0f;
                    for (int s = 0; s < SPLIT_K; ++s) tot += slm[local_r * SPLIT_K + s];
                    y[row] = tot;
                }
            });
    });
}

template <GGMLType WType, int SPLIT_K>
inline void launch_gemv_q8_1_splitk_2row(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y) {
    constexpr int K_WG = (SPLIT_K > SGS_PER_WG) ? (SPLIT_K * SG_SIZE) : WG_SIZE;
    constexpr int K_SGS = K_WG / SG_SIZE;
    constexpr int PAIRS_PER_WG = K_SGS / SPLIT_K;
    constexpr int ROWS_PER_WG  = PAIRS_PER_WG * 2;
    const size_t n_wgs = static_cast<size_t>((n_out + ROWS_PER_WG - 1) / ROWS_PER_WG);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * K_WG, K_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_p  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t r0   = wg_id * ROWS_PER_WG + local_p * 2;
                const int32_t r1   = r0 + 1;

                float acc0 = 0.0f, acc1 = 0.0f;
                if (r0 < n_out) {
                    const uint8_t * rp0 = w_data + static_cast<size_t>(r0) * row_bytes;
                    const uint8_t * rp1 = (r1 < n_out) ? (w_data + static_cast<size_t>(r1) * row_bytes) : rp0;
                    row_dot_quant_q8_1_2row_sg16<WType>(rp0, rp1, x_q8, n_in, lid, k_split, SPLIT_K, acc0, acc1);
                }
                const float s0 = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                if (lid == 0) {
                    slm[(local_p * 2 + 0) * SPLIT_K + k_split] = s0;
                    slm[(local_p * 2 + 1) * SPLIT_K + k_split] = s1;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0 && r0 < n_out) {
                    float t0 = 0.0f, t1 = 0.0f;
                    for (int s = 0; s < SPLIT_K; ++s) {
                        t0 += slm[(local_p * 2 + 0) * SPLIT_K + s];
                        t1 += slm[(local_p * 2 + 1) * SPLIT_K + s];
                    }
                    y[r0] = t0;
                    if (r1 < n_out) y[r1] = t1;
                }
            });
    });
}

template <GGMLType WType>
inline void launch_matmul_q8_1_t1(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y) {
    const size_t row_bytes = gpu_dense_row_bytes(WType, n_in);
    if (n_out <= 260 && n_in >= 4096) {
        launch_gemv_q8_1_splitk<WType, 16>(q, w_data, row_bytes, n_in, n_out, x_q8, y);
        return;
    }
    if (n_out <= 64 && n_in >= 2048) {
        if constexpr (WType == GGMLType::Q8_0) {
            launch_gemv_q8_1_splitk<WType, 16>(q, w_data, row_bytes, n_in, n_out, x_q8, y);
            return;
        }
    }
    if (n_out <= 512 && n_in >= 2048) {
        launch_gemv_q8_1_splitk<WType, 8>(q, w_data, row_bytes, n_in, n_out, x_q8, y);
        return;
    }
    if (n_out <= 2048 && n_in >= 4096) {
        if constexpr (WType != GGMLType::Q6_K) {
            if ((n_out & 1) == 0) {
                launch_gemv_q8_1_splitk_2row<WType, 4>(q, w_data, row_bytes, n_in, n_out, x_q8, y);
                return;
            }
        }
        launch_gemv_q8_1_splitk<WType, 4>(q, w_data, row_bytes, n_in, n_out, x_q8, y);
        return;
    }

    if constexpr (WType != GGMLType::Q6_K) {
        if (n_out >= 128 && (n_out & 1) == 0) {
            const size_t n_wgs = static_cast<size_t>((n_out + (SGS_PER_WG * 2) - 1) / (SGS_PER_WG * 2));
            q.parallel_for(
                sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    auto sg = item.get_sub_group();
                    const int32_t r0 = (static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE) * 2;
                    if (r0 >= n_out) return;
                    const int32_t r1 = (r0 + 1 < n_out) ? (r0 + 1) : r0;
                    const int lid = static_cast<int>(sg.get_local_id()[0]);
                    float a0 = 0.0f, a1 = 0.0f;
                    row_dot_quant_q8_1_2row_sg16<WType>(
                        w_data + static_cast<size_t>(r0) * row_bytes,
                        w_data + static_cast<size_t>(r1) * row_bytes,
                        x_q8, n_in, lid, 0, 1, a0, a1);
                    const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                    if (lid == 0) {
                        y[r0] = s0;
                        if (r0 + 1 < n_out) y[r0 + 1] = s1;
                    }
                });
            return;
        }
    }

    const size_t n_wgs = static_cast<size_t>((n_out + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t row = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (row >= n_out) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const uint8_t * rp = w_data + static_cast<size_t>(row) * row_bytes;
            const float acc = row_dot_quant_q8_1_sg16<WType>(rp, x_q8, n_in, lid, 0, 1);
            const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lid == 0) {
                y[row] = sg_sum;
            }
        });
}

template <GGMLType WType, int TM>
inline void launch_matmul_q8_1_tiled(
        sycl::queue & q,
        const uint8_t * w_data,
        size_t row_bytes,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y,
        int32_t y_stride,
        int32_t n_tokens) {
    constexpr int GEMM_WG  = 256;
    constexpr int GEMM_SGS = GEMM_WG / SG_SIZE; // 16 rows/WG
    const int32_t nb256 = n_in / 256;
    const int32_t nb32_per_tok = n_in / 32;
    const int32_t n_t_tiles = (n_tokens + TM - 1) / TM;
    const size_t n_row_wgs  = static_cast<size_t>((n_out + GEMM_SGS - 1) / GEMM_SGS);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(TM * 8), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_row_wgs, static_cast<size_t>(n_t_tiles) * GEMM_WG),
                              sycl::range<2>(1, GEMM_WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t row_wg = static_cast<int32_t>(item.get_group(0));
                const int32_t t_tile = static_cast<int32_t>(item.get_group(1));
                const int tid        = static_cast<int>(item.get_local_id(1));
                const int sg_id      = tid / SG_SIZE;
                const int lid        = static_cast<int>(sg.get_local_id()[0]);
                const int32_t t0     = t_tile * TM;
                const int32_t row    = row_wg * GEMM_SGS + sg_id;
                const int32_t m_cnt  = sycl::min(TM, n_tokens - t0);
                auto slm_ptr = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t * slm_u32 = reinterpret_cast<uint32_t *>(slm_ptr);
                const uint8_t * row_ptr = (row < n_out) ? (w_data + static_cast<size_t>(row) * row_bytes) : nullptr;

                float acc[TM]{};
                constexpr int32_t total_u32 = TM * 80; // 8 BlockQ8_1 * 10 uint32_t each

                for (int32_t kb = 0; kb < nb256; ++kb) {
                    for (int32_t u = tid; u < total_u32; u += GEMM_WG) {
                        const int32_t tok_m = sycl::min(u / 80, m_cnt - 1);
                        const int32_t rem   = u % 80;
                        const int32_t blk8  = rem / 10;
                        const int32_t widx  = rem % 10;
                        const uint32_t * src_u32 = reinterpret_cast<const uint32_t *>(
                            x_q8 + static_cast<size_t>(t0 + tok_m) * nb32_per_tok + kb * 8 + blk8);
                        slm_u32[u] = src_u32[widx];
                    }
                    sycl::group_barrier(item.get_group());

                    if (row < n_out) {
                        if constexpr (WType == GGMLType::Q8_0) {
                            const int blk_in_sg = lid >> 2;
                            const int q_pair    = lid & 3;
                            for (int sub = 0; sub < 2; ++sub) {
                                const int32_t b = kb * 8 + sub * 4 + blk_in_sg;
                                const uint8_t * blk = row_ptr + static_cast<size_t>(b) * 36;
                                const float dw = load_f16_from_u32(*reinterpret_cast<const uint32_t *>(blk), 0);
                                const int32_t w0 = *reinterpret_cast<const int32_t *>(blk + 4 + q_pair * 8 + 0);
                                const int32_t w1 = *reinterpret_cast<const int32_t *>(blk + 4 + q_pair * 8 + 4);
                                #pragma unroll
                                for (int m = 0; m < TM; ++m) {
                                    const BlockQ8_1 & xb = slm_ptr[m * 8 + sub * 4 + blk_in_sg];
                                    const int32_t sumi = dp4a_ss(w1, xb.qs[q_pair * 2 + 1], dp4a_ss(w0, xb.qs[q_pair * 2 + 0], 0));
                                    acc[m] = sycl::fma(dw * xb.d, static_cast<float>(sumi), acc[m]);
                                }
                            }
                        } else if constexpr (WType == GGMLType::Q4_K) {
                            const int c  = lid >> 2;
                            const int l8 = lid & 3;
                            const uint8_t * blk = row_ptr + static_cast<size_t>(kb) * 144;
                            const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
                            const float d    = load_f16_from_u32(dd, 0);
                            const float dmin = load_f16_from_u32(dd, 16);
                            const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
                            const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
                            const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);
                            float d1, min1, d2, min2;
                            unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);
                            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
                            const uint32_t vlo0 = q8.x() & 0x0F0F0F0Fu;
                            const uint32_t vlo1 = q8.y() & 0x0F0F0F0Fu;
                            const uint32_t vhi0 = (q8.x() >> 4) & 0x0F0F0F0Fu;
                            const uint32_t vhi1 = (q8.y() >> 4) & 0x0F0F0F0Fu;
                            #pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                const BlockQ8_1 & xlo = slm_ptr[m * 8 + c * 2 + 0];
                                const BlockQ8_1 & xhi = slm_ptr[m * 8 + c * 2 + 1];
                                const int32_t sl = dp4a_ss(static_cast<int32_t>(vlo1), xlo.qs[l8 * 2 + 1],
                                                           dp4a_ss(static_cast<int32_t>(vlo0), xlo.qs[l8 * 2 + 0], 0));
                                const int32_t sh = dp4a_ss(static_cast<int32_t>(vhi1), xhi.qs[l8 * 2 + 1],
                                                           dp4a_ss(static_cast<int32_t>(vhi0), xhi.qs[l8 * 2 + 0], 0));
                                acc[m] = sycl::fma(d1 * xlo.d, static_cast<float>(sl), sycl::fma(d2 * xhi.d, static_cast<float>(sh), acc[m]));
                                acc[m] = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s), acc[m]);
                            }
                        } else if constexpr (WType == GGMLType::Q5_K) {
                            const int c    = lid >> 2;
                            const int l8   = lid & 3;
                            const int c_sh = 2 * c;
                            const uint8_t * blk = row_ptr + static_cast<size_t>(kb) * 176;
                            const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
                            const float d    = load_f16_from_u32(dd, 0);
                            const float dmin = load_f16_from_u32(dd, 16);
                            const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
                            const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
                            const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);
                            float d1, min1, d2, min2;
                            unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);
                            const sycl::uint2 h8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + l8 * 8);
                            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 48 + c * 32 + l8 * 8);
                            const uint32_t hb0 = h8.x() >> c_sh;
                            const uint32_t hb1 = h8.y() >> c_sh;
                            const uint32_t vlo0 = (q8.x() & 0x0F0F0F0Fu)        | ((hb0 & 0x01010101u) << 4);
                            const uint32_t vlo1 = (q8.y() & 0x0F0F0F0Fu)        | ((hb1 & 0x01010101u) << 4);
                            const uint32_t vhi0 = ((q8.x() >> 4) & 0x0F0F0F0Fu) | ((hb0 & 0x02020202u) << 3);
                            const uint32_t vhi1 = ((q8.y() >> 4) & 0x0F0F0F0Fu) | ((hb1 & 0x02020202u) << 3);
                            #pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                const BlockQ8_1 & xlo = slm_ptr[m * 8 + c * 2 + 0];
                                const BlockQ8_1 & xhi = slm_ptr[m * 8 + c * 2 + 1];
                                const int32_t sl = dp4a_ss(static_cast<int32_t>(vlo1), xlo.qs[l8 * 2 + 1],
                                                           dp4a_ss(static_cast<int32_t>(vlo0), xlo.qs[l8 * 2 + 0], 0));
                                const int32_t sh = dp4a_ss(static_cast<int32_t>(vhi1), xhi.qs[l8 * 2 + 1],
                                                           dp4a_ss(static_cast<int32_t>(vhi0), xhi.qs[l8 * 2 + 0], 0));
                                acc[m] = sycl::fma(d1 * xlo.d, static_cast<float>(sl), sycl::fma(d2 * xhi.d, static_cast<float>(sh), acc[m]));
                                acc[m] = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s), acc[m]);
                            }
                        } else if constexpr (WType == GGMLType::Q6_K) {
                            const int nh     = lid >> 3;
                            const int is     = (lid >> 2) & 1;
                            const int l4     = lid & 3;
                            const int l_base = is * 16 + l4 * 4;
                            const int sc_sh  = is * 8;
                            const int q_idx  = is * 4 + l4;
                            const uint8_t * blk = row_ptr + static_cast<size_t>(kb) * 212;
                            const float d = load_f16_from_u32(*reinterpret_cast<const uint32_t *>(blk + 208), 0);
                            const uint32_t sc03 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8);
                            const uint32_t sc47 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8 + 4);
                            const float s0 = d * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh +  0)) & 0xFFu));
                            const float s1 = d * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh + 16)) & 0xFFu));
                            const float s2 = d * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh +  0)) & 0xFFu));
                            const float s3 = d * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh + 16)) & 0xFFu));
                            const uint32_t qla4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base);
                            const uint32_t qlb4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base + 32);
                            const uint32_t qhc4 = *reinterpret_cast<const uint32_t *>(blk + 128 + nh * 32 + l_base);
                            const int32_t v0 = byte_sub_4((qla4 & 0x0F0F0F0Fu)        | ((qhc4 & 0x03030303u) << 4), 0x20202020u);
                            const int32_t v1 = byte_sub_4((qlb4 & 0x0F0F0F0Fu)        | ((qhc4 & 0x0C0C0C0Cu) << 2), 0x20202020u);
                            const int32_t v2 = byte_sub_4(((qla4 >> 4) & 0x0F0F0F0Fu) | ((qhc4 & 0x30303030u)     ), 0x20202020u);
                            const int32_t v3 = byte_sub_4(((qlb4 >> 4) & 0x0F0F0F0Fu) | ((qhc4 >> 2) & 0x30303030u), 0x20202020u);
                            #pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                const BlockQ8_1 & xb0 = slm_ptr[m * 8 + nh * 4 + 0];
                                const BlockQ8_1 & xb1 = slm_ptr[m * 8 + nh * 4 + 1];
                                const BlockQ8_1 & xb2 = slm_ptr[m * 8 + nh * 4 + 2];
                                const BlockQ8_1 & xb3 = slm_ptr[m * 8 + nh * 4 + 3];
                                acc[m] = sycl::fma(s0 * xb0.d, static_cast<float>(dp4a_ss(v0, xb0.qs[q_idx], 0)), acc[m]);
                                acc[m] = sycl::fma(s1 * xb1.d, static_cast<float>(dp4a_ss(v1, xb1.qs[q_idx], 0)), acc[m]);
                                acc[m] = sycl::fma(s2 * xb2.d, static_cast<float>(dp4a_ss(v2, xb2.qs[q_idx], 0)), acc[m]);
                                acc[m] = sycl::fma(s3 * xb3.d, static_cast<float>(dp4a_ss(v3, xb3.qs[q_idx], 0)), acc[m]);
                            }
                        } else if constexpr (WType == GGMLType::IQ4_XS) {
                            static constexpr uint8_t KVAL_U8[16] = {
                                0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
                                1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
                            };
                            const int ib   = lid >> 1;
                            const int half = lid & 1;
                            const uint8_t * blk = row_ptr + static_cast<size_t>(kb) * 136;
                            const uint32_t hdr0 = *reinterpret_cast<const uint32_t *>(blk);
                            const uint32_t hdr1 = *reinterpret_cast<const uint32_t *>(blk + 4);
                            const float d       = load_f16_from_u32(hdr0, 0);
                            const uint32_t sc_h = hdr0 >> 16;
                            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
                            const float dl = d * static_cast<float>(ls - 32);
                            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 8 + ib * 16 + half * 8);
                            const uint32_t vlo0 =
                                static_cast<uint32_t>(KVAL_U8[(q8.x() >>  0) & 0x0Fu]) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.x() >>  8) & 0x0Fu]) << 8) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 16) & 0x0Fu]) << 16) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 24) & 0x0Fu]) << 24);
                            const uint32_t vhi0 =
                                static_cast<uint32_t>(KVAL_U8[(q8.x() >>  4) & 0x0Fu]) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 12) & 0x0Fu]) << 8) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 20) & 0x0Fu]) << 16) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 28) & 0x0Fu]) << 24);
                            const uint32_t vlo1 =
                                static_cast<uint32_t>(KVAL_U8[(q8.y() >>  0) & 0x0Fu]) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.y() >>  8) & 0x0Fu]) << 8) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 16) & 0x0Fu]) << 16) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 24) & 0x0Fu]) << 24);
                            const uint32_t vhi1 =
                                static_cast<uint32_t>(KVAL_U8[(q8.y() >>  4) & 0x0Fu]) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 12) & 0x0Fu]) << 8) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 20) & 0x0Fu]) << 16) |
                                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 28) & 0x0Fu]) << 24);
                            #pragma unroll
                            for (int m = 0; m < TM; ++m) {
                                const BlockQ8_1 & xb = slm_ptr[m * 8 + ib];
                                int32_t sumi = dp4a_ss(static_cast<int32_t>(vlo0), xb.qs[half * 2 + 0], 0);
                                sumi = dp4a_ss(static_cast<int32_t>(vhi0), xb.qs[4 + half * 2 + 0], sumi);
                                sumi = dp4a_ss(static_cast<int32_t>(vlo1), xb.qs[half * 2 + 1], sumi);
                                sumi = dp4a_ss(static_cast<int32_t>(vhi1), xb.qs[4 + half * 2 + 1], sumi);
                                acc[m] = sycl::fma(dl * xb.d, static_cast<float>(sumi), acc[m]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (row < n_out) {
                    #pragma unroll
                    for (int m = 0; m < TM; ++m) {
                        const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                        if (lid == 0 && m < m_cnt) {
                            y[static_cast<size_t>(t0 + m) * y_stride + row] = s;
                        }
                    }
                }
            });
    });
}

template <GGMLType WType>
inline void launch_matmul_q8_1_xmx(sycl::queue & q, const uint8_t * w_data, size_t row_bytes, int32_t n_in,
                                   int32_t n_out, const BlockQ8_1 * x_q8, float * y, int32_t y_stride,
                                   int32_t n_tokens); // dense_prefill_xmx.hpp
template <GGMLType WType>
inline bool xmx_matmul_wanted(int32_t n_out, int32_t n_tokens); // dense_prefill_xmx.hpp

template <GGMLType WType>
inline void launch_matmul_q8_1_batch(
        sycl::queue & q,
        const uint8_t * w_data,
        int32_t n_in,
        int32_t n_out,
        const BlockQ8_1 * x_q8,
        float * y,
        int32_t y_stride,
        int32_t n_tokens,
        bool verify_pair = false) {
    if (n_tokens == 1 && y_stride == n_out) {
        launch_matmul_q8_1_t1<WType>(q, w_data, n_in, n_out, x_q8, y);
        return;
    }
    const size_t row_bytes = gpu_dense_row_bytes(WType, n_in);
    if (verify_pair) {
        launch_matmul_q8_1_tiled<WType, 2>(q, w_data, row_bytes, n_in, n_out, x_q8, y, y_stride, n_tokens);
        return;
    }
    if (xmx_matmul_wanted<WType>(n_out, n_tokens)) {
        launch_matmul_q8_1_xmx<WType>(q, w_data, row_bytes, n_in, n_out, x_q8, y, y_stride, n_tokens);
        return;
    }
    if constexpr (WType == GGMLType::Q6_K || WType == GGMLType::IQ4_XS) {
        if (n_tokens <= 8) {
            launch_matmul_q8_1_tiled<WType, 8>(q, w_data, row_bytes, n_in, n_out, x_q8, y, y_stride, n_tokens);
        } else {
            launch_matmul_q8_1_tiled<WType, 16>(q, w_data, row_bytes, n_in, n_out, x_q8, y, y_stride, n_tokens);
        }
    } else {
        launch_matmul_q8_1_tiled<WType, 8>(q, w_data, row_bytes, n_in, n_out, x_q8, y, y_stride, n_tokens);
    }
}

// ============================================================================
// Token Embedding Expand / Hyper-Connections / PLE Kernels
// ============================================================================

inline void launch_expand_emb_to_hc(
        sycl::queue & q,
        const float * d_emb,
        float * d_res_hc,
        int32_t n_tokens) {
    const int32_t total = n_tokens * HC_DIM;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t t = idx / HC_DIM;
        const int32_t d = idx % D_MODEL;
        d_res_hc[idx] = d_emb[t * D_MODEL + d];
    });
}

inline void launch_grouped_rmsnorm(
        sycl::queue & q,
        const float * x,
        const float * w,
        float * dst,
        int32_t n_groups_total,
        int32_t n_streams_mod,
        int32_t group_dim,
        BlockQ8_1 * dst_q8 = nullptr) {
    const size_t n_wgs = static_cast<size_t>((n_groups_total + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t g = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (g >= n_groups_total) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            const float * xg = x + static_cast<size_t>(g) * group_dim;
            const float * wg = w + static_cast<size_t>(g % n_streams_mod) * group_dim;
            float * dg       = dst + static_cast<size_t>(g) * group_dim;

            float sum_sq = 0.0f;
            for (int32_t i = lid; i < group_dim; i += SG_SIZE) {
                const float v = xg[i];
                sum_sq = sycl::fma(v, v, sum_sq);
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(sum_sq / static_cast<float>(group_dim) + RMS_EPS);
            if (dst_q8) {
                const int32_t nb32 = group_dim >> 5;
                for (int32_t blk = 0; blk < nb32; ++blk) {
                    const int32_t i0 = blk * 32 + lid * 2;
                    const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(xg + i0);
                    const sycl::float2 wv = *reinterpret_cast<const sycl::float2 *>(wg + i0);
                    const float v0 = (xv.x() * inv) * wv.x();
                    const float v1 = (xv.y() * inv) * wv.y();
                    *reinterpret_cast<sycl::float2 *>(dg + i0) = sycl::float2(v0, v1);
                    quantize_block_q8_1_sg16(sg, lid, v0, v1, dst_q8 + static_cast<size_t>(g) * nb32 + blk);
                }
            } else {
                for (int32_t i = lid; i < group_dim; i += SG_SIZE) {
                    dg[i] = (xg[i] * inv) * wg[i];
                }
            }
        });
}

inline void launch_hc_scale_silu_inject(
        sycl::queue & q,
        const float * lo_inj,
        int32_t down_rows,
        bool has_inject,
        float * lo_silu,
        float * inject_out,
        int32_t n_tokens,
        BlockQ8_1 * lo_silu_q8 = nullptr) {
    if (lo_silu_q8) {
        constexpr int BLKS_PER_TOK = HC_LOW_RANK / 32; // 8
        const int32_t total_blks = n_tokens * BLKS_PER_TOK;
        const size_t n_wgs = static_cast<size_t>((total_blks + SGS_PER_WG - 1) / SGS_PER_WG);
        q.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t gs = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
                if (gs >= total_blks) return;
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                const int32_t t   = gs / BLKS_PER_TOK;
                const int32_t blk = gs % BLKS_PER_TOK;
                const int32_t r0  = blk * 32 + lid * 2;
                const float v0 = lo_inj[static_cast<size_t>(t) * down_rows + r0 + 0] * (1.0f / static_cast<float>(HC_MULT));
                const float v1 = lo_inj[static_cast<size_t>(t) * down_rows + r0 + 1] * (1.0f / static_cast<float>(HC_MULT));
                const float s0 = silu_dev(v0);
                const float s1 = silu_dev(v1);
                *reinterpret_cast<sycl::float2 *>(lo_silu + static_cast<size_t>(t) * HC_LOW_RANK + r0) = sycl::float2(s0, s1);
                quantize_block_q8_1_sg16(sg, lid, s0, s1, lo_silu_q8 + gs);
                if (has_inject && inject_out && blk == 0 && lid < HC_MULT) {
                    inject_out[static_cast<size_t>(t) * HC_MULT + lid] =
                        lo_inj[static_cast<size_t>(t) * down_rows + HC_LOW_RANK + lid] * (1.0f / static_cast<float>(HC_MULT));
                }
            });
        return;
    }

    const int32_t total = n_tokens * down_rows;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t t = idx / down_rows;
        const int32_t r = idx % down_rows;
        const float v = lo_inj[idx] * (1.0f / static_cast<float>(HC_MULT));
        if (r < HC_LOW_RANK) {
            lo_silu[t * HC_LOW_RANK + r] = silu_dev(v);
        } else if (has_inject && inject_out) {
            inject_out[t * HC_MULT + (r - HC_LOW_RANK)] = v;
        }
    });
}

inline void launch_hc_stream_mix(
        sycl::queue & q,
        const float * xn,
        const float * gate,
        float * mixed_out,
        int32_t n_tokens,
        BlockQ8_1 * mixed_q8_out = nullptr) {
    if (mixed_q8_out) {
        constexpr int BLKS_PER_TOK = D_MODEL / 32; // 64
        const int32_t total_blks = n_tokens * BLKS_PER_TOK;
        const size_t n_wgs = static_cast<size_t>((total_blks + SGS_PER_WG - 1) / SGS_PER_WG);
        q.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t gs = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
                if (gs >= total_blks) return;
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                const int32_t t   = gs / BLKS_PER_TOK;
                const int32_t blk = gs % BLKS_PER_TOK;
                const int32_t d0  = blk * 32 + lid * 2;
                const float * xnt = xn   + static_cast<size_t>(t) * HC_DIM;
                const float * gt  = gate + static_cast<size_t>(t) * HC_DIM;
                float sum0 = 0.0f, sum1 = 0.0f;
                for (int s = 0; s < HC_MULT; ++s) {
                    const int32_t off = s * D_MODEL + d0;
                    const sycl::float2 xnv = *reinterpret_cast<const sycl::float2 *>(xnt + off);
                    const sycl::float2 gv  = *reinterpret_cast<const sycl::float2 *>(gt  + off);
                    sum0 = sycl::fma(xnv.x(), sigmoid_dev(gv.x()), sum0);
                    sum1 = sycl::fma(xnv.y(), sigmoid_dev(gv.y()), sum1);
                }
                const float v0 = sum0 * (1.0f / static_cast<float>(HC_MULT));
                const float v1 = sum1 * (1.0f / static_cast<float>(HC_MULT));
                *reinterpret_cast<sycl::float2 *>(mixed_out + static_cast<size_t>(t) * D_MODEL + d0) = sycl::float2(v0, v1);
                quantize_block_q8_1_sg16(sg, lid, v0, v1, mixed_q8_out + gs);
            });
        return;
    }

    const int32_t total = n_tokens * D_MODEL;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t t = idx / D_MODEL;
        const int32_t d = idx % D_MODEL;
        const float * xnt = xn + static_cast<size_t>(t) * HC_DIM;
        const float * gt  = gate + static_cast<size_t>(t) * HC_DIM;
        float sum = 0.0f;
        for (int s = 0; s < HC_MULT; ++s) {
            const int32_t off = s * D_MODEL + d;
            sum = sycl::fma(xnt[off], sigmoid_dev(gt[off]), sum);
        }
        mixed_out[idx] = sum * (1.0f / static_cast<float>(HC_MULT));
    });
}

inline void launch_swiglu_quantize_q8_1_batch(
        sycl::queue & q,
        const float * gate,
        const float * up,
        BlockQ8_1 * hid_q8_out,
        int32_t dim,
        int32_t n_tokens) {
    const int32_t nb_per_tok = dim / 32;
    const int32_t total_blks = n_tokens * nb_per_tok;
    const size_t n_wgs = static_cast<size_t>((total_blks + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gs = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gs >= total_blks) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t off = gs * 32 + lid * 2;
            const sycl::float2 gv = *reinterpret_cast<const sycl::float2 *>(gate + off);
            const sycl::float2 uv = *reinterpret_cast<const sycl::float2 *>(up + off);
            quantize_block_q8_1_sg16(sg, lid, silu_dev(gv.x()) * uv.x(), silu_dev(gv.y()) * uv.y(), hid_q8_out + gs);
        });
}


// Prefill fused HC combine_add (optional) + grouped RMSNorm -> FP16 xn + Q8_1 xn_q8.
// Halves xn VRAM bandwidth (134MB -> 67MB) and eliminates separate launch_hc_combine_add.
inline void launch_hc_combine_rmsnorm_f16(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,   // optional: if non-null, res_hc += block_out * inject
        const float * inject,      // [n_tokens][HC_MULT] when block_out != nullptr
        const float * w_norm,      // [HC_MULT][D_MODEL]
        sycl::half * dst_f16,      // [n_tokens][HC_DIM]
        BlockQ8_1 * dst_q8,        // [n_tokens][HC_DIM / 32]
        int32_t n_tokens) {
    const int32_t n_groups_total = n_tokens * HC_MULT;
    const size_t n_wgs = static_cast<size_t>((n_groups_total + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t g = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (g >= n_groups_total) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t = g / HC_MULT;
            const int32_t s = g % HC_MULT;

            float * xg = res_hc + static_cast<size_t>(g) * D_MODEL;
            const float * wg = w_norm + static_cast<size_t>(s) * D_MODEL;
            sycl::half * df = dst_f16 + static_cast<size_t>(g) * D_MODEL;

            float sum_sq = 0.0f;
            if (block_out) {
                const float * bo = block_out + static_cast<size_t>(t) * D_MODEL;
                const float inj = 2.0f * sigmoid_dev(inject[static_cast<size_t>(t) * HC_MULT + s]);
                constexpr int N4 = D_MODEL / 4;
                sycl::float4 * xg4 = reinterpret_cast<sycl::float4 *>(xg);
                const sycl::float4 * bo4 = reinterpret_cast<const sycl::float4 *>(bo);
                for (int32_t i4 = lid; i4 < N4; i4 += SG_SIZE) {
                    sycl::float4 v = xg4[i4] + bo4[i4] * inj;
                    xg4[i4] = v;
                    sum_sq = sycl::fma(v.x(), v.x(), sum_sq);
                    sum_sq = sycl::fma(v.y(), v.y(), sum_sq);
                    sum_sq = sycl::fma(v.z(), v.z(), sum_sq);
                    sum_sq = sycl::fma(v.w(), v.w(), sum_sq);
                }
            } else {
                constexpr int N4 = D_MODEL / 4;
                const sycl::float4 * xg4 = reinterpret_cast<const sycl::float4 *>(xg);
                for (int32_t i4 = lid; i4 < N4; i4 += SG_SIZE) {
                    const sycl::float4 v = xg4[i4];
                    sum_sq = sycl::fma(v.x(), v.x(), sum_sq);
                    sum_sq = sycl::fma(v.y(), v.y(), sum_sq);
                    sum_sq = sycl::fma(v.z(), v.z(), sum_sq);
                    sum_sq = sycl::fma(v.w(), v.w(), sum_sq);
                }
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(sum_sq / static_cast<float>(D_MODEL) + RMS_EPS);

            constexpr int32_t nb32 = D_MODEL >> 5; // 64
            for (int32_t blk = 0; blk < nb32; ++blk) {
                const int32_t i0 = blk * 32 + lid * 2;
                const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(xg + i0);
                const sycl::float2 wv = *reinterpret_cast<const sycl::float2 *>(wg + i0);
                const float v0 = (xv.x() * inv) * wv.x();
                const float v1 = (xv.y() * inv) * wv.y();
                *reinterpret_cast<sycl::half2 *>(df + i0) = sycl::half2(static_cast<sycl::half>(v0), static_cast<sycl::half>(v1));
                quantize_block_q8_1_sg16(sg, lid, v0, v1, dst_q8 + static_cast<size_t>(g) * nb32 + blk);
            }
        });
}

inline void launch_hc_stream_mix_f16(
        sycl::queue & q,
        const sycl::half * xn_f16,
        const sycl::half * gate_f16,
        float * mixed_out,
        int32_t n_tokens,
        BlockQ8_1 * mixed_q8_out) {
    constexpr int BLKS_PER_TOK = D_MODEL / 32; // 64
    const int32_t total_blks = n_tokens * BLKS_PER_TOK;
    const size_t n_wgs = static_cast<size_t>((total_blks + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gs = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gs >= total_blks) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t   = gs / BLKS_PER_TOK;
            const int32_t blk = gs % BLKS_PER_TOK;
            const int32_t d0  = blk * 32 + lid * 2;
            const sycl::half * xnt = xn_f16   + static_cast<size_t>(t) * HC_DIM;
            const sycl::half * gt  = gate_f16 + static_cast<size_t>(t) * HC_DIM;
            float sum0 = 0.0f, sum1 = 0.0f;
            #pragma unroll
            for (int s = 0; s < HC_MULT; ++s) {
                const int32_t off = s * D_MODEL + d0;
                const sycl::half2 xnv = *reinterpret_cast<const sycl::half2 *>(xnt + off);
                const sycl::half2 gv  = *reinterpret_cast<const sycl::half2 *>(gt  + off);
                sum0 = sycl::fma(static_cast<float>(xnv.x()), sigmoid_dev(static_cast<float>(gv.x())), sum0);
                sum1 = sycl::fma(static_cast<float>(xnv.y()), sigmoid_dev(static_cast<float>(gv.y())), sum1);
            }
            const float v0 = sum0 * (1.0f / static_cast<float>(HC_MULT));
            const float v1 = sum1 * (1.0f / static_cast<float>(HC_MULT));
            *reinterpret_cast<sycl::float2 *>(mixed_out + static_cast<size_t>(t) * D_MODEL + d0) = sycl::float2(v0, v1);
            quantize_block_q8_1_sg16(sg, lid, v0, v1, mixed_q8_out + gs);
        });
}

inline void launch_hc_combine_add(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * inject,
        int32_t n_tokens) {
    // float4 vectorized: 1 thread processes 4 consecutive dims across all HC_MULT streams
    constexpr int D4 = D_MODEL / 4;
    const int32_t total = n_tokens * D4;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t t = idx / D4;
        const int32_t d4 = idx % D4;
        const sycl::float4 b = reinterpret_cast<const sycl::float4 *>(block_out + static_cast<size_t>(t) * D_MODEL)[d4];
        const float * inj = inject + static_cast<size_t>(t) * HC_MULT;
        sycl::float4 * rbase = reinterpret_cast<sycl::float4 *>(res_hc + static_cast<size_t>(t) * HC_DIM);
        #pragma unroll
        for (int s = 0; s < HC_MULT; ++s) {
            const float w = 2.0f * sigmoid_dev(inj[s]);
            sycl::float4 & dst = rbase[s * D4 + d4];
            dst = sycl::fma(sycl::float4(w), b, dst);
        }
    });
}

inline void launch_hc_combine_add_t1(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * extra_add,
        const float * inject) {
    const size_t global = static_cast<size_t>(D_MODEL);
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t d = static_cast<int32_t>(item.get_global_id(0));
        const float b = block_out[d] + (extra_add ? extra_add[d] : 0.0f);
        for (int s = 0; s < HC_MULT; ++s) {
            const float w = 2.0f * sigmoid_dev(inject[s]);
            res_hc[s * D_MODEL + d] = sycl::fma(w, b, res_hc[s * D_MODEL + d]);
        }
    });
}

inline void launch_hc_combine_rmsnorm_t1(
        sycl::queue & q,
        float * res_hc,
        const float * block_out,
        const float * extra_add,
        const float * inject,
        const float * norm_w,
        float * xn_out,
        BlockQ8_1 * xn_q8_out = nullptr) {
    constexpr int HC_WG = 256; // 16 SGs/WG per stream; each SG handles 4 contiguous 32-elem blocks
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(HC_WG / SG_SIZE), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(HC_MULT) * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int s     = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE; // 0..15
                const int lid   = static_cast<int>(sg.get_local_id()[0]);

                float * rs = res_hc + static_cast<size_t>(s) * D_MODEL;
                sycl::float2 r[4];
                const float w_inj = block_out ? (2.0f * sigmoid_dev(inject[s])) : 0.0f;
                const sycl::float2 wv(w_inj);
                float sq = 0.0f;

                for (int blk = 0; blk < 4; ++blk) {
                    const int32_t d = sg_id * 128 + blk * 32 + lid * 2;
                    sycl::float2 rv = *reinterpret_cast<const sycl::float2 *>(rs + d);
                    if (block_out) {
                        sycl::float2 bv = *reinterpret_cast<const sycl::float2 *>(block_out + d);
                        if (extra_add) {
                            bv += *reinterpret_cast<const sycl::float2 *>(extra_add + d);
                        }
                        rv = sycl::fma(wv, bv, rv);
                        *reinterpret_cast<sycl::float2 *>(rs + d) = rv;
                    }
                    r[blk] = rv;
                    sq = sycl::fma(rv.x(), rv.x(), sycl::fma(rv.y(), rv.y(), sq));
                }

                const float sg_sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                if (lid == 0) {
                    slm[sg_id] = sg_sq;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    const float tot = sycl::reduce_over_group(sg, slm[lid], sycl::plus<float>());
                    if (lid == 0) {
                        slm[0] = sycl::rsqrt(tot / static_cast<float>(D_MODEL) + RMS_EPS);
                    }
                }
                sycl::group_barrier(item.get_group());

                const sycl::float2 inv_v(slm[0]);
                const float * nws = norm_w + static_cast<size_t>(s) * D_MODEL;
                float * xns = xn_out + static_cast<size_t>(s) * D_MODEL;
                for (int blk = 0; blk < 4; ++blk) {
                    const int32_t d = sg_id * 128 + blk * 32 + lid * 2;
                    const sycl::float2 nw = *reinterpret_cast<const sycl::float2 *>(nws + d);
                    const sycl::float2 xn = (r[blk] * inv_v) * nw;
                    *reinterpret_cast<sycl::float2 *>(xns + d) = xn;
                    if (xn_q8_out) {
                        quantize_block_q8_1_sg16(sg, lid, xn.x(), xn.y(), xn_q8_out + s * 64 + sg_id * 4 + blk);
                    }
                }
            });
    });
}

inline void launch_hc_down_silu_inject_t1(
        sycl::queue & q,
        const uint8_t * w_down_inject,
        int32_t down_rows,
        bool has_inject,
        const float * xn,
        float * lo_silu,
        float * inject_out) {
    constexpr int SPLIT_K = 16;
    constexpr int HC_WG = SPLIT_K * SG_SIZE; // 256
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(down_rows) * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t row = static_cast<int32_t>(item.get_group(0));
                const int sg_id   = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid     = static_cast<int>(sg.get_local_id()[0]);

                float acc[1]{0.0f};
                row_dot_quant_sg16<GGMLType::Q8_0, 1>(
                    sg, w_down_inject + static_cast<size_t>(row) * Q8_ROW_BYTES,
                    xn, HC_DIM, HC_DIM, 0, 1, lid, sg_id, SPLIT_K, acc);
                const float sg_sum = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                if (lid == 0) {
                    slm[sg_id] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    const float tot = sycl::reduce_over_group(sg, slm[lid], sycl::plus<float>());
                    if (lid == 0) {
                        const float v = tot * (1.0f / static_cast<float>(HC_MULT));
                        if (row < HC_LOW_RANK) {
                            lo_silu[row] = silu_dev(v);
                        } else if (has_inject && inject_out) {
                            inject_out[row - HC_LOW_RANK] = v;
                        }
                    }
                }
            });
    });
}

inline void launch_hc_down_silu_inject_q8_t1(
        sycl::queue & q,
        const uint8_t * w_down_inject,
        int32_t down_rows,
        bool has_inject,
        const BlockQ8_1 * xn_q8,
        float * lo_silu,
        float * inject_out) {
    constexpr int SPLIT_K = 16;
    constexpr int HC_WG = SPLIT_K * SG_SIZE; // 256
    constexpr size_t Q8_ROW_BYTES = (HC_DIM / 32) * 36;
    const size_t n_wgs = static_cast<size_t>((down_rows + 1) / 2);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(2 * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * HC_WG, HC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t r0 = static_cast<int32_t>(item.get_group(0)) * 2;
                const int32_t r1 = (r0 + 1 < down_rows) ? (r0 + 1) : r0;
                const int sg_id  = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);

                float a0 = 0.0f, a1 = 0.0f;
                row_dot_quant_q8_1_2row_sg16<GGMLType::Q8_0>(
                    w_down_inject + static_cast<size_t>(r0) * Q8_ROW_BYTES,
                    w_down_inject + static_cast<size_t>(r1) * Q8_ROW_BYTES,
                    xn_q8, HC_DIM, lid, sg_id, SPLIT_K, a0, a1);
                const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                if (lid == 0) {
                    slm[sg_id]           = s0;
                    slm[SPLIT_K + sg_id] = s1;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id < 2) {
                    const int32_t row = r0 + sg_id;
                    const float tot = sycl::reduce_over_group(sg, slm[sg_id * SPLIT_K + lid], sycl::plus<float>());
                    if (lid == 0 && row < down_rows) {
                        const float v = tot * (1.0f / static_cast<float>(HC_MULT));
                        if (row < HC_LOW_RANK) {
                            lo_silu[row] = silu_dev(v);
                        } else if (has_inject && inject_out) {
                            inject_out[row - HC_LOW_RANK] = v;
                        }
                    }
                }
            });
    });
}

template <GGMLType UpType>
inline void launch_hc_up_stream_mix_q8_t1(
        sycl::queue & q,
        const uint8_t * w_up,
        const float * lo_silu,
        const float * xn,
        float * mixed_out,
        BlockQ8_1 * mixed_q8_out) {
    // 64 WGs x 256 threads (16 SGs/WG -> 2 cols/SG, 32 cols/WG, 2x occupancy + 2x SLM reuse)
    constexpr int MIX_WG = 256;
    constexpr int MIX_SGS = MIX_WG / SG_SIZE; // 16
    constexpr size_t UP_ROW_BYTES = (UpType == GGMLType::Q6_K) ? 212 : ((HC_LOW_RANK / 32) * 36);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_q8(sycl::range<1>(HC_LOW_RANK / 32), h);
        sycl::local_accessor<float, 1>     slm_mix(sycl::range<1>(MIX_SGS * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(D_MODEL / (MIX_SGS * 2)) * MIX_WG, MIX_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int wg_id = static_cast<int>(item.get_group(0));
                const int tid   = static_cast<int>(item.get_local_id(0));
                const int sg_id = tid / SG_SIZE; // 0..15
                const int lid   = static_cast<int>(sg.get_local_id()[0]);
                auto slm_ptr    = slm_q8.template get_multi_ptr<sycl::access::decorated::no>().get();

                if (sg_id < (HC_LOW_RANK / 32)) {
                    const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(lo_silu + sg_id * 32 + lid * 2);
                    quantize_block_q8_1_sg16(sg, lid, xv.x(), xv.y(), slm_ptr + sg_id);
                }
                sycl::group_barrier(item.get_group());

                const int32_t d0 = wg_id * (MIX_SGS * 2) + sg_id * 2;
                float mixed_sum0 = 0.0f, mixed_sum1 = 0.0f;
                for (int s = 0; s < HC_MULT; ++s) {
                    const uint8_t * rp0 = w_up + static_cast<size_t>(s * D_MODEL + d0) * UP_ROW_BYTES;
                    const uint8_t * rp1 = rp0 + UP_ROW_BYTES;
                    float a0 = 0.0f, a1 = 0.0f;
                    if constexpr (UpType == GGMLType::Q8_0) {
                        row_dot_quant_q8_1_2row_sg16<GGMLType::Q8_0>(rp0, rp1, slm_ptr, HC_LOW_RANK, lid, 0, 1, a0, a1);
                    } else {
                        a0 = row_dot_quant_q8_1_sg16<UpType>(rp0, slm_ptr, HC_LOW_RANK, lid, 0, 1);
                        a1 = row_dot_quant_q8_1_sg16<UpType>(rp1, slm_ptr, HC_LOW_RANK, lid, 0, 1);
                    }
                    const float g0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                    const float g1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                    if (lid == 0) {
                        const sycl::float2 xnv = *reinterpret_cast<const sycl::float2 *>(xn + s * D_MODEL + d0);
                        mixed_sum0 = sycl::fma(xnv.x(), sigmoid_dev(g0), mixed_sum0);
                        mixed_sum1 = sycl::fma(xnv.y(), sigmoid_dev(g1), mixed_sum1);
                    }
                }
                if (lid == 0) {
                    const float v0 = mixed_sum0 * (1.0f / static_cast<float>(HC_MULT));
                    const float v1 = mixed_sum1 * (1.0f / static_cast<float>(HC_MULT));
                    *reinterpret_cast<sycl::float2 *>(mixed_out + d0) = sycl::float2(v0, v1);
                    slm_mix[sg_id * 2 + 0] = v0;
                    slm_mix[sg_id * 2 + 1] = v1;
                }
                if (mixed_q8_out) {
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0) {
                        quantize_block_q8_1_sg16(sg, lid, slm_mix[lid * 2], slm_mix[lid * 2 + 1], mixed_q8_out + wg_id);
                    }
                }
            });
    });
}

template <GGMLType UpType>
inline void launch_hc_up_stream_mix_t1(
        sycl::queue & q,
        const uint8_t * w_up,
        const float * lo_silu,
        const float * xn,
        float * mixed_out) {
    const size_t n_wgs = static_cast<size_t>((D_MODEL + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t d = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (d >= D_MODEL) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            float mixed_sum = 0.0f;
            if constexpr (UpType == GGMLType::Q6_K) {
                const int nh     = lid >> 3;
                const int is     = (lid >> 2) & 1;
                const int l4     = lid & 3;
                const int l_base = is * 16 + l4 * 4;
                const int sc_sh  = is * 8;
                const float * xm = lo_silu + nh * 128 + l_base;
                const sycl::float4 x0 = *reinterpret_cast<const sycl::float4 *>(xm +  0);
                const sycl::float4 x1 = *reinterpret_cast<const sycl::float4 *>(xm + 32);
                const sycl::float4 x2 = *reinterpret_cast<const sycl::float4 *>(xm + 64);
                const sycl::float4 x3 = *reinterpret_cast<const sycl::float4 *>(xm + 96);

                auto dec4 = [](uint32_t qla_w, uint32_t qlb_w, uint32_t qhc_w, int sh,
                               float s0, float s1, float s2, float s3,
                               float & w0, float & w1, float & w2, float & w3) {
                    const uint32_t qla = (qla_w >> sh) & 0xFFu;
                    const uint32_t qlb = (qlb_w >> sh) & 0xFFu;
                    const uint32_t qhc = (qhc_w >> sh) & 0xFFu;
                    w0 = s0 * static_cast<float>(static_cast<int>((qla & 0x0Fu) | (((qhc >> 0) & 3u) << 4)) - 32);
                    w1 = s1 * static_cast<float>(static_cast<int>((qlb & 0x0Fu) | (((qhc >> 2) & 3u) << 4)) - 32);
                    w2 = s2 * static_cast<float>(static_cast<int>((qla >> 4)    | (((qhc >> 4) & 3u) << 4)) - 32);
                    w3 = s3 * static_cast<float>(static_cast<int>((qlb >> 4)    | (((qhc >> 6) & 3u) << 4)) - 32);
                };

                for (int s = 0; s < HC_MULT; ++s) {
                    const uint8_t * blk = w_up + static_cast<size_t>(s * D_MODEL + d) * 212;
                    const uint32_t dw = *reinterpret_cast<const uint32_t *>(blk + 208);
                    const float df = load_f16_from_u32(dw, 0);
                    const uint32_t sc03 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8);
                    const uint32_t sc47 = *reinterpret_cast<const uint32_t *>(blk + 192 + nh * 8 + 4);
                    const float s0 = df * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh +  0)) & 0xFFu));
                    const float s1 = df * static_cast<float>(static_cast<int8_t>((sc03 >> (sc_sh + 16)) & 0xFFu));
                    const float s2 = df * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh +  0)) & 0xFFu));
                    const float s3 = df * static_cast<float>(static_cast<int8_t>((sc47 >> (sc_sh + 16)) & 0xFFu));

                    const uint32_t qla4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base);
                    const uint32_t qlb4 = *reinterpret_cast<const uint32_t *>(blk + nh * 64 + l_base + 32);
                    const uint32_t qhc4 = *reinterpret_cast<const uint32_t *>(blk + 128 + nh * 32 + l_base);

                    float w00, w01, w02, w03, w10, w11, w12, w13, w20, w21, w22, w23, w30, w31, w32, w33;
                    dec4(qla4, qlb4, qhc4,  0, s0, s1, s2, s3, w00, w01, w02, w03);
                    dec4(qla4, qlb4, qhc4,  8, s0, s1, s2, s3, w10, w11, w12, w13);
                    dec4(qla4, qlb4, qhc4, 16, s0, s1, s2, s3, w20, w21, w22, w23);
                    dec4(qla4, qlb4, qhc4, 24, s0, s1, s2, s3, w30, w31, w32, w33);

                    float dot = 0.0f;
                    dot = sycl::fma(w00, x0.x(), sycl::fma(w10, x0.y(), sycl::fma(w20, x0.z(), sycl::fma(w30, x0.w(), dot))));
                    dot = sycl::fma(w01, x1.x(), sycl::fma(w11, x1.y(), sycl::fma(w21, x1.z(), sycl::fma(w31, x1.w(), dot))));
                    dot = sycl::fma(w02, x2.x(), sycl::fma(w12, x2.y(), sycl::fma(w22, x2.z(), sycl::fma(w32, x2.w(), dot))));
                    dot = sycl::fma(w03, x3.x(), sycl::fma(w13, x3.y(), sycl::fma(w23, x3.z(), sycl::fma(w33, x3.w(), dot))));
                    const float gate_s = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (lid == 0) {
                        mixed_sum = sycl::fma(xn[s * D_MODEL + d], sigmoid_dev(gate_s), mixed_sum);
                    }
                }
            } else {
                constexpr size_t Q8_ROW_BYTES = (HC_LOW_RANK / 32) * 36;
                for (int s = 0; s < HC_MULT; ++s) {
                    float acc[1]{0.0f};
                    row_dot_quant_sg16<GGMLType::Q8_0, 1>(
                        sg, w_up + static_cast<size_t>(s * D_MODEL + d) * Q8_ROW_BYTES,
                        lo_silu, HC_LOW_RANK, HC_LOW_RANK, 0, 1, lid, 0, 1, acc);
                    const float gate_s = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                    if (lid == 0) {
                        mixed_sum = sycl::fma(xn[s * D_MODEL + d], sigmoid_dev(gate_s), mixed_sum);
                    }
                }
            }
            if (lid == 0) {
                mixed_out[d] = mixed_sum * (1.0f / static_cast<float>(HC_MULT));
            }
        });
}

// ExactAccum: sum of products in two floats. The device has no double type; instead every
// product is split by an fma into its rounded value and its exact error, and the running sum keeps
// the rounding error of each addition in a second float. Relative error ~1e-14, and every lane
// sees the same elements in the same order in every kernel variant, so the reduced float is
// identical between implementations.
struct ExactAccum {
    float hi = 0.0f;
    float lo = 0.0f;
    inline void add(float a, float b) {
        const float p = a * b;
        const float e = sycl::fma(a, b, -p);
        const float t = hi + p;
        const float v = t - hi;
        lo += (hi - (t - v)) + (p - v) + e;
        hi = t;
    }
};
inline float reduce_exact(sycl::sub_group sg, const ExactAccum & acc) {
    const float h = sycl::reduce_over_group(sg, acc.hi, sycl::plus<float>());
    const float l = sycl::reduce_over_group(sg, acc.lo, sycl::plus<float>());
    return h + l;
}

// EXACT_DOT: the key . query sum without float rounding noise. The gate is
// sigmoid(sign(x) * sqrt(|x|)) whose derivative is unbounded at x = 0, so a rounding difference of
// 1e-7 in the sum comes out of the sqrt as ~1e-3 in the gate. For kernel validation
// (QWEN4_PLE_DOUBLE=1) both kernels under comparison take the exact sum and the tensors stay
// comparable at their own precision.
template <bool DOUBLE_DOT = false>
inline void launch_ple_gate(
        sycl::queue & q,
        const float * key,
        const float * query,
        const float * val,
        float * gated,
        int32_t n_tokens) {
    const int32_t n_streams = n_tokens * HC_MULT;
    const size_t n_wgs = static_cast<size_t>((n_streams + SGS_PER_WG - 1) / SGS_PER_WG);
    const float inv_sqrt_d = 1.0f / sycl::sqrt(static_cast<float>(D_MODEL));

    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gs = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gs >= n_streams) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t = gs / HC_MULT;

            const float * kt = key + static_cast<size_t>(gs) * D_MODEL;
            const float * qt = query + static_cast<size_t>(gs) * D_MODEL;
            const float * vt = val + static_cast<size_t>(t) * D_MODEL;
            float * gt       = gated + static_cast<size_t>(gs) * D_MODEL;

            float dot;
            if constexpr (DOUBLE_DOT) {
                ExactAccum sum;
                for (int32_t d = lid; d < D_MODEL; d += SG_SIZE) sum.add(kt[d], qt[d]);
                dot = reduce_exact(sg, sum) * inv_sqrt_d;
            } else {
                float sum = 0.0f;
                for (int32_t d = lid; d < D_MODEL; d += SG_SIZE) {
                    sum = sycl::fma(kt[d], qt[d], sum);
                }
                dot = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) * inv_sqrt_d;
            }
            const float sgn = (dot > 0.0f) ? 1.0f : ((dot < 0.0f) ? -1.0f : 0.0f);
            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
            const float g = sigmoid_dev(sgn * mag);

            for (int32_t d = lid; d < D_MODEL; d += SG_SIZE) {
                gt[d] = vt[d] * g;
            }
        });
}

inline void launch_ple_conv1d_silu_update_add(
        sycl::queue & q,
        const float * normed,
        const uint8_t * w_f16_bytes,
        float * conv_hist,
        const float * gated,
        float * conv_out,
        float * res_hc,
        int32_t n_tokens,
        float * first_hist = nullptr) {
    const size_t global = static_cast<size_t>(HC_DIM);
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t c = static_cast<int32_t>(item.get_global_id(0));
        const uint8_t * wc = w_f16_bytes + static_cast<size_t>(c * PLE_CONV_K) * 2;
        const auto load16 = [](const uint8_t * p) -> float {
            const uint16_t u = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
            return static_cast<float>(sycl::bit_cast<sycl::half>(u));
        };
        const float w0 = load16(wc + 0);
        const float w1 = load16(wc + 2);
        const float w2 = load16(wc + 4);
        const float w3 = load16(wc + 6);

        float h[PLE_CONV_HIST];
        for (int i = 0; i < PLE_CONV_HIST; ++i) {
            h[i] = conv_hist[i * HC_DIM + c];
        }

        for (int32_t t = 0; t < n_tokens; ++t) {
            const float cur = normed[t * HC_DIM + c];
            const float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * cur;
            const float cout = silu_dev(acc);
            const size_t off = static_cast<size_t>(t) * HC_DIM + c;
            conv_out[off] = cout;
            res_hc[off] += gated[off] + cout;

            for (int i = 0; i < PLE_CONV_HIST - 1; ++i) {
                h[i] = h[i + 1];
            }
            h[PLE_CONV_HIST - 1] = cur;
            if (first_hist && t == 0) {
                for (int i = 0; i < PLE_CONV_HIST; ++i) {
                    first_hist[i * HC_DIM + c] = h[i];
                }
            }
        }

        for (int i = 0; i < PLE_CONV_HIST; ++i) {
            conv_hist[i * HC_DIM + c] = h[i];
        }
    });
}

// ============================================================================
// DeltaNet Kernels (Dedicated zero-spill T=1 decode path + T>1 register path)
// ============================================================================

inline constexpr int SSM_CONV_RING      = 8;
inline constexpr int SSM_CONV_RING_MASK = SSM_CONV_RING - 1;

inline void launch_deltanet_conv_silu_update(
        sycl::queue & q,
        const float * qkvz,
        const float * conv_w,
        float * conv_hist,
        float * conv_out,
        int32_t n_tokens,
        int32_t ring_pos = 3,
        bool keep_ring = false) {
    const int32_t s0 = (ring_pos + SSM_CONV_RING - 3) & SSM_CONV_RING_MASK;
    const int32_t s1 = (ring_pos + SSM_CONV_RING - 2) & SSM_CONV_RING_MASK;
    const int32_t s2 = (ring_pos + SSM_CONV_RING - 1) & SSM_CONV_RING_MASK;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(SSM_CONV_DIM), WG_SIZE),
        [=](sycl::nd_item<1> item) {
            const int32_t c = static_cast<int32_t>(item.get_global_id(0));
            const float w0 = conv_w[c * 4 + 0];
            const float w1 = conv_w[c * 4 + 1];
            const float w2 = conv_w[c * 4 + 2];
            const float w3 = conv_w[c * 4 + 3];

            float h0 = conv_hist[static_cast<size_t>(s0) * SSM_CONV_DIM + c];
            float h1 = conv_hist[static_cast<size_t>(s1) * SSM_CONV_DIM + c];
            float h2 = conv_hist[static_cast<size_t>(s2) * SSM_CONV_DIM + c];

            for (int32_t t = 0; t < n_tokens; ++t) {
                const float cur = qkvz[static_cast<size_t>(t) * SSM_QKV_GATE_ROWS + c];
                const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
                conv_out[static_cast<size_t>(t) * SSM_CONV_DIM + c] = silu_dev(acc);
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }

            if (keep_ring) {
                // Two-token verification writes into the two free ring slots.
                conv_hist[static_cast<size_t>(ring_pos & SSM_CONV_RING_MASK) * SSM_CONV_DIM + c] = qkvz[c];
                conv_hist[static_cast<size_t>((ring_pos + 1) & SSM_CONV_RING_MASK) * SSM_CONV_DIM + c] = qkvz[SSM_QKV_GATE_ROWS + c];
            } else {
                conv_hist[0 * SSM_CONV_DIM + c] = h0;
                conv_hist[1 * SSM_CONV_DIM + c] = h1;
                conv_hist[2 * SSM_CONV_DIM + c] = h2;
            }
        });
}

inline void launch_gdn_qkvz_ba_q8_t1(
        sycl::queue & q,
        const uint8_t * attn_qkv_gate_w,
        const uint8_t * ssm_beta_alpha_w,
        const BlockQ8_1 * hc_mixed_q8,
        float * qkvz_out,
        float * ba_out) {
    constexpr int QKV_WGS = SSM_QKV_GATE_ROWS / (SGS_PER_WG * 2); // 12288 / 16 = 768 WGs
    constexpr int BA_ROWS = 2 * SSM_DT_RANK;                        // 64 WGs (SPLIT_K=8, 1 row/WG)
    constexpr size_t Q5_ROW_BYTES = (D_MODEL / 256) * 176;
    constexpr size_t Q8_ROW_BYTES = (D_MODEL / 32) * 36;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(SGS_PER_WG), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(QKV_WGS + BA_ROWS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t wg_id = static_cast<int32_t>(item.get_group(0));
                const int sg_id     = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid       = static_cast<int>(sg.get_local_id()[0]);

                if (wg_id < QKV_WGS) {
                    const int32_t r0 = (wg_id * SGS_PER_WG + sg_id) * 2;
                    float a0 = 0.0f, a1 = 0.0f;
                    row_dot_quant_q8_1_2row_sg16<GGMLType::Q5_K>(
                        attn_qkv_gate_w + static_cast<size_t>(r0) * Q5_ROW_BYTES,
                        attn_qkv_gate_w + static_cast<size_t>(r0 + 1) * Q5_ROW_BYTES,
                        hc_mixed_q8, D_MODEL, lid, 0, 1, a0, a1);
                    const float s0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                    const float s1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                    if (lid == 0) {
                        *reinterpret_cast<sycl::float2 *>(qkvz_out + r0) = sycl::float2(s0, s1);
                    }
                } else {
                    const int32_t r = wg_id - QKV_WGS;
                    const float acc = row_dot_quant_q8_1_sg16<GGMLType::Q8_0>(
                        ssm_beta_alpha_w + static_cast<size_t>(r) * Q8_ROW_BYTES,
                        hc_mixed_q8, D_MODEL, lid, sg_id, SGS_PER_WG);
                    const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                    if (lid == 0) slm[sg_id] = sg_sum;
                    sycl::group_barrier(item.get_group());
                    if (sg_id == 0 && lid == 0) {
                        float tot = 0.0f;
                        for (int s = 0; s < SGS_PER_WG; ++s) tot += slm[s];
                        ba_out[r] = tot;
                    }
                }
            });
    });
}

inline void launch_deltanet_l2_norm_qk(
        sycl::queue & q,
        float * conv_out,
        int32_t n_tokens) {
    const int32_t heads_per_tok = 2 * SSM_N_GROUP;
    const int32_t total_heads   = n_tokens * heads_per_tok;
    const size_t n_wgs          = static_cast<size_t>((total_heads + SGS_PER_WG - 1) / SGS_PER_WG);

    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gh = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gh >= total_heads) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            const int32_t t = gh / heads_per_tok;
            const int32_t h = gh % heads_per_tok;
            float * vec = conv_out + static_cast<size_t>(t) * SSM_CONV_DIM + h * SSM_D_STATE;

            float v[8];
            float sum_sq = 0.0f;
            for (int c = 0; c < 8; ++c) {
                const float val = vec[c * SG_SIZE + lid];
                v[c] = val;
                sum_sq = sycl::fma(val, val, sum_sq);
            }
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            const float inv = sycl::rsqrt(sum_sq + RMS_EPS);
            for (int c = 0; c < 8; ++c) {
                vec[c * SG_SIZE + lid] = v[c] * inv;
            }
        });
}

inline void launch_deltanet_conv_silu_l2norm_t1(
        sycl::queue & q,
        const float * qkvz,
        const float * conv_w,
        float * conv_hist,
        float * conv_out) {
    constexpr int N_HEADS = SSM_CONV_DIM / SSM_D_STATE; // 64
    const size_t n_wgs = static_cast<size_t>((N_HEADS + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t h = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (h >= N_HEADS) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            float v[8];
            float sum_sq = 0.0f;
            for (int i = 0; i < 8; ++i) {
                const int32_t c = h * SSM_D_STATE + i * SG_SIZE + lid;
                const float w0 = conv_w[c * 4 + 0];
                const float w1 = conv_w[c * 4 + 1];
                const float w2 = conv_w[c * 4 + 2];
                const float w3 = conv_w[c * 4 + 3];
                const float h0 = conv_hist[0 * SSM_CONV_DIM + c];
                const float h1 = conv_hist[1 * SSM_CONV_DIM + c];
                const float h2 = conv_hist[2 * SSM_CONV_DIM + c];
                const float cur = qkvz[c];
                const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
                const float s_val = silu_dev(acc);
                v[i] = s_val;
                sum_sq = sycl::fma(s_val, s_val, sum_sq);
                conv_hist[0 * SSM_CONV_DIM + c] = h1;
                conv_hist[1 * SSM_CONV_DIM + c] = h2;
                conv_hist[2 * SSM_CONV_DIM + c] = cur;
            }
            if (h < 2 * SSM_N_GROUP) {
                sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sum_sq + RMS_EPS);
                for (int i = 0; i < 8; ++i) {
                    v[i] *= inv;
                }
            }
            for (int i = 0; i < 8; ++i) {
                const int32_t c = h * SSM_D_STATE + i * SG_SIZE + lid;
                conv_out[c] = v[i];
            }
        });
}

template <bool SaveFirst>
inline void launch_deltanet_recurrent_prefill_raw(
        sycl::queue & q,
        const float * conv_out,
        const float * ba,
        const float * dt_bias,
        const float * ssm_a,
        float * ssm_state,
        float * attn_out,
        int32_t n_tokens,
        float * first_ssm) {
    constexpr int PRE_WG = 256; // 16 SGs/WG = 16 rows/WG -> 8 WGs/head = 256 WGs, zero spill
    constexpr int TB     = 8;
    const float q_scale  = 1.0f / sycl::sqrt(static_cast<float>(SSM_D_STATE));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_q(sycl::range<1>(TB * SSM_D_STATE), h);
        sycl::local_accessor<float, 1> slm_k(sycl::range<1>(TB * SSM_D_STATE), h);
        sycl::local_accessor<float, 1> slm_v(sycl::range<1>(TB * 16), h);
        sycl::local_accessor<float, 1> slm_o(sycl::range<1>(TB * 16), h);
        sycl::local_accessor<float, 1> slm_beta(sycl::range<1>(TB), h);
        sycl::local_accessor<float, 1> slm_decay(sycl::range<1>(TB), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(SSM_DT_RANK * 8) * PRE_WG, PRE_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t wg_id   = static_cast<int32_t>(item.get_group(0));
                const int32_t vh      = wg_id >> 3; // 0..31
                const int32_t row_blk = wg_id & 7;  // 0..7
                const int32_t tid     = static_cast<int32_t>(item.get_local_id(0));
                const int sg_id       = tid / SG_SIZE; // 0..15
                const int lid         = static_cast<int>(sg.get_local_id()[0]);

                const int32_t qh = vh % SSM_N_GROUP;
                const int32_t kh = vh % SSM_N_GROUP;
                const float dt_b = dt_bias[vh];
                const float sa   = ssm_a[vh];

                const int32_t j = row_blk * 16 + sg_id;
                float * S_vh = ssm_state + static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
                sycl::float4 * row4 = reinterpret_cast<sycl::float4 *>(S_vh + j * SSM_D_STATE);
                sycl::float4 s0 = row4[lid];
                sycl::float4 s1 = row4[16 + lid];

                const int i0 = lid * 4;
                const int i1 = 64 + lid * 4;

                for (int32_t t0 = 0; t0 < n_tokens; t0 += TB) {
                    const int32_t tb = sycl::min(TB, n_tokens - t0);
                    const int32_t total_qk = tb * SSM_D_STATE;
                    for (int32_t idx = tid; idx < total_qk; idx += PRE_WG) {
                        const int32_t dt = idx >> 7;
                        const int32_t d  = idx & 127;
                        const float * cptr = conv_out + static_cast<size_t>(t0 + dt) * SSM_CONV_DIM;
                        slm_q[idx] = cptr[qh * SSM_D_STATE + d];
                        slm_k[idx] = cptr[SSM_KEY_DIM + kh * SSM_D_STATE + d];
                    }
                    if (tid < tb * 16) {
                        const int32_t dt = tid >> 4;
                        const int32_t r  = tid & 15;
                        const float * cptr = conv_out + static_cast<size_t>(t0 + dt) * SSM_CONV_DIM;
                        slm_v[tid] = cptr[2 * SSM_KEY_DIM + vh * SSM_D_STATE + row_blk * 16 + r];
                    }
                    if (tid < tb) {
                        const float beta_raw  = ba[static_cast<size_t>(t0 + tid) * 2 * SSM_DT_RANK + vh];
                        const float alpha_raw = ba[static_cast<size_t>(t0 + tid) * 2 * SSM_DT_RANK + SSM_DT_RANK + vh];
                        slm_beta[tid] = sigmoid_dev(beta_raw);
                        const float a_dt = alpha_raw + dt_b;
                        const float sp   = (a_dt > 20.0f) ? a_dt : sycl::log1p(sycl::exp(a_dt));
                        slm_decay[tid] = sycl::exp(sp * sa);
                    }
                    sycl::group_barrier(item.get_group());

                    for (int dt = 0; dt < tb; ++dt) {
                        const int32_t base = dt * SSM_D_STATE;
                        const sycl::float4 k0(slm_k[base + i0 + 0], slm_k[base + i0 + 1], slm_k[base + i0 + 2], slm_k[base + i0 + 3]);
                        const sycl::float4 k1(slm_k[base + i1 + 0], slm_k[base + i1 + 1], slm_k[base + i1 + 2], slm_k[base + i1 + 3]);
                        const sycl::float4 q0(slm_q[base + i0 + 0], slm_q[base + i0 + 1], slm_q[base + i0 + 2], slm_q[base + i0 + 3]);
                        const sycl::float4 q1(slm_q[base + i1 + 0], slm_q[base + i1 + 1], slm_q[base + i1 + 2], slm_q[base + i1 + 3]);

                        const sycl::float4 dec_v(slm_decay[dt]);
                        s0 *= dec_v;
                        s1 *= dec_v;

                        const float dot_sk =
                            sycl::fma(s0.x(), k0.x(), sycl::fma(s0.y(), k0.y(), sycl::fma(s0.z(), k0.z(), sycl::fma(s0.w(), k0.w(),
                            sycl::fma(s1.x(), k1.x(), sycl::fma(s1.y(), k1.y(), sycl::fma(s1.z(), k1.z(), s1.w() * k1.w())))))));
                        const float sum_sk  = sycl::reduce_over_group(sg, dot_sk, sycl::plus<float>());
                        const float delta_j = (slm_v[dt * 16 + sg_id] - sum_sk) * slm_beta[dt];
                        const sycl::float4 del_v(delta_j);

                        s0 = sycl::fma(del_v, k0, s0);
                        s1 = sycl::fma(del_v, k1, s1);
                        if constexpr (SaveFirst) {
                            if (t0 == 0 && dt == 0) {
                                const size_t off = (static_cast<size_t>(vh) * SSM_D_STATE + j) * SSM_D_STATE;
                                sycl::float4 * first_row = reinterpret_cast<sycl::float4 *>(first_ssm + off);
                                first_row[lid] = s0;
                                first_row[16 + lid] = s1;
                            }
                        }

                        const float dot_sq =
                            sycl::fma(s0.x(), q0.x(), sycl::fma(s0.y(), q0.y(), sycl::fma(s0.z(), q0.z(), sycl::fma(s0.w(), q0.w(),
                            sycl::fma(s1.x(), q1.x(), sycl::fma(s1.y(), q1.y(), sycl::fma(s1.z(), q1.z(), s1.w() * q1.w())))))));
                        const float sum_sq = sycl::reduce_over_group(sg, dot_sq, sycl::plus<float>());
                        if (lid == 0) {
                            slm_o[dt * 16 + sg_id] = sum_sq * q_scale;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (tid < tb * 16) {
                        const int32_t dt = tid >> 4;
                        const int32_t r  = tid & 15;
                        attn_out[(static_cast<size_t>(t0 + dt) * SSM_VAL_DIM + vh * SSM_D_STATE + row_blk * 16 + r)] = slm_o[tid];
                    }
                    sycl::group_barrier(item.get_group());
                }

                row4[lid]      = s0;
                row4[16 + lid] = s1;
            });
    });
}

inline void launch_deltanet_rmsnorm_gate_batch(
        sycl::queue & q,
        const float * qkvz,
        const float * ssm_norm,
        float * attn_out,
        int32_t n_tokens,
        BlockQ8_1 * attn_out_q8 = nullptr) {
    const int32_t total_heads = n_tokens * SSM_DT_RANK;
    const size_t n_wgs = static_cast<size_t>((total_heads + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gh = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gh >= total_heads) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t  = gh / SSM_DT_RANK;
            const int32_t vh = gh % SSM_DT_RANK;

            float * od        = attn_out + static_cast<size_t>(t) * SSM_VAL_DIM + vh * SSM_D_STATE;
            const float * z_d = qkvz + static_cast<size_t>(t) * SSM_QKV_GATE_ROWS + SSM_CONV_DIM + vh * SSM_D_STATE;

            sycl::float2 r[4];
            float sq = 0.0f;
            for (int blk = 0; blk < 4; ++blk) {
                const int32_t d = blk * 32 + lid * 2;
                r[blk] = *reinterpret_cast<const sycl::float2 *>(od + d);
                sq = sycl::fma(r[blk].x(), r[blk].x(), sycl::fma(r[blk].y(), r[blk].y(), sq));
            }
            const float inv_rms = sycl::rsqrt(
                sycl::reduce_over_group(sg, sq, sycl::plus<float>()) / static_cast<float>(SSM_D_STATE) + RMS_EPS);

            BlockQ8_1 * q8_dst = attn_out_q8 ? (attn_out_q8 + static_cast<size_t>(t) * (SSM_VAL_DIM / 32) + vh * 4) : nullptr;
            for (int blk = 0; blk < 4; ++blk) {
                const int32_t d = blk * 32 + lid * 2;
                const sycl::float2 nw = *reinterpret_cast<const sycl::float2 *>(ssm_norm + d);
                const sycl::float2 zv = *reinterpret_cast<const sycl::float2 *>(z_d + d);
                const float o0 = ((r[blk].x() * inv_rms) * nw.x()) * sigmoid_dev(zv.x());
                const float o1 = ((r[blk].y() * inv_rms) * nw.y()) * sigmoid_dev(zv.y());
                *reinterpret_cast<sycl::float2 *>(od + d) = sycl::float2(o0, o1);
                if (q8_dst) {
                    quantize_block_q8_1_sg16(sg, lid, o0, o1, q8_dst + blk);
                }
            }
        });
}

inline void launch_deltanet_recurrent_fused(
        sycl::queue & q,
        const float * conv_out,
        const float * qkvz,
        const float * ba,
        const float * dt_bias,
        const float * ssm_a,
        const float * ssm_norm,
        float * ssm_state,
        float * attn_out,
        int32_t n_tokens,
        BlockQ8_1 * attn_out_q8 = nullptr,
        float * first_ssm = nullptr) {
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(SSM_D_STATE));

    if (n_tokens == 1) {
        // Zero-spill single-token streaming path: 32 WGs x 512 threads (32 SGs of 16 -> 1,024 SGs),
        // using sycl::float4 coalesced state loads/stores (4 rows/SG, 1 row at a time).
        constexpr int DEC_WG = 512;
        q.submit([&](sycl::handler & h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(5 * SSM_D_STATE), h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(SSM_DT_RANK) * DEC_WG, DEC_WG),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    auto sg = item.get_sub_group();
                    const int32_t vh  = static_cast<int32_t>(item.get_group(0));
                    const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
                    const int sg_id   = tid / SG_SIZE; // 0..31
                    const int lid     = static_cast<int>(sg.get_local_id()[0]);

                    const int32_t qh = vh % SSM_N_GROUP;
                    const int32_t kh = vh % SSM_N_GROUP;

                    if (tid < 128) {
                        slm[0 + tid] = conv_out[qh * SSM_D_STATE + tid];
                    } else if (tid < 256) {
                        const int idx = tid - 128;
                        slm[128 + idx] = conv_out[SSM_KEY_DIM + kh * SSM_D_STATE + idx];
                    } else if (tid < 384) {
                        const int idx = tid - 256;
                        slm[256 + idx] = conv_out[2 * SSM_KEY_DIM + vh * SSM_D_STATE + idx];
                    } else {
                        const int idx = tid - 384;
                        slm[384 + idx] = ssm_norm[idx];
                    }
                    sycl::group_barrier(item.get_group());

                    const float beta_val = sigmoid_dev(ba[vh]);
                    const float a_dt     = ba[SSM_DT_RANK + vh] + dt_bias[vh];
                    const float sp       = (a_dt > 20.0f) ? a_dt : sycl::log1p(sycl::exp(a_dt));
                    const float decay    = sycl::exp(sp * ssm_a[vh]);

                    const int i0 = lid * 4;
                    const int i1 = 64 + lid * 4;
                    const sycl::float4 q0(slm[0 + i0 + 0], slm[0 + i0 + 1], slm[0 + i0 + 2], slm[0 + i0 + 3]);
                    const sycl::float4 q1(slm[0 + i1 + 0], slm[0 + i1 + 1], slm[0 + i1 + 2], slm[0 + i1 + 3]);
                    const sycl::float4 k0(slm[128 + i0 + 0], slm[128 + i0 + 1], slm[128 + i0 + 2], slm[128 + i0 + 3]);
                    const sycl::float4 k1(slm[128 + i1 + 0], slm[128 + i1 + 1], slm[128 + i1 + 2], slm[128 + i1 + 3]);
                    const sycl::float4 dec_v(decay);

                    float * S_vh = ssm_state + static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
                    for (int r = 0; r < 4; ++r) {
                        const int32_t j = sg_id * 4 + r;
                        sycl::float4 * row4 = reinterpret_cast<sycl::float4 *>(S_vh + j * SSM_D_STATE);
                        sycl::float4 s0 = row4[lid] * dec_v;
                        sycl::float4 s1 = row4[16 + lid] * dec_v;

                        const float dot_sk =
                            sycl::fma(s0.x(), k0.x(), sycl::fma(s0.y(), k0.y(), sycl::fma(s0.z(), k0.z(), sycl::fma(s0.w(), k0.w(),
                            sycl::fma(s1.x(), k1.x(), sycl::fma(s1.y(), k1.y(), sycl::fma(s1.z(), k1.z(), s1.w() * k1.w())))))));
                        const float sum_sk  = sycl::reduce_over_group(sg, dot_sk, sycl::plus<float>());
                        const float delta_j = (slm[256 + j] - sum_sk) * beta_val;
                        const sycl::float4 del_v(delta_j);

                        s0 = sycl::fma(del_v, k0, s0);
                        s1 = sycl::fma(del_v, k1, s1);
                        row4[lid]      = s0;
                        row4[16 + lid] = s1;

                        const float dot_sq =
                            sycl::fma(s0.x(), q0.x(), sycl::fma(s0.y(), q0.y(), sycl::fma(s0.z(), q0.z(), sycl::fma(s0.w(), q0.w(),
                            sycl::fma(s1.x(), q1.x(), sycl::fma(s1.y(), q1.y(), sycl::fma(s1.z(), q1.z(), s1.w() * q1.w())))))));
                        const float sum_sq = sycl::reduce_over_group(sg, dot_sq, sycl::plus<float>());
                        if (lid == 0) {
                            slm[512 + j] = sum_sq * q_scale;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (sg_id == 0) {
                        const sycl::float4 o0(slm[512 + i0 + 0], slm[512 + i0 + 1], slm[512 + i0 + 2], slm[512 + i0 + 3]);
                        const sycl::float4 o1(slm[512 + i1 + 0], slm[512 + i1 + 1], slm[512 + i1 + 2], slm[512 + i1 + 3]);
                        const float sq_norm =
                            (o0.x() * o0.x() + o0.y() * o0.y() + o0.z() * o0.z() + o0.w() * o0.w()) +
                            (o1.x() * o1.x() + o1.y() * o1.y() + o1.z() * o1.z() + o1.w() * o1.w());
                        const float inv_rms = sycl::rsqrt(
                            sycl::reduce_over_group(sg, sq_norm, sycl::plus<float>()) / static_cast<float>(SSM_D_STATE) + RMS_EPS);
                        if (lid == 0) {
                            slm[0] = inv_rms;
                        }
                    }
                    sycl::group_barrier(item.get_group());

                    if (sg_id < 4) {
                        const float inv_rms = slm[0];
                        const float * z_d = qkvz + SSM_CONV_DIM + vh * SSM_D_STATE;
                        float * out_d     = attn_out + vh * SSM_D_STATE;
                        const int32_t idx0 = sg_id * 32 + lid * 2;
                        const int32_t idx1 = idx0 + 1;
                        const float val0 = ((slm[512 + idx0] * inv_rms) * slm[384 + idx0]) * sigmoid_dev(z_d[idx0]);
                        const float val1 = ((slm[512 + idx1] * inv_rms) * slm[384 + idx1]) * sigmoid_dev(z_d[idx1]);
                        *reinterpret_cast<sycl::float2 *>(out_d + idx0) = sycl::float2(val0, val1);
                        if (attn_out_q8) {
                            quantize_block_q8_1_sg16(sg, lid, val0, val1, attn_out_q8 + vh * 4 + sg_id);
                        }
                    }
                });
        });
        return;
    }

    if (first_ssm) {
        launch_deltanet_recurrent_prefill_raw<true>(q, conv_out, ba, dt_bias, ssm_a,
                                                   ssm_state, attn_out, n_tokens, first_ssm);
    } else {
        launch_deltanet_recurrent_prefill_raw<false>(q, conv_out, ba, dt_bias, ssm_a,
                                                    ssm_state, attn_out, n_tokens, nullptr);
    }
    launch_deltanet_rmsnorm_gate_batch(q, qkvz, ssm_norm, attn_out, n_tokens, attn_out_q8);
}

inline void launch_deltanet_conv_recurrent_t1(
        sycl::queue & q,
        const float * qkvz,
        const float * ba,
        const float * conv_w,
        const float * dt_bias,
        const float * ssm_a,
        const float * ssm_norm,
        float * conv_hist_ring4,
        int32_t ring_pos,
        float * ssm_state,
        float * attn_out,
        BlockQ8_1 * attn_out_q8 = nullptr,
        const int32_t * ring_pos_dev = nullptr) {
    constexpr int DEC_WG = 256; // 16 SGs/WG -> 8 rows/SG, zero-spill streaming float4
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(SSM_D_STATE));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(5 * SSM_D_STATE), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(SSM_DT_RANK) * DEC_WG, DEC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                // A command graph bakes the arguments, so the ring position comes from device memory there.
                const int32_t rp = ring_pos_dev ? ring_pos_dev[0] : ring_pos;
                const int32_t s0 = (rp + SSM_CONV_RING - 3) & SSM_CONV_RING_MASK;
                const int32_t s1 = (rp + SSM_CONV_RING - 2) & SSM_CONV_RING_MASK;
                const int32_t s2 = (rp + SSM_CONV_RING - 1) & SSM_CONV_RING_MASK;
                const int32_t sw = rp & SSM_CONV_RING_MASK;
                auto sg = item.get_sub_group();
                const int32_t vh  = static_cast<int32_t>(item.get_group(0));
                const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
                const int sg_id   = tid / SG_SIZE; // 0..15
                const int lid     = static_cast<int>(sg.get_local_id()[0]);
                const int32_t qh  = vh % SSM_N_GROUP;
                const int32_t kh  = vh % SSM_N_GROUP;
                const bool write_qk_ring = vh < SSM_N_GROUP;
                const bool write_v_ring  = true;

                auto eval_conv_chan = [&](int32_t c, bool write_ring) -> float {
                    const float w0 = conv_w[c * 4 + 0];
                    const float w1 = conv_w[c * 4 + 1];
                    const float w2 = conv_w[c * 4 + 2];
                    const float w3 = conv_w[c * 4 + 3];
                    const float h0 = conv_hist_ring4[static_cast<size_t>(s0) * SSM_CONV_DIM + c];
                    const float h1 = conv_hist_ring4[static_cast<size_t>(s1) * SSM_CONV_DIM + c];
                    const float h2 = conv_hist_ring4[static_cast<size_t>(s2) * SSM_CONV_DIM + c];
                    const float cur = qkvz[c];
                    const float acc = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur;
                    if (write_ring) {
                        conv_hist_ring4[static_cast<size_t>(sw) * SSM_CONV_DIM + c] = cur;
                    }
                    return silu_dev(acc);
                };

                if (tid < 128) {
                    slm[0 + tid] = eval_conv_chan(qh * SSM_D_STATE + tid, write_qk_ring);
                    slm[256 + tid] = eval_conv_chan(2 * SSM_KEY_DIM + vh * SSM_D_STATE + tid, write_v_ring);
                } else {
                    const int idx = tid - 128;
                    slm[128 + idx] = eval_conv_chan(SSM_KEY_DIM + kh * SSM_D_STATE + idx, write_qk_ring);
                    slm[384 + idx] = ssm_norm[idx];
                }
                sycl::group_barrier(item.get_group());

                if (sg_id < 2) {
                    const int base = sg_id * 128;
                    float lv[8];
                    float sq = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        const float x = slm[base + i * SG_SIZE + lid];
                        lv[i] = x;
                        sq = sycl::fma(x, x, sq);
                    }
                    sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                    const float inv = sycl::rsqrt(sq + RMS_EPS);
                    for (int i = 0; i < 8; ++i) {
                        slm[base + i * SG_SIZE + lid] = lv[i] * inv;
                    }
                }
                sycl::group_barrier(item.get_group());

                const float beta_val = sigmoid_dev(ba[vh]);
                const float a_dt     = ba[SSM_DT_RANK + vh] + dt_bias[vh];
                const float sp       = (a_dt > 20.0f) ? a_dt : sycl::log1p(sycl::exp(a_dt));
                const float decay    = sycl::exp(sp * ssm_a[vh]);

                const int i0 = lid * 4;
                const int i1 = 64 + lid * 4;
                const sycl::float4 q0(slm[0 + i0 + 0], slm[0 + i0 + 1], slm[0 + i0 + 2], slm[0 + i0 + 3]);
                const sycl::float4 q1(slm[0 + i1 + 0], slm[0 + i1 + 1], slm[0 + i1 + 2], slm[0 + i1 + 3]);
                const sycl::float4 k0(slm[128 + i0 + 0], slm[128 + i0 + 1], slm[128 + i0 + 2], slm[128 + i0 + 3]);
                const sycl::float4 k1(slm[128 + i1 + 0], slm[128 + i1 + 1], slm[128 + i1 + 2], slm[128 + i1 + 3]);
                const sycl::float4 dec_v(decay);

                float * S_vh = ssm_state + static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
                constexpr int ROWS_PER_SG = 8;
                for (int r = 0; r < ROWS_PER_SG; ++r) {
                    const int32_t j = sg_id * ROWS_PER_SG + r;
                    sycl::float4 * row4 = reinterpret_cast<sycl::float4 *>(S_vh + j * SSM_D_STATE);
                    sycl::float4 sv0 = row4[lid] * dec_v;
                    sycl::float4 sv1 = row4[16 + lid] * dec_v;

                    const float dot_sk =
                        sycl::fma(sv0.x(), k0.x(), sycl::fma(sv0.y(), k0.y(), sycl::fma(sv0.z(), k0.z(), sycl::fma(sv0.w(), k0.w(),
                        sycl::fma(sv1.x(), k1.x(), sycl::fma(sv1.y(), k1.y(), sycl::fma(sv1.z(), k1.z(), sv1.w() * k1.w())))))));
                    const float sum_sk  = sycl::reduce_over_group(sg, dot_sk, sycl::plus<float>());
                    const float delta_j = (slm[256 + j] - sum_sk) * beta_val;
                    const sycl::float4 del_v(delta_j);

                    sv0 = sycl::fma(del_v, k0, sv0);
                    sv1 = sycl::fma(del_v, k1, sv1);
                    row4[lid]      = sv0;
                    row4[16 + lid] = sv1;

                    const float dot_sq =
                        sycl::fma(sv0.x(), q0.x(), sycl::fma(sv0.y(), q0.y(), sycl::fma(sv0.z(), q0.z(), sycl::fma(sv0.w(), q0.w(),
                        sycl::fma(sv1.x(), q1.x(), sycl::fma(sv1.y(), q1.y(), sycl::fma(sv1.z(), q1.z(), sv1.w() * q1.w())))))));
                    const float sum_sq = sycl::reduce_over_group(sg, dot_sq, sycl::plus<float>());
                    if (lid == 0) {
                        slm[512 + j] = sum_sq * q_scale;
                    }
                }
                sycl::group_barrier(item.get_group());

                if (sg_id == 0) {
                    const sycl::float4 o0(slm[512 + i0 + 0], slm[512 + i0 + 1], slm[512 + i0 + 2], slm[512 + i0 + 3]);
                    const sycl::float4 o1(slm[512 + i1 + 0], slm[512 + i1 + 1], slm[512 + i1 + 2], slm[512 + i1 + 3]);
                    const float sq_norm =
                        (o0.x() * o0.x() + o0.y() * o0.y() + o0.z() * o0.z() + o0.w() * o0.w()) +
                        (o1.x() * o1.x() + o1.y() * o1.y() + o1.z() * o1.z() + o1.w() * o1.w());
                    const float inv_rms = sycl::rsqrt(
                        sycl::reduce_over_group(sg, sq_norm, sycl::plus<float>()) / static_cast<float>(SSM_D_STATE) + RMS_EPS);
                    if (lid == 0) {
                        slm[0] = inv_rms;
                    }
                }
                sycl::group_barrier(item.get_group());

                if (sg_id < 4) {
                    const float inv_rms = slm[0];
                    const float * z_d = qkvz + SSM_CONV_DIM + vh * SSM_D_STATE;
                    float * out_d     = attn_out + vh * SSM_D_STATE;
                    const int32_t idx0 = sg_id * 32 + lid * 2;
                    const int32_t idx1 = idx0 + 1;
                    const float val0 = ((slm[512 + idx0] * inv_rms) * slm[384 + idx0]) * sigmoid_dev(z_d[idx0]);
                    const float val1 = ((slm[512 + idx1] * inv_rms) * slm[384 + idx1]) * sigmoid_dev(z_d[idx1]);
                    *reinterpret_cast<sycl::float2 *>(out_d + idx0) = sycl::float2(val0, val1);
                    if (attn_out_q8) {
                        quantize_block_q8_1_sg16(sg, lid, val0, val1, attn_out_q8 + vh * 4 + sg_id);
                    }
                }
            });
    });
}

// Two-token fused DeltaNet conv + recurrent + first-token state checkpoint (bit-exact with
// two launch_deltanet_conv_recurrent_t1 calls and the intermediate ssm_state -> first_ssm copy).
// Reads ssm_state ONCE per layer, updates token 0 in registers, writes the checkpoint to
// first_ssm_state, updates token 1 in registers, and writes the final state back to ssm_state.
// Uses the 8-slot conv ring so both writes (rp&7, (rp+1)&7) are disjoint from all reads.
inline void launch_deltanet_conv_recurrent_t2(
        sycl::queue & q,
        const float * qkvz,         // [2][SSM_QKV_GATE_ROWS]
        const float * ba,           // [2][2 * SSM_DT_RANK]
        const float * conv_w,
        const float * dt_bias,
        const float * ssm_a,
        const float * ssm_norm,
        float * conv_hist_ring8,
        int32_t ring_pos,
        float * ssm_state,
        float * first_ssm_state,    // optional checkpoint of state after token 0
        float * attn_out,           // [2][SSM_VAL_DIM]
        BlockQ8_1 * attn_out_q8 = nullptr, // [2][SSM_VAL_DIM / 32]
        const int32_t * ring_pos_dev = nullptr) {
    constexpr int DEC_WG = 256;
    const float q_scale = 1.0f / sycl::sqrt(static_cast<float>(SSM_D_STATE));

    q.submit([&](sycl::handler & h) {
        // 0:q0, 128:k0, 256:q1, 384:k1, 512:v0, 640:v1, 768:norm, 896:o0, 1024:o1
        sycl::local_accessor<float, 1> slm(sycl::range<1>(9 * SSM_D_STATE), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(SSM_DT_RANK) * DEC_WG, DEC_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t rp  = ring_pos_dev ? ring_pos_dev[0] : ring_pos;
                const int32_t s0  = (rp + SSM_CONV_RING - 3) & SSM_CONV_RING_MASK;
                const int32_t s1  = (rp + SSM_CONV_RING - 2) & SSM_CONV_RING_MASK;
                const int32_t s2  = (rp + SSM_CONV_RING - 1) & SSM_CONV_RING_MASK;
                const int32_t sw0 = rp & SSM_CONV_RING_MASK;
                const int32_t sw1 = (rp + 1) & SSM_CONV_RING_MASK;
                auto sg = item.get_sub_group();
                const int32_t vh  = static_cast<int32_t>(item.get_group(0));
                const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
                const int sg_id   = tid / SG_SIZE; // 0..15
                const int lid     = static_cast<int>(sg.get_local_id()[0]);
                const int32_t qh  = vh % SSM_N_GROUP;
                const int32_t kh  = vh % SSM_N_GROUP;
                const bool write_qk_ring = vh < SSM_N_GROUP;

                const float * qkvz0 = qkvz;
                const float * qkvz1 = qkvz + SSM_QKV_GATE_ROWS;

                auto eval_conv_chan2 = [&](int32_t c, bool write_ring, float & o0, float & o1) {
                    const float w0 = conv_w[c * 4 + 0];
                    const float w1 = conv_w[c * 4 + 1];
                    const float w2 = conv_w[c * 4 + 2];
                    const float w3 = conv_w[c * 4 + 3];
                    const float h0 = conv_hist_ring8[static_cast<size_t>(s0) * SSM_CONV_DIM + c];
                    const float h1 = conv_hist_ring8[static_cast<size_t>(s1) * SSM_CONV_DIM + c];
                    const float h2 = conv_hist_ring8[static_cast<size_t>(s2) * SSM_CONV_DIM + c];
                    const float cur0 = qkvz0[c];
                    const float cur1 = qkvz1[c];
                    const float acc0 = w0 * h0 + w1 * h1 + w2 * h2 + w3 * cur0;
                    const float acc1 = w0 * h1 + w1 * h2 + w2 * cur0 + w3 * cur1;
                    if (write_ring) {
                        conv_hist_ring8[static_cast<size_t>(sw0) * SSM_CONV_DIM + c] = cur0;
                        conv_hist_ring8[static_cast<size_t>(sw1) * SSM_CONV_DIM + c] = cur1;
                    }
                    o0 = silu_dev(acc0);
                    o1 = silu_dev(acc1);
                };

                if (tid < 128) {
                    float a0, a1, b0, b1;
                    eval_conv_chan2(qh * SSM_D_STATE + tid, write_qk_ring, a0, a1);
                    eval_conv_chan2(2 * SSM_KEY_DIM + vh * SSM_D_STATE + tid, true, b0, b1);
                    slm[0 + tid]   = a0;
                    slm[256 + tid] = a1;
                    slm[512 + tid] = b0;
                    slm[640 + tid] = b1;
                } else {
                    const int idx = tid - 128;
                    float k0v, k1v;
                    eval_conv_chan2(SSM_KEY_DIM + kh * SSM_D_STATE + idx, write_qk_ring, k0v, k1v);
                    slm[128 + idx] = k0v;
                    slm[384 + idx] = k1v;
                    slm[768 + idx] = ssm_norm[idx];
                }
                sycl::group_barrier(item.get_group());

                // L2-norm q0, k0, q1, k1 in parallel across 4 sub-groups
                if (sg_id < 4) {
                    const int base = sg_id * 128;
                    float lv[8];
                    float sq = 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        const float x = slm[base + i * SG_SIZE + lid];
                        lv[i] = x;
                        sq = sycl::fma(x, x, sq);
                    }
                    sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                    const float inv = sycl::rsqrt(sq + RMS_EPS);
                    for (int i = 0; i < 8; ++i) {
                        slm[base + i * SG_SIZE + lid] = lv[i] * inv;
                    }
                }
                sycl::group_barrier(item.get_group());

                const float * ba0 = ba;
                const float * ba1 = ba + 2 * SSM_DT_RANK;
                const float dtb = dt_bias[vh];
                const float sa  = ssm_a[vh];
                const float beta0 = sigmoid_dev(ba0[vh]);
                const float a_dt0 = ba0[SSM_DT_RANK + vh] + dtb;
                const float sp0   = (a_dt0 > 20.0f) ? a_dt0 : sycl::log1p(sycl::exp(a_dt0));
                const float dec0  = sycl::exp(sp0 * sa);

                const float beta1 = sigmoid_dev(ba1[vh]);
                const float a_dt1 = ba1[SSM_DT_RANK + vh] + dtb;
                const float sp1   = (a_dt1 > 20.0f) ? a_dt1 : sycl::log1p(sycl::exp(a_dt1));
                const float dec1  = sycl::exp(sp1 * sa);

                const int i0 = lid * 4;
                const int i1 = 64 + lid * 4;
                const sycl::float4 q0a(slm[0 + i0 + 0], slm[0 + i0 + 1], slm[0 + i0 + 2], slm[0 + i0 + 3]);
                const sycl::float4 q0b(slm[0 + i1 + 0], slm[0 + i1 + 1], slm[0 + i1 + 2], slm[0 + i1 + 3]);
                const sycl::float4 k0a(slm[128 + i0 + 0], slm[128 + i0 + 1], slm[128 + i0 + 2], slm[128 + i0 + 3]);
                const sycl::float4 k0b(slm[128 + i1 + 0], slm[128 + i1 + 1], slm[128 + i1 + 2], slm[128 + i1 + 3]);
                const sycl::float4 q1a(slm[256 + i0 + 0], slm[256 + i0 + 1], slm[256 + i0 + 2], slm[256 + i0 + 3]);
                const sycl::float4 q1b(slm[256 + i1 + 0], slm[256 + i1 + 1], slm[256 + i1 + 2], slm[256 + i1 + 3]);
                const sycl::float4 k1a(slm[384 + i0 + 0], slm[384 + i0 + 1], slm[384 + i0 + 2], slm[384 + i0 + 3]);
                const sycl::float4 k1b(slm[384 + i1 + 0], slm[384 + i1 + 1], slm[384 + i1 + 2], slm[384 + i1 + 3]);
                const sycl::float4 dec0_v(dec0);
                const sycl::float4 dec1_v(dec1);

                const size_t vh_off = static_cast<size_t>(vh) * SSM_D_STATE * SSM_D_STATE;
                float * S_vh = ssm_state + vh_off;
                float * F_vh = first_ssm_state ? (first_ssm_state + vh_off) : nullptr;
                constexpr int ROWS_PER_SG = 8;
                for (int r = 0; r < ROWS_PER_SG; ++r) {
                    const int32_t j = sg_id * ROWS_PER_SG + r;
                    sycl::float4 * row4 = reinterpret_cast<sycl::float4 *>(S_vh + j * SSM_D_STATE);
                    sycl::float4 sv0 = row4[lid] * dec0_v;
                    sycl::float4 sv1 = row4[16 + lid] * dec0_v;

                    // Token 0
                    const float dot_sk0 =
                        sycl::fma(sv0.x(), k0a.x(), sycl::fma(sv0.y(), k0a.y(), sycl::fma(sv0.z(), k0a.z(), sycl::fma(sv0.w(), k0a.w(),
                        sycl::fma(sv1.x(), k0b.x(), sycl::fma(sv1.y(), k0b.y(), sycl::fma(sv1.z(), k0b.z(), sv1.w() * k0b.w())))))));
                    const float sum_sk0 = sycl::reduce_over_group(sg, dot_sk0, sycl::plus<float>());
                    const sycl::float4 del0_v((slm[512 + j] - sum_sk0) * beta0);
                    sv0 = sycl::fma(del0_v, k0a, sv0);
                    sv1 = sycl::fma(del0_v, k0b, sv1);
                    if (F_vh) {
                        sycl::float4 * frow4 = reinterpret_cast<sycl::float4 *>(F_vh + j * SSM_D_STATE);
                        frow4[lid]      = sv0;
                        frow4[16 + lid] = sv1;
                    }
                    const float dot_sq0 =
                        sycl::fma(sv0.x(), q0a.x(), sycl::fma(sv0.y(), q0a.y(), sycl::fma(sv0.z(), q0a.z(), sycl::fma(sv0.w(), q0a.w(),
                        sycl::fma(sv1.x(), q0b.x(), sycl::fma(sv1.y(), q0b.y(), sycl::fma(sv1.z(), q0b.z(), sv1.w() * q0b.w())))))));
                    const float sum_sq0 = sycl::reduce_over_group(sg, dot_sq0, sycl::plus<float>());
                    if (lid == 0) slm[896 + j] = sum_sq0 * q_scale;

                    // Token 1 (in-register continuation from token 0's updated state)
                    sv0 = sv0 * dec1_v;
                    sv1 = sv1 * dec1_v;
                    const float dot_sk1 =
                        sycl::fma(sv0.x(), k1a.x(), sycl::fma(sv0.y(), k1a.y(), sycl::fma(sv0.z(), k1a.z(), sycl::fma(sv0.w(), k1a.w(),
                        sycl::fma(sv1.x(), k1b.x(), sycl::fma(sv1.y(), k1b.y(), sycl::fma(sv1.z(), k1b.z(), sv1.w() * k1b.w())))))));
                    const float sum_sk1 = sycl::reduce_over_group(sg, dot_sk1, sycl::plus<float>());
                    const sycl::float4 del1_v((slm[640 + j] - sum_sk1) * beta1);
                    sv0 = sycl::fma(del1_v, k1a, sv0);
                    sv1 = sycl::fma(del1_v, k1b, sv1);
                    row4[lid]      = sv0;
                    row4[16 + lid] = sv1;
                    const float dot_sq1 =
                        sycl::fma(sv0.x(), q1a.x(), sycl::fma(sv0.y(), q1a.y(), sycl::fma(sv0.z(), q1a.z(), sycl::fma(sv0.w(), q1a.w(),
                        sycl::fma(sv1.x(), q1b.x(), sycl::fma(sv1.y(), q1b.y(), sycl::fma(sv1.z(), q1b.z(), sv1.w() * q1b.w())))))));
                    const float sum_sq1 = sycl::reduce_over_group(sg, dot_sq1, sycl::plus<float>());
                    if (lid == 0) slm[1024 + j] = sum_sq1 * q_scale;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id < 2) {
                    const int obase = 896 + sg_id * 128;
                    const sycl::float4 o0(slm[obase + i0 + 0], slm[obase + i0 + 1], slm[obase + i0 + 2], slm[obase + i0 + 3]);
                    const sycl::float4 o1(slm[obase + i1 + 0], slm[obase + i1 + 1], slm[obase + i1 + 2], slm[obase + i1 + 3]);
                    const float sq_norm =
                        (o0.x() * o0.x() + o0.y() * o0.y() + o0.z() * o0.z() + o0.w() * o0.w()) +
                        (o1.x() * o1.x() + o1.y() * o1.y() + o1.z() * o1.z() + o1.w() * o1.w());
                    const float inv_rms = sycl::rsqrt(
                        sycl::reduce_over_group(sg, sq_norm, sycl::plus<float>()) / static_cast<float>(SSM_D_STATE) + RMS_EPS);
                    if (lid == 0) slm[sg_id] = inv_rms;
                }
                sycl::group_barrier(item.get_group());

                if (sg_id < 8) {
                    const int tok = sg_id >> 2;
                    const int s4  = sg_id & 3;
                    const float inv_rms = slm[tok];
                    const float * z_d = (tok ? qkvz1 : qkvz0) + SSM_CONV_DIM + vh * SSM_D_STATE;
                    float * out_d     = attn_out + static_cast<size_t>(tok) * SSM_VAL_DIM + vh * SSM_D_STATE;
                    const int obase   = 896 + tok * 128;
                    const int32_t idx0 = s4 * 32 + lid * 2;
                    const int32_t idx1 = idx0 + 1;
                    const float val0 = ((slm[obase + idx0] * inv_rms) * slm[768 + idx0]) * sigmoid_dev(z_d[idx0]);
                    const float val1 = ((slm[obase + idx1] * inv_rms) * slm[768 + idx1]) * sigmoid_dev(z_d[idx1]);
                    *reinterpret_cast<sycl::float2 *>(out_d + idx0) = sycl::float2(val0, val1);
                    if (attn_out_q8) {
                        quantize_block_q8_1_sg16(
                            sg, lid, val0, val1,
                            attn_out_q8 + static_cast<size_t>(tok) * (SSM_VAL_DIM / 32) + vh * 4 + s4);
                    }
                }
            });
    });
}

// ============================================================================
// QSA GPU Preparation & Indexer Pool/Scoring Kernels
// ============================================================================

inline int32_t mrope_resolve_pos(const int32_t * mrope_tab, int32_t mrope_cells,
                                 int32_t mrope_delta, int32_t cell_pos, int pair_idx) {
    if (mrope_tab && cell_pos >= 0 && cell_pos < mrope_cells) {
        return mrope_tab[static_cast<size_t>(cell_pos) * 3 + (pair_idx % 3)];
    }
    return cell_pos + mrope_delta;
}

// MTP prefill helper: RMSNorm + imRoPE on K [n_tokens, N_KV_HEADS * HEAD_DIM] and pack K/V to FP16.
inline void launch_mtp_kv_rope_fp16(
        sycl::queue & q,
        const float * k_raw,
        const float * v_raw,
        const float * k_norm_w,
        uint16_t * k_fp16_out,
        uint16_t * v_fp16_out,
        int32_t start_pos,
        int32_t n_tokens,
        const int32_t * mrope_tab = nullptr,
        int32_t mrope_cells = 0,
        int32_t mrope_delta = 0) {
    constexpr int HEADS_PER_TOK = N_KV_HEADS * 2;
    const int32_t total_heads = n_tokens * HEADS_PER_TOK;
    const size_t n_wgs = static_cast<size_t>((total_heads + SGS_PER_WG - 1) / SGS_PER_WG);
    const float theta_scale = sycl::pow(ROPE_FREQ_BASE, -2.0f / static_cast<float>(ROPE_DIM));
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gh = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gh >= total_heads) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t t = gh / HEADS_PER_TOK;
            const int32_t h = gh % HEADS_PER_TOK;
            const int32_t pos = start_pos + t;
            if (h < N_KV_HEADS) {
                const float * ksrc = k_raw + (static_cast<size_t>(t) * N_KV_HEADS + h) * HEAD_DIM;
                uint16_t * kdst = k_fp16_out + (static_cast<size_t>(t) * N_KV_HEADS + h) * HEAD_DIM;
                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const float val = ksrc[c * SG_SIZE + lid];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    v[c] = (v[c] * inv) * k_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const int32_t rpos = mrope_resolve_pos(mrope_tab, mrope_cells, mrope_delta, pos, pair_idx);
                    const float theta = static_cast<float>(rpos) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    kdst[c * SG_SIZE + lid] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v[c]));
                }
            } else {
                const int32_t vh = h - N_KV_HEADS;
                const float * vsrc = v_raw + (static_cast<size_t>(t) * N_KV_HEADS + vh) * HEAD_DIM;
                uint16_t * vdst = v_fp16_out + (static_cast<size_t>(t) * N_KV_HEADS + vh) * HEAD_DIM;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    vdst[d] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(vsrc[d]));
                }
            }
        });
}

inline void launch_qsa_qkv_rope_pack(
        sycl::queue & q,
        const float * q_full,
        const float * k_raw,
        const float * v_raw,
        const float * q_norm_w,
        const float * k_norm_w,
        float * q_out,
        float * gate_out,
        uint16_t * k_fp16_out,
        uint16_t * v_fp16_out,
        int32_t start_pos,
        int32_t n_tokens,
        int32_t qkv_stride = 0,
        const int32_t * mrope_tab = nullptr,
        int32_t mrope_cells = 0,
        int32_t mrope_delta = 0) {
    constexpr int HEADS_PER_TOK = N_Q_HEADS + N_KV_HEADS + N_KV_HEADS;
    const int32_t total_heads = n_tokens * HEADS_PER_TOK;
    const size_t n_wgs = static_cast<size_t>((total_heads + SGS_PER_WG - 1) / SGS_PER_WG);
    const float theta_scale = sycl::pow(ROPE_FREQ_BASE, -2.0f / static_cast<float>(ROPE_DIM));

    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gh = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gh >= total_heads) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            const int32_t t = gh / HEADS_PER_TOK;
            const int32_t h = gh % HEADS_PER_TOK;
            const int32_t pos = start_pos + t;

            if (h < N_Q_HEADS) {
                const float * qh_src = (qkv_stride > 0)
                    ? (q_full + static_cast<size_t>(t) * qkv_stride + h * (HEAD_DIM * 2))
                    : (q_full + (static_cast<size_t>(t) * N_Q_HEADS + h) * (HEAD_DIM * 2));
                const float * gh_src = qh_src + HEAD_DIM;
                float * qh_dst = q_out    + (static_cast<size_t>(t) * N_Q_HEADS + h) * HEAD_DIM;
                float * gh_dst = gate_out + (static_cast<size_t>(t) * N_Q_HEADS + h) * HEAD_DIM;

                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    const float val = qh_src[d];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                    gh_dst[d] = gh_src[d];
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    v[c] = (v[c] * inv) * q_norm_w[d];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const int32_t rpos = mrope_resolve_pos(mrope_tab, mrope_cells, mrope_delta, pos, pair_idx);
                    const float theta = static_cast<float>(rpos) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    qh_dst[c * SG_SIZE + lid] = v[c];
                }
            } else if (h < N_Q_HEADS + N_KV_HEADS) {
                const int32_t kh = h - N_Q_HEADS;
                const float * kh_src = (qkv_stride > 0)
                    ? (q_full + static_cast<size_t>(t) * qkv_stride + N_Q_HEADS * (HEAD_DIM * 2) + kh * HEAD_DIM)
                    : (k_raw + (static_cast<size_t>(t) * N_KV_HEADS + kh) * HEAD_DIM);
                uint16_t * kh_dst = k_fp16_out + (static_cast<size_t>(t) * N_KV_HEADS + kh) * HEAD_DIM;

                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    const float val = kh_src[d];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    v[c] = (v[c] * inv) * k_norm_w[d];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const int32_t rpos = mrope_resolve_pos(mrope_tab, mrope_cells, mrope_delta, pos, pair_idx);
                    const float theta = static_cast<float>(rpos) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    kh_dst[c * SG_SIZE + lid] = float_to_f16_bits(v[c]);
                }
            } else {
                const int32_t vh = h - (N_Q_HEADS + N_KV_HEADS);
                const float * vh_src = (qkv_stride > 0)
                    ? (q_full + static_cast<size_t>(t) * qkv_stride + N_Q_HEADS * (HEAD_DIM * 2) + N_KV_HEADS * HEAD_DIM + vh * HEAD_DIM)
                    : (v_raw + (static_cast<size_t>(t) * N_KV_HEADS + vh) * HEAD_DIM);
                uint16_t * vh_dst = v_fp16_out + (static_cast<size_t>(t) * N_KV_HEADS + vh) * HEAD_DIM;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    vh_dst[d] = float_to_f16_bits(vh_src[d]);
                }
            }
        });
}

inline void launch_qsa_dense_gqa_prefill(
        sycl::queue & q,
        const float * q_in,
        const float * gate_in,
        const uint16_t * k_fp16_all,
        const uint16_t * v_fp16_all,
        float * kqv_out,
        BlockQ8_1 * kqv_q8_out,
        int32_t start_pos,
        int32_t n_tokens) {
    if (n_tokens <= 0) return;
    constexpr int QT      = 4;
    constexpr int GQA_WG  = QT * GQA_GROUP * SG_SIZE; // 512 (32 SGs = 4 Q-tokens x 8 GQA heads)
    constexpr int KV_TILE = 16;
    const int32_t n_t_blks = (n_tokens + QT - 1) / QT;
    const float kq_scale   = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_kv(sycl::range<1>(KV_TILE * HEAD_DIM), h);
        sycl::local_accessor<float, 1>      slm_s(sycl::range<1>(QT * GQA_GROUP * KV_TILE), h);

        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_t_blks), static_cast<size_t>(N_KV_HEADS) * GQA_WG),
                              sycl::range<2>(1, GQA_WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t t_blk = static_cast<int32_t>(item.get_group(0));
                const int32_t kvh   = static_cast<int32_t>(item.get_group(1));
                const int tid       = static_cast<int>(item.get_local_id(1));
                const int sg_id     = tid / SG_SIZE; // 0..31
                const int lid       = static_cast<int>(sg.get_local_id()[0]);
                const int qt        = sg_id / GQA_GROUP; // 0..3
                const int gh_loc    = sg_id % GQA_GROUP; // 0..7
                const int32_t t     = t_blk * QT + qt;
                const bool valid_t  = (t < n_tokens);
                const int32_t pos   = start_pos + t;
                const int32_t max_pos = start_pos + sycl::min(t_blk * QT + QT - 1, n_tokens - 1);

                auto slm_kv_ptr = slm_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_s_ptr  = slm_s.template get_multi_ptr<sycl::access::decorated::no>().get();

                float q_reg[16]{};
                if (valid_t) {
                    const float * q_ptr = q_in + (static_cast<size_t>(t) * N_Q_HEADS + kvh * GQA_GROUP + gh_loc) * HEAD_DIM;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        q_reg[c] = q_ptr[c * SG_SIZE + lid];
                    }
                }

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;

                const int k_row = tid >> 5; // 0..15
                const int d8    = tid & 31; // 0..31

                for (int32_t j0 = 0; j0 <= max_pos; j0 += KV_TILE) {
                    const int32_t cnt = sycl::min(KV_TILE, max_pos + 1 - j0);
                    if (k_row < cnt) {
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(
                            k_fp16_all + (static_cast<size_t>(j0 + k_row) * N_KV_HEADS + kvh) * HEAD_DIM);
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[tid] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    const int32_t tile_cnt = valid_t ? sycl::max(0, sycl::min(cnt, pos + 1 - j0)) : 0;
                    if (tile_cnt > 0) {
                        float tile_max = -1e30f;
                        for (int k = 0; k < tile_cnt; ++k) {
                            float dot = 0.0f;
                            #pragma unroll
                            for (int c = 0; c < 16; ++c) {
                                const int32_t d = c * SG_SIZE + lid;
                                dot = sycl::fma(q_reg[c], static_cast<float>(slm_kv_ptr[k * HEAD_DIM + d]), dot);
                            }
                            const float s = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * kq_scale;
                            if (lid == 0) {
                                slm_s_ptr[sg_id * KV_TILE + k] = s;
                            }
                            if (s > tile_max) tile_max = s;
                        }

                        const float old_max = m_max;
                        const float new_max = sycl::fmax(old_max, tile_max);
                        const float alpha   = (j0 > 0) ? sycl::exp(old_max - new_max) : 0.0f;
                        l_sum *= alpha;
                        #pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            o_reg[c] *= alpha;
                        }
                        sycl::group_barrier(sg);
                        float p_lane = 0.0f;
                        if (lid < tile_cnt) {
                            p_lane = sycl::exp(slm_s_ptr[sg_id * KV_TILE + lid] - new_max);
                            slm_s_ptr[sg_id * KV_TILE + lid] = p_lane;
                        }
                        l_sum += sycl::reduce_over_group(sg, p_lane, sycl::plus<float>());
                        m_max = new_max;
                    }
                    sycl::group_barrier(item.get_group());

                    if (k_row < cnt) {
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(
                            v_fp16_all + (static_cast<size_t>(j0 + k_row) * N_KV_HEADS + kvh) * HEAD_DIM);
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[tid] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    if (tile_cnt > 0) {
                        for (int k = 0; k < tile_cnt; ++k) {
                            const float p = slm_s_ptr[sg_id * KV_TILE + k];
                            #pragma unroll
                            for (int c = 0; c < 16; ++c) {
                                const int32_t d = c * SG_SIZE + lid;
                                o_reg[c] = sycl::fma(p, static_cast<float>(slm_kv_ptr[k * HEAD_DIM + d]), o_reg[c]);
                            }
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (valid_t) {
                    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                    const int32_t qh  = kvh * GQA_GROUP + gh_loc;
                    const float * gh  = gate_in + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
                    float * oh        = kqv_out + (static_cast<size_t>(t) * N_Q_HEADS + qh) * HEAD_DIM;
                    BlockQ8_1 * dst_q8 = kqv_q8_out
                        ? (kqv_q8_out + (static_cast<size_t>(t) * N_Q_HEADS + qh) * (HEAD_DIM / 32))
                        : nullptr;
                    float * slm_tmp = reinterpret_cast<float *>(slm_kv_ptr) + sg_id * 32;
                    #pragma unroll
                    for (int blk = 0; blk < (HEAD_DIM / 32); ++blk) {
                        const float v0 = (o_reg[blk * 2 + 0] * inv_l) * sigmoid_dev(gh[blk * 32 + lid]);
                        const float v1 = (o_reg[blk * 2 + 1] * inv_l) * sigmoid_dev(gh[blk * 32 + 16 + lid]);
                        oh[blk * 32 + lid]      = v0;
                        oh[blk * 32 + 16 + lid] = v1;
                        if (dst_q8) {
                            slm_tmp[lid]      = v0;
                            slm_tmp[16 + lid] = v1;
                            sycl::group_barrier(sg);
                            quantize_block_q8_1_sg16(sg, lid, slm_tmp[lid * 2], slm_tmp[lid * 2 + 1], dst_q8 + blk);
                            sycl::group_barrier(sg);
                        }
                    }
                }
            });
    });
}

// Copies the 2 x N_KV_HEADS x HEAD_DIM fp16 K/V of the current token from the package
// launch_qsa_prep_pack_t1 filled to row `pos` of the device KV stage and to the per-layer step
// buffer. A separate one-work-group kernel: adding the destinations to the pack kernel itself
// cost ~40 us per layer in register pressure on its 16 query sub-groups.
inline void launch_qsa_kv_fanout_t1(
        sycl::queue & q,
        const uint16_t * k_src,
        const uint16_t * v_src,
        uint16_t * k_stage,
        uint16_t * v_stage,
        uint16_t * k_step,
        uint16_t * v_step,
        int32_t pos_scalar,
        const int32_t * pos_dev = nullptr,
        int32_t stage_rows = 0x7fffffff) {
    constexpr int ROW = N_KV_HEADS * HEAD_DIM; // 512 halves = 1024 B
    q.parallel_for(
        sycl::nd_range<1>(WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) {
            const int32_t pos = pos_dev ? pos_dev[0] : pos_scalar;
            const int tid = static_cast<int>(item.get_local_id(0));
            const bool write_stage = (k_stage != nullptr) && (pos < stage_rows);
            const size_t base = static_cast<size_t>(pos) * ROW;
            for (int i = tid * 8; i < ROW; i += WG_SIZE * 8) {
                const sycl::uint4 kv = reinterpret_cast<const sycl::uint4 *>(k_src)[i / 8];
                const sycl::uint4 vv = reinterpret_cast<const sycl::uint4 *>(v_src)[i / 8];
                if (write_stage) {
                    reinterpret_cast<sycl::uint4 *>(k_stage + base)[i / 8] = kv;
                    reinterpret_cast<sycl::uint4 *>(v_stage + base)[i / 8] = vv;
                }
                if (k_step) reinterpret_cast<sycl::uint4 *>(k_step)[i / 8] = kv;
                if (v_step) reinterpret_cast<sycl::uint4 *>(v_step)[i / 8] = vv;
            }
        });
}

// Single-query dense GQA attention over the device KV stage, i.e. the GPU half of one
// sparse-attention layer of a decode token. For pos < IDX_TOP_K the host selector
// (qsa_select_positions_tok) takes its first branch and returns every position 0..pos, so the
// attention is dense in the range this kernel is used for and no block scores are needed.
// The position is read from device memory so that one recorded command graph serves every step.
//
// Two work-groups for the whole attention would leave 26 of the 28 Xe cores idle, so the
// positions are split over QSA_DECODE_SPLITS work-groups per KV head (flash decoding): each
// keeps its own running max / sum / accumulator, and launch_qsa_decode_attn_merge_t1 combines
// the partials with the usual log-sum-exp rescale.
inline constexpr int QSA_DECODE_SPLITS = 16;
// Largest number of splits per KV head the kernel family is instantiated for: the sparse
// attention of qsa_sparse_gpu.hpp uses 64 (128 work-groups instead of 32) and the merge kernel
// reads at most QSA_SPLITS_MAX partials per query head.
inline constexpr int QSA_SPLITS_MAX = 64;

template <int SPLITS = QSA_DECODE_SPLITS>
inline void launch_qsa_decode_attn_split_t1(
        sycl::queue & q,
        const float * q_in,
        const uint16_t * k_fp16_all,
        const uint16_t * v_fp16_all,
        float * part_o,   // [N_KV_HEADS * SPLITS * GQA_GROUP][HEAD_DIM]
        float * part_ml,  // [N_KV_HEADS * SPLITS * GQA_GROUP][2] = (max, sum)
        int32_t pos_scalar,
        const int32_t * pos_dev = nullptr) {
    constexpr int KV_TILE = 16;
    constexpr int ROWS_PER_PASS = WG_SIZE / 32; // 4 rows of 256 halves per cooperative load
    const float kq_scale = 1.0f / sycl::sqrt(static_cast<float>(HEAD_DIM));

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> slm_kv(sycl::range<1>(KV_TILE * HEAD_DIM), h);
        sycl::local_accessor<float, 1>      slm_s(sycl::range<1>(GQA_GROUP * KV_TILE), h);

        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_KV_HEADS * SPLITS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t pos   = pos_dev ? pos_dev[0] : pos_scalar;
                const int32_t n_pos = pos + 1;
                const int32_t w     = static_cast<int32_t>(item.get_group(0));
                const int32_t kvh   = w / SPLITS;
                const int32_t sp    = w % SPLITS;
                const int32_t lo    = static_cast<int32_t>((static_cast<int64_t>(n_pos) * sp) / SPLITS);
                const int32_t hi    = static_cast<int32_t>((static_cast<int64_t>(n_pos) * (sp + 1)) / SPLITS);
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE; // 0..GQA_GROUP-1
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                const int32_t row = (kvh * SPLITS + sp) * GQA_GROUP + sg_id;

                if (lo >= hi) {
                    // This split is empty: an empty partial contributes nothing to the merge.
                    if (lid == 0) {
                        part_ml[row * 2 + 0] = -1e30f;
                        part_ml[row * 2 + 1] = 0.0f;
                    }
                    float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM;
                    for (int c = 0; c < 16; ++c) {
                        dst[c * SG_SIZE + lid] = 0.0f;
                    }
                    return;
                }

                auto slm_kv_ptr = slm_kv.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_s_ptr  = slm_s.template get_multi_ptr<sycl::access::decorated::no>().get();

                float q_reg[16];
                const float * q_ptr = q_in + static_cast<size_t>(kvh * GQA_GROUP + sg_id) * HEAD_DIM;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    q_reg[c] = q_ptr[c * SG_SIZE + lid];
                }

                float o_reg[16]{};
                float m_max = -1e30f;
                float l_sum = 0.0f;

                const int k_row = tid >> 5; // 0..ROWS_PER_PASS-1
                const int d8    = tid & 31; // 32 lanes x 8 halves = one 256-half row

                for (int32_t j0 = lo; j0 < hi; j0 += KV_TILE) {
                    const int32_t cnt = sycl::min(KV_TILE, hi - j0);
                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(
                            k_fp16_all + (static_cast<size_t>(j0 + r) * N_KV_HEADS + kvh) * HEAD_DIM);
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    float tile_max = -1e30f;
                    for (int k = 0; k < cnt; ++k) {
                        // Four partial sums: one accumulator over 16 lanes' 16 products each
                        // would be a 16-long FMA dependency chain, the dominant cost of this loop.
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        const sycl::half * krow = slm_kv_ptr + k * HEAD_DIM;
                        #pragma unroll
                        for (int c = 0; c < 16; c += 4) {
                            d0 = sycl::fma(q_reg[c + 0], static_cast<float>(krow[(c + 0) * SG_SIZE + lid]), d0);
                            d1 = sycl::fma(q_reg[c + 1], static_cast<float>(krow[(c + 1) * SG_SIZE + lid]), d1);
                            d2 = sycl::fma(q_reg[c + 2], static_cast<float>(krow[(c + 2) * SG_SIZE + lid]), d2);
                            d3 = sycl::fma(q_reg[c + 3], static_cast<float>(krow[(c + 3) * SG_SIZE + lid]), d3);
                        }
                        const float dot = (d0 + d1) + (d2 + d3);
                        const float s = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * kq_scale;
                        if (lid == 0) {
                            slm_s_ptr[sg_id * KV_TILE + k] = s;
                        }
                        if (s > tile_max) tile_max = s;
                    }

                    const float old_max = m_max;
                    const float new_max = sycl::fmax(old_max, tile_max);
                    const float alpha   = (j0 > lo) ? sycl::exp(old_max - new_max) : 0.0f;
                    l_sum *= alpha;
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        o_reg[c] *= alpha;
                    }
                    sycl::group_barrier(sg);
                    float p_lane = 0.0f;
                    if (lid < cnt) {
                        p_lane = sycl::exp(slm_s_ptr[sg_id * KV_TILE + lid] - new_max);
                        slm_s_ptr[sg_id * KV_TILE + lid] = p_lane;
                    }
                    l_sum += sycl::reduce_over_group(sg, p_lane, sycl::plus<float>());
                    m_max = new_max;
                    sycl::group_barrier(item.get_group());

                    for (int r = k_row; r < cnt; r += ROWS_PER_PASS) {
                        const sycl::uint4 * src4 = reinterpret_cast<const sycl::uint4 *>(
                            v_fp16_all + (static_cast<size_t>(j0 + r) * N_KV_HEADS + kvh) * HEAD_DIM);
                        reinterpret_cast<sycl::uint4 *>(slm_kv_ptr)[r * 32 + d8] = src4[d8];
                    }
                    sycl::group_barrier(item.get_group());

                    for (int k = 0; k < cnt; ++k) {
                        const float p = slm_s_ptr[sg_id * KV_TILE + k];
                        #pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            const int32_t d = c * SG_SIZE + lid;
                            o_reg[c] = sycl::fma(p, static_cast<float>(slm_kv_ptr[k * HEAD_DIM + d]), o_reg[c]);
                        }
                    }
                    sycl::group_barrier(item.get_group());
                }

                if (lid == 0) {
                    part_ml[row * 2 + 0] = m_max;
                    part_ml[row * 2 + 1] = l_sum;
                }
                float * dst = part_o + static_cast<size_t>(row) * HEAD_DIM;
                #pragma unroll
                for (int c = 0; c < 16; ++c) {
                    dst[c * SG_SIZE + lid] = o_reg[c];
                }
            });
    });
}

// Second half of the split decode attention: log-sum-exp merge of the per-split partials of
// every query head, then the gate, the float output and its q8_1 quantization. One work-group
// per query head (128 threads over 256 dimensions) so that the 16 partials are read in parallel.
template <int SPLITS = QSA_DECODE_SPLITS>
inline void launch_qsa_decode_attn_merge_t1(
        sycl::queue & q,
        const float * part_o,
        const float * part_ml,
        const float * gate_in,
        float * kqv_out,
        BlockQ8_1 * kqv_q8_out) {
    constexpr int THREADS = WG_SIZE;                 // 128 threads x 2 dims = HEAD_DIM
    constexpr int DIMS_PER_THREAD = HEAD_DIM / THREADS;
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_out(sycl::range<1>(HEAD_DIM + GQA_GROUP * 32), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_Q_HEADS) * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t qh  = static_cast<int32_t>(item.get_group(0));
                const int32_t kvh = qh / GQA_GROUP;
                const int32_t gh  = qh % GQA_GROUP;
                const int tid = static_cast<int>(item.get_local_id(0));
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                auto slm = slm_out.template get_multi_ptr<sycl::access::decorated::no>().get();

                float m = -1e30f;
                for (int sp = 0; sp < SPLITS; ++sp) {
                    const int32_t row = (kvh * SPLITS + sp) * GQA_GROUP + gh;
                    m = sycl::fmax(m, part_ml[row * 2 + 0]);
                }
                float l = 0.0f;
                float o[DIMS_PER_THREAD]{};
                for (int sp = 0; sp < SPLITS; ++sp) {
                    const int32_t row = (kvh * SPLITS + sp) * GQA_GROUP + gh;
                    const float w = sycl::exp(part_ml[row * 2 + 0] - m); // 0 for an empty split
                    l = sycl::fma(part_ml[row * 2 + 1], w, l);
                    const float * src = part_o + static_cast<size_t>(row) * HEAD_DIM;
                    #pragma unroll
                    for (int i = 0; i < DIMS_PER_THREAD; ++i) {
                        o[i] = sycl::fma(w, src[tid * DIMS_PER_THREAD + i], o[i]);
                    }
                }

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                const float * gh_ptr = gate_in + static_cast<size_t>(qh) * HEAD_DIM;
                float * oh = kqv_out + static_cast<size_t>(qh) * HEAD_DIM;
                #pragma unroll
                for (int i = 0; i < DIMS_PER_THREAD; ++i) {
                    const int d = tid * DIMS_PER_THREAD + i;
                    const float v = (o[i] * inv_l) * sigmoid_dev(gh_ptr[d]);
                    oh[d] = v;
                    slm[d] = v;
                }
                if (kqv_q8_out) {
                    sycl::group_barrier(item.get_group());
                    // 8 blocks of 32 values, one per sub-group of this work-group.
                    const int blk = tid / SG_SIZE;
                    float * tmp = slm + HEAD_DIM + blk * 32;
                    tmp[lid]      = slm[blk * 32 + lid];
                    tmp[16 + lid] = slm[blk * 32 + 16 + lid];
                    sycl::group_barrier(sg);
                    quantize_block_q8_1_sg16(sg, lid, tmp[lid * 2], tmp[lid * 2 + 1],
                                             kqv_q8_out + static_cast<size_t>(qh) * (HEAD_DIM / 32) + blk);
                }
            });
    });
}

inline void launch_qsa_indexer_prep(
        sycl::queue & q,
        float * idx_q,
        const float * idx_k_raw,
        const float * idx_q_norm_w,
        const float * idx_k_norm_w,
        float * tail_k_raw,
        uint16_t * pooled_k,
        int32_t start_pos,
        int32_t n_tokens,
        const int32_t * mrope_tab = nullptr,
        int32_t mrope_cells = 0,
        int32_t mrope_delta = 0) {
    const float theta_scale = sycl::pow(ROPE_FREQ_BASE, -2.0f / static_cast<float>(ROPE_DIM));
    {
        const int32_t total_q_heads = n_tokens * IDX_HEADS;
        const size_t n_wgs = static_cast<size_t>((total_q_heads + SGS_PER_WG - 1) / SGS_PER_WG);
        q.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t gh = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
                if (gh >= total_q_heads) return;
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                const int32_t t = gh / IDX_HEADS;
                const int32_t pos = start_pos + t;
                float * vec = idx_q + static_cast<size_t>(gh) * IDX_DIM;

                float v[8];
                float sq = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    const float val = vec[c * SG_SIZE + lid];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(IDX_DIM) + RMS_EPS);
                for (int c = 0; c < 8; ++c) {
                    v[c] = (v[c] * inv) * idx_q_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const int32_t rpos = mrope_resolve_pos(mrope_tab, mrope_cells, mrope_delta, pos, pair_idx);
                    const float theta = static_cast<float>(rpos) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 8; ++c) {
                    vec[c * SG_SIZE + lid] = v[c];
                }
            });
    }

    const int32_t end_pos = start_pos + n_tokens;
    const int32_t b_start = start_pos / IDX_KPOOL;
    const int32_t b_end   = end_pos / IDX_KPOOL;
    const int32_t n_blocks = b_end - b_start;
    if (n_blocks > 0) {
        const size_t n_wgs = static_cast<size_t>((n_blocks + SGS_PER_WG - 1) / SGS_PER_WG);
        q.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int32_t bi = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
                if (bi >= n_blocks) return;
                const int lid = static_cast<int>(sg.get_local_id()[0]);
                const int32_t b = b_start + bi;
                const int32_t blk_pos = b * IDX_KPOOL;

                float v[8];
                float sq = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    const int d = c * SG_SIZE + lid;
                    float sum = 0.0f;
                    for (int m = 0; m < IDX_KPOOL; ++m) {
                        const int32_t p = blk_pos + m;
                        if (p < start_pos) {
                            sum += tail_k_raw[(p % IDX_KPOOL) * IDX_DIM + d];
                        } else {
                            sum += idx_k_raw[(p - start_pos) * IDX_DIM + d];
                        }
                    }
                    const float avg = sum * (1.0f / static_cast<float>(IDX_KPOOL));
                    v[c] = avg;
                    sq = sycl::fma(avg, avg, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(IDX_DIM) + RMS_EPS);
                for (int c = 0; c < 8; ++c) {
                    v[c] = (v[c] * inv) * idx_k_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const int32_t rpos = mrope_resolve_pos(mrope_tab, mrope_cells, mrope_delta, blk_pos, pair_idx);
                    const float theta = static_cast<float>(rpos) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                uint16_t * dst = pooled_k + static_cast<size_t>(b) * IDX_DIM;
                for (int c = 0; c < 8; ++c) {
                    dst[c * SG_SIZE + lid] = float_to_f16_bits(v[c]);
                }
            });
    }

    const int32_t tail_count = end_pos % IDX_KPOOL;
    if (tail_count > 0) {
        const int32_t total = tail_count * IDX_DIM;
        const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
        q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
            const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
            if (idx >= total) return;
            const int32_t m = idx / IDX_DIM;
            const int32_t d = idx % IDX_DIM;
            const int32_t p = b_end * IDX_KPOOL + m;
            if (p >= start_pos) {
                tail_k_raw[m * IDX_DIM + d] = idx_k_raw[(p - start_pos) * IDX_DIM + d];
            }
        });
    }
}

inline void launch_qsa_prep_pack_t1(
        sycl::queue & q,
        const float * q_full,
        const float * k_raw,
        const float * v_raw,
        const float * q_norm_w,
        const float * k_norm_w,
        float * q_out,
        float * gate_out,
        uint16_t * k_fp16_out,
        uint16_t * v_fp16_out,
        float * idx_q,
        const float * idx_k_raw,
        const float * idx_q_norm_w,
        const float * idx_k_norm_w,
        float * tail_k_raw,
        uint16_t * pooled_k,
        int32_t pos_scalar,
        const int32_t * pos_dev = nullptr,
        const int32_t * mrope_delta_dev = nullptr) {
    // 4 WGs x 128 threads (32 SGs): 0..15=Q, 16..17=K, 18..19=V, 20..23=idx_q, 24=idx_k
    const float theta_scale = sycl::pow(ROPE_FREQ_BASE, -2.0f / static_cast<float>(ROPE_DIM));
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(4) * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            // A command graph bakes the arguments, so the position comes from device memory there.
            const int32_t pos = pos_dev ? pos_dev[0] : pos_scalar;
            const int32_t mdelta = mrope_delta_dev ? mrope_delta_dev[0] : 0;
            auto sg = item.get_sub_group();
            const int32_t sg_g = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (sg_g >= 25) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            if (sg_g < N_Q_HEADS) {
                if (!q_out) return;
                const float * qh_src = q_full + static_cast<size_t>(sg_g) * (HEAD_DIM * 2);
                const float * gh_src = qh_src + HEAD_DIM;
                float * qh_dst = q_out    + static_cast<size_t>(sg_g) * HEAD_DIM;
                float * gh_dst = gate_out + static_cast<size_t>(sg_g) * HEAD_DIM;
                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    const float val = qh_src[d];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                    gh_dst[d] = gh_src[d];
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    v[c] = (v[c] * inv) * q_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const float theta = static_cast<float>(pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    qh_dst[c * SG_SIZE + lid] = v[c];
                }
            } else if (sg_g < N_Q_HEADS + N_KV_HEADS) {
                const int32_t kh = sg_g - N_Q_HEADS;
                const float * kh_src = k_raw + static_cast<size_t>(kh) * HEAD_DIM;
                uint16_t * kh_dst = k_fp16_out + static_cast<size_t>(kh) * HEAD_DIM;
                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const float val = kh_src[c * SG_SIZE + lid];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    v[c] = (v[c] * inv) * k_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const float theta = static_cast<float>(pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    kh_dst[c * SG_SIZE + lid] = float_to_f16_bits(v[c]);
                }
            } else if (sg_g < N_Q_HEADS + 2 * N_KV_HEADS) {
                const int32_t vh = sg_g - (N_Q_HEADS + N_KV_HEADS);
                const float * vh_src = v_raw + static_cast<size_t>(vh) * HEAD_DIM;
                uint16_t * vh_dst = v_fp16_out + static_cast<size_t>(vh) * HEAD_DIM;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    vh_dst[d] = float_to_f16_bits(vh_src[d]);
                }
            } else if (sg_g < N_Q_HEADS + 2 * N_KV_HEADS + IDX_HEADS) {
                if (!idx_q) return;
                const int32_t ih = sg_g - (N_Q_HEADS + 2 * N_KV_HEADS);
                float * vec = idx_q + static_cast<size_t>(ih) * IDX_DIM;
                float v[8];
                float sq = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    const float val = vec[c * SG_SIZE + lid];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(IDX_DIM) + RMS_EPS);
                for (int c = 0; c < 8; ++c) {
                    v[c] = (v[c] * inv) * idx_q_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const float theta = static_cast<float>(pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 8; ++c) {
                    vec[c * SG_SIZE + lid] = v[c];
                }
            } else {
                // sg_g == 24: idx_k tail write OR 64-tok block mean-pool
                const int32_t m_cur = pos % IDX_KPOOL;
                if (m_cur < IDX_KPOOL - 1) {
                    for (int c = 0; c < 8; ++c) {
                        const int d = c * SG_SIZE + lid;
                        tail_k_raw[m_cur * IDX_DIM + d] = idx_k_raw[d];
                    }
                } else {
                    const int32_t b = pos / IDX_KPOOL;
                    const int32_t blk_pos = b * IDX_KPOOL;
                    float v[8];
                    float sq = 0.0f;
                    for (int c = 0; c < 8; ++c) {
                        const int d = c * SG_SIZE + lid;
                        float sum = idx_k_raw[d];
                        for (int m = 0; m < IDX_KPOOL - 1; ++m) {
                            sum += tail_k_raw[m * IDX_DIM + d];
                        }
                        const float avg = sum * (1.0f / static_cast<float>(IDX_KPOOL));
                        v[c] = avg;
                        sq = sycl::fma(avg, avg, sq);
                    }
                    sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                    const float inv = sycl::rsqrt(sq / static_cast<float>(IDX_DIM) + RMS_EPS);
                    for (int c = 0; c < 8; ++c) {
                        v[c] = (v[c] * inv) * idx_k_norm_w[c * SG_SIZE + lid];
                    }
                    for (int p_blk = 0; p_blk < 2; ++p_blk) {
                        const int pair_idx = p_blk * SG_SIZE + lid;
                        const float theta = static_cast<float>(blk_pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                        const float cs = sycl::cos(theta);
                        const float sn = sycl::sin(theta);
                        const float x0 = v[p_blk];
                        const float x1 = v[p_blk + 2];
                        v[p_blk]     = x0 * cs - x1 * sn;
                        v[p_blk + 2] = x0 * sn + x1 * cs;
                    }
                    uint16_t * dst = pooled_k + static_cast<size_t>(b) * IDX_DIM;
                    for (int c = 0; c < 8; ++c) {
                        dst[c * SG_SIZE + lid] = float_to_f16_bits(v[c]);
                    }
                }
            }
        });
}

// Two-token batched QSA prep, in the same position order as two single-token calls.
// 7 WGs x 128 threads = 56 SGs (49 active):
//   0..23: token 0 Q/K/V/idx_q,  24: index keys for both tokens,
//   25..48: token 1 Q/K/V/idx_q.
inline void launch_qsa_prep_pack_t2(
        sycl::queue & q,
        const float * qkv_raw,      // [2][TOTAL_QKV_ROW]
        const float * q_norm_w,
        const float * k_norm_w,
        uint8_t * pkg_out,          // [2][PKG_BYTES]
        float * idx_q,              // [2][IDX_HEADS * IDX_DIM]
        const float * idx_k_raw,    // [2][IDX_DIM]
        const float * idx_q_norm_w,
        const float * idx_k_norm_w,
        float * tail_k_raw,
        uint16_t * pooled_k,
        const int32_t * pos_dev,
        const int32_t * mrope_delta_dev = nullptr) {
    constexpr int32_t Q_RAW_ROWS    = N_Q_HEADS * HEAD_DIM * 2;
    constexpr int32_t KV_RAW_ROWS   = N_KV_HEADS * HEAD_DIM;
    constexpr int32_t TOTAL_QKV_ROW = Q_RAW_ROWS + 2 * KV_RAW_ROWS;
    constexpr size_t Q1_BYTES  = static_cast<size_t>(N_Q_HEADS) * HEAD_DIM * sizeof(float);
    constexpr size_t KV1_BYTES = static_cast<size_t>(N_KV_HEADS) * HEAD_DIM * sizeof(uint16_t);
    constexpr size_t PKG_BYTES = 2 * Q1_BYTES + 2 * KV1_BYTES;
    const float theta_scale = sycl::pow(ROPE_FREQ_BASE, -2.0f / static_cast<float>(ROPE_DIM));

    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(7) * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t sg_g = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (sg_g >= 49) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t mdelta = mrope_delta_dev ? mrope_delta_dev[0] : 0;

            if (sg_g == 24) {
                // Token 1 can complete the block containing token 0.
                for (int32_t t = 0; t < 2; ++t) {
                    const int32_t pos = pos_dev[t];
                    const float * ik_raw = idx_k_raw + static_cast<size_t>(t) * IDX_DIM;
                    const int32_t m_cur = pos % IDX_KPOOL;
                    if (m_cur < IDX_KPOOL - 1) {
                        for (int c = 0; c < 8; ++c) {
                            const int d = c * SG_SIZE + lid;
                            tail_k_raw[m_cur * IDX_DIM + d] = ik_raw[d];
                        }
                    } else {
                        const int32_t b = pos / IDX_KPOOL;
                        const int32_t blk_pos = b * IDX_KPOOL;
                        float v[8];
                        float sq = 0.0f;
                        for (int c = 0; c < 8; ++c) {
                            const int d = c * SG_SIZE + lid;
                            float sum = ik_raw[d];
                            for (int m = 0; m < IDX_KPOOL - 1; ++m) {
                                sum += tail_k_raw[m * IDX_DIM + d];
                            }
                            const float avg = sum * (1.0f / static_cast<float>(IDX_KPOOL));
                            v[c] = avg;
                            sq = sycl::fma(avg, avg, sq);
                        }
                        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                        const float inv = sycl::rsqrt(sq / static_cast<float>(IDX_DIM) + RMS_EPS);
                        for (int c = 0; c < 8; ++c) {
                            v[c] = (v[c] * inv) * idx_k_norm_w[c * SG_SIZE + lid];
                        }
                        for (int p_blk = 0; p_blk < 2; ++p_blk) {
                            const int pair_idx = p_blk * SG_SIZE + lid;
                            const float theta = static_cast<float>(blk_pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                            const float cs = sycl::cos(theta);
                            const float sn = sycl::sin(theta);
                            const float x0 = v[p_blk];
                            const float x1 = v[p_blk + 2];
                            v[p_blk]     = x0 * cs - x1 * sn;
                            v[p_blk + 2] = x0 * sn + x1 * cs;
                        }
                        uint16_t * dst = pooled_k + static_cast<size_t>(b) * IDX_DIM;
                        for (int c = 0; c < 8; ++c) {
                            dst[c * SG_SIZE + lid] = float_to_f16_bits(v[c]);
                        }
                    }
                }
                return;
            }

            const int32_t t     = (sg_g < 24) ? 0 : 1;
            const int32_t sg_t  = (sg_g < 24) ? sg_g : (sg_g - 25);
            const int32_t pos   = pos_dev[t];
            const float * qkv_t = qkv_raw + static_cast<size_t>(t) * TOTAL_QKV_ROW;
            uint8_t * pkg_t     = pkg_out + static_cast<size_t>(t) * PKG_BYTES;

            if (sg_t < N_Q_HEADS) {
                const float * qh_src = qkv_t + static_cast<size_t>(sg_t) * (HEAD_DIM * 2);
                const float * gh_src = qh_src + HEAD_DIM;
                float * qh_dst = reinterpret_cast<float *>(pkg_t) + static_cast<size_t>(sg_t) * HEAD_DIM;
                float * gh_dst = reinterpret_cast<float *>(pkg_t + Q1_BYTES) + static_cast<size_t>(sg_t) * HEAD_DIM;
                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    const float val = qh_src[d];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                    gh_dst[d] = gh_src[d];
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    v[c] = (v[c] * inv) * q_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const float theta = static_cast<float>(pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    qh_dst[c * SG_SIZE + lid] = v[c];
                }
            } else if (sg_t < N_Q_HEADS + N_KV_HEADS) {
                const int32_t kh = sg_t - N_Q_HEADS;
                const float * kh_src = qkv_t + Q_RAW_ROWS + static_cast<size_t>(kh) * HEAD_DIM;
                uint16_t * kh_dst = reinterpret_cast<uint16_t *>(pkg_t + 2 * Q1_BYTES) + static_cast<size_t>(kh) * HEAD_DIM;
                float v[16];
                float sq = 0.0f;
                for (int c = 0; c < 16; ++c) {
                    const float val = kh_src[c * SG_SIZE + lid];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(HEAD_DIM) + RMS_EPS);
                for (int c = 0; c < 16; ++c) {
                    v[c] = (v[c] * inv) * k_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const float theta = static_cast<float>(pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 16; ++c) {
                    kh_dst[c * SG_SIZE + lid] = float_to_f16_bits(v[c]);
                }
            } else if (sg_t < N_Q_HEADS + 2 * N_KV_HEADS) {
                const int32_t vh = sg_t - (N_Q_HEADS + N_KV_HEADS);
                const float * vh_src = qkv_t + Q_RAW_ROWS + KV_RAW_ROWS + static_cast<size_t>(vh) * HEAD_DIM;
                uint16_t * vh_dst = reinterpret_cast<uint16_t *>(pkg_t + 2 * Q1_BYTES + KV1_BYTES) + static_cast<size_t>(vh) * HEAD_DIM;
                for (int c = 0; c < 16; ++c) {
                    const int d = c * SG_SIZE + lid;
                    vh_dst[d] = float_to_f16_bits(vh_src[d]);
                }
            } else {
                if (!idx_q) return;
                const int32_t ih = sg_t - (N_Q_HEADS + 2 * N_KV_HEADS);
                float * vec = idx_q + (static_cast<size_t>(t) * IDX_HEADS + ih) * IDX_DIM;
                float v[8];
                float sq = 0.0f;
                for (int c = 0; c < 8; ++c) {
                    const float val = vec[c * SG_SIZE + lid];
                    v[c] = val;
                    sq = sycl::fma(val, val, sq);
                }
                sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
                const float inv = sycl::rsqrt(sq / static_cast<float>(IDX_DIM) + RMS_EPS);
                for (int c = 0; c < 8; ++c) {
                    v[c] = (v[c] * inv) * idx_q_norm_w[c * SG_SIZE + lid];
                }
                for (int p_blk = 0; p_blk < 2; ++p_blk) {
                    const int pair_idx = p_blk * SG_SIZE + lid;
                    const float theta = static_cast<float>(pos + mdelta) * sycl::pow(theta_scale, static_cast<float>(pair_idx));
                    const float cs = sycl::cos(theta);
                    const float sn = sycl::sin(theta);
                    const float x0 = v[p_blk];
                    const float x1 = v[p_blk + 2];
                    v[p_blk]     = x0 * cs - x1 * sn;
                    v[p_blk + 2] = x0 * sn + x1 * cs;
                }
                for (int c = 0; c < 8; ++c) {
                    vec[c * SG_SIZE + lid] = v[c];
                }
            }
        });
}

inline void launch_qsa_indexer_score(
        sycl::queue & q,
        const float * idx_q_chunk,
        const uint16_t * pooled_k,
        float * scores_out,
        int32_t n_tok_chunk,
        int32_t max_nv) {
    if (n_tok_chunk <= 0 || max_nv <= 0) return;
    const float idx_scale = 1.0f / sycl::sqrt(static_cast<float>(IDX_DIM));
    const size_t n_b_wgs = static_cast<size_t>((max_nv + SGS_PER_WG - 1) / SGS_PER_WG);
    const sycl::range<2> global_rng(static_cast<size_t>(n_tok_chunk), n_b_wgs * WG_SIZE);
    const sycl::range<2> local_rng(1, WG_SIZE);

    q.parallel_for(
        sycl::nd_range<2>(global_rng, local_rng),
        [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t t = static_cast<int32_t>(item.get_global_id(0));
            const int32_t b = static_cast<int32_t>(item.get_global_id(1)) / SG_SIZE;
            if (b >= max_nv) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            const uint16_t * pk = pooled_k + static_cast<size_t>(b) * IDX_DIM;
            const float * iq = idx_q_chunk + static_cast<size_t>(t) * IDX_HEADS * IDX_DIM;

            float qk0 = 0.0f, qk1 = 0.0f, qk2 = 0.0f, qk3 = 0.0f;
            for (int c = 0; c < 8; ++c) {
                const int d = c * SG_SIZE + lid;
                const float kv = static_cast<float>(sycl::bit_cast<sycl::half>(pk[d]));
                qk0 = sycl::fma(iq[0 * IDX_DIM + d], kv, qk0);
                qk1 = sycl::fma(iq[1 * IDX_DIM + d], kv, qk1);
                qk2 = sycl::fma(iq[2 * IDX_DIM + d], kv, qk2);
                qk3 = sycl::fma(iq[3 * IDX_DIM + d], kv, qk3);
            }
            const float s0 = sycl::fmax(sycl::reduce_over_group(sg, qk0, sycl::plus<float>()), 0.0f);
            const float s1 = sycl::fmax(sycl::reduce_over_group(sg, qk1, sycl::plus<float>()), 0.0f);
            const float s2 = sycl::fmax(sycl::reduce_over_group(sg, qk2, sycl::plus<float>()), 0.0f);
            const float s3 = sycl::fmax(sycl::reduce_over_group(sg, qk3, sycl::plus<float>()), 0.0f);
            if (lid == 0) {
                scores_out[static_cast<size_t>(t) * max_nv + b] = (s0 + s1 + s2 + s3) * idx_scale;
            }
        });
}

// ============================================================================
// MoE & Shared Expert Kernels
// ============================================================================

inline void launch_moe_router_top8_pack_ctrl(
        sycl::queue & q,
        const float * router_logits, // [T, logit_stride]
        const float * hc_mixed,      // nullable unless ctrl_pkg_out != nullptr (T=1)
        int32_t * top_idx_out,       // [T, 8]
        float * top_w_out,           // [T, 8]
        uint8_t * ctrl_pkg_out,      // optional single-token contiguous [idx(32B), w(32B), x(8192B)]
        int32_t n_tokens,
        int32_t logit_stride = N_EXPERTS,
        float * shexp_gate_logit_out = nullptr) {
    const size_t n_wgs = static_cast<size_t>((n_tokens + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t t = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (t >= n_tokens) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const float * rl = router_logits + static_cast<size_t>(t) * logit_stride;

            if (ctrl_pkg_out && t == 0) {
                float * x_dst = reinterpret_cast<float *>(ctrl_pkg_out + 64);
                for (int32_t d = lid; d < D_MODEL; d += SG_SIZE) {
                    x_dst[d] = hc_mixed[d];
                }
            }

            float vals[16];
            float max_l = -1e30f;
            for (int c = 0; c < 16; ++c) {
                const float v = rl[c * SG_SIZE + lid];
                vals[c] = v;
                max_l = sycl::fmax(max_l, v);
            }
            max_l = sycl::reduce_over_group(sg, max_l, sycl::maximum<float>());

            float sum_p = 0.0f;
            for (int c = 0; c < 16; ++c) {
                const float p = sycl::exp(vals[c] - max_l);
                vals[c] = p;
                sum_p += p;
            }
            sum_p = sycl::reduce_over_group(sg, sum_p, sycl::plus<float>());
            const float inv_p = 1.0f / sum_p;
            for (int c = 0; c < 16; ++c) {
                vals[c] *= inv_p;
            }

            float sel_w[N_EXPERTS_USED];
            int32_t sel_i[N_EXPERTS_USED];
            float w_sum = 0.0f;

            for (int k = 0; k < N_EXPERTS_USED; ++k) {
                float local_best = -1.0f;
                int32_t local_idx = N_EXPERTS;
                for (int c = 0; c < 16; ++c) {
                    const float p = vals[c];
                    const int32_t e = c * SG_SIZE + lid;
                    if (p > local_best) {
                        local_best = p;
                        local_idx = e;
                    }
                }
                const float g_best = sycl::reduce_over_group(sg, local_best, sycl::maximum<float>());
                const int32_t cand_idx = (local_best == g_best) ? local_idx : N_EXPERTS;
                const int32_t g_idx = sycl::reduce_over_group(sg, cand_idx, sycl::minimum<int32_t>());

                for (int c = 0; c < 16; ++c) {
                    if (c * SG_SIZE + lid == g_idx) {
                        vals[c] = -1.0f;
                    }
                }
                sel_w[k] = g_best;
                sel_i[k] = g_idx;
                w_sum += g_best;
            }

            if (lid == 0) {
                if (shexp_gate_logit_out) {
                    shexp_gate_logit_out[t] = rl[N_EXPERTS];
                }
                const float inv_w = 1.0f / sycl::fmax(w_sum, 6.103515625e-5f);
                for (int k = 0; k < N_EXPERTS_USED; ++k) {
                    const float wk = sel_w[k] * inv_w;
                    top_idx_out[t * N_EXPERTS_USED + k] = sel_i[k];
                    top_w_out[t * N_EXPERTS_USED + k]   = wk;
                    if (ctrl_pkg_out && t == 0) {
                        reinterpret_cast<int32_t *>(ctrl_pkg_out)[k]     = sel_i[k];
                        reinterpret_cast<float *>(ctrl_pkg_out + 32)[k]  = wk;
                    }
                }
            }
        });
}

inline void launch_swiglu(
        sycl::queue & q,
        float * gate_dst,
        const float * up,
        int32_t total) {
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        gate_dst[idx] = silu_dev(gate_dst[idx]) * up[idx];
    });
}

inline void launch_shexp_gate_up_swiglu_t1(
        sycl::queue & q,
        const uint8_t * gate_w,
        const uint8_t * up_w,
        const float * x,
        float * hidden_out) {
    // D_FF_SHEXP = 512 rows, D_MODEL = 2048 cols (padded Q8_0: 64*36 = 2304 B/row)
    // Sequential gate then up per sub-group -> 0 spill, 1 kernel launch instead of 3!
    constexpr int SPLIT_K = 4;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K; // 2
    constexpr size_t Q8_ROW_BYTES = (D_MODEL / 32) * 36;
    const size_t n_wgs = static_cast<size_t>((D_FF_SHEXP + ROWS_PER_WG - 1) / ROWS_PER_WG);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t r    = wg_id * ROWS_PER_WG + local_r;
                const size_t roff  = static_cast<size_t>(r) * Q8_ROW_BYTES;

                float acc[1]{0.0f};
                row_dot_quant_sg16<GGMLType::Q8_0, 1>(sg, gate_w + roff, x, D_MODEL, D_MODEL, 0, 1, lid, k_split, SPLIT_K, acc);
                const float gs = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());

                row_dot_quant_sg16<GGMLType::Q8_0, 1>(sg, up_w + roff, x, D_MODEL, D_MODEL, 0, 1, lid, k_split, SPLIT_K, acc);
                const float us = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());

                if (lid == 0) {
                    slm[local_r * (SPLIT_K * 2) + k_split * 2 + 0] = gs;
                    slm[local_r * (SPLIT_K * 2) + k_split * 2 + 1] = us;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    float g_tot = 0.0f, u_tot = 0.0f;
                    for (int s = 0; s < SPLIT_K; ++s) {
                        g_tot += slm[local_r * (SPLIT_K * 2) + s * 2 + 0];
                        u_tot += slm[local_r * (SPLIT_K * 2) + s * 2 + 1];
                    }
                    hidden_out[r] = silu_dev(g_tot) * u_tot;
                }
            });
    });
}

inline void launch_shexp_down_scale_t1(
        sycl::queue & q,
        const uint8_t * down_w,
        const float * hidden,
        const float * gate_logit_ptr,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K; // 4
    constexpr size_t Q8_ROW_BYTES = (D_FF_SHEXP / 32) * 36; // 576 B
    const size_t n_wgs = static_cast<size_t>((D_MODEL + ROWS_PER_WG - 1) / ROWS_PER_WG);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;

                float acc[1]{0.0f};
                if (row < D_MODEL) {
                    row_dot_quant_sg16<GGMLType::Q8_0, 1>(
                        sg, down_w + static_cast<size_t>(row) * Q8_ROW_BYTES,
                        hidden, D_FF_SHEXP, D_FF_SHEXP, 0, 1, lid, k_split, SPLIT_K, acc);
                }
                const float sg_sum = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0 && row < D_MODEL) {
                    const float sg_w = sigmoid_dev(gate_logit_ptr[0]);
                    block_out[row] = sg_w * (slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1]);
                }
            });
    });
}

inline void launch_shexp_gate_scale(
        sycl::queue & q,
        const float * sh_gate_logit,
        const float * sh_out,
        float * block_out,
        int32_t n_tokens) {
    const int32_t total = n_tokens * D_MODEL;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t t = idx / D_MODEL;
        const float sg = sigmoid_dev(sh_gate_logit[t]);
        block_out[idx] = sg * sh_out[idx];
    });
}

inline void launch_moe_hit_gate_up_swiglu(
        sycl::queue & q,
        HitExpertBatch batch,
        const float * x,
        float * hidden_out) {
    if (batch.count <= 0) return;
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136; // 1088 B
    const int32_t total_rows = batch.count * D_FF_EXP;

    if (batch.count <= 2) {
        constexpr int SPLIT_K = 2;
        constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K;
        const size_t n_wgs = static_cast<size_t>((total_rows + ROWS_PER_WG - 1) / ROWS_PER_WG);
        q.submit([&](sycl::handler & h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K * 2), h);
            h.parallel_for(
                sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                    auto sg = item.get_sub_group();
                    const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                    const int lid      = static_cast<int>(sg.get_local_id()[0]);
                    const int wg_id    = static_cast<int>(item.get_group(0));
                    const int local_r  = sg_in_wg / SPLIT_K;
                    const int k_split  = sg_in_wg % SPLIT_K;
                    const int32_t gr   = wg_id * ROWS_PER_WG + local_r;

                    float gs = 0.0f, us = 0.0f;
                    if (gr < total_rows) {
                        const int32_t k = gr / D_FF_EXP;
                        const int32_t r = gr % D_FF_EXP;
                        const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;
                        float acc[1]{0.0f};
                        row_dot_quant_sg16<GGMLType::IQ4_XS, 1>(sg, batch.gate_ptrs[k] + off, x, D_MODEL, D_MODEL, 0, 1, lid, k_split, SPLIT_K, acc);
                        gs = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                        row_dot_quant_sg16<GGMLType::IQ4_XS, 1>(sg, batch.up_ptrs[k] + off,   x, D_MODEL, D_MODEL, 0, 1, lid, k_split, SPLIT_K, acc);
                        us = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
                    }
                    if (lid == 0) {
                        slm[local_r * 4 + k_split * 2 + 0] = gs;
                        slm[local_r * 4 + k_split * 2 + 1] = us;
                    }
                    sycl::group_barrier(item.get_group());
                    if (k_split == 0 && lid == 0 && gr < total_rows) {
                        const float g_tot = slm[local_r * 4 + 0] + slm[local_r * 4 + 2];
                        const float u_tot = slm[local_r * 4 + 1] + slm[local_r * 4 + 3];
                        hidden_out[gr] = silu_dev(g_tot) * u_tot;
                    }
                });
        });
        return;
    }

    const size_t n_wgs = static_cast<size_t>((total_rows + SGS_PER_WG - 1) / SGS_PER_WG);
    q.parallel_for(
        sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            auto sg = item.get_sub_group();
            const int32_t gr = static_cast<int32_t>(item.get_global_id(0)) / SG_SIZE;
            if (gr >= total_rows) return;
            const int lid = static_cast<int>(sg.get_local_id()[0]);
            const int32_t k = gr / D_FF_EXP;
            const int32_t r = gr % D_FF_EXP;
            const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;

            float acc[1]{0.0f};
            row_dot_quant_sg16<GGMLType::IQ4_XS, 1>(sg, batch.gate_ptrs[k] + off, x, D_MODEL, D_MODEL, 0, 1, lid, 0, 1, acc);
            const float g_tot = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
            row_dot_quant_sg16<GGMLType::IQ4_XS, 1>(sg, batch.up_ptrs[k] + off,   x, D_MODEL, D_MODEL, 0, 1, lid, 0, 1, acc);
            const float u_tot = sycl::reduce_over_group(sg, acc[0], sycl::plus<float>());
            if (lid == 0) {
                hidden_out[gr] = silu_dev(g_tot) * u_tot;
            }
        });
}

inline void launch_moe_hit_down_accum(
        sycl::queue & q,
        HitExpertBatch batch,
        const float * hidden_in,
        float * block_out) {
    if (batch.count <= 0) return;
    // SPLIT_K=2 -> 4 rows per WG of 128 threads -> 4,096 SGs saturating A750,
    // with ONE subgroup reduction per row across all hit experts.
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K; // 4
    constexpr size_t DOWN_ROW_BYTES = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>((D_MODEL + ROWS_PER_WG - 1) / ROWS_PER_WG);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg & 1;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;
                const size_t roff  = static_cast<size_t>(row) * DOWN_ROW_BYTES;

                float lane_total = 0.0f;
                for (int k = 0; k < batch.count; ++k) {
                    float acc[1];
                    row_dot_quant_sg16<GGMLType::Q4_K, 1>(
                        sg, batch.down_ptrs[k] + roff,
                        hidden_in + k * D_FF_EXP, D_FF_EXP, D_FF_EXP,
                        0, 1, lid, k_split, SPLIT_K, acc);
                    lane_total = sycl::fma(batch.weights[k], acc[0], lane_total);
                }
                const float sg_sum = sycl::reduce_over_group(sg, lane_total, sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    block_out[row] += slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1];
                }
            });
    });
}

// ============================================================================
// GPU-Side Strata Routing & Indirect DP4A MoE / Shared Expert Kernels
// ============================================================================

inline void launch_apply_slot_ptr_updates(
        sycl::queue & q,
        uint8_t ** d_slot_ptrs,
        SlotPtrUpdates upd) {
    if (upd.count <= 0) return;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(SG_SIZE), SG_SIZE),
        [=](sycl::nd_item<1> item) {
            const int tid = static_cast<int>(item.get_local_id(0));
            if (tid < upd.count) {
                d_slot_ptrs[upd.flat_idx[tid]] = upd.ptrs[tid];
            }
        });
}

// ---- flag & direct-to-host writes in host memory visible while a command graph is running ----
// On this platform (Arc A750, i915, oneAPI 2026.2 AOT) a load/store only bypasses GPU L1/L2 to
// reach host memory while a command graph is still executing when both L1 and L2 carry the
// uncached hint and the access is `u[0]` on the pointer itself; an indexed or offset access
// through the same annotated pointer silently becomes a cached one.
using HostFlagRead = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::read_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached,
        sycl::ext::oneapi::experimental::cache_level::L1,
        sycl::ext::oneapi::experimental::cache_level::L2>>));

inline uint32_t host_flag_load(const uint32_t * flag) {
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    sycl::ext::oneapi::experimental::annotated_ptr<const uint32_t, HostFlagRead> u(flag);
    return u[0];
}

using HostFlagWrite = decltype(sycl::ext::oneapi::experimental::properties(
    sycl::ext::intel::experimental::write_hint<sycl::ext::intel::experimental::cache_control<
        sycl::ext::intel::experimental::cache_mode::uncached,
        sycl::ext::oneapi::experimental::cache_level::L1,
        sycl::ext::oneapi::experimental::cache_level::L2>>));

inline void host_flag_store(uint32_t * flag, uint32_t v) {
    sycl::ext::oneapi::experimental::annotated_ptr<uint32_t, HostFlagWrite> u(flag);
    u[0] = v;
}

template <int NT = 1, size_t GATE_BYTES = EXP_GATE_BYTES, size_t UP_BYTES = EXP_UP_BYTES>
inline void launch_moe_router_top8_strata_t1(
        sycl::queue & q,
        const float * router_logits,
        const float * hc_mixed,
        uint8_t ** d_slot_ptrs_base,
        int32_t layer_idx,
        SlotPtrUpdates upd,
        DeviceHitPlan * hit_plan_out,
        uint8_t * ctrl_pkg_out,
        const int32_t * forced_ids = nullptr) {
    // forced_ids: routing replay for the numeric gate. [N_LAYERS * N_EXPERTS_USED] holds a
    // non-zero flag and [layer * N_EXPERTS_USED + k] the expert ids of a recorded run; the
    // weights are still this run's own softmax values, so only the expert choice is forced.
    q.submit([&](sycl::handler & h) {
        h.parallel_for(
        sycl::nd_range<1>(WG_SIZE, WG_SIZE),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
            const int tid = static_cast<int>(item.get_local_id(0));
            if (upd.count > 0) {
                if (tid < upd.count) {
                    d_slot_ptrs_base[upd.flat_idx[tid]] = upd.ptrs[tid];
                }
                sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
                sycl::group_barrier(item.get_group());
            }
            uint8_t * const * layer_slot_ptrs = d_slot_ptrs_base + static_cast<size_t>(layer_idx) * N_EXPERTS;

            constexpr size_t ctrl_bytes = CTRL_PKG_HDR_BYTES + D_MODEL * sizeof(float);
            if (ctrl_pkg_out) {
                const sycl::float4 * src4 = reinterpret_cast<const sycl::float4 *>(hc_mixed);
                for (int i = tid; i < NT * D_MODEL / 4; i += WG_SIZE) {
                    const int row = i / (D_MODEL / 4);
                    auto * dst4 = reinterpret_cast<sycl::float4 *>(ctrl_pkg_out + row * ctrl_bytes + CTRL_PKG_HDR_BYTES);
                    dst4[i % (D_MODEL / 4)] = src4[i];
                }
            }

            if (tid >= NT * SG_SIZE) return;
            const int row = tid / SG_SIZE;
            auto * pkg = ctrl_pkg_out ? ctrl_pkg_out + row * ctrl_bytes : nullptr;
            auto * plan = hit_plan_out + row;
            const float * logits = router_logits + row * (N_EXPERTS + 1);
            auto sg = item.get_sub_group();
            const int lid = static_cast<int>(sg.get_local_id()[0]);

            float vals[16];
            float max_l = -1e30f;
            for (int c = 0; c < 16; ++c) {
                const float v = logits[c * SG_SIZE + lid];
                vals[c] = v;
                max_l = sycl::fmax(max_l, v);
            }
            max_l = sycl::reduce_over_group(sg, max_l, sycl::maximum<float>());

            float sum_p = 0.0f;
            for (int c = 0; c < 16; ++c) {
                const float p = sycl::exp(vals[c] - max_l);
                vals[c] = p;
                sum_p += p;
            }
            sum_p = sycl::reduce_over_group(sg, sum_p, sycl::plus<float>());
            const float inv_p = 1.0f / sum_p;
            for (int c = 0; c < 16; ++c) {
                vals[c] *= inv_p;
            }

            float sel_w[N_EXPERTS_USED];
            int32_t sel_i[N_EXPERTS_USED];
            float w_sum = 0.0f;
            if (forced_ids && forced_ids[N_LAYERS * N_EXPERTS_USED] != 0) {
                for (int k = 0; k < N_EXPERTS_USED; ++k) {
                    const int32_t e = forced_ids[layer_idx * N_EXPERTS_USED + k];
                    sel_i[k] = e;
                    sel_w[k] = sycl::select_from_group(sg, vals[e / SG_SIZE], e % SG_SIZE);
                    w_sum += sel_w[k];
                }
            } else {
                // Top-8 in descending probability, lower id first on equal values. Every lane
                // owns sixteen probabilities; per round each lane offers its best remaining one
                // (its global expert id) through local memory, and the winner is found with four
                // sub-group shuffles instead of sixteen serial SLM reads per lane.
                bool used[16];
                for (int c = 0; c < 16; ++c) used[c] = false;
                for (int k = 0; k < N_EXPERTS_USED; ++k) {
                    float local_best = -1.0f;
                    int32_t local_c = -1;
                    for (int c = 0; c < 16; ++c) {
                        if (!used[c] && vals[c] > local_best) {
                            local_best = vals[c];
                            local_c = c;
                        }
                    }
                    const int32_t local_e = (local_c >= 0) ? local_c * SG_SIZE + lid : N_EXPERTS;
                    float g_best = local_best;
                    int32_t g_idx = local_e;
                    for (int off = SG_SIZE >> 1; off > 0; off >>= 1) {
                        const float ov = sycl::select_from_group(sg, g_best, lid ^ off);
                        const int32_t oe = sycl::select_from_group(sg, g_idx, lid ^ off);
                        if (ov > g_best || (ov == g_best && oe < g_idx)) {
                            g_best = ov;
                            g_idx  = oe;
                        }
                    }
                    if (g_idx == local_e && local_c >= 0) used[local_c] = true;
                    sel_w[k] = g_best;
                    sel_i[k] = g_idx;
                    w_sum += g_best;
                }
            }

            // Epilogue, one lane per selected expert: the slot-table loads go out together and
            // the hit/miss ranks come from one ballot instead of a serial walk by lane 0.
            // Lanes are visited in selection order, so the plan keeps its original ordering.
            const float inv_w = 1.0f / sycl::fmax(w_sum, 6.103515625e-5f);
            // The sub-group has 16 lanes but only eight experts: lanes 8..15 take part in the
            // collective with a null slot and write nothing.
            const bool active     = lid < N_EXPERTS_USED;
            const int32_t e = active ? sel_i[lid] : 0;
            const float wk  = active ? sel_w[lid] * inv_w : 0.0f;
            if (pkg && active) {
                reinterpret_cast<int32_t *>(pkg)[lid]     = e;
                reinterpret_cast<float *>(pkg + 32)[lid]  = wk;
            }
            uint8_t * base = active ? layer_slot_ptrs[e] : nullptr;
            const bool hit        = base != nullptr;
            const int32_t hit_rank = sycl::exclusive_scan_over_group(sg, hit ? 1 : 0, sycl::plus<int>());
            const int32_t hit_cnt  = sycl::reduce_over_group(sg, hit ? 1 : 0, sycl::plus<int>());
            if (active) {
                if (hit) {
                    plan->gate_ptrs[hit_rank] = base;
                    plan->up_ptrs[hit_rank]   = base + GATE_BYTES;
                    plan->down_ptrs[hit_rank] = base + GATE_BYTES + UP_BYTES;
                    plan->weights[hit_rank]   = wk;
                } else {
                    const int32_t miss_rank = lid - hit_rank;
                    plan->miss_ids[miss_rank]     = e;
                    plan->miss_weights[miss_rank] = wk;
                    if (pkg) {
                        reinterpret_cast<int32_t *>(pkg + 72)[miss_rank] = e;
                        reinterpret_cast<float *>(pkg + 104)[miss_rank]  = wk;
                    }
                }
            }
            if (lid == 0) {
                plan->hit_count  = hit_cnt;
                plan->miss_count = N_EXPERTS_USED - hit_cnt;
                if (pkg) {
                    reinterpret_cast<int32_t *>(pkg + 64)[0] = hit_cnt;
                    reinterpret_cast<int32_t *>(pkg + 68)[0] = N_EXPERTS_USED - hit_cnt;
                }
            }
        });
    });
}

// Router variant for the host bridge: identical routing / hit-plan output, but
// the control package is written straight into pinned host memory (MoeDoorbell)
// and published with `seq` as the very last action of the kernel. No D2H copy
// and no event wait are needed on the host side.
template <int NT = 1>
inline sycl::event launch_moe_router_doorbell_t1(
        sycl::queue & q,
        const float * router_logits,
        const float * hc_mixed,
        uint8_t ** d_slot_ptrs_base,
        int32_t layer_idx,
        SlotPtrUpdates upd,
        DeviceHitPlan * hit_plan_out,
        MoeDoorbell * db_out,
        uint32_t seq) {
    return q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint32_t, 2> slm(sycl::range<2>(NT, 2 + N_EXPERTS_USED), h);
        h.parallel_for(
            sycl::nd_range<1>(WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int tid = static_cast<int>(item.get_local_id(0));
                if (upd.count > 0) {
                    if (tid < upd.count) {
                        d_slot_ptrs_base[upd.flat_idx[tid]] = upd.ptrs[tid];
                    }
                    sycl::atomic_fence(sycl::memory_order::acq_rel, sycl::memory_scope::device);
                    sycl::group_barrier(item.get_group());
                }
                uint8_t * const * layer_slot_ptrs = d_slot_ptrs_base + static_cast<size_t>(layer_idx) * N_EXPERTS;

                // Router input rows -> host (posted PCIe writes), done by the whole group first.
                const sycl::float4 * src4 = reinterpret_cast<const sycl::float4 *>(hc_mixed);
                for (int i = tid; i < NT * D_MODEL / 4; i += WG_SIZE) {
                    const int row = i / (D_MODEL / 4);
                    sycl::float4 * dst4 = reinterpret_cast<sycl::float4 *>(db_out->x[row]);
                    dst4[i % (D_MODEL / 4)] = src4[i];
                }

                if (tid < NT * SG_SIZE) {
                    const int row = tid / SG_SIZE;
                    auto * plan = hit_plan_out + row;
                    const float * logits = router_logits + row * (N_EXPERTS + 1);
                    auto sg = item.get_sub_group();
                    const int lid = static_cast<int>(sg.get_local_id()[0]);

                    float vals[16];
                    float max_l = -1e30f;
                    for (int c = 0; c < 16; ++c) {
                        const float v = logits[c * SG_SIZE + lid];
                        vals[c] = v;
                        max_l = sycl::fmax(max_l, v);
                    }
                    max_l = sycl::reduce_over_group(sg, max_l, sycl::maximum<float>());

                    float sum_p = 0.0f;
                    for (int c = 0; c < 16; ++c) {
                        const float p = sycl::exp(vals[c] - max_l);
                        vals[c] = p;
                        sum_p += p;
                    }
                    sum_p = sycl::reduce_over_group(sg, sum_p, sycl::plus<float>());
                    const float inv_p = 1.0f / sum_p;
                    for (int c = 0; c < 16; ++c) {
                        vals[c] *= inv_p;
                    }

                    float sel_w[N_EXPERTS_USED];
                    int32_t sel_i[N_EXPERTS_USED];
                    float w_sum = 0.0f;
                    for (int k = 0; k < N_EXPERTS_USED; ++k) {
                        float local_best = -1.0f;
                        int32_t local_idx = N_EXPERTS;
                        for (int c = 0; c < 16; ++c) {
                            const float p = vals[c];
                            const int32_t e = c * SG_SIZE + lid;
                            if (p > local_best) {
                                local_best = p;
                                local_idx = e;
                            }
                        }
                        const float g_best = sycl::reduce_over_group(sg, local_best, sycl::maximum<float>());
                        const int32_t cand_idx = (local_best == g_best) ? local_idx : N_EXPERTS;
                        const int32_t g_idx = sycl::reduce_over_group(sg, cand_idx, sycl::minimum<int32_t>());
                        for (int c = 0; c < 16; ++c) {
                            if (c * SG_SIZE + lid == g_idx) vals[c] = -1.0f;
                        }
                        sel_w[k] = g_best;
                        sel_i[k] = g_idx;
                        w_sum += g_best;
                    }

                    if (lid == 0) {
                        const float inv_w = 1.0f / sycl::fmax(w_sum, 6.103515625e-5f);
                        int32_t hit_cnt  = 0;
                        int32_t miss_cnt = 0;
                        for (int k = 0; k < N_EXPERTS_USED; ++k) {
                            const int32_t e = sel_i[k];
                            const float wk  = sel_w[k] * inv_w;
                            db_out->ids[row][k] = e;
                            db_out->w[row][k]   = wk;
                            slm[row][k] = static_cast<uint32_t>(e);
                            const uint8_t * base = layer_slot_ptrs[e];
                            if (base != nullptr) {
                                plan->gate_ptrs[hit_cnt] = base;
                                plan->up_ptrs[hit_cnt]   = base + EXP_GATE_BYTES;
                                plan->down_ptrs[hit_cnt] = base + EXP_GATE_BYTES + EXP_UP_BYTES;
                                plan->weights[hit_cnt]   = wk;
                                ++hit_cnt;
                            } else {
                                plan->miss_ids[miss_cnt]     = e;
                                plan->miss_weights[miss_cnt] = wk;
                                db_out->miss_ids[row][miss_cnt] = e;
                                db_out->miss_w[row][miss_cnt]   = wk;
                                ++miss_cnt;
                            }
                        }
                        plan->hit_count  = hit_cnt;
                        plan->miss_count = miss_cnt;
                        db_out->n_hit[row]  = hit_cnt;
                        db_out->n_miss[row] = miss_cnt;
                        slm[row][N_EXPERTS_USED]     = static_cast<uint32_t>(miss_cnt);
                        slm[row][N_EXPERTS_USED + 1] = static_cast<uint32_t>(hit_cnt);
                    }
                }
                sycl::group_barrier(item.get_group());
                if (tid == 0) {
                    uint32_t sum = 0;
                    for (int row = 0; row < NT; ++row) {
                        for (int k = 0; k < N_EXPERTS_USED; ++k) {
                            sum = sum * 31u + slm[row][k] * 7u + static_cast<uint32_t>(k);
                        }
                        sum = sum * 1315423911u + slm[row][N_EXPERTS_USED];
                    }
                    db_out->magic    = BRIDGE_MAGIC;
                    db_out->checksum = sum;
                    sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::system,
                                      sycl::access::address_space::global_space>(db_out->seq).store(seq);
                }
            });
    });
}

inline void launch_shexp_gate_up_swiglu_q8_t1(
        sycl::queue & q,
        const uint8_t * gate_w,
        const uint8_t * up_w,
        const BlockQ8_1 * x_q8,
        float * hidden_out) {
    constexpr int SPLIT_K = 4;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K; // 2
    constexpr size_t Q8_ROW_BYTES = (D_MODEL / 32) * 36;
    const size_t n_wgs = static_cast<size_t>((D_FF_SHEXP + ROWS_PER_WG - 1) / ROWS_PER_WG);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg % SPLIT_K;
                const int32_t r    = wg_id * ROWS_PER_WG + local_r;
                const size_t roff  = static_cast<size_t>(r) * Q8_ROW_BYTES;

                const float ga = row_dot_quant_q8_1_sg16<GGMLType::Q8_0>(gate_w + roff, x_q8, D_MODEL, lid, k_split, SPLIT_K);
                const float gs = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
                const float ua = row_dot_quant_q8_1_sg16<GGMLType::Q8_0>(up_w + roff, x_q8, D_MODEL, lid, k_split, SPLIT_K);
                const float us = sycl::reduce_over_group(sg, ua, sycl::plus<float>());

                if (lid == 0) {
                    slm[local_r * (SPLIT_K * 2) + k_split * 2 + 0] = gs;
                    slm[local_r * (SPLIT_K * 2) + k_split * 2 + 1] = us;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    float g_tot = 0.0f, u_tot = 0.0f;
                    for (int s = 0; s < SPLIT_K; ++s) {
                        g_tot += slm[local_r * (SPLIT_K * 2) + s * 2 + 0];
                        u_tot += slm[local_r * (SPLIT_K * 2) + s * 2 + 1];
                    }
                    hidden_out[r] = silu_dev(g_tot) * u_tot;
                }
            });
    });
}

inline void launch_shexp_down_scale_q8_t1(
        sycl::queue & q,
        const uint8_t * down_w,
        const float * hidden,
        const float * gate_logit_ptr,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K; // 4
    constexpr size_t Q8_ROW_BYTES = (D_FF_SHEXP / 32) * 36;
    const size_t n_wgs = static_cast<size_t>((D_MODEL + ROWS_PER_WG - 1) / ROWS_PER_WG);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_q8(sycl::range<1>(D_FF_SHEXP / 32), h);
        sycl::local_accessor<float, 1>     slm_red(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                auto slm_ptr       = slm_q8.template get_multi_ptr<sycl::access::decorated::no>().get();

                // All 8 SGs in WG collaboratively quantize 16 Q8_1 blocks of hidden[512] into SLM
                for (int r = 0; r < 2; ++r) {
                    const int blk = sg_in_wg * 2 + r;
                    const sycl::float2 xv = *reinterpret_cast<const sycl::float2 *>(hidden + blk * 32 + lid * 2);
                    quantize_block_q8_1_sg16(sg, lid, xv.x(), xv.y(), slm_ptr + blk);
                }
                sycl::group_barrier(item.get_group());

                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg & 1;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;
                const float acc = row_dot_quant_q8_1_sg16<GGMLType::Q8_0>(
                    down_w + static_cast<size_t>(row) * Q8_ROW_BYTES,
                    slm_ptr, D_FF_SHEXP, lid, k_split, SPLIT_K);
                const float sg_sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lid == 0) {
                    slm_red[local_r * SPLIT_K + k_split] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    const float sg_w = sigmoid_dev(gate_logit_ptr[0]);
                    block_out[row] = sg_w * (slm_red[local_r * SPLIT_K + 0] + slm_red[local_r * SPLIT_K + 1]);
                }
            });
    });
}

inline void launch_moe_hit_gate_up_swiglu_indirect_q8_t1(
        sycl::queue & q,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * hidden_q8_out) {
    constexpr int MOE_WG  = 512;
    constexpr int MOE_SGS = MOE_WG / SG_SIZE; // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / MOE_SGS; // 16
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm_hid(sycl::range<1>(MOE_SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N_EXPERTS_USED * WGS_PER_EXP) * MOE_WG, MOE_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int wg_id  = static_cast<int>(item.get_group(0));
                const int k      = wg_id / WGS_PER_EXP;
                if (k >= plan->hit_count) return;
                const int wg_blk = wg_id % WGS_PER_EXP;
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                const int32_t r  = wg_blk * MOE_SGS + sg_id;
                const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;

                const float ga = row_dot_quant_q8_1_sg16<GGMLType::IQ4_XS>(plan->gate_ptrs[k] + off, x_q8, D_MODEL, lid, 0, 1);
                const float g_tot = sycl::reduce_over_group(sg, ga, sycl::plus<float>());
                const float ua = row_dot_quant_q8_1_sg16<GGMLType::IQ4_XS>(plan->up_ptrs[k] + off, x_q8, D_MODEL, lid, 0, 1);
                const float u_tot = sycl::reduce_over_group(sg, ua, sycl::plus<float>());

                if (lid == 0) {
                    slm_hid[sg_id] = silu_dev(g_tot) * u_tot;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    quantize_block_q8_1_sg16(
                        sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1],
                        hidden_q8_out + k * WGS_PER_EXP + wg_blk);
                }
            });
    });
}

inline void launch_moe_hit_down_accum_indirect_q8_t1(
        sycl::queue & q,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hidden_q8_in,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int ROWS_PER_WG = SGS_PER_WG / SPLIT_K; // 4
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32; // 16
    constexpr size_t DOWN_ROW_BYTES = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>((D_MODEL + ROWS_PER_WG - 1) / ROWS_PER_WG);

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(ROWS_PER_WG * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t hit_cnt = plan->hit_count;
                if (hit_cnt <= 0) return;

                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const int wg_id    = static_cast<int>(item.get_group(0));
                const int local_r  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg & 1;
                const int32_t row  = wg_id * ROWS_PER_WG + local_r;
                const size_t roff  = static_cast<size_t>(row) * DOWN_ROW_BYTES;

                float lane_total = 0.0f;
                for (int k = 0; k < hit_cnt; ++k) {
                    const float acc = row_dot_quant_q8_1_sg16<GGMLType::Q4_K>(
                        plan->down_ptrs[k] + roff, hidden_q8_in + k * BLKS_PER_EXP,
                        D_FF_EXP, lid, k_split, SPLIT_K);
                    lane_total = sycl::fma(plan->weights[k], acc, lane_total);
                }
                const float sg_sum = sycl::reduce_over_group(sg, lane_total, sycl::plus<float>());
                if (lid == 0) {
                    slm[local_r * SPLIT_K + k_split] = sg_sum;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    block_out[row] += slm[local_r * SPLIT_K + 0] + slm[local_r * SPLIT_K + 1];
                }
            });
    });
}

template <int NT = 1>
inline void launch_shexp_and_moe_hit_gate_up_q8_t1(
        sycl::queue & q,
        const uint8_t * shexp_gate_w,
        const uint8_t * shexp_up_w,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * shexp_hid_q8_out,
        BlockQ8_1 * hit_hid_q8_out) {
    static_assert(D_FF_SHEXP == D_FF_EXP, "Shared and routed expert hidden dims must match");
    constexpr int FUSED_WG = 512; // 32 SGs/WG -> 1 (gate, up) pair/SG -> 32 rows/WG = 1 BlockQ8_1 (zero spill)
    constexpr int FUSED_SGS = FUSED_WG / SG_SIZE; // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / FUSED_SGS; // 16
    constexpr int WGS_PER_TOKEN = (1 + N_EXPERTS_USED) * WGS_PER_EXP;
    constexpr size_t Q8_ROW_BYTES   = (D_MODEL / 32) * 36;
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(D_MODEL / 32), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(FUSED_SGS), h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NT * WGS_PER_TOKEN) * FUSED_WG, FUSED_WG),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int group = static_cast<int>(item.get_group(0));
                const int row = group / WGS_PER_TOKEN;
                const int wg_id = group % WGS_PER_TOKEN;
                const DeviceHitPlan & hits = plan[row];
                const int wg_grp = wg_id / WGS_PER_EXP; // 0 = shexp, 1..8 = hit k=0..7
                if (wg_grp > 0 && (wg_grp - 1) >= hits.hit_count) return;

                const int wg_blk = wg_id % WGS_PER_EXP;
                const int tid    = static_cast<int>(item.get_local_id(0));
                const int sg_id  = tid / SG_SIZE;
                const int lid    = static_cast<int>(sg.get_local_id()[0]);
                auto slm_x_ptr   = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();

                if (tid < (D_MODEL / 32)) {
                    slm_x_ptr[tid] = x_q8[row * (D_MODEL / 32) + tid];
                }
                sycl::group_barrier(item.get_group());

                const int32_t r = wg_blk * FUSED_SGS + sg_id;
                float g = 0.0f, u = 0.0f;
                if (wg_grp == 0) {
                    const size_t off = static_cast<size_t>(r) * Q8_ROW_BYTES;
                    row_dot_quant_q8_1_2row_sg16<GGMLType::Q8_0>(
                        shexp_gate_w + off, shexp_up_w + off, slm_x_ptr, D_MODEL, lid, 0, 1, g, u);
                } else {
                    const int k = wg_grp - 1;
                    const size_t off = static_cast<size_t>(r) * GATE_ROW_BYTES;
                    row_dot_quant_q8_1_2row_sg16<GGMLType::IQ4_XS>(
                        hits.gate_ptrs[k] + off, hits.up_ptrs[k] + off, slm_x_ptr, D_MODEL, lid, 0, 1, g, u);
                }

                const float rg = sycl::reduce_over_group(sg, g, sycl::plus<float>());
                const float ru = sycl::reduce_over_group(sg, u, sycl::plus<float>());
                if (lid == 0) {
                    slm_hid[sg_id] = silu_dev(rg) * ru;
                }
                sycl::group_barrier(item.get_group());
                if (sg_id == 0) {
                    BlockQ8_1 * dst_blk = (wg_grp == 0)
                        ? (shexp_hid_q8_out + row * WGS_PER_EXP + wg_blk)
                        : (hit_hid_q8_out + (row * N_EXPERTS_USED + wg_grp - 1) * WGS_PER_EXP + wg_blk);
                    quantize_block_q8_1_sg16(sg, lid, slm_hid[lid * 2], slm_hid[lid * 2 + 1], dst_blk);
                }
            });
    });
}

template <int NT = 1>
inline void launch_shexp_and_moe_hit_down_q8_t1(
        sycl::queue & q,
        const uint8_t * shexp_down_w,
        const BlockQ8_1 * shexp_hid_q8,
        const float * gate_logit_ptr,
        const DeviceHitPlan * plan,
        const BlockQ8_1 * hit_hid_q8,
        float * block_out) {
    constexpr int SPLIT_K = 2;
    constexpr int PAIRS_PER_WG = SGS_PER_WG / SPLIT_K; // 4 pairs -> 8 rows/WG
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32; // 16
    constexpr size_t SHEXP_DOWN_ROW_BYTES = (D_FF_SHEXP / 32) * 36;
    constexpr size_t EXP_DOWN_ROW_BYTES   = (D_FF_EXP / 256) * 144;
    const size_t n_wgs = static_cast<size_t>(D_MODEL / (PAIRS_PER_WG * 2)); // 256 WGs

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> slm(sycl::range<1>(PAIRS_PER_WG * 2 * SPLIT_K), h);
        h.parallel_for(
            sycl::nd_range<1>(NT * n_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto sg = item.get_sub_group();
                const int sg_in_wg = static_cast<int>(item.get_local_id(0)) / SG_SIZE;
                const int lid      = static_cast<int>(sg.get_local_id()[0]);
                const size_t group = item.get_group(0);
                const int row = static_cast<int>(group / n_wgs);
                const int wg_id = static_cast<int>(group % n_wgs);
                const DeviceHitPlan & hits = plan[row];
                const int local_p  = sg_in_wg / SPLIT_K;
                const int k_split  = sg_in_wg & 1;
                const int32_t r0   = wg_id * (PAIRS_PER_WG * 2) + local_p * 2;

                float sa0 = 0.0f, sa1 = 0.0f;
                const size_t sh_off0 = static_cast<size_t>(r0) * SHEXP_DOWN_ROW_BYTES;
                row_dot_quant_q8_1_2row_sg16<GGMLType::Q8_0>(
                    shexp_down_w + sh_off0, shexp_down_w + sh_off0 + SHEXP_DOWN_ROW_BYTES,
                    shexp_hid_q8 + row * (D_FF_SHEXP / 32), D_FF_SHEXP, lid, k_split, SPLIT_K, sa0, sa1);
                const float sg_w = sigmoid_dev(gate_logit_ptr[row * (N_EXPERTS + 1)]);
                float tot0 = sg_w * sa0;
                float tot1 = sg_w * sa1;

                const int32_t hit_cnt = hits.hit_count;
                const size_t exp_off0 = static_cast<size_t>(r0) * EXP_DOWN_ROW_BYTES;
                for (int k = 0; k < hit_cnt; ++k) {
                    const uint8_t * dp0 = hits.down_ptrs[k] + exp_off0;
                    float ea0 = 0.0f, ea1 = 0.0f;
                    row_dot_quant_q8_1_2row_sg16<GGMLType::Q4_K>(
                        dp0, dp0 + EXP_DOWN_ROW_BYTES,
                        hit_hid_q8 + (row * N_EXPERTS_USED + k) * BLKS_PER_EXP, D_FF_EXP, lid, k_split, SPLIT_K, ea0, ea1);
                    const float wk = hits.weights[k];
                    tot0 = sycl::fma(wk, ea0, tot0);
                    tot1 = sycl::fma(wk, ea1, tot1);
                }

                const float s0 = sycl::reduce_over_group(sg, tot0, sycl::plus<float>());
                const float s1 = sycl::reduce_over_group(sg, tot1, sycl::plus<float>());
                if (lid == 0) {
                    slm[(local_p * 2 + 0) * SPLIT_K + k_split] = s0;
                    slm[(local_p * 2 + 1) * SPLIT_K + k_split] = s1;
                }
                sycl::group_barrier(item.get_group());
                if (k_split == 0 && lid == 0) {
                    const float y0 = slm[(local_p * 2 + 0) * SPLIT_K + 0] + slm[(local_p * 2 + 0) * SPLIT_K + 1];
                    const float y1 = slm[(local_p * 2 + 1) * SPLIT_K + 0] + slm[(local_p * 2 + 1) * SPLIT_K + 1];
                    *reinterpret_cast<sycl::float2 *>(block_out + row * D_MODEL + r0) = sycl::float2(y0, y1);
                }
            });
    });
}

inline void launch_vec_add_f32(
        sycl::queue & q,
        float * dst,
        const float * src,
        int32_t n) {
    const size_t global = static_cast<size_t>((n + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx < n) {
            dst[idx] += src[idx];
        }
    });
}

// Raises a host flag; used right after a D2H copy of a package so the host can read the
// package without an event (the in-order queue has finished the copy when this runs).
inline void launch_host_flag_set(sycl::queue & q, uint32_t * host_flag) {
    q.single_task([=]() { host_flag_store(host_flag, 1u); });
}

// Bounded wait for a non-zero host flag that the host cleared before the step. The poll count
// (1 = flag was already up) and the timeout (1 = the flag never came) go to host memory.
inline void launch_host_flag_wait(
        sycl::queue & q,
        const uint32_t * host_flag,
        uint32_t bound,
        uint32_t * spins_out,
        uint32_t * tmo_out) {
    q.single_task([=]() {
        uint32_t i = 0;
        for (; i < bound; ++i) {
            if (host_flag_load(host_flag) != 0u) break;
        }
        host_flag_store(spins_out, i + 1);
        host_flag_store(tmo_out, (i == bound) ? 1u : 0u);
    });
}

// The same wait, followed by `dst += host_rows` (the CPU experts of one layer).
// Flag encoding: 1u = legacy always-add; 0x80u | (has_tok0 << 1) | (has_tok1 << 2) = selective skip.
inline void launch_host_wait_add_f32(
        sycl::queue & q,
        float * dst,
        const float * host_rows,
        const uint32_t * host_flag,
        uint32_t bound,
        uint32_t * spins_out,
        uint32_t * tmo_out,
        int32_t n) {
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint32_t, 1> slm_flag(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(WG_SIZE, WG_SIZE), [=](sycl::nd_item<1> item) {
            const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
            if (tid == 0) {
                uint32_t i = 0;
                uint32_t fv = 0u;
                for (; i < bound; ++i) {
                    fv = host_flag_load(host_flag);
                    if (fv != 0u) break;
                }
                slm_flag[0] = fv;
                host_flag_store(spins_out, i + 1);
                host_flag_store(tmo_out, (i == bound) ? 1u : 0u);
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            sycl::group_barrier(item.get_group());
            const uint32_t fv = slm_flag[0];
            if (fv == 1u || (fv & 2u) != 0u) {
                for (int32_t idx = tid; idx < n; idx += WG_SIZE) {
                    dst[idx] += host_rows[idx];
                }
            }
        });
    });
}

inline void launch_host_wait_add2_f32(
        sycl::queue & q,
        float * dst0,
        float * dst1,
        const float * host_rows0,
        const float * host_rows1,
        const uint32_t * host_flag,
        uint32_t bound,
        uint32_t * spins_out0,
        uint32_t * spins_out1,
        uint32_t * tmo_out0,
        uint32_t * tmo_out1,
        int32_t n) {
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<uint32_t, 1> slm_flag(sycl::range<1>(1), h);
        h.parallel_for(sycl::nd_range<1>(WG_SIZE, WG_SIZE), [=](sycl::nd_item<1> item) {
            const int32_t tid = static_cast<int32_t>(item.get_local_id(0));
            if (tid == 0) {
                uint32_t i = 0;
                uint32_t fv = 0u;
                for (; i < bound; ++i) {
                    fv = host_flag_load(host_flag);
                    if (fv != 0u) break;
                }
                slm_flag[0] = fv;
                host_flag_store(spins_out0, i + 1);
                host_flag_store(spins_out1, i + 1);
                host_flag_store(tmo_out0, (i == bound) ? 1u : 0u);
                host_flag_store(tmo_out1, (i == bound) ? 1u : 0u);
            }
            sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
            sycl::group_barrier(item.get_group());
            const uint32_t fv = slm_flag[0];
            const bool add0 = (fv == 1u) || ((fv & 2u) != 0u);
            const bool add1 = (fv == 1u) || ((fv & 4u) != 0u);
            if (!add0 && !add1) return;
            for (int32_t idx = tid; idx < 2 * n; idx += WG_SIZE) {
                if (idx < n) {
                    if (add0) dst0[idx] += host_rows0[idx];
                } else {
                    if (add1) dst1[idx - n] += host_rows1[idx - n];
                }
            }
        });
    });
}

// The same bounded wait, but it first raises `ready`: the host may only start its work once
// the package before this kernel has landed, and this kernel is next in the queue.
inline void launch_host_flag_wait_ready(
        sycl::queue & q,
        const uint32_t * host_flag,
        uint32_t bound,
        uint32_t * spins_out,
        uint32_t * tmo_out,
        uint32_t * ready) {
    q.single_task([=]() {
        host_flag_store(ready, 1u);
        uint32_t i = 0;
        for (; i < bound; ++i) {
            if (host_flag_load(host_flag) != 0u) break;
        }
        host_flag_store(spins_out, i + 1);
        host_flag_store(tmo_out, (i == bound) ? 1u : 0u);
    });
}

// ---- top-5 of a logits vector, on the device ----
struct TopKEntry {
    int32_t id;
    float val;
};

// Better = larger value, lower id on ties (the rule of the host's argmax as well).
inline bool topk_better(TopKEntry a, TopKEntry b) {
    return a.val > b.val || (a.val == b.val && a.id < b.id);
}

// `n_chunks` work-groups; work-group c writes its five best entries to out[5c .. 5c+4].
inline void launch_topk5_f32(
        sycl::queue & q,
        const float * x,
        int32_t n,
        TopKEntry * out,
        int32_t n_chunks) {
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<TopKEntry, 1> slm(sycl::range<1>(WG_SIZE * 5), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(n_chunks) * WG_SIZE, WG_SIZE), [=](sycl::nd_item<1> item) {
            auto slm_ptr = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            const int32_t tid   = static_cast<int32_t>(item.get_local_id(0));
            const int32_t chunk = static_cast<int32_t>(item.get_group(0));
            const int32_t begin = static_cast<int32_t>(static_cast<int64_t>(chunk) * n / n_chunks);
            const int32_t end   = static_cast<int32_t>(static_cast<int64_t>(chunk + 1) * n / n_chunks);
            TopKEntry loc[5];
            for (int k = 0; k < 5; ++k) loc[k] = TopKEntry{0x7fffffff, -3.4e38f};
            for (int32_t i = begin + tid; i < end; i += WG_SIZE) {
                const TopKEntry e{i, x[i]};
                if (topk_better(e, loc[4])) {
                    int k = 4;
                    while (k > 0 && topk_better(e, loc[k - 1])) {
                        loc[k] = loc[k - 1];
                        --k;
                    }
                    loc[k] = e;
                }
            }
            for (int k = 0; k < 5; ++k) slm_ptr[tid * 5 + k] = loc[k];
            sycl::group_barrier(item.get_group());
            // Tree merge (7 levels): a single thread walking WG_SIZE * 5 entries five times
            // costs ~0.3 ms, far more than the scan itself.
            TopKEntry mine[5];
            for (int k = 0; k < 5; ++k) mine[k] = loc[k];
            for (int32_t stride = WG_SIZE / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const TopKEntry * other = slm_ptr + (tid + stride) * 5;
                    TopKEntry merged[5];
                    int32_t a = 0, b = 0;
                    for (int k = 0; k < 5; ++k) {
                        const bool take_mine = b >= 5 || (a < 5 && topk_better(mine[a], other[b]));
                        if (take_mine) merged[k] = mine[a++];
                        else            merged[k] = other[b++];
                    }
                    for (int k = 0; k < 5; ++k) mine[k] = merged[k];
                    for (int k = 0; k < 5; ++k) slm_ptr[tid * 5 + k] = merged[k];
                }
                sycl::group_barrier(item.get_group());
            }
            if (tid == 0) {
                for (int k = 0; k < 5; ++k) out[chunk * 5 + k] = mine[k];
            }
        });
    });
}

// Multi-token batched top-5: one launch covers NT logit rows (bit-exact with NT launch_topk5_f32 calls).
template <int NT>
inline void launch_topk5_f32_tn(
        sycl::queue & q,
        const float * x,      // [NT][n]
        int32_t n,
        TopKEntry * out,      // [NT][n_chunks * 5]
        int32_t n_chunks) {
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<TopKEntry, 1> slm(sycl::range<1>(WG_SIZE * 5), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(NT * n_chunks) * WG_SIZE, WG_SIZE), [=](sycl::nd_item<1> item) {
            auto slm_ptr = slm.get_multi_ptr<sycl::access::decorated::no>().get();
            const int32_t tid   = static_cast<int32_t>(item.get_local_id(0));
            const int32_t grp   = static_cast<int32_t>(item.get_group(0));
            const int32_t tok   = grp / n_chunks;
            const int32_t chunk = grp % n_chunks;
            const float * xt    = x + static_cast<size_t>(tok) * n;
            const int32_t begin = static_cast<int32_t>(static_cast<int64_t>(chunk) * n / n_chunks);
            const int32_t end   = static_cast<int32_t>(static_cast<int64_t>(chunk + 1) * n / n_chunks);
            TopKEntry loc[5];
            for (int k = 0; k < 5; ++k) loc[k] = TopKEntry{0x7fffffff, -3.4e38f};
            for (int32_t i = begin + tid; i < end; i += WG_SIZE) {
                const TopKEntry e{i, xt[i]};
                if (topk_better(e, loc[4])) {
                    int k = 4;
                    while (k > 0 && topk_better(e, loc[k - 1])) {
                        loc[k] = loc[k - 1];
                        --k;
                    }
                    loc[k] = e;
                }
            }
            for (int k = 0; k < 5; ++k) slm_ptr[tid * 5 + k] = loc[k];
            sycl::group_barrier(item.get_group());
            TopKEntry mine[5];
            for (int k = 0; k < 5; ++k) mine[k] = loc[k];
            for (int32_t stride = WG_SIZE / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    const TopKEntry * other = slm_ptr + (tid + stride) * 5;
                    TopKEntry merged[5];
                    int32_t a = 0, b = 0;
                    for (int k = 0; k < 5; ++k) {
                        const bool take_mine = b >= 5 || (a < 5 && topk_better(mine[a], other[b]));
                        if (take_mine) merged[k] = mine[a++];
                        else            merged[k] = other[b++];
                    }
                    for (int k = 0; k < 5; ++k) mine[k] = merged[k];
                    for (int k = 0; k < 5; ++k) slm_ptr[tid * 5 + k] = merged[k];
                }
                sycl::group_barrier(item.get_group());
            }
            if (tid == 0) {
                TopKEntry * dst = out + static_cast<size_t>(tok) * n_chunks * 5 + chunk * 5;
                for (int k = 0; k < 5; ++k) dst[k] = mine[k];
            }
        });
    });
}

inline void launch_topk5_f32_t2(sycl::queue & q, const float * x, int32_t n, TopKEntry * out, int32_t n_chunks) {
    launch_topk5_f32_tn<2>(q, x, n, out, n_chunks);
}

inline void launch_topk5_f32_t3(sycl::queue & q, const float * x, int32_t n, TopKEntry * out, int32_t n_chunks) {
    launch_topk5_f32_tn<3>(q, x, n, out, n_chunks);
}

inline void launch_gather_rows_f32(
        sycl::queue & q,
        const float * src,
        const int32_t * tok_idx,
        float * dst,
        int32_t m) {
    const int32_t total = m * D_MODEL;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t i = idx / D_MODEL;
        const int32_t d = idx % D_MODEL;
        dst[idx] = src[static_cast<size_t>(tok_idx[i]) * D_MODEL + d];
    });
}

inline void launch_scatter_tok_exp_f32(
        sycl::queue & q,
        const float * y_grp,
        const int32_t * tok_idx,
        const int32_t * slot_idx,
        float * tok_exp,
        int32_t m) {
    const int32_t total = m * D_MODEL;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t i = idx / D_MODEL;
        const int32_t d = idx % D_MODEL;
        const size_t dst_off = (static_cast<size_t>(tok_idx[i]) * N_EXPERTS_USED + slot_idx[i]) * D_MODEL + d;
        tok_exp[dst_off] = y_grp[idx];
    });
}

template <int TM = MOE_PREFILL_TM>
inline void moe_tile_gate_up_swiglu_q8_impl(
        sycl::nd_item<2> item,
        const uint8_t * exp_ptr,
        int32_t tile_off,
        int32_t cnt,
        const int32_t * tok_list,
        const BlockQ8_1 * hc_mixed_q8,
        BlockQ8_1 * slm_x_ptr,
        float * slm_hid_ptr,
        BlockQ8_1 * hid_q8_all) {
    static constexpr uint8_t KVAL_U8[16] = {
        0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
        1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
    };
    constexpr int MOE_WG  = 512;
    constexpr int MOE_SGS = MOE_WG / SG_SIZE; // 32
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32; // 16
    constexpr size_t GATE_ROW_BYTES = (D_MODEL / 256) * 136;

    auto sg = item.get_sub_group();
    const int32_t wg_blk = static_cast<int32_t>(item.get_group(1)); // 0..15
    const int tid        = static_cast<int>(item.get_local_id(1));
    const int sg_id      = tid / SG_SIZE; // 0..31
    const int lid        = static_cast<int>(sg.get_local_id()[0]);
    const int32_t r      = wg_blk * MOE_SGS + sg_id;
    const int ib         = lid >> 1;
    const int half       = lid & 1;

    uint32_t * slm_u32 = reinterpret_cast<uint32_t *>(slm_x_ptr);
    constexpr int32_t total_u32 = TM * 80;
    const uint8_t * g_row = exp_ptr + static_cast<size_t>(r) * GATE_ROW_BYTES;
    const uint8_t * u_row = g_row + EXP_GATE_BYTES;

    for (int pass = 0; pass < 2; ++pass) {
        const uint8_t * w_row = (pass == 0) ? g_row : u_row;
        float acc[TM]{};

        for (int kb = 0; kb < (D_MODEL / 256); ++kb) {
            for (int32_t u = tid; u < total_u32; u += MOE_WG) {
                const int32_t m    = sycl::min(u / 80, cnt - 1);
                const int32_t rem  = u % 80;
                const int32_t blk8 = rem / 10;
                const int32_t widx = rem % 10;
                const int32_t tok  = tok_list[tile_off + m];
                const uint32_t * src_u32 = reinterpret_cast<const uint32_t *>(
                    hc_mixed_q8 + static_cast<size_t>(tok) * (D_MODEL / 32) + kb * 8 + blk8);
                slm_u32[u] = src_u32[widx];
            }
            sycl::group_barrier(item.get_group());

            const uint8_t * blk = w_row + static_cast<size_t>(kb) * 136;
            const uint32_t hdr0 = *reinterpret_cast<const uint32_t *>(blk);
            const uint32_t hdr1 = *reinterpret_cast<const uint32_t *>(blk + 4);
            const float d       = load_f16_from_u32(hdr0, 0);
            const uint32_t sc_h = hdr0 >> 16;
            const int ls = static_cast<int>(((hdr1 >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 8 + ib * 16 + half * 8);
            const uint32_t vlo0 =
                static_cast<uint32_t>(KVAL_U8[(q8.x() >>  0) & 0x0Fu]) |
                (static_cast<uint32_t>(KVAL_U8[(q8.x() >>  8) & 0x0Fu]) << 8) |
                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 16) & 0x0Fu]) << 16) |
                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 24) & 0x0Fu]) << 24);
            const uint32_t vhi0 =
                static_cast<uint32_t>(KVAL_U8[(q8.x() >>  4) & 0x0Fu]) |
                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 12) & 0x0Fu]) << 8) |
                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 20) & 0x0Fu]) << 16) |
                (static_cast<uint32_t>(KVAL_U8[(q8.x() >> 28) & 0x0Fu]) << 24);
            const uint32_t vlo1 =
                static_cast<uint32_t>(KVAL_U8[(q8.y() >>  0) & 0x0Fu]) |
                (static_cast<uint32_t>(KVAL_U8[(q8.y() >>  8) & 0x0Fu]) << 8) |
                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 16) & 0x0Fu]) << 16) |
                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 24) & 0x0Fu]) << 24);
            const uint32_t vhi1 =
                static_cast<uint32_t>(KVAL_U8[(q8.y() >>  4) & 0x0Fu]) |
                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 12) & 0x0Fu]) << 8) |
                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 20) & 0x0Fu]) << 16) |
                (static_cast<uint32_t>(KVAL_U8[(q8.y() >> 28) & 0x0Fu]) << 24);
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                const BlockQ8_1 & xb = slm_x_ptr[m * 8 + ib];
                int32_t sumi = dp4a_ss(static_cast<int32_t>(vlo0), xb.qs[half * 2 + 0], 0);
                sumi = dp4a_ss(static_cast<int32_t>(vhi0), xb.qs[4 + half * 2 + 0], sumi);
                sumi = dp4a_ss(static_cast<int32_t>(vlo1), xb.qs[half * 2 + 1], sumi);
                sumi = dp4a_ss(static_cast<int32_t>(vhi1), xb.qs[4 + half * 2 + 1], sumi);
                acc[m] = sycl::fma(dl * xb.d, static_cast<float>(sumi), acc[m]);
            }
            sycl::group_barrier(item.get_group());
        }

        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const float val = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lid == 0 && m < cnt) {
                if (pass == 0) {
                    slm_hid_ptr[m * MOE_SGS + sg_id] = val;
                } else {
                    slm_hid_ptr[m * MOE_SGS + sg_id] = silu_dev(slm_hid_ptr[m * MOE_SGS + sg_id]) * val;
                }
            }
        }
    }
    sycl::group_barrier(item.get_group());

    if (sg_id < cnt) {
        quantize_block_q8_1_sg16(
            sg, lid,
            slm_hid_ptr[sg_id * MOE_SGS + lid * 2 + 0],
            slm_hid_ptr[sg_id * MOE_SGS + lid * 2 + 1],
            hid_q8_all + static_cast<size_t>(tile_off + sg_id) * BLKS_PER_EXP + wg_blk);
    }
}

template <int TM = MOE_PREFILL_TM>
inline void launch_moe_batch_gate_up_swiglu_q8(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const BlockQ8_1 * hc_mixed_q8,
        BlockQ8_1 * hid_q8_all) {
    if (n_tiles <= 0) return;
    constexpr int MOE_WG      = 512;
    constexpr int MOE_SGS     = MOE_WG / SG_SIZE; // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / MOE_SGS; // 16

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(TM * 8), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(TM * MOE_SGS), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(WGS_PER_EXP) * MOE_WG),
                              sycl::range<2>(1, MOE_WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t tile_id = static_cast<int32_t>(item.get_global_id(0));
                const PrefillBucketTile tile = tiles[tile_id];
                auto slm_x_ptr   = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_hid_ptr = slm_hid.template get_multi_ptr<sycl::access::decorated::no>().get();
                moe_tile_gate_up_swiglu_q8_impl<TM>(
                    item, tile.exp_ptr, tile.offset, tile.count,
                    tok_list, hc_mixed_q8, slm_x_ptr, slm_hid_ptr, hid_q8_all);
            });
    });
}

template <int TM = MOE_PREFILL_TM>
inline void launch_moe_single_exp_gate_up_swiglu_q8(
        sycl::queue & q,
        const uint8_t * exp_ptr,
        int32_t base_offset,
        int32_t total_m,
        const int32_t * tok_list,
        const BlockQ8_1 * hc_mixed_q8,
        BlockQ8_1 * hid_q8_all) {
    if (total_m <= 0) return;
    constexpr int MOE_WG      = 512;
    constexpr int MOE_SGS     = MOE_WG / SG_SIZE; // 32
    constexpr int WGS_PER_EXP = D_FF_EXP / MOE_SGS; // 16
    const int32_t n_tiles = (total_m + TM - 1) / TM;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_x(sycl::range<1>(TM * 8), h);
        sycl::local_accessor<float, 1>     slm_hid(sycl::range<1>(TM * MOE_SGS), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(WGS_PER_EXP) * MOE_WG),
                              sycl::range<2>(1, MOE_WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t tile_id = static_cast<int32_t>(item.get_global_id(0));
                const int32_t off = base_offset + tile_id * TM;
                const int32_t cnt = sycl::min(TM, total_m - tile_id * TM);
                auto slm_x_ptr   = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_hid_ptr = slm_hid.template get_multi_ptr<sycl::access::decorated::no>().get();
                moe_tile_gate_up_swiglu_q8_impl<TM>(
                    item, exp_ptr, off, cnt,
                    tok_list, hc_mixed_q8, slm_x_ptr, slm_hid_ptr, hid_q8_all);
            });
    });
}

template <int TM = MOE_PREFILL_TM>
inline void moe_tile_down_scatter_q8_impl(
        sycl::nd_item<2> item,
        const uint8_t * exp_ptr,
        int32_t tile_off,
        int32_t cnt,
        const int32_t * tok_list,
        const int32_t * slot_list,
        const BlockQ8_1 * hid_q8_all,
        BlockQ8_1 * slm_hid_ptr,
        int32_t * slm_tok_ptr,
        int32_t * slm_slot_ptr,
        float * tok_exp) {
    constexpr int DOWN_WG      = 256;
    constexpr int DOWN_SGS     = DOWN_WG / SG_SIZE; // 16
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32;     // 16
    constexpr size_t DOWN_ROW_BYTES = (D_FF_EXP / 256) * 144;

    auto sg = item.get_sub_group();
    const int32_t wg_blk = static_cast<int32_t>(item.get_group(1)); // 0..127
    const int tid        = static_cast<int>(item.get_local_id(1));
    const int sg_id      = tid / SG_SIZE; // 0..15
    const int lid        = static_cast<int>(sg.get_local_id()[0]);
    const int32_t row    = wg_blk * DOWN_SGS + sg_id;

    uint32_t * slm_u32 = reinterpret_cast<uint32_t *>(slm_hid_ptr);
    const uint32_t * src_u32 = reinterpret_cast<const uint32_t *>(
        hid_q8_all + static_cast<size_t>(tile_off) * BLKS_PER_EXP);
    constexpr int32_t row_u32   = BLKS_PER_EXP * 10;
    constexpr int32_t total_u32 = TM * row_u32;
    for (int32_t u = tid; u < total_u32; u += DOWN_WG) {
        const int32_t m_clamped = sycl::min(u / row_u32, cnt - 1);
        const int32_t rem       = u % row_u32;
        slm_u32[u] = src_u32[m_clamped * row_u32 + rem];
    }
    if (tid < cnt) {
        slm_tok_ptr[tid]  = tok_list[tile_off + tid];
        slm_slot_ptr[tid] = slot_list[tile_off + tid];
    }
    sycl::group_barrier(item.get_group());

    const uint8_t * down_base = exp_ptr + EXP_GATE_BYTES + EXP_UP_BYTES + static_cast<size_t>(row) * DOWN_ROW_BYTES;
    const int c  = lid >> 2;
    const int l8 = lid & 3;
    float acc[TM]{};

    for (int kb = 0; kb < (D_FF_EXP / 256); ++kb) {
        const uint8_t * blk = down_base + static_cast<size_t>(kb) * 144;
        const uint32_t dd = *reinterpret_cast<const uint32_t *>(blk);
        const float d    = load_f16_from_u32(dd, 0);
        const float dmin = load_f16_from_u32(dd, 16);
        const uint32_t s0 = *reinterpret_cast<const uint32_t *>(blk + 4);
        const uint32_t s1 = *reinterpret_cast<const uint32_t *>(blk + 8);
        const uint32_t s2 = *reinterpret_cast<const uint32_t *>(blk + 12);
        float d1, min1, d2, min2;
        unpack_k4_scales(c, s0, s1, s2, d, dmin, d1, min1, d2, min2);
        const sycl::uint2 q8 = *reinterpret_cast<const sycl::uint2 *>(blk + 16 + c * 32 + l8 * 8);
        const uint32_t vlo0 = q8.x() & 0x0F0F0F0Fu;
        const uint32_t vlo1 = q8.y() & 0x0F0F0F0Fu;
        const uint32_t vhi0 = (q8.x() >> 4) & 0x0F0F0F0Fu;
        const uint32_t vhi1 = (q8.y() >> 4) & 0x0F0F0F0Fu;

        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            const BlockQ8_1 & xlo = slm_hid_ptr[m * BLKS_PER_EXP + kb * 8 + c * 2 + 0];
            const BlockQ8_1 & xhi = slm_hid_ptr[m * BLKS_PER_EXP + kb * 8 + c * 2 + 1];
            const int32_t sl = dp4a_ss(static_cast<int32_t>(vlo1), xlo.qs[l8 * 2 + 1],
                                       dp4a_ss(static_cast<int32_t>(vlo0), xlo.qs[l8 * 2 + 0], 0));
            const int32_t sh = dp4a_ss(static_cast<int32_t>(vhi1), xhi.qs[l8 * 2 + 1],
                                       dp4a_ss(static_cast<int32_t>(vhi0), xhi.qs[l8 * 2 + 0], 0));
            acc[m] = sycl::fma(d1 * xlo.d, static_cast<float>(sl), sycl::fma(d2 * xhi.d, static_cast<float>(sh), acc[m]));
            acc[m] = sycl::fma(-0.25f, sycl::fma(min1, xlo.s, min2 * xhi.s), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
        if (lid == 0 && m < cnt) {
            const size_t dst_off = (static_cast<size_t>(slm_tok_ptr[m]) * N_EXPERTS_USED + slm_slot_ptr[m]) * D_MODEL + row;
            tok_exp[dst_off] = s;
        }
    }
}

template <int TM = MOE_PREFILL_TM>
inline void launch_moe_batch_down_scatter_q8(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const int32_t * slot_list,
        const BlockQ8_1 * hid_q8_all,
        float * tok_exp) {
    if (n_tiles <= 0) return;
    constexpr int DOWN_WG      = 256;
    constexpr int DOWN_SGS     = DOWN_WG / SG_SIZE; // 16
    constexpr int WGS_PER_EXP  = D_MODEL / DOWN_SGS; // 128
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32; // 16

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_hid(sycl::range<1>(TM * BLKS_PER_EXP), h);
        sycl::local_accessor<int32_t, 1>   slm_tok(sycl::range<1>(TM), h);
        sycl::local_accessor<int32_t, 1>   slm_slot(sycl::range<1>(TM), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(WGS_PER_EXP) * DOWN_WG),
                              sycl::range<2>(1, DOWN_WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t tile_id = static_cast<int32_t>(item.get_global_id(0));
                const PrefillBucketTile tile = tiles[tile_id];
                auto slm_hid_ptr  = slm_hid.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_tok_ptr  = slm_tok.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_slot_ptr = slm_slot.template get_multi_ptr<sycl::access::decorated::no>().get();
                moe_tile_down_scatter_q8_impl<TM>(
                    item, tile.exp_ptr, tile.offset, tile.count,
                    tok_list, slot_list, hid_q8_all, slm_hid_ptr, slm_tok_ptr, slm_slot_ptr, tok_exp);
            });
    });
}

template <int TM = MOE_PREFILL_TM>
inline void launch_moe_single_exp_down_scatter_q8(
        sycl::queue & q,
        const uint8_t * exp_ptr,
        int32_t base_offset,
        int32_t total_m,
        const int32_t * tok_list,
        const int32_t * slot_list,
        const BlockQ8_1 * hid_q8_all,
        float * tok_exp) {
    if (total_m <= 0) return;
    constexpr int DOWN_WG      = 256;
    constexpr int DOWN_SGS     = DOWN_WG / SG_SIZE; // 16
    constexpr int WGS_PER_EXP  = D_MODEL / DOWN_SGS; // 128
    constexpr int BLKS_PER_EXP = D_FF_EXP / 32; // 16
    const int32_t n_tiles = (total_m + TM - 1) / TM;

    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<BlockQ8_1, 1> slm_hid(sycl::range<1>(TM * BLKS_PER_EXP), h);
        sycl::local_accessor<int32_t, 1>   slm_tok(sycl::range<1>(TM), h);
        sycl::local_accessor<int32_t, 1>   slm_slot(sycl::range<1>(TM), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), static_cast<size_t>(WGS_PER_EXP) * DOWN_WG),
                              sycl::range<2>(1, DOWN_WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const int32_t tile_id = static_cast<int32_t>(item.get_global_id(0));
                const int32_t off = base_offset + tile_id * TM;
                const int32_t cnt = sycl::min(TM, total_m - tile_id * TM);
                auto slm_hid_ptr  = slm_hid.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_tok_ptr  = slm_tok.template get_multi_ptr<sycl::access::decorated::no>().get();
                auto slm_slot_ptr = slm_slot.template get_multi_ptr<sycl::access::decorated::no>().get();
                moe_tile_down_scatter_q8_impl<TM>(
                    item, exp_ptr, off, cnt,
                    tok_list, slot_list, hid_q8_all, slm_hid_ptr, slm_tok_ptr, slm_slot_ptr, tok_exp);
            });
    });
}

template <typename TokExpT = float>
inline void launch_moe_reduce_slots(
        sycl::queue & q,
        const TokExpT * tok_exp,
        const float * top_w,
        float * block_out,
        int32_t n_tokens,
        const uint8_t * gpu_slot_mask = nullptr,
        const float * cpu_accum = nullptr) {
    const int32_t total = n_tokens * D_MODEL;
    const size_t global = static_cast<size_t>((total + WG_SIZE - 1) / WG_SIZE) * WG_SIZE;
    q.parallel_for(sycl::nd_range<1>(global, WG_SIZE), [=](sycl::nd_item<1> item) {
        const int32_t idx = static_cast<int32_t>(item.get_global_id(0));
        if (idx >= total) return;
        const int32_t t = idx / D_MODEL;
        const int32_t d = idx % D_MODEL;
        const float * tw = top_w + static_cast<size_t>(t) * N_EXPERTS_USED;
        const TokExpT * te = tok_exp + static_cast<size_t>(t) * N_EXPERTS_USED * D_MODEL + d;
        const uint8_t mask = gpu_slot_mask ? gpu_slot_mask[t] : static_cast<uint8_t>(0xFFu);
        float acc = 0.0f;
        for (int k = 0; k < N_EXPERTS_USED; ++k) {
            if (mask & (1u << k)) {
                acc = sycl::fma(tw[k], static_cast<float>(te[k * D_MODEL]), acc);
            }
        }
        if (cpu_accum) {
            acc += cpu_accum[idx];
        }
        block_out[idx] += acc;
    });
}

} // namespace qwen4::gpu

#include "dense_prefill_xmx.hpp"
