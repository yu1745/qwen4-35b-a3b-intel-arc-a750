#pragma once

// Prefill MoE expert kernels with one work-item per output row.
//
// A work-group takes a tile of up to T tokens routed to one expert. It stages the tile's
// Q8_1 activations in local memory once, and every work-item decodes the 4-bit weights of
// its row a single time and applies them to all T tokens (the activations are broadcast
// reads). The earlier kernels (moe_tile_*_impl) decoded the weights again for every four
// tokens and synchronized the work-group for every 256 input columns.

#include "dense_prefill_xmx.hpp"

#include <array>

namespace qwen4::gpu {

inline constexpr int MOE_PF_WG = 256;

// The eight 4-bit IQ4_XS codes of a weight word as two words of four int8 values:
// lo holds the low nibbles (elements 0..3 of the word), hi the high nibbles.
inline void iq4_decode_word(uint32_t q, int32_t & lo, int32_t & hi) {
    static constexpr uint8_t KVAL_U8[16] = {
        0x81u, 0x98u, 0xADu, 0xBFu, 0xCFu, 0xDDu, 0xEAu, 0xF6u,
        1u, 13u, 25u, 38u, 53u, 69u, 89u, 113u
    };
    lo = static_cast<int32_t>(
        static_cast<uint32_t>(KVAL_U8[(q >>  0) & 0x0Fu]) |
        (static_cast<uint32_t>(KVAL_U8[(q >>  8) & 0x0Fu]) << 8) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 16) & 0x0Fu]) << 16) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 24) & 0x0Fu]) << 24));
    hi = static_cast<int32_t>(
        static_cast<uint32_t>(KVAL_U8[(q >>  4) & 0x0Fu]) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 12) & 0x0Fu]) << 8) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 20) & 0x0Fu]) << 16) |
        (static_cast<uint32_t>(KVAL_U8[(q >> 28) & 0x0Fu]) << 24));
}

// gate/up (IQ4_XS, D_MODEL -> D_FF_EXP) + SwiGLU + Q8_1 quantization of the hidden row.
// Grid: tiles x 2 halves of the D_FF_EXP rows. Tile t covers tok_list[offset .. offset+count).
template <int T>
inline void launch_moe_pf_gate_up(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * hid_q8_all) {
    if (n_tiles <= 0) return;
    constexpr int WG = MOE_PF_WG;
    static_assert(D_FF_EXP == 2 * WG, "two work-groups cover the expert's hidden rows");
    constexpr int XB = D_MODEL / 32;                       // Q8_1 blocks per token: 64
    constexpr int XW = D_MODEL / 4;                        // int8x4 words per token: 512
    constexpr size_t ROW_BYTES = (D_MODEL / 256) * 136;    // IQ4_XS row: 1088
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int32_t, 1> slm_x(sycl::range<1>(T * XW), h);
        sycl::local_accessor<float, 1> slm_d(sycl::range<1>(T * XB), h);
        sycl::local_accessor<float, 1> slm_h(sycl::range<1>(T * WG), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_tiles), 2 * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                const PrefillBucketTile tile = tiles[item.get_group(0)];
                const int half = static_cast<int>(item.get_group(1));
                const int lid = static_cast<int>(item.get_local_id(1));
                int32_t * sx = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * sd = slm_d.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int u = lid; u < T * XB * 8; u += WG) {
                    const int w = u & 7;
                    const int tb = u >> 3;
                    const int t = tb / XB, b = tb % XB;
                    const int tt = sycl::min(t, tile.count - 1);
                    const BlockQ8_1 * xb = x_q8 + static_cast<size_t>(tok_list[tile.offset + tt]) * XB + b;
                    sx[t * XW + b * 8 + w] = xb->qs[w];
                    if (w == 0) sd[tb] = xb->d;
                }
                sycl::group_barrier(item.get_group());

                const int r = half * WG + lid;
                float * sh = slm_h.template get_multi_ptr<sycl::access::decorated::no>().get();  // T x WG
                #pragma unroll 1
                for (int pass = 0; pass < 2; ++pass) {
                    const uint8_t * w_row = tile.exp_ptr + (pass ? EXP_GATE_BYTES : 0) + static_cast<size_t>(r) * ROW_BYTES;
                    float acc[T];
                    #pragma unroll
                    for (int t = 0; t < T; ++t) acc[t] = 0.0f;
                    #pragma unroll 1
                    for (int kb = 0; kb < D_MODEL / 256; ++kb) {
                        const uint8_t * wb = w_row + kb * 136;
                        const sycl::uint2 wh = *reinterpret_cast<const sycl::uint2 *>(wb);
                        const float wd = load_f16_from_u32(wh.x(), 0);
                        #pragma unroll 1
                        for (int ib = 0; ib < 8; ++ib) {
                            const int ls = static_cast<int>(((wh.y() >> (4 * ib)) & 0x0Fu) | (((wh.x() >> (16 + 2 * ib)) & 3u) << 4));
                            const float dl = wd * static_cast<float>(ls - 32);
                            const sycl::uint2 q0 = *reinterpret_cast<const sycl::uint2 *>(wb + 8 + ib * 16);
                            const sycl::uint2 q1 = *reinterpret_cast<const sycl::uint2 *>(wb + 16 + ib * 16);
                            int32_t w[8];
                            iq4_decode_word(q0.x(), w[0], w[4]);
                            iq4_decode_word(q0.y(), w[1], w[5]);
                            iq4_decode_word(q1.x(), w[2], w[6]);
                            iq4_decode_word(q1.y(), w[3], w[7]);
                            const int blk = kb * 8 + ib;
                            #pragma unroll
                            for (int t = 0; t < T; ++t) {
                                const sycl::int4 xa = *reinterpret_cast<const sycl::int4 *>(sx + t * XW + blk * 8);
                                const sycl::int4 xc = *reinterpret_cast<const sycl::int4 *>(sx + t * XW + blk * 8 + 4);
                                int32_t si = dp4a_ss(w[0], xa.x(), 0);
                                si = dp4a_ss(w[1], xa.y(), si);
                                si = dp4a_ss(w[2], xa.z(), si);
                                si = dp4a_ss(w[3], xa.w(), si);
                                si = dp4a_ss(w[4], xc.x(), si);
                                si = dp4a_ss(w[5], xc.y(), si);
                                si = dp4a_ss(w[6], xc.z(), si);
                                si = dp4a_ss(w[7], xc.w(), si);
                                acc[t] = sycl::fma(dl * sd[t * XB + blk], static_cast<float>(si), acc[t]);
                            }
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < T; ++t) {
                        if (pass == 0) sh[t * WG + lid] = acc[t];
                        else sh[t * WG + lid] = silu_dev(sh[t * WG + lid]) * acc[t];
                    }
                }
                sycl::group_barrier(item.get_group());
                auto sg = item.get_sub_group();
                const int sg_id = lid / SG_SIZE;
                const int lane = lid % SG_SIZE;
                constexpr int N_SG = WG / SG_SIZE;
                constexpr int BLK_PER_WG = WG / 32;
                for (int qb = sg_id; qb < T * BLK_PER_WG; qb += N_SG) {
                    const int t = qb / BLK_PER_WG, b = qb % BLK_PER_WG;
                    if (t >= tile.count) break;
                    const float v0 = sh[t * WG + b * 32 + lane * 2];
                    const float v1 = sh[t * WG + b * 32 + lane * 2 + 1];
                    quantize_block_q8_1_sg16(
                        sg, lane, v0, v1,
                        hid_q8_all + static_cast<size_t>(tile.offset + t) * (D_FF_EXP / 32) + half * BLK_PER_WG + b);
                }
            });
    });
}

inline constexpr int MOE_XMX_TOKENS = 32;
inline constexpr int MOE_XMX_MIN_TOKENS = 16;
inline constexpr int MOE_XMX_PREP_EXPERTS = 8;
inline constexpr int MOE_XMX_PREP_TILES = 64;
inline constexpr size_t MOE_XMX_A_HALVES = static_cast<size_t>(MOE_XMX_TOKENS) * D_MODEL;
inline constexpr size_t MOE_XMX_B_HALVES = static_cast<size_t>(2) * D_FF_EXP * D_MODEL;

struct MoeXmxPrepGroup {
    std::array<const uint8_t *, MOE_XMX_PREP_EXPERTS> weights{};
    std::array<int32_t, MOE_XMX_PREP_EXPERTS> tile_ends{};
    int32_t count = 0;
};

inline sycl::vec<sycl::half, 4> moe_xmx_q8_word(const BlockQ8_1 & block, int word) {
    const uint32_t qs = static_cast<uint32_t>(block.qs[word]);
    sycl::vec<sycl::half, 4> values;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto v = static_cast<int8_t>((qs >> (8 * i)) & 0xFFu);
        values[i] = static_cast<sycl::half>(block.d * static_cast<float>(v));
    }
    return values;
}

inline void moe_xmx_pack_weight_subblock(const uint8_t * row, int kb, sycl::half * dst) {
    constexpr int PAIR_STRIDE = 16;
    float w[32];
    xmx_detail::decode_sub32<GGMLType::IQ4_XS>(row, kb, w);
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        const sycl::vec<sycl::half, 2> values(static_cast<sycl::half>(w[2 * p]),
                                               static_cast<sycl::half>(w[2 * p + 1]));
        *reinterpret_cast<sycl::vec<sycl::half, 2> *>(dst + p * PAIR_STRIDE) = values;
    }
}

// [tile][K block][token][32]. Each route is gathered and converted once, even
// though its activations are used by every output-channel work-group.
inline void launch_moe_xmx_pack_a(
        sycl::queue & q, const PrefillBucketTile * tiles, int32_t n_tiles,
        const int32_t * tok_list, const BlockQ8_1 * x_q8, sycl::half * packed_a) {
    constexpr int M = MOE_XMX_TOKENS, XB = D_MODEL / 32;
    constexpr int WORDS = D_MODEL / 4;
    const size_t count = static_cast<size_t>(n_tiles) * M * WORDS;
    q.parallel_for(sycl::range<1>(count), [=](sycl::id<1> id) {
        const size_t row = id[0] / WORDS;
        const int word = id[0] % WORDS;
        const int kb = word / 8;
        const size_t tile_idx = row / M;
        const int t = row % M;
        const auto tile = tiles[tile_idx];
        if (t >= ((tile.count + 7) / 8) * 8) return;
        const int tok = tok_list[tile.offset + sycl::min(t, tile.count - 1)];
        const auto & block = x_q8[static_cast<size_t>(tok) * XB + kb];
        const size_t dst = ((tile_idx * XB + kb) * M + t) * 32 + (word % 8) * 4;
        *reinterpret_cast<sycl::vec<sycl::half, 4> *>(packed_a + dst) = moe_xmx_q8_word(block, word % 8);
    });
}

// [expert][projection][8-column group][K pair][column][2]. Every token
// tile of an expert reads the same packed weights.
inline void launch_moe_xmx_pack_b(sycl::queue & q, MoeXmxPrepGroup group, sycl::half * packed_b) {
    constexpr int XB = D_MODEL / 32;
    constexpr size_t ROW_BYTES = EXP_GATE_BYTES / D_FF_EXP;
    constexpr size_t ROWS = static_cast<size_t>(D_FF_EXP) * XB;
    q.parallel_for(sycl::range<1>(static_cast<size_t>(group.count) * 2 * ROWS), [=](sycl::id<1> id) {
        const int row = id[0] % D_FF_EXP;
        const int kb = (id[0] / D_FF_EXP) % XB;
        const size_t projection = id[0] / ROWS;
        const uint8_t * src = group.weights[projection / 2] + (projection % 2) * EXP_GATE_BYTES +
                              row * ROW_BYTES;
        sycl::half * dst = packed_b + projection * (MOE_XMX_B_HALVES / 2) +
                          (row / 8) * (D_MODEL * 8) + kb * (32 * 8) + (row % 8) * 2;
        moe_xmx_pack_weight_subblock(src, kb, dst);
    });
}

// Grouped expert GEMM. Each work-group owns up to 32 routed tokens and 32 hidden
// channels. Both IQ4_XS projections share the activation tile and only Q8_1
// SwiGLU blocks are written to global memory.
template <bool Prepared = false>
inline void launch_moe_gate_up_xmx(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const BlockQ8_1 * x_q8,
        BlockQ8_1 * hid_q8_all,
        const sycl::half * packed_a = nullptr,
        const sycl::half * packed_b = nullptr,
        MoeXmxPrepGroup prep = {}) {
    if (n_tiles <= 0) return;
    namespace jm = sycl::ext::oneapi::experimental::matrix;
    constexpr int SG = 8, N = 32, K = 32, M = MOE_XMX_TOKENS;
    constexpr int WG = N;
    constexpr int B_LD = 2 * SG;
    constexpr int XB = D_MODEL / 32, HB = D_FF_EXP / 32;
    constexpr size_t ROW_BYTES = EXP_GATE_BYTES / D_FF_EXP;
    static_assert(D_FF_EXP % N == 0 && D_MODEL % K == 0);
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<sycl::half, 1> a(sycl::range<1>(Prepared ? 1 : M * K), h);
        sycl::local_accessor<sycl::half, 1> b(sycl::range<1>(Prepared ? 1 : 2 * K * N), h);
        sycl::local_accessor<float, 1> c(sycl::range<1>(2 * M * N), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_tiles, (D_FF_EXP / N) * WG), sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG)]] {
                const int32_t tile_idx = static_cast<int32_t>(item.get_group(0));
                const auto tile = tiles[tile_idx];
                const int row0 = static_cast<int>(item.get_group(1)) * N;
                const int lid = static_cast<int>(item.get_local_id(1));
                const int sg_id = lid / SG, lane = lid % SG;
                const auto sg = item.get_sub_group();
                const int m_tiles = (tile.count + 7) / 8;
                auto a_ptr = a.template get_multi_ptr<sycl::access::decorated::no>();
                auto b_ptr = b.template get_multi_ptr<sycl::access::decorated::no>();
                auto c_ptr = c.template get_multi_ptr<sycl::access::decorated::no>();
                jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 8> gate[M / 8], up[M / 8];
                #pragma unroll
                for (int m = 0; m < M / 8; ++m) {
                    jm::joint_matrix_fill(sg, gate[m], 0.0f);
                    jm::joint_matrix_fill(sg, up[m], 0.0f);
                }

                const sycl::half * a_tile = packed_a;
                const sycl::half * b_columns = packed_b;
                if constexpr (Prepared) {
                    int32_t expert = 0;
                    while (expert + 1 < prep.count && tile_idx >= prep.tile_ends[expert]) ++expert;
                    a_tile += static_cast<size_t>(tile_idx) * MOE_XMX_A_HALVES;
                    b_columns += static_cast<size_t>(expert) * MOE_XMX_B_HALVES +
                                 (row0 + sg_id * SG) * D_MODEL;
                }

                for (int k0 = 0; k0 < XB; ++k0) {
                    if constexpr (!Prepared) {
                        for (int t = lid; t < m_tiles * 8; t += WG) {
                            const int tok = tok_list[tile.offset + sycl::min(t, tile.count - 1)];
                            const BlockQ8_1 & xb = x_q8[static_cast<size_t>(tok) * XB + k0];
                            #pragma unroll
                            for (int w = 0; w < 8; ++w) {
                                *reinterpret_cast<sycl::vec<sycl::half, 4> *>(
                                    a_ptr.get() + t * K + w * 4) = moe_xmx_q8_word(xb, w);
                            }
                        }

                        // Store each subgroup's eight channels together in XMX packed layout.
                        for (int job = lid; job < 2 * N; job += WG) {
                            const int proj = job / N, row = job % N;
                            const auto * src = tile.exp_ptr + proj * EXP_GATE_BYTES +
                                              static_cast<size_t>(row0 + row) * ROW_BYTES;
                            const int packed_row = (row / SG) * K * SG + (row % SG) * 2;
                            moe_xmx_pack_weight_subblock(src, k0, b_ptr.get() + proj * K * N + packed_row);
                        }
                        sycl::group_barrier(item.get_group());
                    }
                    #pragma unroll
                    for (int k = 0; k < K; k += 16) {
                        using MatB = jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::b,
                                                      16, 8, jm::layout::ext_intel_packed>;
                        MatB bg, bu;
                        if constexpr (Prepared) {
                            auto w = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                               sycl::access::decorated::no>(
                                b_columns + (k0 * K + k) * SG);
                            jm::joint_matrix_load(sg, bg, w, B_LD);
                            jm::joint_matrix_load(sg, bu, w + MOE_XMX_B_HALVES / 2, B_LD);
                        } else {
                            const int offset = sg_id * K * SG + (k / 2) * B_LD;
                            jm::joint_matrix_load(sg, bg, b_ptr + offset, B_LD);
                            jm::joint_matrix_load(sg, bu, b_ptr + K * N + offset, B_LD);
                        }
                        #pragma unroll
                        for (int m = 0; m < M / 8; ++m) {
                            if (m >= m_tiles) break;
                            jm::joint_matrix<sycl::sub_group, sycl::half, jm::use::a, 8, 16, jm::layout::row_major> am;
                            if constexpr (Prepared) {
                                auto x = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                   sycl::access::decorated::no>(
                                    a_tile + (k0 * M + m * 8) * K + k);
                                jm::joint_matrix_load(sg, am, x, K);
                            } else {
                                jm::joint_matrix_load(sg, am, a_ptr + m * 8 * K + k, K);
                            }
                            jm::joint_matrix_mad(sg, gate[m], am, bg, gate[m]);
                            jm::joint_matrix_mad(sg, up[m], am, bu, up[m]);
                        }
                    }
                    if constexpr (!Prepared) sycl::group_barrier(item.get_group());
                }

                for (int m = 0; m < m_tiles; ++m) {
                    const int offset = m * 8 * N + sg_id * 8;
                    jm::joint_matrix_store(sg, gate[m], c_ptr + offset, N, jm::layout::row_major);
                    jm::joint_matrix_store(sg, up[m], c_ptr + M * N + offset, N, jm::layout::row_major);
                }
                sycl::group_barrier(item.get_group());

                // One SIMD8 subgroup quantizes one 32-channel block, four values per lane.
                for (int block = sg_id; block < tile.count * (N / 32); block += WG / SG) {
                    const int t = block / (N / 32), n = block % (N / 32);
                    const int offset = t * N + n * 32 + lane * 4;
                    float v[4], amax = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        v[i] = silu_dev(c_ptr[offset + i]) * c_ptr[M * N + offset + i];
                        amax = sycl::fmax(amax, sycl::fabs(v[i]));
                    }
                    amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float d = amax * (1.0f / 127.0f);
                    const float inv_d = amax > 0.0f ? 127.0f / amax : 0.0f;
                    int32_t sum = 0;
                    uint32_t packed = 0;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int32_t qi = static_cast<int32_t>(sycl::rint(v[i] * inv_d));
                        sum += qi;
                        packed |= (static_cast<uint32_t>(qi) & 0xFFu) << (8 * i);
                    }
                    sum = sycl::reduce_over_group(sg, sum, sycl::plus<int32_t>());
                    auto * dst = hid_q8_all + static_cast<size_t>(tile.offset + t) * HB + row0 / 32 + n;
                    dst->qs[lane] = static_cast<int32_t>(packed);
                    if (lane == 0) {
                        dst->d = d;
                        dst->s = d * static_cast<float>(sum);
                    }
                }
            });
    });
}

// down (Q4_K, D_FF_EXP -> D_MODEL), written to tok_exp[(tok * 8 + slot) * D_MODEL + row].
// Grid: input tiles x token subtiles x D_MODEL / 256 row groups.
template <int T, int InputTile = T>
inline void launch_moe_pf_down(
        sycl::queue & q,
        const PrefillBucketTile * tiles,
        int32_t n_tiles,
        const int32_t * tok_list,
        const int32_t * slot_list,
        const BlockQ8_1 * hid_q8_all,
        float * tok_exp) {
    if (n_tiles <= 0) return;
    constexpr int WG = MOE_PF_WG;
    constexpr int ROW_GROUPS = D_MODEL / WG;
    constexpr int TOKEN_GROUPS = (InputTile + T - 1) / T;
    constexpr int HB = D_FF_EXP / 32;                      // 16 blocks per hidden row
    constexpr int HW = D_FF_EXP / 4;                       // 128 words
    constexpr size_t ROW_BYTES = (D_FF_EXP / 256) * 144;   // Q4_K row: 288
    q.submit([&](sycl::handler & h) {
        sycl::local_accessor<int32_t, 1> slm_x(sycl::range<1>(T * HW), h);
        sycl::local_accessor<float, 1> slm_d(sycl::range<1>(T * HB), h);
        sycl::local_accessor<float, 1> slm_s(sycl::range<1>(T * HB), h);
        sycl::local_accessor<int32_t, 1> slm_dst(sycl::range<1>(T), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_tiles, TOKEN_GROUPS * D_MODEL),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(SG_SIZE)]] {
                auto tile = tiles[item.get_group(0)];
                const int group = static_cast<int>(item.get_group(1));
                if constexpr (TOKEN_GROUPS > 1) {
                    const int token_base = group / ROW_GROUPS * T;
                    if (token_base >= tile.count) return;
                    tile.offset += token_base;
                    tile.count = sycl::min(T, tile.count - token_base);
                }
                const int lid = static_cast<int>(item.get_local_id(1));
                const int row = group % ROW_GROUPS * WG + lid;
                int32_t * sx = slm_x.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * sd = slm_d.template get_multi_ptr<sycl::access::decorated::no>().get();
                float * ss = slm_s.template get_multi_ptr<sycl::access::decorated::no>().get();
                int32_t * sdst = slm_dst.template get_multi_ptr<sycl::access::decorated::no>().get();
                for (int u = lid; u < T * HB * 8; u += WG) {
                    const int w = u & 7;
                    const int tb = u >> 3;
                    const int t = tb / HB, b = tb % HB;
                    const int tt = sycl::min(t, tile.count - 1);
                    const BlockQ8_1 * xb = hid_q8_all + static_cast<size_t>(tile.offset + tt) * HB + b;
                    sx[t * HW + b * 8 + w] = xb->qs[w];
                    if (w == 0) { sd[tb] = xb->d; ss[tb] = xb->s; }
                }
                if (lid < T) {
                    const int tt = sycl::min(lid, tile.count - 1);
                    sdst[lid] = tok_list[tile.offset + tt] * N_EXPERTS_USED + slot_list[tile.offset + tt];
                }
                sycl::group_barrier(item.get_group());

                const uint8_t * base = tile.exp_ptr + EXP_GATE_BYTES + EXP_UP_BYTES + static_cast<size_t>(row) * ROW_BYTES;
                float acc[T];
                #pragma unroll
                for (int t = 0; t < T; ++t) acc[t] = 0.0f;
                for (int kb = 0; kb < D_FF_EXP / 256; ++kb) {
                    const uint8_t * blk = base + kb * 144;
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4 *>(blk);
                    const float d    = load_f16_from_u32(hdr.x(), 0);
                    const float dmin = load_f16_from_u32(hdr.x(), 16);
                    #pragma unroll 1
                    for (int c = 0; c < 4; ++c) {
                        float d1, min1, d2, min2;
                        unpack_k4_scales(c, hdr.y(), hdr.z(), hdr.w(), d, dmin, d1, min1, d2, min2);
                        const sycl::uint4 qa = *reinterpret_cast<const sycl::uint4 *>(blk + 16 + c * 32);
                        const sycl::uint4 qb = *reinterpret_cast<const sycl::uint4 *>(blk + 32 + c * 32);
                        const uint32_t qw[8] = {qa.x(), qa.y(), qa.z(), qa.w(), qb.x(), qb.y(), qb.z(), qb.w()};
                        int32_t lo[8], hi[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            lo[i] = static_cast<int32_t>(qw[i] & 0x0F0F0F0Fu);
                            hi[i] = static_cast<int32_t>((qw[i] >> 4) & 0x0F0F0F0Fu);
                        }
                        const int b_lo = kb * 8 + c * 2;
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            const int32_t * xl = sx + t * HW + b_lo * 8;
                            const sycl::int4 x0 = *reinterpret_cast<const sycl::int4 *>(xl);
                            const sycl::int4 x1 = *reinterpret_cast<const sycl::int4 *>(xl + 4);
                            const sycl::int4 x2 = *reinterpret_cast<const sycl::int4 *>(xl + 8);
                            const sycl::int4 x3 = *reinterpret_cast<const sycl::int4 *>(xl + 12);
                            int32_t il = dp4a_ss(lo[0], x0.x(), 0);
                            il = dp4a_ss(lo[1], x0.y(), il);
                            il = dp4a_ss(lo[2], x0.z(), il);
                            il = dp4a_ss(lo[3], x0.w(), il);
                            il = dp4a_ss(lo[4], x1.x(), il);
                            il = dp4a_ss(lo[5], x1.y(), il);
                            il = dp4a_ss(lo[6], x1.z(), il);
                            il = dp4a_ss(lo[7], x1.w(), il);
                            int32_t ih = dp4a_ss(hi[0], x2.x(), 0);
                            ih = dp4a_ss(hi[1], x2.y(), ih);
                            ih = dp4a_ss(hi[2], x2.z(), ih);
                            ih = dp4a_ss(hi[3], x2.w(), ih);
                            ih = dp4a_ss(hi[4], x3.x(), ih);
                            ih = dp4a_ss(hi[5], x3.y(), ih);
                            ih = dp4a_ss(hi[6], x3.z(), ih);
                            ih = dp4a_ss(hi[7], x3.w(), ih);
                            const int bt = t * HB + b_lo;
                            float a = acc[t];
                            a = sycl::fma(d1 * sd[bt], static_cast<float>(il), a);
                            a = sycl::fma(d2 * sd[bt + 1], static_cast<float>(ih), a);
                            a = sycl::fma(-min1, ss[bt], a);
                            a = sycl::fma(-min2, ss[bt + 1], a);
                            acc[t] = a;
                        }
                    }
                }
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    if (t < tile.count) tok_exp[static_cast<size_t>(sdst[t]) * D_MODEL + row] = acc[t];
                }
            });
    });
}

} // namespace qwen4::gpu
